"""Small OpenAI-compatible HTTP client. No implicit retries or content repair."""

import json
import math
import os
import re
import stat
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from .validation import ROOT, parse_json, write_json


class NoCredentialRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if req.has_header("Authorization"):
            raise RuntimeError("Authenticated API redirects are disabled")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def response_schema(stage):
    prediction = parse_json((ROOT / "schemas/prediction.schema.json").read_text())
    prediction.pop("$schema", None)
    prediction.pop("title", None)
    string_array = {"type": "array", "items": {"type": "string"}}
    if stage == "plan":
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["queries", "checks"],
            "properties": {
                "queries": {**string_array, "minItems": 1, "maxItems": 4},
                "checks": {**string_array, "minItems": 1, "maxItems": 8},
            },
        }
    elif stage.startswith("self_check"):
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["prediction", "needs_more_evidence", "search_queries", "check_notes"],
            "properties": {
                "prediction": prediction,
                "needs_more_evidence": {"type": "boolean"},
                "search_queries": {**string_array, "maxItems": 4},
                "check_notes": {"type": "string", "minLength": 1},
            },
        }
    else:
        schema = prediction
    # This server's XGrammar supports structural constraints but rejects e.g.
    # uniqueItems and some numeric/string bounds. Keep full checks locally.
    unsupported = {
        "uniqueItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "multipleOf",
    }

    def structural(value):
        if isinstance(value, dict):
            return {k: structural(v) for k, v in value.items() if k not in unsupported}
        if isinstance(value, list):
            return [structural(v) for v in value]
        return value

    return {
        "type": "json_schema",
        "json_schema": {"name": "sciaudit_response", "strict": True, "schema": structural(schema)},
    }


class LLMClient:
    def __init__(self, config, log_dir):
        self.config = config
        self.base_url = os.getenv("SCIAUDIT_BASE_URL", config["base_url"]).rstrip("/")
        self.provider = config.get("provider", "vllm")
        if self.provider not in ("vllm", "openrouter"):
            raise ValueError("Unknown API provider")
        if self.provider == "openrouter":
            url = urlsplit(self.base_url)
            if url.scheme != "https" or url.netloc != "openrouter.ai" or url.path != "/api/v1":
                raise ValueError("OpenRouter credentials require https://openrouter.ai/api/v1")
        self.log_dir = Path(log_dir)
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoCredentialRedirect()
        )
        self.calls = []
        self.serial = 0
        self.tokenization_calls = 0
        self.observed_model = None
        self.cost_usd = 0.0
        self.reserved_upper_cost_usd = 0.0
        self.token_count_method = (
            "utf8_byte_upper_estimate_with_framing"
            if self.provider == "openrouter"
            else "server_tokenizer"
        )
        self._key = None

    def api_key(self):
        if self._key is not None:
            return self._key
        if self.provider == "vllm":
            self._key = os.getenv("SCIAUDIT_API_KEY", "")
            return self._key
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            path = Path(
                self.config.get("api_key_file", "~/.config/sciaudit-llm/openrouter.key")
            ).expanduser()
            mode = path.lstat()
            if (
                not stat.S_ISREG(mode.st_mode)
                or mode.st_uid != os.geteuid()
                or stat.S_IMODE(mode.st_mode) & 0o077
            ):
                raise ValueError(
                    "API key file must be a private regular file owned by this user (chmod 600)"
                )
            key = path.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"sk-or-v1-[0-9a-f]{64}", key):
            raise ValueError("Invalid OpenRouter key format (value not logged)")
        self._key = key
        return key

    def redact(self, value):
        if isinstance(value, str):
            if self._key:
                value = value.replace(self._key, "[REDACTED]")
            return re.sub(r"sk-or-v1-[0-9a-fA-F]{16,}", "[REDACTED]", value)
        if isinstance(value, dict):
            return {k: self.redact(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.redact(v) for v in value]
        return value

    def save_log(self, path, value):
        write_json(path, self.redact(value))

    def request(self, route, payload=None):
        headers = {"Content-Type": "application/json"}
        key = self.api_key()
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(
            self.base_url + route,
            data=None
            if payload is None
            else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(),
            headers=headers,
        )
        try:
            with self.opener.open(request, timeout=self.config["timeout_seconds"]) as response:
                return parse_json(response.read().decode())
        except urllib.error.HTTPError as exc:
            detail = self.redact(exc.read().decode(errors="replace"))[:1500]
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    def preflight(self):
        result = self.request("/models")
        found = next((m for m in result["data"] if m["id"] == self.config["model"]), None)
        if found is None:
            raise ValueError(f"Configured model not served: {self.config['model']}")
        limit = found.get("max_model_len") or found.get("context_length")
        if limit and self.config["context_window"] > limit:
            raise ValueError(f"Configured context exceeds server limit {limit}")
        self.observed_model = found
        return {"data": [found]}

    def count_tokens(self, messages):
        if self.provider == "openrouter":
            # OpenRouter has no vLLM /tokenize route. Byte count deliberately
            # overestimates ordinary BPE token counts, with chat/schema reserve.
            # Exact billed token usage is taken only from the API response.
            return (
                len(json.dumps(messages, ensure_ascii=False).encode("utf-8"))
                + 256 * len(messages)
                + 1024
            )
        # /tokenize lives beside /v1, not inside /v1.
        original = self.base_url
        self.base_url = original.removesuffix("/v1")
        try:
            result = self.request(
                "/tokenize",
                {
                    "model": self.config["model"],
                    "messages": messages,
                    "add_generation_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": self.config["enable_thinking"]},
                },
            )
            self.tokenization_calls += 1
            return result["count"]
        finally:
            self.base_url = original

    def fits(self, messages):
        count = self.count_tokens(messages)
        return count + self.config["max_tokens"] + self.config["context_margin"] <= self.config[
            "context_window"
        ], count

    def complete(self, messages, instance_id, stage):
        fits, count = self.fits(messages)
        if not fits:
            raise ValueError(f"{stage}: prompt exceeds context budget; no truncation was performed")
        payload = {
            "model": self.config["model"],
            "messages": messages,
            "temperature": self.config["temperature"],
            "top_p": self.config["top_p"],
            "seed": self.config["seed"],
            "max_tokens": self.config["max_tokens"],
            "response_format": response_schema(stage),
        }
        if self.provider == "openrouter":
            payload["reasoning"] = {"enabled": self.config["enable_thinking"]}
            payload["provider"] = self.config["provider_preferences"]
            prices = self.config["provider_preferences"]["max_price"]
            upper_cost = (
                count * prices["prompt"] + self.config["max_tokens"] * prices["completion"]
            ) / 1_000_000
            # Reserve every attempt, including failures with unknown billing.
            if self.reserved_upper_cost_usd + upper_cost > self.config["max_run_cost_usd"]:
                raise ValueError("Run budget would be exceeded; request was not sent")
            self.reserved_upper_cost_usd += upper_cost
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": self.config["enable_thinking"]}
        self.serial += 1
        stem = f"{self.serial:04d}_{stage}"
        record = {
            "instance_id": instance_id,
            "stage": stage,
            "request": payload,
            "prompt_tokens_preflight": count,
            "preflight_token_count_method": self.token_count_method,
        }
        self.save_log(self.log_dir / (stem + "_request.json"), record)
        started = time.monotonic()
        try:
            raw = self.request("/chat/completions", payload)
            record.update(response=raw, elapsed_seconds=time.monotonic() - started)
            self.save_log(self.log_dir / (stem + "_response.json"), record)
            actual_cost = raw.get("usage", {}).get("cost")
            if actual_cost is not None:
                if (
                    isinstance(actual_cost, bool)
                    or not isinstance(actual_cost, (int, float))
                    or not math.isfinite(actual_cost)
                    or actual_cost < 0
                ):
                    raise ValueError("Invalid reported inference cost")
                self.cost_usd += actual_cost
            self.calls.append(
                {
                    "instance_id": instance_id,
                    "stage": stage,
                    "elapsed_seconds": record["elapsed_seconds"],
                    "usage": raw.get("usage", {}),
                    "model": raw.get("model"),
                    "system_fingerprint": raw.get("system_fingerprint"),
                    "provider": raw.get("provider"),
                    "cost_usd": actual_cost,
                }
            )
            if self.provider == "openrouter" and actual_cost is None:
                raise ValueError(
                    "OpenRouter omitted usage.cost; stopping instead of spending untracked credits"
                )
            expected_provider = self.config.get("expected_provider")
            if expected_provider and raw.get("provider") != expected_provider:
                raise ValueError("Server returned a different inference provider")
            if raw.get("model") != self.config["model"]:
                raise ValueError("Server returned a different model ID")
            choice = raw["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError(f"Incomplete generation: {choice['finish_reason']}")
            result = parse_json(choice["message"]["content"])
            if not isinstance(result, dict):
                raise ValueError("Expected model JSON object")
            return result
        except Exception as exc:
            self.save_log(
                self.log_dir / (stem + "_error.json"),
                {
                    "instance_id": instance_id,
                    "stage": stage,
                    "elapsed_seconds": time.monotonic() - started,
                    "error": str(exc),
                },
            )
            raise
