#!/usr/bin/env python3
"""One-pass baseline and a retrieval/verification/self-check agent."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import uuid
from datetime import datetime, timezone

from src.agent import run_agent
from src.baseline import run_baseline
from src.llm import LLMClient
from src.paper_loader import load_inputs
from src.prompts import VERSION
from src.validation import ROOT, parse_json, write_json


def load_config(path):
    config = parse_json(path.read_text(encoding="utf-8"))
    provider = config.get("provider", "vllm")
    if provider not in ("vllm", "openrouter"):
        raise ValueError("Unknown API provider")
    if provider == "openrouter":
        budget = config.get("max_run_cost_usd")
        if (
            isinstance(budget, bool)
            or not isinstance(budget, (int, float))
            or not math.isfinite(budget)
            or budget <= 0
        ):
            raise ValueError("max_run_cost_usd must be positive and finite")
        prefs = config.get("provider_preferences", {})
        if (
            not prefs.get("only")
            or prefs.get("allow_fallbacks") is not False
            or prefs.get("require_parameters") is not True
        ):
            raise ValueError("OpenRouter requires explicit provider pinning and parameter support")
        for field in ("prompt", "completion"):
            price = prefs.get("max_price", {}).get(field)
            if (
                isinstance(price, bool)
                or not isinstance(price, (int, float))
                or not math.isfinite(price)
                or price <= 0
            ):
                raise ValueError("Set positive provider price caps in USD per million tokens")
    if config["baseline_context"] not in ("auto", "full", "bm25"):
        raise ValueError("baseline_context must be auto, full or bm25")
    for field in ("context_window", "max_tokens", "context_margin", "top_k", "timeout_seconds"):
        if type(config[field]) is not int or config[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if type(config["neighbors"]) is not int or config["neighbors"] < 0:
        raise ValueError("neighbors must be a nonnegative integer")
    if type(config["max_search_rounds"]) is not int or not 1 <= config["max_search_rounds"] <= 3:
        raise ValueError("max_search_rounds must be 1..3")
    if type(config["enable_thinking"]) is not bool:
        raise ValueError("enable_thinking must be boolean")
    if config["max_tokens"] + config["context_margin"] >= config["context_window"]:
        raise ValueError("No token budget left for prompts")
    return config


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["baseline", "agent"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--output", required=True, help="New file; existing results are never overwritten"
    )
    parser.add_argument("--config", default="configs/openrouter-deepseek.json")
    parser.add_argument(
        "--no-self-check", action="store_true", help="Agent ablation; keep separate outputs"
    )
    args = parser.parse_args()
    if args.no_self_check and args.method != "agent":
        parser.error("--no-self-check applies only to agent")
    input_path = (ROOT / args.input).resolve()
    output_path = (ROOT / args.output).resolve()
    if output_path.exists():
        parser.error("Output already exists. Choose a new filename to preserve raw results.")
    config = load_config(ROOT / args.config)
    rows, papers = load_inputs(input_path, ROOT)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    log_dir = ROOT / "logs" / run_id
    log_dir.mkdir(parents=True)
    client = LLMClient(config, log_dir / "calls")
    manifest = {
        "run_id": run_id,
        "method": args.method,
        "self_check": args.method == "agent" and not args.no_self_check,
        "config": config,
        "effective_base_url": client.base_url,
        "prompt_version": VERSION,
        "input": str(input_path),
        "output": str(output_path),
        "input_sha256": digest(input_path),
        "paper_sha256": {name: digest(ROOT / name) for name in papers},
        "code_sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for p in sorted(
                list((ROOT / "src").glob("*.py"))
                + list((ROOT / "schemas").glob("*.json"))
                + [ROOT / "run.py", ROOT / "requirements.txt"]
            )
        },
        "python": platform.python_version(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "starting",
        "completed": 0,
        "preflight_token_count_method": client.token_count_method,
        "cost_note": (
            "OpenRouter usage.cost: actual reported USD; conservative per-attempt budget reservations."
            if client.provider == "openrouter"
            else "Local inference: monetary cost not measured; actual calls/tokens/time recorded."
        ),
    }
    write_json(log_dir / "run.json", manifest)
    started = time.monotonic()
    try:
        manifest["server_models"] = client.preflight()
        manifest["status"] = "running"
        write_json(log_dir / "run.json", manifest)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents concurrent writers from mixing raw runs.
        with output_path.open("x", encoding="utf-8") as stream:
            for index, row in enumerate(rows, 1):
                trace = log_dir / f"instance_{index:04d}"
                paper = papers[row["article_path"]]
                if args.method == "baseline":
                    result = run_baseline(row, paper, client, config, trace)
                else:
                    result = run_agent(
                        row, paper, client, config, trace, self_check=not args.no_self_check
                    )
                stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                manifest["completed"] += 1
                print(f"[{index}/{len(rows)}] {row['instance_id']}: saved", flush=True)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        # Technical failures never become scientific "insufficient" labels.
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - started
        manifest["llm_calls"] = client.calls
        manifest["generation_calls"] = len(client.calls)
        manifest["generation_attempts"] = client.serial
        manifest["tokenization_calls"] = client.tokenization_calls
        manifest["total_prompt_tokens"] = sum(
            c["usage"].get("prompt_tokens", 0) for c in client.calls
        )
        manifest["total_completion_tokens"] = sum(
            c["usage"].get("completion_tokens", 0) for c in client.calls
        )
        manifest["total_cost_usd"] = client.cost_usd if client.provider == "openrouter" else None
        manifest["reserved_upper_cost_usd"] = (
            client.reserved_upper_cost_usd if client.provider == "openrouter" else None
        )
        client.save_log(log_dir / "run.json", manifest)
        print(f"Run log: {log_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
