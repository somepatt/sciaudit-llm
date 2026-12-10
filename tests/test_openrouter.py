import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from run import load_config
from scripts.set_openrouter_key import save_key
from src.llm import LLMClient
from src.validation import ROOT

FAKE_KEY = "sk-or-v1-" + "a" * 64


def reply(config, cost=0.0001, provider="DeepInfra", finish="stop"):
    return {
        "model": config["model"],
        "provider": provider,
        "choices": [{"finish_reason": finish, "message": {"content": '{"ok":true}'}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 5, "cost": cost},
    }


class OpenRouterTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        self.config = load_config(ROOT / "configs/openrouter-deepseek.json")
        self.config["api_key_file"] = str(self.path / "credentials/openrouter.key")

    def tearDown(self):
        self.temp.cleanup()
        self.env.stop()

    def client(self):
        return LLMClient(self.config, self.path / "logs")

    def test_cloud_payload_and_cost_do_not_use_vllm_routes(self):
        client = self.client()
        requests = []

        def request(route, payload=None):
            requests.append((route, payload))
            return reply(self.config)

        client.request = request
        client.complete([{"role": "user", "content": "hello"}], "test", "baseline")
        self.assertEqual(len(requests), 1)
        route, payload = requests[0]
        self.assertEqual(route, "/chat/completions")
        self.assertNotIn("chat_template_kwargs", payload)
        self.assertEqual(payload["reasoning"], {"enabled": False})
        self.assertFalse(payload["provider"]["allow_fallbacks"])
        self.assertEqual(payload["provider"]["only"], ["deepinfra/fp8"])
        self.assertAlmostEqual(client.cost_usd, 0.0001)

    def test_token_preflight_is_labeled_conservative_and_local(self):
        client = self.client()
        client.request = lambda *a: self.fail("No tokenizer HTTP request expected")
        messages = [{"role": "user", "content": "Проверка на русском"}]
        self.assertGreaterEqual(
            client.count_tokens(messages), len(json.dumps(messages, ensure_ascii=False).encode())
        )
        self.assertIn("estimate", client.token_count_method)

    def test_budget_stops_before_network_or_attempt_counter(self):
        self.config["max_run_cost_usd"] = 0.000000001
        client = self.client()
        client.request = lambda *a: self.fail("Budget violation must not spend")
        with self.assertRaisesRegex(ValueError, "budget"):
            client.complete([{"role": "user", "content": "test"}], "test", "plan")
        self.assertEqual(client.serial, 0)

    def test_private_key_file_is_loaded_and_logs_redact_it(self):
        path = save_key(FAKE_KEY, self.config["api_key_file"])
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
        client = self.client()
        self.assertEqual(client.api_key(), FAKE_KEY)
        client.save_log(self.path / "redacted.json", {"x": FAKE_KEY, "nested": [FAKE_KEY]})
        self.assertNotIn(FAKE_KEY, (self.path / "redacted.json").read_text())

    def test_world_readable_key_and_symlink_are_rejected(self):
        path = save_key(FAKE_KEY, self.config["api_key_file"])
        path.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "private regular file"):
            self.client().api_key()
        path.chmod(0o600)
        link = self.path / "keylink"
        link.symlink_to(path)
        self.config["api_key_file"] = str(link)
        with self.assertRaisesRegex(ValueError, "private regular file"):
            self.client().api_key()

    def test_environment_override_has_no_logged_key(self):
        os.environ["OPENROUTER_API_KEY"] = FAKE_KEY
        client = self.client()
        self.assertEqual(client.api_key(), FAKE_KEY)
        self.assertNotIn(FAKE_KEY, client.redact("error: " + FAKE_KEY))

    def test_wrong_cloud_host_is_rejected_before_credentials(self):
        self.config["base_url"] = "https://example.org/api/v1"
        with self.assertRaisesRegex(ValueError, "credentials require"):
            self.client()

    def test_missing_cost_stops_and_preserves_raw_response(self):
        client = self.client()
        raw = reply(self.config)
        del raw["usage"]["cost"]
        client.request = lambda *a: raw
        with self.assertRaisesRegex(ValueError, "omitted usage.cost"):
            client.complete([{"role": "user", "content": "x"}], "test", "baseline")
        self.assertEqual(len(list((self.path / "logs").glob("*_response.json"))), 1)

    def test_wrong_model_or_provider_stops(self):
        for field, value in [("model", "other/model"), ("provider", "OtherProvider")]:
            client = self.client()
            raw = reply(self.config)
            raw[field] = value
            client.request = lambda *a: raw
            with self.assertRaises(ValueError):
                client.complete([{"role": "user", "content": "x"}], "test", "baseline")

    def test_truncated_response_does_not_become_insufficient(self):
        client = self.client()
        client.request = lambda *a: reply(self.config, finish="length")
        with self.assertRaisesRegex(ValueError, "Incomplete generation"):
            client.complete([{"role": "user", "content": "x"}], "test", "baseline")

    def test_http_error_redacts_credentials(self):
        os.environ["OPENROUTER_API_KEY"] = FAKE_KEY
        client = self.client()

        class Opener:
            def open(self, *args, **kwargs):
                raise urllib.error.HTTPError(
                    "https://openrouter.ai", 401, "Unauthorized", {}, io.BytesIO(FAKE_KEY.encode())
                )

        client.opener = Opener()
        with self.assertRaises(RuntimeError) as error:
            client.request("/models")
        self.assertNotIn(FAKE_KEY, str(error.exception))

    def test_key_rotation_is_explicit_and_atomic(self):
        path = save_key(FAKE_KEY, self.config["api_key_file"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            save_key(FAKE_KEY, path)
        replacement = "sk-or-v1-" + "b" * 64
        save_key(replacement, path, replace=True)
        self.assertEqual(path.read_text().strip(), replacement)


if __name__ == "__main__":
    unittest.main()
