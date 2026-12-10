import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.validation import ROOT, read_jsonl


class ScoringCommandTests(unittest.TestCase):
    def test_score_rejects_matching_but_incomplete_gold_and_predictions(self):
        first = read_jsonl(ROOT / "data/examples/inputs.jsonl")[0]
        second = copy.deepcopy(first)
        second["instance_id"] = "demo_02"
        with tempfile.TemporaryDirectory() as folder:
            inputs = Path(folder) / "inputs.jsonl"
            inputs.write_text("".join(json.dumps(row) + "\n" for row in [first, second]))
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/score.py"),
                    "--inputs",
                    str(inputs),
                    "--gold",
                    "data/examples/final_annotations.jsonl",
                    "--pred",
                    "data/examples/agent_raw.jsonl",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("coverage mismatch", result.stderr)


class PortableCheckoutTests(unittest.TestCase):
    def test_robustness_check_works_without_original_machine_logs(self):
        with tempfile.TemporaryDirectory() as folder:
            checkout = Path(folder)
            for name in [
                "src",
                "schemas",
                "configs",
                "data/robustness",
                "data/experiments",
                "experiments/frozen-v1",
            ]:
                shutil.copytree(
                    ROOT / name, checkout / name, ignore=shutil.ignore_patterns("__pycache__")
                )
            for name in [
                "run.py",
                "requirements.txt",
                "scripts/robustness.py",
                "data/submission/agent_raw.jsonl",
                "data/papers/PYATKIN2025_IFBENCH.json",
                "data/papers/HUA2025_PROMPT_SENSITIVITY.json",
            ]:
                target = checkout / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, target)
            for source in (ROOT / "outputs").glob("p*_deepseek_*_run01.jsonl"):
                target = checkout / "outputs" / source.name
                target.parent.mkdir(exist_ok=True)
                shutil.copy2(source, target)
            result = subprocess.run(
                [sys.executable, str(checkout / "scripts/robustness.py"), "check"],
                cwd=checkout,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["original_predictions_with_matching_provenance"], 8)


if __name__ == "__main__":
    unittest.main()
