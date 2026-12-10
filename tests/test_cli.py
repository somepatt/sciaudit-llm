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
    def test_unmeasured_human_time_requires_an_explicit_quality_only_option(self):
        gold = read_jsonl(ROOT / "data/examples/final_annotations.jsonl")
        gold[0]["human_minutes"] = None
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gold.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in gold))
            command = [
                sys.executable,
                str(ROOT / "scripts/score.py"),
                "--inputs",
                "data/examples/inputs.jsonl",
                "--gold",
                str(path),
                "--pred",
                "data/examples/agent_raw.jsonl",
            ]
            strict = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
            allowed = subprocess.run(
                command + ["--allow-missing-human-time"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertNotEqual(strict.returncode, 0)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        result = json.loads(allowed.stdout)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["missing_human_time_records"], 1)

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
    def test_revised_robustness_reference_does_not_rewrite_frozen_execution(self):
        frozen_paths = [
            ROOT / "data/robustness/final_snapshot.jsonl",
            ROOT / "data/robustness/execution_snapshot.json",
            ROOT / "data/robustness/predictions.jsonl",
            ROOT / "data/robustness/original_predictions.jsonl",
        ]
        before = {path: path.read_bytes() for path in frozen_paths}
        gold = read_jsonl(ROOT / "data/submission/final_annotations.jsonl")
        gold[0]["supporting_eids"] = ["b0010"]
        selected = {
            row["instance_id"] for row in read_jsonl(ROOT / "data/robustness/original_inputs.jsonl")
        }
        relevant = sum(
            len(set(row["supporting_eids"])) for row in gold if row["instance_id"] in selected
        )
        with tempfile.TemporaryDirectory() as folder:
            path, report = Path(folder) / "gold.jsonl", Path(folder) / "metrics.json"
            path.write_text("".join(json.dumps(row) + "\n" for row in gold))
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/robustness.py"),
                    "score",
                    "--evaluation-gold",
                    str(path),
                    "--allow-missing-human-time",
                    "--report",
                    str(report),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            metrics = json.loads(report.read_text())
        self.assertEqual(metrics["evaluation_reference"]["mode"], "revised_posthoc")
        for transform in metrics["results"].values():
            for name in ["original_quality", "variant_quality"]:
                self.assertEqual(transform[name]["evidence_micro"]["relevant"], relevant)
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_robustness_gold_check_can_explicitly_allow_unmeasured_time(self):
        gold = read_jsonl(ROOT / "data/submission/final_annotations.jsonl")
        for row in gold:
            row["human_minutes"] = None
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gold.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in gold))
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/robustness.py"),
                    "check",
                    "--gold",
                    str(path),
                    "--allow-missing-human-time",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["agreed_final_annotations"], 8)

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
