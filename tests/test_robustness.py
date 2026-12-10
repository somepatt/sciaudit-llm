import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import robustness
from scripts.robustness import check_format, compare, run
from src.validation import ROOT


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        self.paper = {
            "paper_id": "P",
            "title": "Test",
            "blocks": [
                {"bid": "b1", "kind": "table", "page": 1, "text": "Model | Accuracy\nZ | 82.0"},
                {"bid": "b2", "kind": "text", "page": 2, "text": "Only on Dataset A."},
            ],
        }
        self.originals = [
            {
                "instance_id": f"c{i}",
                "verdict": "warranted",
                "confidence": 0.8,
                "predicted_eids": ["b1", "b2"],
                "issue_tags": [],
                "rationale_short": "A reason.",
            }
            for i in range(8)
        ]
        self.manifest, self.variants = [], []
        for original in self.originals:
            for transformation in ["claim_paraphrase", "article_format"]:
                identifier = original["instance_id"] + "_" + transformation
                self.manifest.append(
                    {
                        "source_instance_id": original["instance_id"],
                        "variant_instance_id": identifier,
                        "transformation": transformation,
                    }
                )
                self.variants.append(
                    dict(original, instance_id=identifier, predicted_eids=["b2", "b1"])
                )

    def test_whitespace_changes_allowed_but_numeric_and_metadata_changes_rejected(self):
        variant = copy.deepcopy(self.paper)
        for block in variant["blocks"]:
            block["text"] = "\n" + block["text"].replace(" ", "  ") + "\n"
        check_format(self.paper, variant)
        variant["blocks"][0]["text"] = variant["blocks"][0]["text"].replace("82.0", "83.0")
        with self.assertRaisesRegex(ValueError, "non-whitespace"):
            check_format(self.paper, variant)
        variant = copy.deepcopy(self.paper)
        variant["blocks"][0]["bid"] = "b3"
        with self.assertRaisesRegex(ValueError, "IDs/order/metadata"):
            check_format(self.paper, variant)

    def test_neutral_format_must_actually_change_text_and_preserve_block_order(self):
        with self.assertRaisesRegex(ValueError, "identical"):
            check_format(self.paper, self.paper)
        variant = copy.deepcopy(self.paper)
        variant["blocks"].reverse()
        with self.assertRaises(ValueError):
            check_format(self.paper, variant)

    def test_metrics_align_variant_ids_and_compare_evidence_as_sets(self):
        self.variants[0]["verdict"] = "overclaimed"
        self.variants[1]["predicted_eids"] = ["b1"]
        gold = [
            {
                "instance_id": r["instance_id"],
                "verdict": "warranted",
                "supporting_eids": ["b1", "b2"],
            }
            for r in self.originals
        ]
        result = compare(self.originals, list(reversed(self.variants)), self.manifest, gold)
        paraphrase = result["results"]["claim_paraphrase"]
        formatting = result["results"]["article_format"]
        self.assertEqual(paraphrase["verdict_unchanged_count"], 7)
        self.assertEqual(paraphrase["variant_quality"]["accuracy"], 7 / 8)
        self.assertEqual(paraphrase["original_quality"]["accuracy"], 1)
        self.assertEqual(paraphrase["evidence_set_unchanged_count"], 8)
        self.assertEqual(formatting["evidence_set_unchanged_count"], 7)

    def test_without_gold_agreement_is_not_presented_as_accuracy(self):
        report = compare(self.originals, self.variants, self.manifest)
        self.assertFalse(report["gold_accuracy_available"])
        self.assertIsNone(report["results"]["claim_paraphrase"]["variant_quality"])

    def test_partial_or_duplicate_prediction_coverage_is_rejected(self):
        for variants in [self.variants[:-1], self.variants + [self.variants[0]]]:
            with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                compare(self.originals, variants, self.manifest)
        with self.assertRaisesRegex(ValueError, "Each transform"):
            compare(self.originals, self.variants[:-1], self.manifest[:-1])

    def test_no_paid_run_before_equivalence_review(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("scripts.robustness.check", side_effect=ValueError("review pending")) as gate,
            patch("scripts.robustness.subprocess.run") as inference,
        ):
            with self.assertRaisesRegex(ValueError, "review pending"):
                run("data/submission/final_annotations.jsonl", str(Path(temp) / "raw.jsonl"))
            gate.assert_called_once_with(require_reviewed=True)
            inference.assert_not_called()

    def test_variant_generation_executes_the_frozen_pipeline(self):
        def inspect_process(command, *, cwd, check):
            work = Path(cwd)
            self.assertTrue(check)
            self.assertEqual(Path(command[1]), work / "run.py")
            self.assertEqual(
                (work / "src/agent.py").read_bytes(),
                (ROOT / "experiments/frozen-v1/src/agent.py").read_bytes(),
            )
            self.assertEqual(
                (work / "data/robustness/inputs.jsonl").read_bytes(),
                (ROOT / "data/robustness/inputs.jsonl").read_bytes(),
            )
            self.assertTrue(
                (
                    work / "data/robustness/papers/HUA2025_PROMPT_SENSITIVITY_whitespace.json"
                ).is_file()
            )
            self.assertFalse((work / "data/submission/final_annotations.jsonl").exists())

        with (
            tempfile.TemporaryDirectory() as temp,
            patch("scripts.robustness.subprocess.run", side_effect=inspect_process) as process,
        ):
            robustness.run_frozen_agent(Path(temp) / "raw.jsonl")
            self.assertEqual(process.call_count, 1)


if __name__ == "__main__":
    unittest.main()
