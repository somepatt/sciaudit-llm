import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.agent import run_agent
from src.baseline import run_baseline
from src.llm import response_schema
from src.metrics import score
from src.paper_loader import load_inputs, load_paper
from src.retrieval import rank_blocks
from src.validation import ROOT, parse_json, read_jsonl, validate_record


def prediction(verdict="warranted", bids=None):
    return {
        "instance_id": "demo_01",
        "verdict": verdict,
        "confidence": 0.9,
        "predicted_eids": ["b003"] if bids is None else bids,
        "issue_tags": [],
        "rationale_short": "Checked against the original table.",
    }


def checked(result, more=False):
    return {
        "prediction": result,
        "needs_more_evidence": more,
        "search_queries": ["Dataset A limitations"] if more else [],
        "check_notes": "Checked source values.",
    }


class FakeClient:
    def __init__(self, answers):
        self.answers = list(answers)
        self.stages = []

    def fits(self, messages):
        return True, 300

    def complete(self, messages, instance_id, stage):
        self.stages.append(stage)
        return copy.deepcopy(self.answers.pop(0))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        rows, papers = load_inputs(ROOT / "data/examples/inputs.jsonl", ROOT)
        self.row = rows[0]
        self.paper = papers[self.row["article_path"]]
        self.config = parse_json((ROOT / "configs/qwen.json").read_text())
        self.temp = tempfile.TemporaryDirectory()
        self.trace = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_baseline_is_exactly_one_generation(self):
        client = FakeClient([prediction()])
        result = run_baseline(self.row, self.paper, client, self.config, self.trace)
        self.assertEqual(client.stages, ["baseline"])
        self.assertEqual(result["predicted_eids"], ["b003"])

    def test_structured_planner_requires_checks(self):
        from jsonschema import Draft202012Validator

        schema = response_schema("plan")["json_schema"]["schema"]
        errors = list(Draft202012Validator(schema).iter_errors({"queries": ["speed"]}))
        self.assertTrue(errors)
        self.assertIn("checks", errors[0].message)

    def test_server_guidance_keeps_structure_and_local_validation_keeps_bounds(self):
        schema = response_schema("baseline")["json_schema"]["schema"]
        self.assertNotIn("uniqueItems", schema["properties"]["predicted_eids"])
        self.assertIn("predicted_eids", schema["required"])
        result = prediction()
        result["confidence"] = 2
        with self.assertRaises(ValueError):
            validate_record(result, "prediction", self.paper)

    def test_baseline_rejects_hallucinated_reference_without_repair(self):
        client = FakeClient([prediction(bids=["b999"])])
        with self.assertRaisesRegex(ValueError, "Unknown evidence"):
            run_baseline(self.row, self.paper, client, self.config, self.trace)
        self.assertEqual(client.stages, ["baseline"])

    def test_agent_self_check_can_correct_bad_reference(self):
        plan = {"queries": ["Method Z Dataset A accuracy"], "checks": ["Check number"]}
        client = FakeClient([plan, prediction(bids=["b999"]), checked(prediction())])
        result = run_agent(self.row, self.paper, client, self.config, self.trace)
        self.assertEqual(client.stages, ["plan", "verify_1", "self_check_1"])
        self.assertEqual(result["predicted_eids"], ["b003"])

    def test_agent_self_check_can_repair_malformed_evidence(self):
        client = FakeClient(
            [
                {"queries": ["Method Z accuracy"], "checks": ["Check source result"]},
                prediction(bids=[{"bid": "b003"}]),
                checked(prediction()),
            ]
        )
        result = run_agent(self.row, self.paper, client, self.config, self.trace)
        self.assertEqual(result["verdict"], "warranted")
        self.assertEqual(result["predicted_eids"], ["b003"])

    def test_ablation_excludes_self_check(self):
        client = FakeClient([{"queries": ["accuracy"], "checks": ["Check value"]}, prediction()])
        run_agent(self.row, self.paper, client, self.config, self.trace, self_check=False)
        self.assertEqual(client.stages, ["plan", "verify_1"])

    def test_agent_retrieves_again_only_on_explicit_request(self):
        client = FakeClient(
            [
                {"queries": ["accuracy"], "checks": ["Check value"]},
                prediction("insufficient", []),
                checked(prediction("insufficient", []), more=True),
                prediction(),
                checked(prediction()),
            ]
        )
        result = run_agent(self.row, self.paper, client, self.config, self.trace)
        self.assertEqual(
            client.stages, ["plan", "verify_1", "self_check_1", "verify_2", "self_check_2"]
        )
        self.assertEqual(result["verdict"], "warranted")

    def test_context_overflow_fails_before_generation(self):
        client = FakeClient([prediction()])
        client.fits = lambda messages: (False, 100000)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            run_baseline(self.row, self.paper, client, self.config, self.trace)
        self.assertEqual(client.stages, [])

    def test_baseline_fallback_records_only_complete_visible_blocks(self):
        client = FakeClient([prediction()])
        client.fits = lambda msgs: (
            json.loads(msgs[-1]["content"])["coverage"]["visible_blocks"] <= 3,
            700,
        )
        result = run_baseline(self.row, self.paper, client, self.config, self.trace)
        context = json.loads((self.trace / "context.json").read_text())
        self.assertEqual(context["strategy"], "bm25")
        self.assertLessEqual(len(context["visible_bids"]), 3)
        self.assertIn("b003", context["visible_bids"])
        self.assertEqual(client.stages, ["baseline"])
        self.assertEqual(result["verdict"], "warranted")

    def test_duplicate_input_ids_are_rejected(self):
        path = self.trace / "duplicate.jsonl"
        path.write_text((json.dumps(self.row) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "Duplicate instance_id"):
            load_inputs(path, ROOT)

    def test_retrieval_reaches_results_and_limitations(self):
        ranked = rank_blocks(self.paper, ["82.0 Dataset A accuracy"])
        self.assertIn(ranked[0]["bid"], ["b003", "b004"])
        self.assertEqual(len(ranked), len(self.paper["blocks"]))
        ranked = rank_blocks(self.paper, ["other datasets limitations"])
        self.assertEqual(ranked[0]["bid"], "b005")

    def test_invalid_json_and_duplicate_keys_are_not_repaired(self):
        for text in ('{"a":1,"a":2}', '{"x":NaN}', "```json\n{}\n```"):
            with self.assertRaises(ValueError):
                parse_json(text)

    def test_duplicate_paper_blocks_and_wrong_paper_id(self):
        paper = copy.deepcopy(self.paper)
        paper["blocks"].append(paper["blocks"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate bid"):
            validate_record(paper, "paper")
        row = dict(self.row, paper_id="WRONG")
        path = self.trace / "input.jsonl"
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "paper_id mismatch"):
            load_inputs(path, ROOT)

    def test_human_labels_cannot_be_loaded_as_paper(self):
        with self.assertRaises(ValueError):
            load_paper("data/examples/manual.jsonl", ROOT)

    def test_only_visible_block_references_are_accepted(self):
        with self.assertRaisesRegex(ValueError, "absent from its context"):
            validate_record(prediction(), "prediction", self.paper, "demo_01", ["b001"])

    def test_insufficient_is_valid_but_not_missing_evidence_for_other_labels(self):
        validate_record(prediction("insufficient", []), "prediction", self.paper)
        with self.assertRaisesRegex(ValueError, "requires evidence"):
            validate_record(prediction("warranted", []), "prediction", self.paper)

    def test_metrics_reject_partial_coverage_and_handle_empty_evidence(self):
        gold = [{"instance_id": "demo_01", "verdict": "warranted", "supporting_eids": ["b003"]}]
        result = score(gold, [prediction(bids=["b003", "b004"])])
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["evidence_micro"]["precision"], 0.5)
        self.assertEqual(result["evidence_micro"]["recall"], 1)
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            score(gold, [])
        result = score(
            [{"instance_id": "demo_01", "verdict": "insufficient", "supporting_eids": []}],
            [prediction("insufficient", [])],
        )
        self.assertIsNone(result["evidence_micro"]["recall"])

    def test_output_overwrite_is_refused_without_api(self):
        target = self.trace / "raw.jsonl"
        target.write_text("original")
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "run.py"),
                "--method",
                "baseline",
                "--input",
                "data/examples/inputs.jsonl",
                "--output",
                str(target),
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(target.read_text(), "original")

    def test_final_annotation_requires_independent_reviewer(self):
        annotation = read_jsonl(ROOT / "data/examples/final_annotations.jsonl")[0]
        annotation["reviewer_id"] = annotation["annotator_id"]
        with self.assertRaisesRegex(ValueError, "different reviewer"):
            validate_record(annotation, "annotation", self.paper)


if __name__ == "__main__":
    unittest.main()
