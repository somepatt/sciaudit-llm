#!/usr/bin/env python3
"""Prepare, check, run, and score the fixed eight-claim robustness experiment."""

import argparse
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import score as score_predictions
from src.paper_loader import load_inputs
from src.validation import ROOT, parse_json, read_jsonl, validate_record, write_json

FOLDER = ROOT / "data/robustness"
FROZEN_ROOT = ROOT / "experiments/frozen-v1"
CONFIG = ROOT / "configs/openrouter-deepseek.json"
TRANSFORMS = ("claim_paraphrase", "article_format")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def locked_path(name):
    """Research runtime hashes refer to the original, immutable pipeline."""
    if name.startswith(("src/", "schemas/")) or name in ("run.py", "requirements.txt"):
        return FROZEN_ROOT / name
    return ROOT / name


def serialize(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)


def save_new(path, content):
    """Populate template placeholders, never replace nonempty research artifacts."""
    path = Path(path)
    if path.exists() and path.stat().st_size:
        raise ValueError(f"Refusing to overwrite nonempty artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def normalize(text):
    return " ".join(text.split())


def check_format(original, variant):
    """Permit whitespace changes only; retain metadata, all blocks, IDs, and order."""
    if len(original["blocks"]) != len(variant["blocks"]):
        raise ValueError("Formatting changed block count")
    restored = copy.deepcopy(variant)
    changed = False
    for source, edited in zip(original["blocks"], restored["blocks"]):
        if normalize(source["text"]) != normalize(edited["text"]):
            raise ValueError("Formatting changed non-whitespace content")
        changed |= source["text"] != edited["text"]
        edited["text"] = source["text"]
    if original != restored:
        raise ValueError("Formatting changed IDs/order/metadata")
    if not changed:
        raise ValueError("Formatting variant is identical to the original")


def prepare():
    if (FOLDER / "protocol.json").exists():
        raise ValueError("Experiment already prepared; use check to verify it")
    inputs, papers = load_inputs(ROOT / "data/submission/inputs.jsonl", ROOT)
    by_id = {row["instance_id"]: row for row in inputs}
    selection = parse_json((FOLDER / "selection.json").read_text())
    ids = [row["source_instance_id"] for row in selection["claims"]]
    if len(ids) != 8 or len(set(ids)) != 8 or set(ids) - set(by_id):
        raise ValueError("Selection must contain eight distinct original claims")
    originals = [by_id[i] for i in ids]
    variants, manifest, formatted = [], [], {}
    locked = [CONFIG, FOLDER / "selection.json"]
    for row in originals:
        path = row["article_path"]
        if path in formatted:
            continue
        paper = papers[path]
        variant = copy.deepcopy(paper)
        for block in variant["blocks"]:
            block["text"] = "\n" + block["text"].replace(" ", "  ").replace("\n", "\n\n") + "\n"
        check_format(paper, variant)
        validate_record(variant, "paper")
        new_path = f"data/robustness/papers/{paper['paper_id']}_whitespace.json"
        save_new(ROOT / new_path, json.dumps(variant, ensure_ascii=False, indent=2) + "\n")
        formatted[path] = new_path
        locked.extend([ROOT / path, ROOT / new_path])
    for original, selected in zip(originals, selection["claims"]):
        for transformation in TRANSFORMS:
            variant = copy.deepcopy(original)
            suffix = "paraphrase" if transformation == "claim_paraphrase" else "format"
            variant["instance_id"] += "_" + suffix
            if transformation == "claim_paraphrase":
                variant["claim"]["text"] = selected["paraphrase"]
            else:
                variant["article_path"] = formatted[original["article_path"]]
            validate_record(variant, "input")
            variants.append(variant)
            manifest.append(
                {
                    "source_instance_id": original["instance_id"],
                    "variant_instance_id": variant["instance_id"],
                    "transformation": transformation,
                    "semantic_equivalence_checked": False,
                    "checked_by": None,
                }
            )
    save_new(FOLDER / "original_inputs.jsonl", serialize(originals))
    save_new(FOLDER / "inputs.jsonl", serialize(variants))
    save_new(FOLDER / "manifest.jsonl", serialize(manifest))
    locked.extend([FOLDER / "original_inputs.jsonl", FOLDER / "inputs.jsonl"])
    core = sorted(
        list((ROOT / "src").glob("*.py"))
        + list((ROOT / "schemas").glob("*.json"))
        + [ROOT / "run.py", ROOT / "requirements.txt"]
    )
    protocol = {
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "status_at_preparation": "awaiting independent human equivalence review and agreed final gold",
        "selection_rule": selection["selection_rule"],
        "source_claim_count": 8,
        "variant_count": 16,
        "transformations": list(TRANSFORMS),
        "model_config": str(CONFIG.relative_to(ROOT)),
        "locked_sha256": {
            str(p.relative_to(ROOT)): digest(locked_path(str(p.relative_to(ROOT))))
            for p in locked + core
        },
        "formatting": "Only doubles ASCII spaces and existing newlines, adding boundary newlines. Metadata, blocks, order, numbers, and all non-whitespace characters preserved.",
        "paraphrases": "Codex-assisted drafts in the original language. Human review is pending, not simulated.",
        "gold_snapshot": "Created only by run, from the eight selected agreed final annotations; never sent to the agent.",
        "original_results": "Reuse the validated agent_raw records for these original IDs only when their logged model config, paper, input records, and core code hashes match this protocol.",
        "repetitions": 1,
        "limitations": "Single run per variant; cloud inference may vary even at temperature 0. No accuracy until final annotations exist.",
    }
    write_json(FOLDER / "protocol.json", protocol)
    print(json.dumps(check(), ensure_ascii=False, indent=2))


def check(require_reviewed=False):
    protocol = parse_json((FOLDER / "protocol.json").read_text())
    for name, expected in protocol["locked_sha256"].items():
        if digest(locked_path(name)) != expected:
            raise ValueError(f"Frozen artifact changed: {name}")
    originals, original_papers = load_inputs(FOLDER / "original_inputs.jsonl", ROOT)
    variants, variant_papers = load_inputs(FOLDER / "inputs.jsonl", ROOT)
    sources = {row["instance_id"]: row for row in originals}
    by_id = {row["instance_id"]: row for row in variants}
    manifest = read_jsonl(FOLDER / "manifest.jsonl")
    mapped = [row["variant_instance_id"] for row in manifest]
    if (
        len(sources) != 8
        or len(manifest) != 16
        or len(set(mapped)) != 16
        or set(mapped) != set(by_id)
    ):
        raise ValueError("Expected exactly eight sources and sixteen uniquely mapped variants")
    seen, pending = set(), []
    for entry in manifest:
        source_id, transformation = entry["source_instance_id"], entry["transformation"]
        pair = (source_id, transformation)
        if source_id not in sources or transformation not in TRANSFORMS or pair in seen:
            raise ValueError("Unknown or duplicate source/transformation")
        seen.add(pair)
        original = sources[source_id]
        variant = copy.deepcopy(by_id[entry["variant_instance_id"]])
        variant["instance_id"] = source_id
        if transformation == "claim_paraphrase":
            if normalize(variant["claim"]["text"]) == normalize(original["claim"]["text"]):
                raise ValueError("Paraphrase did not change claim text")
            variant["claim"]["text"] = original["claim"]["text"]
        else:
            if variant["article_path"] == original["article_path"]:
                raise ValueError("Formatting requires a separate paper path")
            check_format(
                original_papers[original["article_path"]], variant_papers[variant["article_path"]]
            )
            variant["article_path"] = original["article_path"]
        if variant != original:
            raise ValueError("Transformation changed unrelated input fields")
        reviewed = entry.get("semantic_equivalence_checked")
        reviewer = entry.get("checked_by")
        if type(reviewed) is not bool or (
            reviewed and (not isinstance(reviewer, str) or not reviewer.strip())
        ):
            raise ValueError("A human approval requires true and an actual reviewer ID")
        if not reviewed:
            pending.append(entry["variant_instance_id"])
    if require_reviewed and pending:
        raise ValueError(f"{len(pending)} variants still need independent human equivalence review")
    return {
        "source_claims": 8,
        "variants": 16,
        "format_integrity": "passed",
        "frozen_artifacts": "unchanged",
        "runtime_version": "experiments/frozen-v1",
        "pending_human_reviews": pending,
    }


def original_predictions():
    """Check provenance before reusing originals generated in the two main runs."""
    protocol = parse_json((FOLDER / "protocol.json").read_text())
    originals, papers = load_inputs(FOLDER / "original_inputs.jsonl", ROOT)
    expected = {row["instance_id"]: row for row in originals}
    raw = {row["instance_id"]: row for row in read_jsonl(ROOT / "data/submission/agent_raw.jsonl")}
    index = parse_json((ROOT / "data/experiments/provenance/index.json").read_text())
    runs = []
    for entry in index["runs"]:
        if entry["method"] != "agent":
            continue
        for field in ("log", "input", "output"):
            if digest(ROOT / entry[field + "_path"]) != entry[field + "_sha256"]:
                raise ValueError(f"Original {field} artifact changed")
        runs.append((entry, parse_json((ROOT / entry["log_path"]).read_text())))
    result = []
    for original in originals:
        identifier = original["instance_id"]
        if identifier not in raw:
            raise ValueError(f"Missing original agent result: {identifier}")
        validate_record(raw[identifier], "prediction", papers[original["article_path"]])
        found = False
        for entry, run in runs:
            if (
                run.get("status") != "complete"
                or run.get("method") != "agent"
                or not run.get("self_check")
            ):
                continue
            output = ROOT / entry["output_path"]
            input_path = ROOT / entry["input_path"]
            if digest(input_path) != run.get("input_sha256"):
                raise ValueError("Original input differs from logged hash")
            run_rows = {row["instance_id"]: row for row in read_jsonl(input_path)}
            if run_rows.get(identifier) != expected[identifier]:
                continue
            answers = {row["instance_id"]: row for row in read_jsonl(output)}
            if answers.get(identifier) != raw[identifier]:
                continue
            current_config = parse_json(CONFIG.read_text())
            if run.get("config") != current_config:
                raise ValueError("Original run used different model settings")
            for name, sha in run["code_sha256"].items():
                if protocol["locked_sha256"].get(name) != sha:
                    raise ValueError(f"Original run code differs: {name}")
            if (
                run["paper_sha256"].get(original["article_path"])
                != protocol["locked_sha256"][original["article_path"]]
            ):
                raise ValueError("Original run used a different paper")
            found = True
            break
        if not found:
            raise ValueError(f"No matching original run provenance: {identifier}")
        result.append(raw[identifier])
    return result


def final_gold(path, allow_missing_human_time=False):
    originals, papers = load_inputs(FOLDER / "original_inputs.jsonl", ROOT)
    all_rows = {row["instance_id"]: row for row in read_jsonl(path)}
    selected = []
    for original in originals:
        identifier = original["instance_id"]
        if identifier not in all_rows:
            raise ValueError(f"Missing agreed final annotation: {identifier}")
        row = all_rows[identifier]
        validate_record(
            row,
            "annotation",
            papers[original["article_path"]],
            allow_missing_human_time=allow_missing_human_time,
        )
        if row["method"] != "final":
            raise ValueError(
                "Accuracy/run gate requires final annotations, not draft manual labels"
            )
        selected.append(row)
    return selected


def run_frozen_agent(output):
    """Materialize the original pipeline and only its model inputs in a clean root."""
    inputs, _ = load_inputs(FOLDER / "inputs.jsonl", ROOT)
    runtime = parse_json((FROZEN_ROOT / "manifest.json").read_text())
    with tempfile.TemporaryDirectory(prefix="sciaudit-frozen-") as folder:
        work = Path(folder)
        for name, expected in runtime["source_runtime_sha256"].items():
            source = FROZEN_ROOT / name
            if digest(source) != expected:
                raise ValueError(f"Frozen execution code changed: {name}")
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        paths = {row["article_path"] for row in inputs}
        paths.update(["data/robustness/inputs.jsonl", "configs/openrouter-deepseek.json"])
        for name in paths:
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(work / "run.py"),
                    "--method",
                    "agent",
                    "--input",
                    "data/robustness/inputs.jsonl",
                    "--output",
                    str(output),
                    "--config",
                    "configs/openrouter-deepseek.json",
                ],
                cwd=work,
                check=True,
            )
        finally:
            # Preserve traces even when the external request failed. Logs retain
            # the actual temporary execution root rather than claiming newer code.
            for trace in sorted((work / "logs").glob("*")):
                if trace.is_dir():
                    destination = ROOT / "logs" / trace.name
                    if destination.exists():
                        raise ValueError(f"Run log already exists: {destination}")
                    shutil.copytree(trace, destination)


def run(gold_path, output, allow_missing_human_time=False):
    check(require_reviewed=True)
    originals = original_predictions()
    gold = final_gold(ROOT / gold_path, allow_missing_human_time)
    output = ROOT / output
    if output.exists() or (FOLDER / "predictions.jsonl").stat().st_size:
        raise ValueError("Choose a new run/output; existing raw results are never overwritten")
    save_new(FOLDER / "original_predictions.jsonl", serialize(originals))
    save_new(FOLDER / "final_snapshot.jsonl", serialize(gold))
    write_json(
        FOLDER / "execution_snapshot.json",
        {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": digest(FOLDER / "protocol.json"),
            "reviewed_manifest_sha256": digest(FOLDER / "manifest.jsonl"),
            "gold_snapshot_sha256": digest(FOLDER / "final_snapshot.jsonl"),
            "original_predictions_sha256": digest(FOLDER / "original_predictions.jsonl"),
            "gold_sent_to_agent": False,
            "allow_missing_human_time": allow_missing_human_time,
            "output": str(output.relative_to(ROOT)),
        },
    )
    run_frozen_agent(output)
    validate_predictions(read_jsonl(output))
    save_new(FOLDER / "predictions.jsonl", output.read_text())


def validate_predictions(predictions):
    inputs, papers = load_inputs(FOLDER / "inputs.jsonl", ROOT)
    by_id = {row["instance_id"]: row for row in inputs}
    if len(predictions) != 16 or {p["instance_id"] for p in predictions} != set(by_id):
        raise ValueError("Variant predictions require full coverage of all sixteen inputs")
    for row in predictions:
        validate_record(row, "prediction", papers[by_id[row["instance_id"]]["article_path"]])


def compare(originals, variants, manifest, gold=None):
    """Compare each transform to the same eight original IDs, optionally against final gold."""
    by_id = {row["instance_id"]: row for row in originals}
    if len(by_id) != len(originals) or len(by_id) != 8:
        raise ValueError("Expected eight distinct original predictions")
    variants_by_id = {row["instance_id"]: row for row in variants}
    if len(variants_by_id) != len(variants) or set(variants_by_id) != {
        m["variant_instance_id"] for m in manifest
    }:
        raise ValueError("Variant prediction coverage mismatch")
    result = {}
    for transformation in TRANSFORMS:
        pairs = [m for m in manifest if m["transformation"] == transformation]
        if len(pairs) != 8 or {m["source_instance_id"] for m in pairs} != set(by_id):
            raise ValueError("Each transform needs one prediction for each original")
        aligned, cases = [], []
        for entry in pairs:
            identifier = entry["source_instance_id"]
            original = by_id[identifier]
            variant = variants_by_id[entry["variant_instance_id"]]
            aligned.append(dict(variant, instance_id=identifier))
            cases.append(
                {
                    "source_instance_id": identifier,
                    "variant_instance_id": entry["variant_instance_id"],
                    "original_verdict": original["verdict"],
                    "variant_verdict": variant["verdict"],
                    "verdict_unchanged": original["verdict"] == variant["verdict"],
                    "evidence_set_unchanged": set(original["predicted_eids"])
                    == set(variant["predicted_eids"]),
                    "original_eids": original["predicted_eids"],
                    "variant_eids": variant["predicted_eids"],
                    "original_rationale": original["rationale_short"],
                    "variant_rationale": variant["rationale_short"],
                }
            )
        unchanged = sum(c["verdict_unchanged"] for c in cases)
        evidence = sum(c["evidence_set_unchanged"] for c in cases)
        result[transformation] = {
            "n": 8,
            "verdict_unchanged_count": unchanged,
            "verdict_unchanged_fraction": unchanged / 8,
            "evidence_set_unchanged_count": evidence,
            "evidence_set_unchanged_fraction": evidence / 8,
            "original_quality": score_predictions(gold, originals) if gold is not None else None,
            "variant_quality": score_predictions(gold, aligned) if gold is not None else None,
            "cases": cases,
        }
    return {"gold_accuracy_available": gold is not None, "results": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check", "run", "score"])
    parser.add_argument("--require-reviewed", action="store_true")
    parser.add_argument("--gold", default=None, help="Agreed final annotations; required by run")
    parser.add_argument(
        "--evaluation-gold",
        default=None,
        help="Score stored predictions against revised gold; preserve the original execution snapshot",
    )
    parser.add_argument(
        "--allow-missing-human-time",
        action="store_true",
        help="Allow explicit null timing for quality analysis; strict course schema unchanged",
    )
    parser.add_argument(
        "--output", default="outputs/robustness_agent_run01.jsonl", help="New raw output for run"
    )
    parser.add_argument(
        "--report", default="outputs/robustness_metrics_run01.json", help="New score report"
    )
    args = parser.parse_args()
    if args.evaluation_gold and args.action != "score":
        parser.error("--evaluation-gold is only available for score")
    if args.action == "prepare":
        prepare()
    elif args.action == "check":
        result = check(args.require_reviewed)
        result["original_predictions_with_matching_provenance"] = len(original_predictions())
        if args.gold:
            result["agreed_final_annotations"] = len(
                final_gold(ROOT / args.gold, args.allow_missing_human_time)
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.action == "run":
        if not args.gold:
            parser.error("run requires --gold data/submission/final_annotations.jsonl")
        run(args.gold, args.output, args.allow_missing_human_time)
    else:
        check(require_reviewed=True)
        predictions = read_jsonl(FOLDER / "predictions.jsonl")
        validate_predictions(predictions)
        execution = parse_json((FOLDER / "execution_snapshot.json").read_text())
        allow_time = execution.get("allow_missing_human_time", False)
        for key, name in [
            ("reviewed_manifest_sha256", "manifest.jsonl"),
            ("gold_snapshot_sha256", "final_snapshot.jsonl"),
            ("original_predictions_sha256", "original_predictions.jsonl"),
            ("protocol_sha256", "protocol.json"),
        ]:
            if digest(FOLDER / name) != execution[key]:
                raise ValueError(f"Execution snapshot changed: {name}")
        if (
            args.gold
            and serialize(final_gold(ROOT / args.gold, allow_time))
            != (FOLDER / "final_snapshot.jsonl").read_text()
        ):
            raise ValueError("Final annotations changed after experiment freeze")
        evaluation_path = (
            ROOT / args.evaluation_gold if args.evaluation_gold else FOLDER / "final_snapshot.jsonl"
        )
        report = compare(
            read_jsonl(FOLDER / "original_predictions.jsonl"),
            predictions,
            read_jsonl(FOLDER / "manifest.jsonl"),
            final_gold(
                evaluation_path,
                args.allow_missing_human_time if args.evaluation_gold else allow_time,
            ),
        )
        report["evaluation_reference"] = {
            "mode": "revised_posthoc" if args.evaluation_gold else "frozen_at_execution",
            "path": str(evaluation_path),
            "sha256": digest(evaluation_path),
            "execution_gold_sha256": execution["gold_snapshot_sha256"],
            "new_model_calls": 0,
        }
        save_new(ROOT / args.report, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"Saved {args.report}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
