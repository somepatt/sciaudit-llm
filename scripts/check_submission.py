#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import load_inputs
from src.validation import ROOT, read_jsonl, validate_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/submission")
    args = parser.parse_args()
    folder = ROOT / args.data_dir
    inputs, papers = load_inputs(folder / "inputs.jsonl", ROOT)
    by_id = {row["instance_id"]: row for row in inputs}
    sources = read_jsonl(folder / "paper_sources.jsonl")
    if len({s["paper_id"] for s in sources}) != len(sources):
        raise ValueError("Duplicate paper metadata")
    if not {r["paper_id"] for r in inputs} <= {s["paper_id"] for s in sources}:
        raise ValueError("Missing paper source metadata")
    for source in sources:
        for field in ("paper_id", "title", "source", "authors", "year", "version"):
            if field not in source:
                raise ValueError(f"Paper source metadata missing {field}")
    names = {
        "manual": "annotation",
        "llm_raw": "prediction",
        "llm_corrected": "annotation",
        "agent_raw": "prediction",
        "agent_corrected": "annotation",
        "reviews": "review",
        "final_annotations": "annotation",
    }
    collections = {}
    for name, kind in names.items():
        rows = read_jsonl(folder / (name + ".jsonl"))
        if {row.get("instance_id") for row in rows} != set(by_id):
            raise ValueError(f"{name}: instance coverage mismatch")
        for row in rows:
            paper = papers[by_id[row["instance_id"]]["article_path"]]
            validate_record(row, kind, paper)
            if kind == "annotation":
                expected = "final" if name == "final_annotations" else name
                if row["method"] != expected:
                    raise ValueError(f"{name}: method mismatch")
            if kind == "review":
                if not row["source_checked"]:
                    raise ValueError("Review did not check source")
                if set(row.get("suggested_eids", [])) - {b["bid"] for b in paper["blocks"]}:
                    raise ValueError("Review cites unknown evidence")
        collections[name] = {row["instance_id"]: row for row in rows}
    for identifier in by_id:
        author = collections["manual"][identifier]["annotator_id"]
        review = collections["reviews"][identifier]
        final = collections["final_annotations"][identifier]
        if review["author_id"] != author or review["reviewer_id"] == author:
            raise ValueError(f"{identifier}: independent review author mismatch")
        if final["reviewer_id"] != review["reviewer_id"]:
            raise ValueError(f"{identifier}: final/review reviewer mismatch")
    print(f"OK: {len(inputs)} claims, {len(papers)} paper files, all annotation files complete")
    print(
        "Format/completeness only: does not certify scientific correctness, real human work, or robustness experiment."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
