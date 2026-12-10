#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import score
from src.paper_loader import load_inputs
from src.validation import ROOT, read_jsonl, validate_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--inputs", default="data/submission/inputs.jsonl")
    args = parser.parse_args()
    inputs, papers = load_inputs(ROOT / args.inputs, ROOT)
    by_id = {row["instance_id"]: row for row in inputs}
    gold, pred = read_jsonl(ROOT / args.gold), read_jsonl(ROOT / args.pred)
    for kind, rows in [("annotation", gold), ("prediction", pred)]:
        if {row.get("instance_id") for row in rows} != set(by_id):
            raise ValueError(f"{kind}: ID coverage mismatch with the specified inputs")
        for row in rows:
            if row["instance_id"] not in by_id:
                raise ValueError(f"Unknown instance_id: {row['instance_id']}")
            paper = papers[by_id[row["instance_id"]]["article_path"]]
            validate_record(row, kind, paper)
            if kind == "annotation" and row["method"] != "final":
                raise ValueError("Gold must contain final annotations")
    print(json.dumps(score(gold, pred), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
