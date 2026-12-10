#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import load_inputs
from src.validation import ROOT, SCHEMAS, parse_json, read_jsonl, validate_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=list(SCHEMAS), required=True)
    parser.add_argument("--path", required=True)
    parser.add_argument(
        "--inputs",
        help="Required for predictions/annotations/reviews to validate IDs against papers",
    )
    args = parser.parse_args()
    path = ROOT / args.path
    if args.kind == "input":
        rows, _ = load_inputs(path, ROOT)
    elif args.kind == "paper":
        rows = [parse_json(path.read_text(encoding="utf-8"))]
        validate_record(rows[0], "paper")
    else:
        if not args.inputs:
            parser.error("--inputs is required to check instance IDs and evidence against papers")
        inputs, papers = load_inputs(ROOT / args.inputs, ROOT)
        by_id = {row["instance_id"]: row for row in inputs}
        rows = read_jsonl(path)
        for row in rows:
            identifier = row.get("instance_id")
            if identifier not in by_id:
                raise ValueError(f"Unknown instance_id: {identifier}")
            paper = papers[by_id[identifier]["article_path"]]
            validate_record(row, args.kind, paper)
            if args.kind == "review":
                unknown = set(row.get("suggested_eids", [])) - {b["bid"] for b in paper["blocks"]}
                if unknown:
                    raise ValueError(f"Unknown review evidence: {unknown}")
    print(f"OK: {args.kind}, {len(rows)} records")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
