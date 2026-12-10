import json
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {
    "paper": "paper",
    "input": "claim_input",
    "prediction": "prediction",
    "annotation": "student_annotation",
    "review": "review",
}


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def parse_json(text):
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)


def read_jsonl(path, allow_empty=False):
    records = []
    seen = set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = parse_json(line)
            if not isinstance(row, dict):
                raise ValueError("Expected JSON object")
            identifier = row.get("instance_id")
            if identifier is not None and identifier in seen:
                raise ValueError(f"Duplicate instance_id: {identifier}")
            seen.add(identifier)
            records.append(row)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
    if not records and not allow_empty:
        raise ValueError(f"Empty JSONL: {path}")
    return records


def validate_record(
    record, kind, paper=None, instance_id=None, visible_ids=None, *, allow_missing_human_time=False
):
    schema = parse_json((ROOT / "schemas" / (SCHEMAS[kind] + ".schema.json")).read_text())
    errors = sorted(Draft202012Validator(schema).iter_errors(record), key=lambda e: str(e.path))
    if kind == "annotation" and allow_missing_human_time:
        # Explicit quality-only analysis may retain an honestly unmeasured time.
        # All other course fields and errors, including a missing field, stay strict.
        errors = [
            error
            for error in errors
            if not (
                list(error.path) == ["human_minutes"]
                and error.validator == "type"
                and record.get("human_minutes") is None
            )
        ]
    if errors:
        raise ValueError("; ".join(f"{list(e.path)}: {e.message}" for e in errors))
    if instance_id is not None and record.get("instance_id") != instance_id:
        raise ValueError("Response instance_id differs from input")
    if kind == "paper":
        ids = [b["bid"] for b in record["blocks"]]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate bid in paper")
    field = "predicted_eids" if kind == "prediction" else "supporting_eids"
    if kind in ("prediction", "annotation"):
        ids = record[field]
        if record["verdict"] != "insufficient" and not ids:
            raise ValueError("Non-insufficient verdict requires evidence")
        if paper is not None:
            unknown = set(ids) - {b["bid"] for b in paper["blocks"]}
            if unknown:
                raise ValueError(f"Unknown evidence IDs: {sorted(unknown)}")
        if visible_ids is not None and set(ids) - set(visible_ids):
            raise ValueError("Model cited blocks absent from its context")
    if kind == "annotation" and record["method"] == "final":
        if record["review_status"] not in ("agreed", "resolved"):
            raise ValueError("Final annotation must be agreed or resolved")
        if not record["reviewer_id"] or record["annotator_id"] == record["reviewer_id"]:
            raise ValueError("Final annotation requires a different reviewer")
    if kind == "review" and record["author_id"] == record["reviewer_id"]:
        raise ValueError("Review must be independent")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
