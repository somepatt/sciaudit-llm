#!/usr/bin/env python3
"""Deterministic PDF preparation using source-bound, visually reviewed layout specs."""

import argparse
import collections
import hashlib
import json
import re
import unicodedata
import urllib.request
from pathlib import Path

import pymupdf


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def line_text(line):
    spans = line["spans"]
    largest = max((s["size"] for s in spans), default=10)
    parts = []
    for s in spans:
        value = s["text"]
        # Keep footnote markers separate: alpha=7 + superscript 5 is not 75.
        if value.isdigit() and s["size"] < largest * 0.8 and "NimbusRom" in s["font"]:
            value = f"[superscript {value}]"
        parts.append(value)
    return unicodedata.normalize("NFKC", "".join(parts)).replace("\u00ad", "")


def join_lines(lines):
    value = "\n".join(lines)
    value = value.replace("\x02", "").replace("\x03", "")
    # Conservative typography normalization. Source line text remains in provenance.
    compounds = {
        "in",
        "of",
        "cross",
        "single",
        "multi",
        "post",
        "pre",
        "prompt",
        "instruction",
        "constraint",
        "long",
        "open",
        "closed",
        "word",
        "one",
        "few",
        "zero",
        "ground",
        "task",
        "domain",
        "answer",
        "format",
        "log",
        "chain",
        "top",
        "train",
        "test",
        "user",
        "model",
        "full",
        "case",
        "rank",
        "sentence",
        "mean",
        "human",
        "large",
    }

    def dehyphenate(match):
        left, right = match.groups()
        retain = "-" in left or left.isupper() or left.lower() in compounds
        return left + ("-" if retain else "") + right

    value = re.sub(r"([A-Za-z][A-Za-z-]*)-\n([A-Za-z])", dehyphenate, value)
    return re.sub(r"\s+", " ", value).strip()


def inside(line, bbox):
    x0, y0, x1, y1 = line["bbox"]
    return bbox[0] <= (x0 + x1) / 2 <= bbox[2] and bbox[1] <= (y0 + y1) / 2 <= bbox[3]


def build(root, identifier, spec):
    pdf = root / "data/sources" / (identifier + ".pdf")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    if not pdf.exists():
        with urllib.request.urlopen(spec["url"], timeout=90) as response:
            pdf.write_bytes(response.read())
    if sha(pdf) != spec["pdf_sha256"]:
        raise ValueError(f"{identifier}: PDF checksum differs from frozen source")
    doc = pymupdf.open(pdf)
    blocks, provenance, excluded, page_stats = [], [], [], []
    section = "Front matter"
    headings = {norm(h): h for h in spec["headings"]}
    counts = collections.Counter()
    for page_no, page in enumerate(doc, 1):
        native = page.get_text(
            "dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES, sort=False
        )["blocks"]
        extras = []
        for kind, key in [("table", "tables"), ("other", "equations"), ("other", "figures")]:
            for item in spec.get(key, []):
                if item["page"] == page_no:
                    extras.append(
                        {
                            "kind": kind,
                            **item,
                            "source_lines": [],
                            "source_blocks": set(),
                            "order": None,
                        }
                    )
        appendix = {
            x["native_block"]: x for x in spec.get("appendix_rows", []) if x["page"] == page_no
        }
        for bi, item in appendix.items():
            extras.append(
                {
                    "kind": "table",
                    **item,
                    "source_lines": [],
                    "source_blocks": set(),
                    "order": bi,
                    "appendix_row": True,
                }
            )
        pieces = []
        kept = 0
        all_lines = sum(len(b.get("lines", [])) for b in native)
        removed = 0
        for bi, b in enumerate(native):
            pending = []
            pending_indices = []

            def flush():
                if pending:
                    pieces.append(
                        {
                            "order": bi + pending_indices[0] / 1000,
                            "lines": list(pending),
                            "native_block": bi,
                            "bbox": b["bbox"],
                        }
                    )
                    pending.clear()
                    pending_indices.clear()

            for li, line in enumerate(b.get("lines", [])):
                t = line_text(line)
                if not t.strip():
                    continue
                bbox = line["bbox"]
                # Page numerals and the arXiv margin stamp are document furniture.
                if ((bbox[1] + bbox[3]) / 2 > page.rect.height - 60 and t.strip().isdigit()) or (
                    identifier.startswith("PYATKIN") and bbox[2] < 60
                ):
                    flush()
                    removed += 1
                    excluded.append(
                        {
                            "page": page_no,
                            "native_block": bi,
                            "line": li,
                            "text": t,
                            "reason": "page numeral or arXiv margin stamp",
                        }
                    )
                    continue
                owner = next(
                    (e for e in extras if e.get("appendix_row") and e["native_block"] == bi), None
                )
                if owner is None:
                    owner = next(
                        (
                            e
                            for e in extras
                            if not e.get("appendix_row") and inside(line, e["bbox"])
                        ),
                        None,
                    )
                if owner is not None:
                    flush()
                    owner["source_lines"].append(t)
                    owner["source_blocks"].add(bi)
                    order = bi + li / 1000
                    owner["order"] = (
                        min(owner["order"], order) if owner["order"] is not None else order
                    )
                    kept += 1
                else:
                    pending.append(line)
                    pending_indices.append(li)
                    kept += 1
            flush()
        for e in extras:
            label = e["label"]
            if label.startswith("Figure"):
                asset = f"data/figures/{identifier}_{label.replace(' ', '_')}.png"
                path = root / asset
                path.parent.mkdir(parents=True, exist_ok=True)
                page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2), clip=pymupdf.Rect(e["bbox"]), alpha=False
                ).save(path)
                raw = "\n".join(e["source_lines"])
                if label == "Figure 7" and identifier.startswith("PYATKIN"):
                    body = (
                        "Published diagram text (upper box: prompt; lower box: response):\n" + raw
                    )
                elif e.get("transcription"):
                    body = e["transcription"] + "\nOriginal PDF text-layer labels:\n" + raw
                elif raw.strip():
                    body = "Original PDF text-layer labels:\n" + raw
                else:
                    body = "No body text was extractable from this raster figure."
                limitation = (
                    "Plotted coordinates/error bars are not digitized; labels alone are not numerical observations."
                    if not e.get("transcription")
                    and not (label == "Figure 7" and identifier.startswith("PYATKIN"))
                    else "Diagram/printed-label transcription only; no new measurements inferred."
                )
                if (
                    label == "Figure 9"
                    and identifier.startswith("PYATKIN")
                    and not e.get("transcription")
                ):
                    limitation = "Raster screenshot of a Jinja chat template. Code body is preserved as an image and has not been OCR-transcribed."
                e["text"] = (
                    f"{label}. Source image: {asset}.\n{body}\nExtraction limitation: {limitation}"
                )
            if e["order"] is None:
                # Raster figures have no text-layer lines: insert immediately before caption.
                caption_index = next(
                    (
                        i
                        for i, b in enumerate(native)
                        if label + ":" in " ".join(line_text(line) for line in b.get("lines", []))
                    ),
                    len(native),
                )
                e["order"] = caption_index - 0.1
            pieces.append(e)
        pieces.sort(key=lambda p: p["order"])
        start_count = len(blocks)
        for piece in pieces:
            if "kind" in piece:
                emit = [(piece["kind"], piece["text"], piece["section"], piece.get("label"))]
                raw_lines = piece["source_lines"]
            else:
                lines = piece["lines"]
                emit = []
                current = []
                i = 0
                while i < len(lines):
                    match = None
                    for take in range(1, min(4, len(lines) - i) + 1):
                        candidate = headings.get(
                            norm(" ".join(line_text(line) for line in lines[i : i + take]))
                        )
                        if candidate is not None:
                            match = (candidate, take)
                            break
                    if match:
                        if current:
                            emit.append(("text", join_lines(current), None, None))
                            current = []
                        emit.append(("heading", match[0], None, None))
                        i += match[1]
                    else:
                        current.append(line_text(lines[i]))
                        i += 1
                if current:
                    emit.append(("text", join_lines(current), None, None))
                raw_lines = [line_text(line) for line in lines]
            for kind, value, explicit_section, label in emit:
                if not value.strip():
                    continue
                if kind == "heading":
                    section = value
                if kind == "text":
                    m = re.match(r"(Figure|Table)\s+(\d+):", value)
                    if m:
                        kind = "caption"
                        label = f"{m[1]} {m[2]}"
                        source = next(
                            (
                                e
                                for e in spec.get("figures", []) + spec.get("tables", [])
                                if e["label"] == label
                            ),
                            None,
                        )
                        if source:
                            explicit_section = source["section"]
                    elif section == "Front matter":
                        kind = "other"
                bid = f"b{len(blocks) + 1:04d}"
                record = {
                    "bid": bid,
                    "kind": kind,
                    "section": explicit_section or section,
                    "page": page_no,
                    "text": value,
                }
                if label:
                    record["label"] = label
                blocks.append(record)
                counts[kind] += 1
                provenance.append(
                    {
                        "bid": bid,
                        "page": page_no,
                        "bbox": piece["bbox"],
                        "native_blocks": sorted(
                            piece.get("source_blocks", {piece.get("native_block")})
                        ),
                        "source_lines": raw_lines,
                        "extraction": "reviewed normalization"
                        if "kind" in piece
                        else "PDF text layer",
                    }
                )
            # Captions for the long appendix tables occur inside the last native row.
            if piece.get("appendix_row"):
                raw = " ".join(piece["source_lines"])
                number = int(piece["label"].split()[1])
                if f"Table {number}:" in raw:
                    bid = f"b{len(blocks) + 1:04d}"
                    blocks.append(
                        {
                            "bid": bid,
                            "kind": "caption",
                            "section": piece["section"],
                            "page": page_no,
                            "label": piece["label"],
                            "text": spec["appendix_captions"][str(number)],
                        }
                    )
                    provenance.append(
                        {
                            "bid": bid,
                            "page": page_no,
                            "bbox": piece["bbox"],
                            "native_blocks": [piece["native_block"]],
                            "source_lines": piece["source_lines"],
                            "extraction": "source HTML caption checked against PDF",
                        }
                    )
                    counts["caption"] += 1
        page_stats.append(
            {
                "page": page_no,
                "native_lines": all_lines,
                "assigned_nonblank_lines": kept,
                "excluded_furniture_lines": removed,
                "output_blocks": len(blocks) - start_count,
            }
        )
        assert all_lines == kept + removed, (identifier, page_no, "unaccounted PDF text lines")
        assert len(blocks) > start_count, (identifier, page_no, "empty page")
    mapped = {p["bid"]: p for p in provenance}
    for b in blocks:
        if b["kind"] == "table":
            pattern = r"\d+(?:\.\d+)?%?"
            source_numbers = set(re.findall(pattern, " ".join(mapped[b["bid"]]["source_lines"])))
            normalized_numbers = set(re.findall(pattern, b["text"]))
            assert not source_numbers - normalized_numbers, (
                identifier,
                b["bid"],
                "lost table numbers",
                source_numbers - normalized_numbers,
            )
    paper = {
        "paper_id": identifier,
        "title": spec["title"],
        "source": {
            "url": spec["url"],
            "doi": spec["doi"],
            "authors": spec["authors"],
            "year": 2025,
        },
        "blocks": blocks,
    }
    dest = root / "data/papers" / f"{identifier}.json"
    encoded = json.dumps(paper, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if dest.exists() and dest.read_text(encoding="utf-8") != encoded:
        raise ValueError(
            f"{dest}: frozen IDs/content differ. Preserve existing release; review before replacing."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(encoded, encoding="utf-8")
    dump(root / f"data/preparation/{identifier}_source_map.json", provenance)
    index = [
        {k: b[k] for k in ("bid", "kind", "page", "section", "label") if k in b}
        | {"preview": b["text"][:160]}
        for b in blocks
    ]
    dump(root / f"data/preparation/{identifier}_block_index.json", index)
    report = {
        "paper_id": identifier,
        "version": spec["version"],
        "pdf_sha256": sha(pdf),
        "json_sha256": sha(dest),
        "pages": len(doc),
        "blocks": len(blocks),
        "kinds": dict(counts),
        "page_coverage": page_stats,
        "excluded_furniture": excluded,
        "numbered_tables": sorted(set(b["label"] for b in blocks if b["kind"] == "table")),
        "figures": [x["label"] for x in spec["figures"]],
        "limitations": [
            "Raster plot points and error bars have not been digitized. Figure crops and exact captions are retained.",
            "Author inconsistencies between prose, tables and figures are preserved, not reconciled.",
            "Paragraphs crossing PDF pages remain separate blocks with the correct page number.",
            "Printed mathematical expressions were normalized explicitly in the reviewed layout specification.",
        ],
        "preparation": "Deterministic PDF extraction plus Codex-assisted table/formula transcription and visual review; not claim annotation.",
        "source_license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "changes_from_source": "Text normalization, explicit superscript markers, table serialization, formula transcription, figure-image exports and selected visual transcriptions; source inconsistencies preserved.",
    }
    dump(root / f"data/preparation/{identifier}_preparation.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    specs = json.loads((root / "data/preparation/source_layout.json").read_text(encoding="utf-8"))
    reports = [build(root, identifier, spec) for identifier, spec in specs.items()]
    metadata = []
    for identifier, spec in specs.items():
        metadata.append(
            {
                "paper_id": identifier,
                "title": spec["title"],
                "source": spec["url"],
                "doi": spec["doi"],
                "authors": spec["authors"],
                "year": 2025,
                "version": spec["version"],
            }
        )
    path = root / "data/submission/paper_sources.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in metadata)
    if path.exists() and path.read_text().strip() and path.read_text() != body:
        raise ValueError("Existing paper_sources differs; refusing to overwrite")
    path.write_text(body, encoding="utf-8")
    print(
        json.dumps(
            [{k: r[k] for k in ("paper_id", "pages", "blocks", "kinds")} for r in reports],
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
