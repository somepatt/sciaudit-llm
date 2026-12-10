"""Deterministic BM25 over all paper blocks; no human annotations are read."""

import math
import re
from collections import Counter


def tokens(text):
    return re.findall(r"[^\W_]+(?:[.\-][^\W_]+)*", text.casefold(), re.UNICODE)


def rank_blocks(paper, queries):
    blocks = paper["blocks"]
    docs = [
        Counter(tokens(" ".join(str(b.get(k, "")) for k in ("section", "label", "text"))))
        for b in blocks
    ]
    lengths = [sum(d.values()) for d in docs]
    average = sum(lengths) / max(len(docs), 1) or 1
    terms = sorted(set(tokens(" ".join(queries))))
    df = {term: sum(term in doc for doc in docs) for term in terms}
    ranked = []
    for index, (block, doc, length) in enumerate(zip(blocks, docs, lengths)):
        score = 0.0
        for term in terms:
            count = doc[term]
            if count:
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * length / average))
        ranked.append({"bid": block["bid"], "score": round(score, 8), "index": index})
    return sorted(ranked, key=lambda item: (-item["score"], item["index"]))


def select_blocks(paper, ranked, top_k, neighbors=1):
    indices = set()
    for item in ranked[:top_k]:
        for index in range(
            max(0, item["index"] - neighbors),
            min(len(paper["blocks"]), item["index"] + neighbors + 1),
        ):
            indices.add(index)
    # Preserve complete source blocks and source order, even for tables.
    return [paper["blocks"][i] for i in sorted(indices)]
