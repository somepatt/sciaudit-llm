from .prompts import prediction_messages
from .retrieval import rank_blocks, select_blocks
from .validation import validate_record, write_json


def fit_context(
    client, row, paper, ranked, config, previous=None, validation_error=None, top_k=None
):
    for k in range(top_k or config["top_k"], 0, -1):
        blocks = select_blocks(paper, ranked, k, config["neighbors"])
        request = prediction_messages(row, paper, blocks, previous, validation_error)
        fits, count = client.fits(request)
        if fits:
            return blocks, request, count
    raise ValueError(
        "Even the top candidate plus neighbors does not fit; split oversized blocks during paper preparation"
    )


def run_baseline(row, paper, client, config, trace):
    blocks = paper["blocks"]
    request = prediction_messages(row, paper, blocks)
    fits, count = client.fits(request)
    mode = config["baseline_context"]
    used = "full"
    ranked = None
    if mode == "full" and not fits:
        raise ValueError(
            "Full paper does not fit. Choose auto/bm25 explicitly or change context budget."
        )
    if mode == "bm25" or not fits:
        ranked = rank_blocks(paper, [row["claim"]["text"]])
        blocks, request, count = fit_context(client, row, paper, ranked, config)
        used = "bm25"
    write_json(
        trace / "context.json",
        {
            "strategy": used,
            "visible_bids": [b["bid"] for b in blocks],
            "total_blocks": len(paper["blocks"]),
            "prompt_tokens": count,
            "ranking": ranked,
            "query": row["claim"]["text"],
        },
    )
    # Exactly one generation. No model-assisted query expansion or repair.
    result = client.complete(request, row["instance_id"], "baseline")
    validate_record(result, "prediction", paper, row["instance_id"], [b["bid"] for b in blocks])
    return result
