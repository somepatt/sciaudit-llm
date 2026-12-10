from .baseline import fit_context
from .prompts import planning_messages, prediction_messages
from .retrieval import rank_blocks
from .validation import validate_record, write_json


def string_list(value, maximum):
    return (
        isinstance(value, list)
        and len(value) <= maximum
        and all(isinstance(s, str) and s.strip() for s in value)
    )


def run_agent(row, paper, client, config, trace, self_check=True):
    plan = client.complete(planning_messages(row), row["instance_id"], "plan")
    if (
        set(plan) != {"queries", "checks"}
        or not string_list(plan["queries"], 4)
        or not plan["queries"]
        or not string_list(plan["checks"], 8)
        or not plan["checks"]
    ):
        raise ValueError("Invalid query plan")
    queries = [row["claim"]["text"]] + plan["queries"]
    write_json(trace / "plan.json", plan)
    for round_index in range(config["max_search_rounds"]):
        ranked = rank_blocks(paper, queries)
        blocks, request, count = fit_context(
            client, row, paper, ranked, config, top_k=config["top_k"] * (round_index + 1)
        )
        write_json(
            trace / f"retrieval_{round_index + 1}.json",
            {
                "queries": queries,
                "all_candidates": ranked,
                "visible_bids": [b["bid"] for b in blocks],
                "total_blocks": len(paper["blocks"]),
                "prompt_tokens": count,
            },
        )
        prediction = client.complete(request, row["instance_id"], f"verify_{round_index + 1}")
        visible = [b["bid"] for b in blocks]
        error = None
        try:
            validate_record(prediction, "prediction", paper, row["instance_id"], visible)
        except ValueError as exc:
            error = str(exc)
        write_json(
            trace / f"verification_{round_index + 1}.json",
            {"prediction": prediction, "validation_error": error},
        )
        if not self_check:
            if error:
                raise ValueError(error)
            return prediction
        # Reserve the previous prediction in the context before the separate call.
        checked_blocks, check_request, _ = fit_context(
            client,
            row,
            paper,
            ranked,
            config,
            prediction,
            error,
            top_k=config["top_k"] * (round_index + 1),
        )
        if error or not set(prediction["predicted_eids"]) <= {b["bid"] for b in checked_blocks}:
            # Never drop cited source blocks just to fit self-check.
            check_request = prediction_messages(row, paper, blocks, prediction, error)
        else:
            blocks = checked_blocks
        check = client.complete(check_request, row["instance_id"], f"self_check_{round_index + 1}")
        if set(check) != {"prediction", "needs_more_evidence", "search_queries", "check_notes"}:
            raise ValueError("Invalid self-check fields")
        if (
            type(check["needs_more_evidence"]) is not bool
            or not string_list(check["search_queries"], 4)
            or not isinstance(check["check_notes"], str)
            or not check["check_notes"].strip()
        ):
            raise ValueError("Invalid self-check types")
        validate_record(
            check["prediction"], "prediction", paper, row["instance_id"], [b["bid"] for b in blocks]
        )
        write_json(
            trace / f"self_check_{round_index + 1}.json",
            {
                **check,
                "changed": check["prediction"] != prediction,
                "visible_bids": [b["bid"] for b in blocks],
                "search_budget_exhausted": round_index + 1 == config["max_search_rounds"],
            },
        )
        if not check["needs_more_evidence"] or round_index + 1 == config["max_search_rounds"]:
            return check["prediction"]
        if not check["search_queries"]:
            raise ValueError("Self-check requested search without queries")
        queries.extend(check["search_queries"])
    raise RuntimeError("Unreachable agent state")
