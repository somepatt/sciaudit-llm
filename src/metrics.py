from collections import Counter

LABELS = ("warranted", "overclaimed", "contradicted", "insufficient")


def score(gold, predictions):
    truth = {row["instance_id"]: row for row in gold}
    pred = {row["instance_id"]: row for row in predictions}
    if len(truth) != len(gold) or len(pred) != len(predictions):
        raise ValueError("Duplicate instance IDs")
    if set(truth) != set(pred):
        raise ValueError(
            f"ID coverage mismatch: missing={sorted(set(truth) - set(pred))}, extra={sorted(set(pred) - set(truth))}"
        )
    if not truth:
        raise ValueError("No examples to score")
    confusion = {label: Counter() for label in LABELS}
    tp = retrieved = relevant = correct = exact = 0
    per_instance = []
    for identifier, annotation in truth.items():
        prediction = pred[identifier]
        g, p = set(annotation["supporting_eids"]), set(prediction["predicted_eids"])
        hit = len(g & p)
        tp += hit
        retrieved += len(p)
        relevant += len(g)
        match = annotation["verdict"] == prediction["verdict"]
        correct += match
        exact += g == p
        confusion[annotation["verdict"]][prediction["verdict"]] += 1
        per_instance.append(
            {
                "instance_id": identifier,
                "verdict_correct": match,
                "gold_verdict": annotation["verdict"],
                "predicted_verdict": prediction["verdict"],
                "evidence_hits": hit,
                "retrieved": len(p),
                "relevant": len(g),
                "evidence_exact_match": g == p,
            }
        )
    f1 = {}
    for label in LABELS:
        label_tp = confusion[label][label]
        fp = sum(confusion[g][label] for g in LABELS if g != label)
        fn = sum(confusion[label][p] for p in LABELS if p != label)
        denominator = 2 * label_tp + fp + fn
        f1[label] = 2 * label_tp / denominator if denominator else 0.0
    return {
        "n": len(truth),
        "correct": correct,
        "accuracy": correct / len(truth),
        "gold_distribution": dict(Counter(row["verdict"] for row in gold)),
        "macro_f1_all_four_labels": sum(f1.values()) / len(LABELS),
        "f1_per_class": f1,
        "errors_by_gold_class": {
            label: sum(v for p, v in confusion[label].items() if p != label) for label in LABELS
        },
        "confusion_gold_rows_predicted_columns": {
            g: {p: confusion[g][p] for p in LABELS} for g in LABELS
        },
        "evidence_micro": {
            "hits": tp,
            "retrieved": retrieved,
            "relevant": relevant,
            "precision": tp / retrieved if retrieved else None,
            "recall": tp / relevant if relevant else None,
        },
        "evidence_exact_matches": exact,
        "evidence_exact_match_rate": exact / len(truth),
        "per_instance": per_instance,
        "caveat": "Exact block-ID overlap is not exhaustive evidence quality; inspect alternate valid evidence manually. Null ratios have a zero denominator.",
    }
