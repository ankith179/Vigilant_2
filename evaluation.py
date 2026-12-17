def exact_match(predicted, expected):
    if not expected:
        return 0.0
    correct = sum(1 for a, b in zip(predicted, expected) if a == b)
    return correct / len(expected)


def recall_at_k(ranked_ids, gold_ids, k=10):
    if not gold_ids:
        return 0.0
    found = len(set(ranked_ids[:k]) & set(gold_ids))
    return found / len(gold_ids)


def complete_recall_at_k(ranked_ids, gold_ids, k=10):
    """1 only when every gold evidence item is inside top k."""
    return 1.0 if set(gold_ids).issubset(set(ranked_ids[:k])) else 0.0
