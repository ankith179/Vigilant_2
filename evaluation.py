import json

from agents import call_graph, pick_evidence, retrieve
from models import Artifact
from parser import chunk_python
from rules import ABSTAIN_THRESHOLD, decide

AXES = ("trace", "consistency", "test_obligation", "contract_authority")
RUNGS = ("rules-only", "bm25", "bm25+kg", "bm25+kg+rerank", "oracle")


def exact_match(predicted, expected):
    if not expected:
        return 0.0
    correct = sum(1 for a, b in zip(predicted, expected) if a == b)
    return correct / len(expected)


def recall_at_k(ranked_ids, gold_ids, k=10):
    if not gold_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & set(gold_ids)) / len(gold_ids)


def complete_recall_at_k(ranked_ids, gold_ids, k=10):
    """1 only when every gold evidence item is inside top k."""
    return 1.0 if gold_ids and set(gold_ids).issubset(set(ranked_ids[:k])) else 0.0


def selective_metrics(correct, confidences, threshold=ABSTAIN_THRESHOLD):
    """Coverage and accuracy on non-abstained cases only.

    Secondary metric. Strict exact-match counts abstentions as the
    decision made, so abstaining can never inflate the headline.
    """
    kept = [ok for ok, conf in zip(correct, confidences) if conf >= threshold]
    return {
        "coverage": len(kept) / len(correct) if correct else 0.0,
        "selective_exact": sum(kept) / len(kept) if kept else 0.0,
    }


def calibration_error(confidences, correct, bins=5):
    """Expected calibration error of confidence vs correctness."""
    if not confidences:
        return 0.0
    error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        pairs = [(c, ok) for c, ok in zip(confidences, correct)
                 if low <= c < high or (index == bins - 1 and c == 1.0)]
        if pairs:
            gap = abs(sum(c for c, _ in pairs) / len(pairs)
                      - sum(ok for _, ok in pairs) / len(pairs))
            error += gap * len(pairs) / len(confidences)
    return error


def _case_items(case):
    """Parse one case's code/test snippets into AST chunks."""
    items = []
    artifacts = case.get("input_artifacts") or {}
    for kind in ("code", "test"):
        text = (artifacts.get(kind) or "").strip()
        if not text:
            continue
        path = f"{case['id']}.py"
        try:
            parsed = chunk_python(path, text)
        except SyntaxError:
            parsed = []
        if not parsed:
            parsed = [Artifact(id=f"{path}:{kind}", kind=kind, name=kind,
                               text=text, path=path, line=1)]
        for item in parsed:  # snippet kind wins over test_ naming
            item.kind = kind
        items.extend(parsed)
    return items


def load_cases(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run_ladder(cases):
    """Baseline ladder over cases with provisional_decision axes.

    Corpus is every case's code/test chunks, so retrieval must beat
    distractors from other cases. Gold evidence for a case is its own
    code/test chunks. Rungs: rules-only (no retrieval), clause BM25,
    BM25+KG expansion, +lexical rerank, oracle (gold evidence given).
    Labels here are whatever the caller passes; freeze-120 labels are
    provisional synthetic, not gold, so results prove nothing alone.
    """
    per_case = [(case, _case_items(case)) for case in cases]
    code_items = [i for _, items in per_case for i in items if i.kind == "code"]
    test_items = [i for _, items in per_case for i in items if i.kind == "test"]
    graph = call_graph(code_items, test_items)
    results = {rung: {"recall10": [], "recall50": [], "complete10": [],
                      "axis_exact": [], "consistency": [], "confidence": [],
                      "axis_correct": {axis: [] for axis in AXES}}
               for rung in RUNGS}

    for case, gold_items in per_case:
        artifacts = case.get("input_artifacts") or {}
        requirement = Artifact(id=case["id"], kind="requirement", name=case["id"],
                               text=artifacts.get("requirement", ""),
                               path="cases.jsonl", line=1)
        gold_ids = [item.id for item in gold_items]
        expected = case.get("provisional_decision") or {}
        ranked_by_rung = {
            "rules-only": [],
            "bm25": retrieve(requirement, code_items, test_items, graph, "bm25"),
            "bm25+kg": retrieve(requirement, code_items, test_items, graph, "kg"),
            "bm25+kg+rerank": retrieve(requirement, code_items, test_items,
                                       graph, "rerank"),
        }
        rest = [pair for pair in ranked_by_rung["bm25"] if pair[0] not in gold_ids]
        ranked_by_rung["oracle"] = [(g, 1.0) for g in gold_ids] + rest

        for rung in RUNGS:
            ranked = ranked_by_rung[rung]
            ranked_ids = [doc_id for doc_id, _ in ranked]
            if rung == "rules-only":
                code, tests = [], []
            elif rung == "oracle":
                code = [i for i in gold_items if i.kind == "code"]
                tests = [i for i in gold_items if i.kind == "test"]
            else:
                code, tests = pick_evidence(ranked, code_items, test_items)
            finding = decide(requirement, code, tests)
            bucket = results[rung]
            if gold_ids:
                bucket["recall10"].append(recall_at_k(ranked_ids, gold_ids, 10))
                bucket["recall50"].append(recall_at_k(ranked_ids, gold_ids, 50))
                bucket["complete10"].append(
                    complete_recall_at_k(ranked_ids, gold_ids, 10))
            axis_exact = all(finding.axes.get(axis) == expected.get(axis)
                             for axis in AXES)
            bucket["axis_exact"].append(1.0 if axis_exact else 0.0)
            bucket["consistency"].append(
                1.0 if finding.axes.get("consistency") == expected.get("consistency")
                else 0.0)
            bucket["confidence"].append(finding.confidence)
            for axis in AXES:
                bucket["axis_correct"][axis].append(
                    1.0 if finding.axes.get(axis) == expected.get(axis) else 0.0)

    summary = {}
    for rung, bucket in results.items():
        mean = lambda values: sum(values) / len(values) if values else 0.0
        selective = selective_metrics(bucket["axis_exact"], bucket["confidence"])
        summary[rung] = {
            "n": len(cases),
            "recall_at_10": mean(bucket["recall10"]),
            "recall_at_50": mean(bucket["recall50"]),
            "complete_recall_at_10": mean(bucket["complete10"]),
            "axis_exact_match": mean(bucket["axis_exact"]),
            "consistency_exact": mean(bucket["consistency"]),
            "axis_accuracy": {axis: mean(bucket["axis_correct"][axis])
                              for axis in AXES},
            "coverage": selective["coverage"],
            "selective_exact": selective["selective_exact"],
            "ece": calibration_error(bucket["confidence"], bucket["axis_exact"]),
        }
    return summary


def format_ladder(summary):
    lines = [
        "rung              R@10   R@50  compl@10  axis-exact  consist  "
        "selective  coverage  ECE",
    ]
    for rung in RUNGS:
        row = summary[rung]
        lines.append(
            f"{rung:<18}{row['recall_at_10']:.3f}  {row['recall_at_50']:.3f}  "
            f"{row['complete_recall_at_10']:.3f}     {row['axis_exact_match']:.3f}"
            f"       {row['consistency_exact']:.3f}    "
            f"{row['selective_exact']:.3f}      {row['coverage']:.3f}     "
            f"{row['ece']:.3f}")
    return "\n".join(lines)
