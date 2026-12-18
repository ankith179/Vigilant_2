import hashlib
import json
import math
import platform
import sys

from agents import call_graph, expand_picks, pick_evidence, retrieve
from models import Artifact
from parser import chunk_python
from rules import ABSTAIN_THRESHOLD, decide

AXES = ("trace", "consistency", "test_obligation", "contract_authority")
RUNGS = ("random", "filename", "rules-only", "bm25", "bm25+rerank",
         "bm25+kg", "bm25+kg+rerank", "oracle")
# random/filename are trivial baselines (benchmark comparability:
# a method must beat chance and path-name matching, not just BM25).
# bm25+rerank = KG off arm.


def exact_match(predicted, expected):
    if not expected:
        return 0.0
    correct = sum(1 for a, b in zip(predicted, expected) if a == b)
    return correct / len(expected)


def _check_k(k):
    if k < 0:
        raise ValueError("k must be >= 0")


def _dedupe(ids):
    return list(dict.fromkeys(ids))


def recall_at_k(ranked_ids, gold_ids, k=10):
    _check_k(k)
    if not gold_ids:
        return 0.0
    return len(set(_dedupe(ranked_ids)[:k]) & set(gold_ids)) / len(gold_ids)


def precision_at_k(ranked_ids, gold_ids, k=10):
    _check_k(k)
    if k == 0:
        return 0.0
    return len(set(_dedupe(ranked_ids)[:k]) & set(gold_ids)) / k


def mrr(ranked_ids, gold_ids):
    gold = set(gold_ids)
    for rank, doc_id in enumerate(_dedupe(ranked_ids), start=1):
        if doc_id in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids, gold_ids, k=10):
    _check_k(k)
    gold = set(gold_ids)
    gain = sum(1.0 / math.log2(rank + 1)
               for rank, doc_id in enumerate(_dedupe(ranked_ids)[:k], 1)
               if doc_id in gold)
    ideal = sum(1.0 / math.log2(rank + 1)
                for rank in range(1, min(k, len(gold)) + 1))
    return gain / ideal if ideal else 0.0


def prf(predicted, expected, positive="supported"):
    """Precision/recall/F1 for one label of a decision list."""
    tp = sum(1 for a, b in zip(predicted, expected)
             if a == positive and b == positive)
    fp = sum(1 for a, b in zip(predicted, expected)
             if a == positive and b != positive)
    fn = sum(1 for a, b in zip(predicted, expected)
             if a != positive and b == positive)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1}


def wilson_interval(successes, n, z=1.96):
    """Wilson score interval for a binomial proportion (95% default)."""
    if n <= 0:
        return (0.0, 0.0)
    if not 0 <= successes <= n:
        raise ValueError("successes must be within [0, n]")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def complete_recall_at_k(ranked_ids, gold_ids, k=10):
    """1 only when every gold evidence item is inside top k."""
    _check_k(k)
    return 1.0 if gold_ids and set(gold_ids).issubset(
        set(_dedupe(ranked_ids)[:k])) else 0.0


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


def _case_hash(case):
    canonical = json.dumps(case, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_manifest(path):
    """SHA-256 manifest freezing a cases file and each case in it."""
    with open(path, "rb") as handle:
        raw = handle.read()
    cases = load_cases(path)
    return {"file": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw), "cases": len(cases),
            "case_sha256": {c["id"]: _case_hash(c) for c in cases}}


def verify_manifest(path, manifest):
    """True only if file and every case still match the manifest."""
    try:
        current = build_manifest(path)
    except (OSError, ValueError, KeyError):
        return False
    return (current["sha256"] == manifest.get("sha256")
            and current["case_sha256"] == manifest.get("case_sha256"))


def check_cases(cases):
    """Leakage/shape issues: duplicate ids, cross-split duplicate
    requirement text, missing provisional axes. Empty list is clean."""
    issues, seen_ids, seen_text = [], set(), {}
    for case in cases:
        if case.get("id") in seen_ids:
            issues.append(f"duplicate case id {case.get('id')}")
        seen_ids.add(case.get("id"))
        text = " ".join(((case.get("input_artifacts") or {})
                         .get("requirement", "")).lower().split())
        split = case.get("split")
        if text and text in seen_text and seen_text[text] != split:
            issues.append(f"requirement text leaks across splits: {case.get('id')}")
        seen_text.setdefault(text, split)
        expected = case.get("provisional_decision") or {}
        if any(axis not in expected for axis in AXES):
            issues.append(f"missing provisional axes: {case.get('id')}")
    return issues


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
    results = {rung: {"recall10": [], "recall50": [], "complete10": [], "precision10": [],
                      "mrr": [], "ndcg10": [], "axis_exact": [], "consistency": [], "confidence": [],
                      "axis_correct": {axis: [] for axis in AXES}}
               for rung in RUNGS}

    for case, gold_items in per_case:
        artifacts = case.get("input_artifacts") or {}
        requirement = Artifact(id=case["id"], kind="requirement", name=case["id"],
                               text=artifacts.get("requirement", ""),
                               path="cases.jsonl", line=1)
        gold_ids = [item.id for item in gold_items]
        expected = case.get("provisional_decision") or {}
        all_ids = [i.id for i in code_items + test_items]
        seed = int(hashlib.sha256(case["id"].encode()).hexdigest(), 16)
        shuffled = sorted(all_ids, key=lambda d: hashlib.sha256(
            f"{seed}:{d}".encode()).hexdigest())
        req_words = set(requirement.text.lower().split())
        by_name = sorted(all_ids, key=lambda d: -len(
            req_words & set(d.lower().replace("_", " ")
                            .replace(":", " ").split())))
        ranked_by_rung = {
            "random": [(d, 1.0) for d in shuffled[:50]],
            "filename": [(d, 1.0) for d in by_name[:50]],
            "rules-only": [],
            "bm25": retrieve(requirement, code_items, test_items, graph, "bm25"),
            "bm25+rerank": retrieve(requirement, code_items, test_items,
                                    graph, "bm25+rerank"),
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
                if rung in ("bm25+kg", "bm25+kg+rerank"):
                    code, tests = expand_picks(code, tests, graph,
                                               code_items, test_items,
                                               ranked=ranked)
            if rung == "rules-only":
                finding = decide(requirement, [], [], evidence_given=False)
            else:
                finding = decide(requirement, code, tests,
                                 known_code=code_items, known_tests=test_items)
            bucket = results[rung]
            if gold_ids:
                bucket["recall10"].append(recall_at_k(ranked_ids, gold_ids, 10))
                bucket["recall50"].append(recall_at_k(ranked_ids, gold_ids, 50))
                bucket["complete10"].append(
                    complete_recall_at_k(ranked_ids, gold_ids, 10))
                bucket["precision10"].append(
                    precision_at_k(ranked_ids, gold_ids, 10))
                bucket["mrr"].append(mrr(ranked_ids, gold_ids))
                bucket["ndcg10"].append(ndcg_at_k(ranked_ids, gold_ids, 10))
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
            "precision_at_10": mean(bucket["precision10"]),
            "mrr": mean(bucket["mrr"]),
            "ndcg_at_10": mean(bucket["ndcg10"]),
            "axis_exact_wilson95": wilson_interval(
                int(sum(bucket["axis_exact"])), len(bucket["axis_exact"])),
        }
    summary["_meta"] = {
        "n": len(cases), "provisional_labels": True,
        "cases_sha256": hashlib.sha256(json.dumps(
            cases, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "issues": check_cases(cases),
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
    for rung in RUNGS:
        low, high = summary[rung]["axis_exact_wilson95"]
        lines.append(f"{rung:<18}axis-exact Wilson95 [{low:.3f}, {high:.3f}]"
                     f"  P@10 {summary[rung]['precision_at_10']:.3f}"
                     f"  MRR {summary[rung]['mrr']:.3f}"
                     f"  nDCG@10 {summary[rung]['ndcg_at_10']:.3f}")
    return "\n".join(lines)
