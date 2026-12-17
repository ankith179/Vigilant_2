import math
import re

from models import Finding
from parser import split_clauses
from retrieval import words

STOP = {"the", "a", "an", "must", "shall", "should", "will", "system", "is",
        "are", "be", "to", "of", "and", "or", "when", "with", "for", "in",
        "on", "it", "this", "that", "through", "checked", "receives"}
MODALS = ("must", "shall", "required", "needs to", "need to", "should",
          "is required", "has to", "have to")
NEGATIVE = {"reject", "refuse", "block", "deny", "stop", "prevent", "raise",
            "fail", "invalid", "not", "never", "exclude", "forbid"}
POSITIVE = {"accept", "allow", "approve", "pass", "valid", "return true"}
ABSTAIN_THRESHOLD = 0.55


def _content(text):
    return {w for w in words(text) if w not in STOP and not w.isdigit()}


def _threshold_numbers(text):
    """Numbers tied to a limit/comparison in the requirement."""
    numbers = set()
    for clause in split_clauses(text):
        low = clause.lower()
        if any(word in low for word in ("exceed", "within", "at least", "at most",
                                        "more than", "less than", "limit",
                                        "maximum", "minimum", "after", "before")):
            numbers.update(re.findall(r"\b\d+\b", clause))
    return numbers


def _code_numbers(items):
    numbers = set()
    for item in items:
        numbers.update(re.findall(r"[<>=!]=?\s*(\d+)", item.text))
        numbers.update(re.findall(r"\bassert\b[^=\n]*==\s*(\d+)", item.text))
    return numbers


def calibrate(raw):
    """Squash a raw evidence score into a confidence in (0, 1).

    Heuristic only until fitted on labelled dev data; do not read it as
    a measured probability. It estimates P(all four axes correct), so
    it stays modest. Evaluation reports ECE against labels.
    """
    return round(1.0 / (1.0 + math.exp(-raw)), 3)


def decide(requirement, code_items, test_items, threshold=ABSTAIN_THRESHOLD):
    """Deterministic final decision. LLM advice never overrides this alone.

    Returns a headline decision plus four axes (trace, consistency,
    test_obligation, contract_authority), a confidence, and an abstain
    flag when confidence < threshold. Abstaining never changes the
    strict decision; it only marks the case for selective accuracy.
    """
    text = requirement.text.lower()
    evidence = [f"{requirement.path}:{requirement.line} {requirement.id}"]
    evidence += [f"{i.path}:{i.line} {i.name}" for i in code_items + test_items]
    vague = not any(modal in text for modal in MODALS) or len(_content(text)) < 2

    def finding(decision, reason, raw, axes):
        confidence = calibrate(raw)
        return Finding(requirement.id, decision, reason, evidence,
                       confidence, axes, confidence < threshold)

    if vague:
        axes = {axis: "unresolved" for axis in
                ("trace", "consistency", "test_obligation", "contract_authority")}
        return finding("unresolved", "requirement is vague or has no obligation",
                       -0.8, axes)

    if not code_items:
        axes = {"trace": "contradicted", "consistency": "contradicted",
                "test_obligation": "contradicted",
                "contract_authority": "unresolved"}
        return finding("contradicted", "no linked code found", 0.1, axes)

    req_words = _content(text)
    code_text = " ".join(item.text for item in code_items)
    all_text = code_text + " " + " ".join(item.text for item in test_items)
    coverage = len(req_words & _content(all_text)) / max(len(req_words), 1)
    clause_hits = []
    for clause in split_clauses(requirement.text):
        clause_words = _content(clause)
        if clause_words:
            clause_hits.append(
                len(clause_words & _content(all_text)) / len(clause_words))
    clause_coverage = sum(clause_hits) / len(clause_hits) if clause_hits else coverage

    wanted = _threshold_numbers(requirement.text)
    found = _code_numbers(code_items + test_items)
    number_clash = bool(wanted and found and not (wanted & found))
    req_negative = bool(req_words & NEGATIVE) or "must not" in text
    code_words = set(words(code_text))
    polarity_clash = req_negative and not (code_words & NEGATIVE) and bool(
        code_words & {"accept", "allow", "approve"})
    validate_clash = "validate" in text and "validate" not in code_text.lower()

    trace = "supported" if coverage >= 0.15 else "unresolved"
    if number_clash or polarity_clash or validate_clash:
        reason = ("code limit differs from requirement" if number_clash else
                  "code polarity differs from requirement" if polarity_clash
                  else "code does not validate as required")
        axes = {"trace": trace, "consistency": "contradicted",
                "test_obligation": "supported" if test_items else "contradicted",
                "contract_authority": "supported"}
        return finding("contradicted", reason, 0.2 + 0.6 * clause_coverage, axes)

    if coverage < 0.12:
        axes = {"trace": "unresolved", "consistency": "unresolved",
                "test_obligation": "unresolved",
                "contract_authority": "unresolved"}
        return finding("unresolved", "linked code barely matches requirement",
                       -0.8 + coverage, axes)

    if not test_items:
        axes = {"trace": trace, "consistency": "supported",
                "test_obligation": "contradicted",
                "contract_authority": "supported"}
        return finding("contradicted", "no linked test found",
                       0.0 + 0.6 * clause_coverage, axes)

    axes = {"trace": trace, "consistency": "supported",
            "test_obligation": "supported", "contract_authority": "supported"}
    raw = -0.7 + 1.8 * clause_coverage + (0.4 if wanted & found else 0.0)
    return finding("supported", "requirement, code and test agree", raw, axes)
