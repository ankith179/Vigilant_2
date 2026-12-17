"""Deterministic decision rules. LLM advice never overrides these alone.

Axes: trace, consistency, test_obligation, contract_authority.
Retrieval/token overlap is candidate evidence only: a requirement is
never "supported" by overlap alone. Support needs a structural link
(req-id mention, a criterion test calling the code, or code whose
threshold and polarity match the requirement) plus agreeing tests.
Identity matters: a criterion test calling a symbol that no longer
exists is deletion/stale-link evidence, not coverage by a survivor.
"""
import ast
import math
import re

from models import Finding
from parser import split_clauses
from retrieval import words

STOP = {"the", "a", "an", "must", "shall", "should", "will", "system", "is",
        "are", "be", "to", "of", "and", "or", "when", "with", "for", "in",
        "on", "it", "this", "that", "through", "checked", "receives",
        "always", "regardless", "even", "above", "below", "exceeds",
        "within", "required", "needs", "need", "has", "have"}
STRONG = ("must", "shall", "required", "needs to", "need to",
          "is required", "has to", "have to")
VAGUE = {"reasonably", "quickly", "suitable", "suitably", "fast", "nice",
         "appropriate", "appropriately", "properly", "efficiently",
         "robust", "seamless", "adequate"}
# Signed actions: antonyms share a canonical action with opposite sign,
# so "must not include" and "must exclude" agree, not contradict.
ACTIONS = {
    "include": ("include", 1), "exclude": ("include", -1),
    "accept": ("accept", 1), "approve": ("accept", 1),
    "reject": ("accept", -1), "refuse": ("accept", -1),
    "allow": ("accept", 1), "deny": ("accept", -1), "block": ("accept", -1),
    "stop": ("accept", -1), "prevent": ("accept", -1),
    "forbid": ("accept", -1), "pass": ("pass", 1), "fail": ("pass", -1),
    "valid": ("valid", 1), "invalid": ("valid", -1),
    "raise": ("accept", -1),
}
ABSTAIN_THRESHOLD = 0.55
AXES = ("trace", "consistency", "test_obligation", "contract_authority")


def _content(text):
    return {w for w in words(text) if w not in STOP and not w.isdigit()}


def signed_actions(text):
    """{(canonical_action, sign)} with negation flipping the sign."""
    tokens = words(text)
    found = set()
    for i, token in enumerate(tokens):
        if token in ACTIONS:
            action, sign = ACTIONS[token]
            if any(t in ("not", "never", "no") for t in tokens[max(0, i - 3):i]):
                sign = -sign
            found.add((action, sign))
    return found


def contradicts(text_a, text_b):
    """Opposite signed positions on a shared subject.

    "must not include" vs "must exclude" is False (both negative).
    """
    shared = (_content(text_a) & _content(text_b)) - set(ACTIONS)
    if not shared:
        return False
    return any((action, -sign) in signed_actions(text_b)
               for action, sign in signed_actions(text_a))


def _internal_clash(text):
    """Two requirement clauses stating incompatible rules."""
    clauses = []
    for segment in re.split(r"\bREQ[-_][\w-]*\s*:", text):
        clauses += split_clauses(segment)
    for i, first in enumerate(clauses):
        for second in clauses[i + 1:]:
            if not contradicts(first, second):
                continue
            both_conditional = all(
                re.search(r"\b(when|if|exceeds|within|above|below)\b", c.lower())
                and not re.search(r"\b(always|regardless|never)\b", c.lower())
                for c in (first, second))
            if not both_conditional:  # complementary branches are fine
                return True
    return False


def _req_rule(text):
    """(threshold, sign_above_threshold) from a requirement."""
    low = text.lower()
    sign = next((v for a, v in signed_actions(text)
                 if a == "accept"), None)
    match = re.search(r"(?:exceeds?|more than|above|over)\s+(\d+)", low)
    if match:
        return int(match.group(1)), sign
    match = re.search(r"(?:within|at most|up to|below)\s+(\d+)", low)
    if match:  # largest allowed value; above it the sign flips
        return int(match.group(1)), (-sign if sign else None)
    numbers = re.findall(r"\b\d+\b", low)
    return (int(numbers[0]) if numbers else None), sign


def _verb_sign(name):
    return next((ACTIONS[t][1] for t in words(name) if t in ACTIONS), None)


def _code_rule(item):
    """(threshold, outcome_sign(value)) simulated from code branches."""
    branches = re.findall(
        r"if\s+\w+\s*(>=|<=|>|<)\s*(\d+)\s*:\s*(?:\n\s*)?return\s+(\w+)",
        item.text)
    returns = re.findall(r"return\s+(\w+)", item.text)
    if not branches:
        sign = _verb_sign(returns[-1]) if returns else None
        return None, lambda value, s=sign: s
    op, limit, verb = branches[0]
    limit, branch_sign = int(limit), _verb_sign(verb)
    fallback = _verb_sign(returns[-1]) if len(returns) > 1 else None
    ops = {">": lambda v: v > limit, ">=": lambda v: v >= limit,
           "<": lambda v: v < limit, "<=": lambda v: v <= limit}
    test = ops[op]
    return limit, lambda v: branch_sign if test(v) else fallback


def _test_asserts(item):
    """[(symbol, value, outcome_sign)] from outcome assertions in a test."""
    asserts = []
    for symbol, value, status in re.findall(
            r"(\w+)\((\d+)[^)]*\)\s*(?:\.status)?\s*==\s*['\"](\w+)['\"]",
            item.text):
        sign = {"rejected": -1, "denied": -1, "blocked": -1, "failed": -1,
                "accepted": 1, "approved": 1, "allowed": 1,
                "passed": 1}.get(status, _verb_sign(status))
        asserts.append((symbol, int(value), sign))
    return asserts


def _is_real_code(item):
    return bool(re.search(r"\bdef\s+\w+", item.text)) or "alias " in item.text


_ASSERT_SKIP = {"assert", "assertEqual", "assertNotEqual", "assertTrue",
                "assertFalse", "assertIs", "assertIsNot", "assertIsNone",
                "assertIsNotNone", "assertIn", "assertNotIn", "assertRaises",
                "raises", "expect", "self", "True", "False", "None",
                "is", "not", "in", "and", "or"}


def asserted_symbols(item):
    """Symbols a test actually asserts on, call or plain reference.

    "assert name is not None", "assert name(x) == y" and
    "self.assertEqual(name(x), y)" all count: the assertion names the
    symbol under test. Import-only and "assert True" smoke tests name
    nothing and do not count.
    """
    found = []
    for line in item.text.splitlines():
        if not re.search(r"\bassert\w*\b|\braises\b|\bexpect\s*\(", line):
            continue
        for name in re.findall(r"\b([A-Za-z_]\w*)\b", line):
            if name not in _ASSERT_SKIP and name != item.name \
                    and name not in found:
                found.append(name)
    return found


def criterion_symbols(item):
    """Symbols a test genuinely checks.

    Calling the symbol in an assertion always counts. A plain
    reference ("assert name is not None") counts when the test is
    named for that symbol (test_name), i.e. an existence check on
    the unit under test. The same line in a generic import/smoke
    test (test_imports) only proves the import worked.
    """
    found = []
    for line in item.text.splitlines():
        if not re.search(r"\bassert\w*\b|\braises\b|\bexpect\s*\(", line):
            continue
        for name in re.findall(r"\b([A-Za-z_]\w*)\b", line):
            if name in _ASSERT_SKIP or name == item.name:
                continue
            if f"{name}(" in line or name in item.name:
                if name not in found:
                    found.append(name)
    return found


def is_stub(item):
    """True when the function body does no work.

    Empty/pass/ellipsis bodies, "return None" (or bare return) and
    "raise NotImplementedError" are stubs: the symbol exists but the
    behaviour the requirement demands is not implemented.
    """
    source = "\n".join(
        line for line in item.text.splitlines()
        if not re.match(r"(symbol|docstring|calls|imports|alias) ", line))
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = [n for n in node.body
                if not (isinstance(n, ast.Expr)
                        and isinstance(n.value, ast.Constant)
                        and isinstance(n.value.value, str))]
        if not body:
            return True

        def empty(stmt):
            if isinstance(stmt, ast.Pass):
                return True
            if isinstance(stmt, ast.Expr) and isinstance(
                    stmt.value, ast.Constant) \
                    and stmt.value.value is Ellipsis:
                return True
            if isinstance(stmt, ast.Return):
                return stmt.value is None or (
                    isinstance(stmt.value, ast.Constant)
                    and stmt.value.value is None)
            if isinstance(stmt, ast.Raise):
                exc = stmt.exc
                if isinstance(exc, ast.Call):
                    exc = exc.func
                return isinstance(exc, ast.Name) \
                    and exc.id == "NotImplementedError"
            return False

        return all(empty(stmt) for stmt in body)
    return False


def _stem(path):
    return re.sub(r"\.py$", "", (path or "").replace("\\", "/")
                  .rsplit("/", 1)[-1])


def same_module(first, second):
    """Same symbol identity needs the same module, not just the name.

    A same-named function in another file/case is a different symbol:
    it neither covers a deletion nor satisfies a test obligation.
    Test files pair with their module (test_x.py with x.py), and a
    test importing the module counts too.
    """
    a, b = _stem(first.path), _stem(second.path)
    if not a or not b:
        return True
    if a == b or a == f"test_{b}" or b == f"test_{a}":
        return True
    return bool(re.search(rf"^imports .*\b{re.escape(b)}\b",
                          first.text, flags=re.M)
                or re.search(rf"^imports .*\b{re.escape(a)}\b",
                             second.text, flags=re.M))


def calibrate(raw):
    """Squash a raw evidence score into a confidence in (0, 1).

    Heuristic only until fitted on labelled dev data; do not read it as
    a measured probability. Evaluation reports ECE against labels.
    """
    return round(1.0 / (1.0 + math.exp(-raw)), 3)


def decide(requirement, code_items, test_items, threshold=ABSTAIN_THRESHOLD,
           known_code=None, known_tests=None, evidence_given=True):
    """Headline decision plus four axes, confidence and abstain flag.

    known_code/known_tests are the indexed corpus (symbol table). They
    separate "deleted from the corpus" (contradicted) from "exists but
    retrieval missed it" (unresolved). evidence_given=False is the
    rules-only rung: requirement text alone, no corpus at all.
    Abstaining never changes the strict decision.
    """
    text = requirement.text.lower()
    evidence = [f"{requirement.path}:{requirement.line} {requirement.id}"]
    evidence += [f"{i.path}:{i.line} {i.name}" for i in code_items + test_items]

    def finding(decision, reason, raw, axes):
        confidence = calibrate(raw)
        return Finding(requirement.id, decision, reason, evidence,
                       confidence, axes, confidence < threshold)

    def axes(trace, consistency, test, contract):
        return {"trace": trace, "consistency": consistency,
                "test_obligation": test, "contract_authority": contract}

    vague = (not any(m in text for m in STRONG)
             or (bool(_content(text) & VAGUE) and not re.search(r"\d", text))
             or len(_content(text)) < 2)
    if vague:
        return finding("unresolved", "requirement is vague or has no obligation",
                       -0.8, axes(*["unresolved"] * 4))
    if _internal_clash(requirement.text):
        return finding("contradicted",
                       "requirement clauses state incompatible rules", 2.0,
                       axes("unresolved", "contradicted",
                            "unresolved", "contradicted"))
    if not evidence_given:
        return finding("unresolved", "no evidence given to rules", -0.5,
                       axes(*["unresolved"] * 4))

    known_code = code_items if known_code is None else known_code
    known_tests = test_items if known_tests is None else known_tests
    known_names = {i.name for i in known_code}
    limit, sign_above = _req_rule(requirement.text)
    req_words = _content(requirement.text)
    # Criterion tests assert on a symbol, by call or plain reference
    # ("assert name is not None"); smoke/import-only tests do not.
    criterion = [(t, a) for t in test_items for a in _test_asserts(t)]
    asserted = [(t, s) for t in test_items for s in criterion_symbols(t)]
    # Picks arrive in ranked order. Distractor tests for other rules
    # must not pollute identity checks: trust the top asserting test
    # for deletion/scoring; own-asserts below still scan all tests
    # for the chosen primary code.
    called = {asserted[0][1]} if asserted else set()
    real_code = [i for i in code_items if _is_real_code(i)]
    alias_target = {}
    for item in known_code:
        match = re.search(r"alias (\w+) = (\w+)", item.text)
        if match:
            alias_target[match.group(1)] = match.group(2)

    def code_score(item):
        score = len(req_words & _content(item.text))
        if limit is not None and _code_rule(item)[0] == limit:
            score += 4
        if item.name in called:
            score += 4
        if re.search(r"(?<![\w-])" + re.escape(requirement.id) + r"(?![\w-])",
                     item.text):
            score += 4
        return score

    primary = max(real_code, key=code_score) if real_code else None
    top_test = asserted[0][0] if asserted else None

    def identity_exists(symbol):
        # Same name alone is not identity: the known symbol must be
        # in the test's module or actually speak to the requirement
        # subject (a same-named stub elsewhere is a distractor).
        subject = req_words - set(words(symbol))
        return any(i.name == symbol and (
            top_test is None or same_module(top_test, i)
            or subject & _content(i.text)) for i in known_code)

    deleted = sorted(s for s in called
                     if s not in alias_target
                     and not identity_exists(s))
    if deleted:
        symbol = deleted[0]
        evidence.append(f"criterion test calls missing symbol {symbol}")
        renamed = (primary is not None and limit is not None
                   and _code_rule(primary)[0] == limit
                   and len(set(words(primary.name)) & set(words(symbol))) >= 2
                   and primary.name != symbol)
        if renamed:
            return finding("unresolved",
                           f"trace link points to renamed symbol {symbol}",
                           1.9, axes("contradicted", "unresolved",
                                     "supported", "supported"))
        # A surviving/distractor implementation under an unrelated name
        # is not coverage for the deleted identity. The requirement
        # stays the authoritative contract; the test obligation is
        # unmet because there is no code left to verify against.
        return finding("contradicted",
                       f"implementing symbol {symbol} is missing/deleted",
                       2.2, axes("contradicted", "contradicted",
                                 "contradicted", "supported"))

    if primary is None:
        if any(i.name in called and top_test is not None
               and same_module(top_test, i) for i in known_code):
            # exists in corpus, retrieval missed it
            return finding("unresolved", "linked code not in retrieved evidence",
                           -0.2, axes(*["unresolved"] * 4))
        # Missing code breaks trace/consistency/test obligation, not
        # the contract: a clear requirement remains authoritative.
        return finding("contradicted", "no linked code found", 1.6,
                       axes("contradicted", "contradicted",
                            "contradicted", "supported"))

    if is_stub(primary) and (
            primary.name in {s for _, s in asserted}
            or requirement.id in primary.text
            or req_words & _content(primary.text)):
        # Symbol exists and is traced, but an empty/return-None/
        # NotImplemented body does not implement the requirement.
        tested = primary.name in {s for _, s in asserted}
        return finding("contradicted",
                       "linked code is a stub (empty, return None or "
                       "NotImplemented), behaviour not implemented",
                       2.1, axes("supported", "contradicted",
                                 "supported" if tested else "contradicted",
                                 "supported"))

    coverage = len(req_words & _content(primary.text)) / max(len(req_words), 1)
    linked = (primary.name in {s for _, s in asserted}
              or any(alias_target.get(s) == primary.name for s in called)
              or (limit is not None and _code_rule(primary)[0] == limit
                  and coverage >= 0.1))
    if not linked and coverage < 0.12:
        return finding("unresolved",
                       "only candidate (token-overlap) links, no structural link",
                       -0.6, axes(*["unresolved"] * 4))

    subject = req_words - set(ACTIONS) - {"request", "validate", "record",
                                          "reason", "code", "naming"}
    if (subject and not (subject & _content(primary.text))
            and requirement.id not in primary.text):
        return finding("unresolved",
                       "linked code does not mention the requirement subject",
                       -0.4, axes(*["unresolved"] * 4))

    code_limit, outcome = _code_rule(primary)
    code_clash = False
    if limit is not None and sign_above is not None:
        for value, expected in ((limit + 1, sign_above), (limit, -sign_above)):
            got = outcome(value)
            if got is not None and got != expected:
                code_clash = True
        if code_limit is not None and code_limit != limit:
            code_clash = True
    elif sign_above is not None and outcome(0) is not None and not criterion:
        code_clash = outcome(0) != sign_above

    names = {primary.name} | {a for a, t in alias_target.items()
                              if t == primary.name}
    own_asserts = [a for _, a in criterion if a[0] in names]

    def criterion_call(item):  # assert naming the code, call or plain
        return bool(names & set(criterion_symbols(item)))

    own_criterion = bool(own_asserts) or any(map(criterion_call, test_items))
    known_criterion = any(
        same_module(t, primary) and (criterion_call(t) or
                                     any(a[0] in names
                                         for a in _test_asserts(t)))
        for t in known_tests)
    if code_clash:
        # Code breaks the contract; the requirement stays authoritative.
        return finding("contradicted",
                       "code threshold/polarity differs from requirement",
                       2.0, axes("supported", "contradicted",
                                 "contradicted", "supported"))
    if own_asserts and limit is not None and sign_above is not None:
        stale = any((sign_above if value > limit else -sign_above) != sign
                    for _, value, sign in own_asserts if sign is not None)
        if stale:
            return finding("unresolved",
                           "test asserts a stale limit, code matches requirement",
                           1.9, axes("supported", "unresolved",
                                     "unresolved", "supported"))
    if not own_criterion:
        if known_criterion:  # criterion test exists, retrieval missed it
            return finding("unresolved", "criterion test not in retrieved evidence",
                           0.0, axes("supported", "supported",
                                     "unresolved", "supported"))
        return finding("contradicted",
                       "no criterion test calls the linked code "
                       "(smoke/import-only tests do not count)",
                       2.0, axes("supported", "supported",
                                 "contradicted", "supported"))
    raw = 1.8 + coverage + (0.4 if limit is not None else 0.0)
    return finding("supported", "requirement, code and criterion test agree",
                   raw, axes(*["supported"] * 4))
