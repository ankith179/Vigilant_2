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
import sys

from models import Finding
from parser import split_clauses
from retrieval import _embed, words

STOP = {"the", "a", "an", "must", "shall", "should", "will", "system", "is",
        "are", "be", "to", "of", "and", "or", "when", "with", "for", "in",
        "on", "it", "its", "this", "that", "these", "those", "their",
        "they", "them", "through", "checked", "receives",
        "always", "regardless", "even", "above", "below", "exceeds",
        "within", "required", "needs", "need", "has", "have"}
STRONG = ("must", "shall", "required", "needs to", "need to",
          "is required", "has to", "have to")
VAGUE = {"reasonably", "quickly", "suitable", "suitably", "fast", "nice",
         "appropriate", "appropriately", "properly", "efficiently",
         "robust", "seamless", "adequate", "better", "nicer", "improve",
         "improved", "good", "great"}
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
_criterion_cache = {}
_stub_cache = {}
ABSTAIN_THRESHOLD = 0.55
# Minimum requirement-content coverage in the primary code chunk
# to claim supported. Dev calibration 2026-12-18 pooled dev n=172:
# exact rises to a plateau at 0.70 (159/172) from 0.55; below it a
# sibling implementation satisfying a missing/stub requirement
# textually was claimed supported. Structural exact evidence
# (threshold + criterion test, req-id) is exempt.
SUPPORT_COVERAGE = 0.7
# Primary-code selection weights, dev-tuned only (2026-12-18 pooled
# dev). A criterion test asserting a symbol is identity evidence:
# the asserted stub/missing symbol must outrank a sibling that merely
# shares requirement words, so asserted identity gets a rank-decayed
# bonus and retrieval score breaks remaining ties.
ASSERT_BONUS = 6.0
# Exact-symbol priority, dev-tuned only: requirement naming the
# symbol (or all its words) is identity evidence stronger than a
# sibling's word overlap.
EXACT_SYMBOL_BONUS = 4.0
DUPLICATE_IDENTITY_BONUS = 10.0  # dev-tuned, duplicate copies only
RETRIEVAL_WEIGHT = 0.0
ASSERTED_EXEMPT = 1
WEAK_SCAN = 1  # known-test stub/missing scan, dev-tuned  # criterion-asserted symbol named by requirement
AXES = ("trace", "consistency", "test_obligation", "contract_authority")
# Leave-one-rule audit toggles (2026-12-19): names in this set
# skip that rule in decide(). Default empty = shipped behaviour.
# Audit use only on dev data; never set for sealed/fresh runs.
DISABLED_RULES = set()


def _content(text):
    # Synonym-canonical (see _SYNONYM below): paraphrased
    # requirements must cover the same content words as the
    # docstring they paraphrase, or weak-coverage gates
    # false-fire missing on present code (paraphrase ledger).
    tokens = words(text)
    out, index = set(), 0
    while index < len(tokens):
        pair = tuple(tokens[index:index + 2])
        if pair in _SYNONYM_BIGRAM:
            out.add(_SYNONYM_BIGRAM[pair])
            index += 2
            continue
        word = _SYNONYM_STEM.get(tokens[index], tokens[index])
        if word not in STOP and not word.isdigit():
            out.add(word)
        index += 1
    return out


_content_cache = {}


def _item_content(item):
    """Content words of a chunk, filename header excluded.

    The AST header carries "file invoice.py"; counting that as
    subject evidence let an unrelated format_label in invoice.py
    "implement" encrypt-invoice (dev scenario, 2026-12-17). Symbol
    name, docstring, calls and body still count; the path does not.
    Cached by item identity (text object checked) because the
    identity scan touches the whole indexed corpus per case.
    """
    cached = _content_cache.get(id(item))
    if cached is not None and cached[0] is item.text:
        return cached[1]
    text = re.sub(r"\bfile\s+\S+", " ", item.text or "")
    result = _content(text)
    if len(_content_cache) < 20000:
        _content_cache[id(item)] = (item.text, result)
    return result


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
            if not both_conditional:
                return True
            # Complementary branches differ in condition (exceeds 9
            # vs within 9). Opposite actions under the *same*
            # condition are a clash, not branches.
            def condition(clause):
                match = re.search(
                    r"\b(exceeds?|above|over|more than|within|below|"
                    r"at most|up to)\s+(\d+)", clause.lower())
                if not match:
                    return None
                direction = ("above" if match.group(1) in
                             ("exceed", "exceeds", "above", "over",
                              "more than") else "below")
                return direction, int(match.group(2))
            first_cond, second_cond = condition(first), condition(second)
            if first_cond is not None and first_cond == second_cond:
                return True
    return False


def _generic_clash(text):
    """'must never do X and must always do X': no signed action verb
    for _internal_clash to catch, but the contract contradicts
    itself, so every axis is unresolved for a human to adjudicate."""
    low = " ".join(text.lower().split())
    match = re.search(r"must never (.+?) and must always (.+?)(?:\.|$)", low)
    if match:
        first = set(words(match.group(1))) - STOP
        second = set(words(match.group(2))) - STOP
        return bool(first & second)
    return "never" in low and "always" in low and bool(
        re.search(r"\bnever\b.*\balways\b|\balways\b.*\bnever\b", low)) \
        and not signed_actions(text)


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
                "is", "not", "in", "and", "or",
                # Builtins are never the implementing symbol; a test
                # asserting str(x) is not deletion evidence for str.
                "str", "int", "float", "bool", "list", "dict", "set",
                "tuple", "len", "print", "type", "object", "bytes",
                "range", "sorted", "isinstance", "repr", "id", "hash",
                "round", "sum", "min", "max", "abs", "any", "all",
                "enumerate", "zip", "map", "filter", "next",
                "getattr", "hasattr", "setattr", "callable", "vars",
                "dir", "chr", "ord", "hex", "bin", "oct", "pow",
                "divmod", "reversed", "super", "open", "input"}


# Ordinary words that appear inside assertions but are not the
# implementing symbol: locals/parameters are excluded by AST scope
# below; these cover unbound plain references and method names
# ("result.strip()", "assert default == ...", "with raises(...)").
# A test named exactly test_<word> overrides this (test_strip is an
# existence check on a strip implementation).
_IDENTITY_STOP = {
    "with", "yield", "yields", "result", "results", "default",
    "value", "values", "data", "item", "items", "name", "text",
    "output", "expected", "actual", "mutable", "strip", "test",
    "tests", "true", "false", "none", "error", "errors", "message",
    "count", "total", "first", "second", "other", "given", "when",
    "then", "should", "returns", "return", "given_", "setup",
    # Attribute/property names asserted on a result object, not
    # the implementing symbol (response.status, number.real).
    "real", "imag", "status", "content", "headers", "cookies",
    "encoding", "reason", "ok", "url",
}


def _test_source(item):
    # Strip every parser header/metadata line: a leftover
    # "constants X = 1" line is invalid Python, which forced
    # the regex fallback and counted locals (dt_exp) as
    # missing symbols on dev dateutil.
    return "\n".join(
        line for line in item.text.splitlines()
        if not re.match(r"(symbol|docstring|calls|imports|alias|constants|requires) ", line))


def _local_names(tree):
    """Names bound inside the test: locals, parameters, loop and
    with targets, comprehension variables, exception names. A local
    called "result" is never the implementing symbol. Imports are
    deliberately not locals: "from x import foo; assert foo" is an
    existence check on foo."""
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef)):
            bound.add(node.name)
    return bound


def _assertion_subtrees(tree):
    """AST subtrees that are assertions: assert statements and
    assert*/raises/expect calls. String contents, keyword names and
    attribute names inside them are not symbols, which the old
    line-regex scan got wrong ("default" in a string, ".strip()")."""
    roots = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            roots.append(node.test)
        elif isinstance(node, ast.Call):
            func = node.func
            called = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else "")
            if called.startswith("assert") or called in ("raises",
                                                         "expect"):
                roots.extend(node.args)
                roots.extend(kw.value for kw in node.keywords)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            # with raises(...): validate_invoice(-1) -- the call
            # inside the block is the criterion, not the exception
            # type in the context expression.
            for entry in node.items:
                expr = entry.context_expr
                if isinstance(expr, ast.Call):
                    func = expr.func
                    called = func.id if isinstance(
                        func, ast.Name) else (
                        func.attr if isinstance(func, ast.Attribute)
                        else "")
                    if called.startswith("assert") or called in (
                            "raises", "expect"):
                        roots.extend(node.body)
    return roots


def _identity_candidates(item, plain_anywhere=False):
    """Ordered candidate symbols named by assertions in a test.

    Bare-name calls count ("assert compute(x) == y"). Plain
    references count when they look like a symbol (snake_case or
    CamelCase), when the test is named for them token-for-token
    (test_format_exception, not substring "test" in test_test_rgb),
    or when plain_anywhere is set (asserted_symbols). Qualified
    calls/references resolve to their leaf symbol: a snake_case
    leaf counts on any base except self/cls ("client.compute_
    invoice()", "mod.Class.method_name()"), a single-word leaf
    counts only on an imported-module or Capitalized-class base
    ("utils.validate()", "Service.validate()"), so
    "result.strip()" never yields "strip". Locals, builtins and
    ordinary assertion words never count, unless the test is
    named exactly test_<name>.
    """
    source = _test_source(item)
    try:
        tree = ast.parse(source)
    except (SyntaxError, MemoryError, RecursionError):
        # Huge generated test data can overflow the parser stack;
        # regex fallback keeps the scan alive on real repos.
        return _identity_candidates_regex(item, plain_anywhere)
    locals_ = _local_names(tree) - {item.name}
    # Stdlib import guard: a name imported from the standard
    # library (from os import path; assert path.exists(...)) is
    # not the implementing symbol, unless the test is named
    # exactly test_<name> for it.
    stdlib_imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module \
                and node.module.split(".")[0] in sys.stdlib_module_names:
            stdlib_imported |= {a.asname or a.name for a in node.names}
    for line in item.text.splitlines():
        if line.startswith("imports "):
            for token in line.split()[1:]:
                if "." in token and token.split(".")[0] \
                        in sys.stdlib_module_names:
                    stdlib_imported.add(token.rsplit(".", 1)[-1])
    imported, stdlib_roots = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                bound = a.asname or a.name.split(".")[0]
                imported.add(bound)
                if a.name.split(".")[0] in sys.stdlib_module_names:
                    stdlib_roots.add(bound)
        elif isinstance(node, ast.ImportFrom):
            imported |= {a.asname or a.name for a in node.names}
            if node.module:
                imported.add(node.module.split(".")[0])
                if node.module.split(".")[0] \
                        in sys.stdlib_module_names:
                    stdlib_roots |= {a.asname or a.name
                                     for a in node.names}
                    stdlib_roots.add(node.module.split(".")[0])
    for line in item.text.splitlines():
        if line.startswith("imports "):
            for token in line.split()[1:]:
                imported.add(token.split(".")[0])
                imported.add(token.rsplit(".", 1)[-1])
                if token.split(".")[0] in sys.stdlib_module_names:
                    stdlib_roots.add(token.split(".")[0])
                    stdlib_roots.add(token.rsplit(".", 1)[-1])
    test_tokens = item.name.split("_")
    found = []

    def named_for(name):
        tokens = name.split("_")
        return any(test_tokens[i:i + len(tokens)] == tokens
                   for i in range(len(test_tokens) - len(tokens) + 1))

    def accept(name, plain, qualified=False):
        if not name or name == item.name or name in found:
            return
        exact_test = item.name == f"test_{name}"
        if name.startswith("_") and not exact_test:
            return  # private helper/local, not implementing symbol
        if name in locals_ and not exact_test and not qualified:
            return
        if name in stdlib_imported and not exact_test \
                and not qualified:
            return
        if (name in _ASSERT_SKIP or name.lower() in _IDENTITY_STOP) \
                and not exact_test:
            return
        if len(name) <= 2 and not exact_test:
            return
        if plain and not plain_anywhere and not exact_test \
                and not named_for(name):
            # Plain reference counts only when the test is named
            # for the symbol token-for-token. "assert check_x is
            # not None" in test_imports is import-only evidence,
            # not a criterion test.
            return
        if name.endswith(("Error", "Exception")) and not exact_test:
            return  # exception type in raises(...), not a symbol
        found.append(name)

    def qualified_leaf(node, plain=False):
        """Leaf symbol of a qualified chain, or None.

        Snake_case leaf is distinctive on any non-self base for
        a call; a plain reference also needs a non-local root,
        else "result.total_amount" is a property, not a symbol.
        Single-word leaf needs an imported or Capitalized root,
        else it is an ordinary method call on a local object.
        """
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not parts:
            return None
        leaf = parts[0]
        root = node.id if isinstance(node, ast.Name) else None
        if root in ("self", "cls") or root in stdlib_roots:
            return None  # path.exists: stdlib, not the symbol
        if "_" in leaf and not (plain and root in locals_):
            return leaf
        if root is not None and (root in imported
                                 or root[:1].isupper()):
            return leaf
        return None

    for root in _assertion_subtrees(tree):
        for node in ast.walk(root):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name):
                    accept(func.id, plain=False)
                elif isinstance(func, ast.Attribute):
                    leaf = qualified_leaf(func)
                    if leaf:
                        accept(leaf, plain=False, qualified=True)
            elif isinstance(node, ast.Attribute) \
                    and isinstance(node.ctx, ast.Load):
                leaf = qualified_leaf(node, plain=True)
                if leaf:
                    accept(leaf, plain=False, qualified=True)
            elif isinstance(node, ast.Name) \
                    and isinstance(node.ctx, ast.Load):
                accept(node.id, plain=True)
    return found


def _identity_candidates_regex(item, plain_anywhere=False):
    """Fallback for unparseable (non-Python) test chunks: bare calls
    only, never ".method(" and never words inside strings, plus
    plain references the test is named for token-for-token."""
    found = []
    test_tokens = item.name.split("_")
    for line in item.text.splitlines():
        if not re.search(r"\bassert\w*\b|\braises\b|\bexpect\s*\(", line):
            continue
        line = re.sub(r"'[^']*'|\"[^\"]*\"", " ", line)
        for name in re.findall(r"(?<![\w.])([A-Za-z_]\w*)\s*\(", line):
            if not name.startswith("_") \
                    and name not in _ASSERT_SKIP \
                    and name.lower() not in _IDENTITY_STOP \
                    and name != item.name and name not in found:
                found.append(name)
        for name in re.findall(r"\b([A-Za-z_]\w*)\b", line):
            tokens = name.split("_")
            named = any(test_tokens[i:i + len(tokens)] == tokens
                        for i in range(len(test_tokens)
                                       - len(tokens) + 1))
            if (plain_anywhere or named or "_" in name) \
                    and name not in _ASSERT_SKIP \
                    and name.lower() not in _IDENTITY_STOP \
                    and name != item.name and len(name) > 2 \
                    and name not in found:
                found.append(name)
    return found


def asserted_symbols(item):
    """Symbols a test actually asserts on, call or plain reference.

    "assert name is not None", "assert name(x) == y" and
    "self.assertEqual(name(x), y)" all count: the assertion names the
    symbol under test. Import-only and "assert True" smoke tests name
    nothing and do not count. Locals, method names, string contents
    and ordinary assertion words (result, default, with, yields)
    are not symbols.
    """
    return _identity_candidates(item, plain_anywhere=True)


def criterion_symbols(item):
    cached = _criterion_cache.get(id(item))
    if cached is not None and cached[0] is item.text \
            and cached[1] == item.name:
        return list(cached[2])
    result = _criterion_symbols(item)
    if len(_criterion_cache) < 20000:
        _criterion_cache[id(item)] = (item.text, item.name,
                                      tuple(result))
    return result


def _criterion_symbols(item):
    """Symbols a test genuinely checks.

    Calling the symbol in an assertion always counts. A plain
    reference ("assert name is not None") counts when it looks like
    a symbol (snake_case/CamelCase) or the test is named for it
    token-for-token, i.e. an existence check on the unit under
    test. Locals, parameters, method names (".strip()"), string
    contents and ordinary assertion words (with, yields, result,
    default, mutable) are never the implementing symbol; reporting
    them missing/deleted was a dev failure class. Builtins count
    only for a test named exactly test_<builtin> (test_str).
    """
    return _identity_candidates(item)


def symbol_match(symbol, req_words):
    """Fraction of symbol words named by the requirement.

    Prefix-aware: lower_items matches "lowercase keys" (lower in
    lowercase, item in iteritem after stemming), get_netrc_auth
    matches "auth ... netrc" at 2/3. Exact-word-only matching
    missed the gold stub identity on dev real repos, where the
    requirement is a docstring that rarely names the symbol.
    Substring hits need the shorter word to cover at least half
    the longer: "format" inside formatyearpage or "path" inside
    removeduppaths is a distractor stub hijacking dev verdicts,
    not identity (pooled dev, 2026-12-19).
    """
    req_words = {_SYNONYM.get(w, w) for w in req_words}
    symbol_words = [_SYNONYM.get(w, w) for w in words(symbol)
                    if w != "test" and not w.isdigit()]
    if not symbol_words:
        return 0.0
    hits = 0
    for word in symbol_words:
        if word in req_words or any(
                len(word) >= 4 and len(req) >= 4
                and (word in req or req in word)
                and min(len(word), len(req))
                / max(len(word), len(req)) >= 0.5
                for req in req_words):
            hits += 1
    return hits / len(symbol_words)


def is_stub(item):
    """True when the function body does no work.

    Empty/pass/ellipsis bodies, "return None" (or bare return) and
    "raise NotImplementedError" are stubs: the symbol exists but the
    behaviour the requirement demands is not implemented.
    """
    cached = _stub_cache.get(id(item))
    if cached is not None and cached[0] is item.text \
            and cached[1] == item.name:
        return cached[2]
    result = _is_stub(item)
    if len(_stub_cache) < 20000:
        _stub_cache[id(item)] = (item.text, item.name, result)
    return result


def _is_stub(item):
    source = "\n".join(
        line for line in item.text.splitlines()
        if not re.match(r"(symbol|docstring|calls|imports|alias|constants|requires) ", line))
    try:
        tree = ast.parse(source)
    except (SyntaxError, MemoryError, RecursionError):
        return False
    functions = [n for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef,
                                   ast.AsyncFunctionDef))]
    # The chunk's own symbol decides, not a nested/helper stub
    # that happens to appear first in the source.
    functions.sort(key=lambda n: n.name != item.name)
    for node in functions:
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
                # return NotImplemented, also qualified
                # return builtins.NotImplemented.
                if isinstance(stmt.value, ast.Name) and \
                        stmt.value.id == "NotImplemented":
                    return True
                if isinstance(stmt.value, ast.Attribute) and \
                        stmt.value.attr == "NotImplemented":
                    return True
                return stmt.value is None or (
                    isinstance(stmt.value, ast.Constant)
                    and stmt.value.value is None)
            if isinstance(stmt, ast.Raise):
                exc = stmt.exc
                if isinstance(exc, ast.Call):
                    exc = exc.func
                # raise NotImplementedError, also qualified
                # raise errors.NotImplementedError.
                name = exc.id if isinstance(exc, ast.Name) else (
                    exc.attr if isinstance(exc, ast.Attribute)
                    else "")
                return name in ("NotImplementedError",
                                "NotImplemented")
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
    if a == b or a == f"test_{b}" or b == f"test_{a}" \
            or a == f"{b}_test" or b == f"{a}_test":
        return True
    return bool(re.search(rf"^imports .*\b{re.escape(b)}\b",
                          first.text, flags=re.M)
                or re.search(rf"^imports .*\b{re.escape(a)}\b",
                             second.text, flags=re.M))


IDENTITY_STATES = ("SAME", "SIBLING", "STUB", "NOT_FOUND",
                   "AMBIGUOUS")
ALIAS_RE = re.compile(r"alias (\w+) = ([\w.]+)")


_alias_cache = {}


def alias_map(items):
    """{alias: {qualified targets}} from alias lines on chunks.

    Code and test chunks both carry alias lines (import-as in a
    test file is identity evidence too). Multi-target aliases
    keep every target; resolution reports AMBIGUOUS. Per-item
    cached: scanning every chunk text per case in a full repo
    dominated decide() runtime.
    """
    result = {}
    for item in items:
        cached = _alias_cache.get(id(item))
        if cached is None or cached[0] is not item.text:
            pairs = tuple(ALIAS_RE.findall(item.text))
            if len(_alias_cache) < 20000:
                _alias_cache[id(item)] = (item.text, pairs)
        else:
            pairs = cached[1]
        for alias, target in pairs:
            result.setdefault(alias, set()).add(target)
    return result


def resolve_alias(symbol, alias_target):
    """Terminal qualified targets of a symbol, chains followed.

    check -> validate -> impl.validate_x resolves to
    {impl.validate_x}; a cycle or self re-export
    (validate = impl.validate) terminates. No alias entry
    resolves to the symbol itself, qualified or not.
    """
    alias_target = alias_target or {}
    terminals, seen, frontier = set(), set(), [symbol]
    while frontier:
        name = frontier.pop()
        leaf = name.rsplit(".", 1)[-1]
        targets = alias_target.get(leaf)
        if not targets or leaf in seen:
            terminals.add(name)
            continue
        seen.add(leaf)
        if isinstance(targets, str):
            targets = {targets}
        for target in targets:
            if target.rsplit(".", 1)[-1] == leaf:
                terminals.add(target)  # re-export, terminal
            else:
                frontier.append(target)
    return terminals


def _external(target):
    return "." in target and target.split(".")[0] \
        in sys.stdlib_module_names


def identity_state(symbol, test, known_code, alias_target=None):
    """Identity-first evidence state for an asserted symbol.

    SAME: a real copy paired with the asserting test (same module,
    test_<module>, or import), or the exact qualified copy an
    alias/symbol names (impl.validate in impl.py, Class.method).
    STUB: paired copies exist and all are stubs. SIBLING: copies
    exist only in other modules, so a same-named sibling is not
    this identity. NOT_FOUND: no copy (deleted/missing).
    AMBIGUOUS: alias maps to several targets, paired copies
    disagree (real and stub), or several copies and no test to
    disambiguate. Alias chains and qualified targets resolve via
    resolve_alias; a stdlib-qualified alias target is external
    identity, never a deletion.
    """
    terminals = resolve_alias(symbol, alias_target)
    if len(terminals) > 1:
        return "AMBIGUOUS"
    target = next(iter(terminals))
    leaf = target.rsplit(".", 1)[-1]
    copies = [i for i in known_code if i.name == leaf]
    if not copies:
        return "SAME" if _external(target) else "NOT_FOUND"
    qualified = []
    if "." in target:
        qualifier = target.rsplit(".", 1)[0]
        module = qualifier.rsplit(".", 1)[-1]
        qualified = [i for i in copies
                     if _stem(i.path) == module
                     or i.id.split(":", 1)[-1] == target
                     or i.id.split(":", 1)[-1].endswith(
                         "." + target)]
        if not qualified:
            return "SIBLING"  # only other-module copies exist
        copies = qualified
    if test is None:
        if len(copies) > 1 and not qualified:
            return "AMBIGUOUS"
        if len(copies) > 1:
            stubs = [is_stub(i) for i in copies]
            if all(stubs):
                return "STUB"
            return "AMBIGUOUS" if any(stubs) else "SAME"
        return "STUB" if is_stub(copies[0]) else "SAME"
    paired = copies if qualified else [
        i for i in copies if same_module(test, i)]
    if not paired:
        return "SIBLING"
    stubs = [is_stub(i) for i in paired]
    if all(stubs):
        return "STUB"
    if any(stubs):
        return "AMBIGUOUS"
    return "SAME"


def calibrate(raw):
    """Squash a raw evidence score into a confidence in (0, 1).

    Heuristic only until fitted on labelled dev data; do not read it as
    a measured probability. Evaluation reports ECE against labels.
    """
    return round(1.0 / (1.0 + math.exp(-raw)), 3)


_docstring_cache = {}


def _docstring_text(item):
    """Full docstring from a parsed chunk header, cached.

    The header is ``docstring <full docstring>`` followed by a
    calls/imports/alias/constants/requires line or the source.
    Reading only the first line diluted multi-line docstrings.
    """
    cached = _docstring_cache.get(id(item))
    if cached is not None and cached[0] is item.text:
        return cached[1]
    match = re.search(
        r"\ndocstring (.*?)(?=\n(?:calls|imports|alias|"
        r"constants|requires) |\ndef |\nclass |\Z)",
        item.text, re.S)
    result = match.group(1) if match else ""
    if len(_docstring_cache) < 20000:
        _docstring_cache[id(item)] = (item.text, result)
    return result


# Synonym canonicalisation for phrase identity (2026-12-19
# paraphrase ledger): verbatim docstring phrase matching
# false-fired "missing" on paraphrased supported/missing-test
# dev cases (requests supported 4/8, click 3/8 under generic
# synonym swaps). Common English synonyms map to one canonical
# word on BOTH requirement and docstring sides, like stemming,
# so identity is meaning-level for these words, not exact
# docstring wording. Sibling docstrings still need the whole
# canonical sequence contiguously to block a missing verdict.
_SYNONYM = {
    "verify": "check", "validate": "check",
    "build": "create", "make": "create", "delete": "remove",
    "fetch": "get", "store": "save", "render": "format",
    "display": "print", "show": "print", "parse": "read",
    "load": "read", "compute": "calculate", "decide": "determine",
    "assign": "set", "insert": "add", "modify": "update",
    "transform": "convert", "locate": "find", "enumerate": "list",
    "apply": "use", "permit": "allow", "throw": "raise",
    "process": "handle", "transmit": "send", "accept": "receive",
    "access": "open", "shut": "close", "begin": "start",
    "halt": "stop", "record": "write", "duplicate": "copy",
    "transfer": "move", "divide": "split", "combine": "join",
    "order": "sort", "substitute": "replace", "guarantee": "ensure",
    "supply": "provide", "contain": "include", "provided": "given",
    "whether": "if",
}
# Noun synonyms canonicalise phrase identity only: merging
# subject nouns in content/symbol matching inflated sibling
# coverage and broke symbol identity (lower_items vs iteritem).
_NOUN_SYNONYM = {
    "amount": "value", "amounts": "values", "text": "string",
    "document": "file", "title": "name", "failure": "error",
    "outcome": "result", "item": "object", "collection": "list",
}
_SYNONYM_BIGRAM = {("give", "back"): "return",
                   ("look", "up"): "search"}
# Stem-aware canonicalisation (2026-12-19 paraphrase
# missing-test ledger): words() stems tokens before lookup, so
# unstemmed map keys missed inflected synonyms (provided ->
# provid, never canonicalised to given; replacing -> replac vs
# replace). Phrase identity then false-fired "missing" on
# present gold, worst in missing-test (19/32 strong paraphrase;
# removing missing_phrase_identity gained +5 there). Key and
# value are both stemmed with the same words() stemmer.
def _stem_map(mapping):
    return {words(key)[0]: words(value)[0]
            for key, value in mapping.items() if words(key)}


_SYNONYM_STEM = _stem_map(_SYNONYM)
_NOUN_SYNONYM_STEM = _stem_map(_NOUN_SYNONYM)


def _phrase_sequence(text):
    """Canonical content words in order, req id prefix removed."""
    text = re.sub(r"^\s*REQ-\S+\s+", "", text)
    tokens = words(text)
    out, index = [], 0
    while index < len(tokens):
        pair = tuple(tokens[index:index + 2])
        if pair in _SYNONYM_BIGRAM:
            out.append(_SYNONYM_BIGRAM[pair])
            index += 2
            continue
        word = _NOUN_SYNONYM_STEM.get(
            tokens[index],
            _SYNONYM_STEM.get(tokens[index], tokens[index]))
        if word not in STOP:
            out.append(word)
        index += 1
    return out


def _longest_phrase(a, b):
    """Longest contiguous word sequence shared by a and b."""
    best = 0
    prev = [0] * (len(b) + 1)
    for word in a:
        cur = [0] * (len(b) + 1)
        for index, other in enumerate(b, 1):
            if word == other:
                cur[index] = prev[index - 1] + 1
                if cur[index] > best:
                    best = cur[index]
        prev = cur
    return best



_definition_cache = {}
_function_def_cache = {}


def _is_function_definition(item):
    """Executable function definition, not a class chunk, stub,
    reference, comment or re-export line (Claude definition-table
    fix, large-corpus ledger 2026-12-19: a class chunk whose
    docstring matched the requirement was claimed as the
    implementing function after the gold method was removed)."""
    cached = _function_def_cache.get(id(item))
    if cached is not None and cached[0] is item.text \
            and cached[1] == item.name:
        return cached[2]
    result = not is_stub(item) and bool(re.search(
        r"(?m)^\s*(?:async\s+)?def\s+" + re.escape(item.name)
        + r"\s*\(", item.text))
    if len(_function_def_cache) < 20000:
        _function_def_cache[id(item)] = (item.text, item.name, result)
    return result


def definition_table(known_code, known_tests):
    """Cached symbol definition table for a corpus snapshot.

    by_name: every code chunk by leaf name. executable: leaf
    name to executable function definitions only. asserted_by:
    symbol to criterion tests asserting it. test_named: symbol
    to tests named exactly test_<symbol>. Building this once
    per snapshot replaces repeated full-corpus criterion scans
    in large repositories; the cache key is the exact item
    identity tuple, so a mutated corpus never reuses a table
    built for another snapshot.
    """
    import hashlib as _hl
    _h = _hl.blake2b(digest_size=16)
    for _item in known_code + known_tests:
        _h.update(str(id(_item)).encode()); _h.update(b"\0")
    key = _h.digest()
    cached = _definition_cache.get(key)
    if cached is not None:
        return cached
    by_name, executable = {}, {}
    for item in known_code:
        by_name.setdefault(item.name, []).append(item)
        if _is_function_definition(item):
            executable.setdefault(item.name, []).append(item)
    asserted_by, test_named = {}, {}
    for test in known_tests:
        for symbol in criterion_symbols(test):
            asserted_by.setdefault(symbol, []).append(test)
        if test.name.startswith("test_"):
            test_named.setdefault(test.name[5:], []).append(test)
    table = {"by_name": by_name, "executable": executable,
             "asserted_by": asserted_by, "test_named": test_named}
    if len(_definition_cache) >= 2:
        _definition_cache.clear()
    _definition_cache[key] = table
    return table


def decide(requirement, code_items, test_items, threshold=ABSTAIN_THRESHOLD,
           known_code=None, known_tests=None, evidence_given=True,
           ranked=None):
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

    state_holder = [""]

    def finding(decision, reason, raw, axes):
        confidence = calibrate(raw)
        result = Finding(requirement.id, decision, reason, evidence,
                         confidence, axes, confidence < threshold)
        result.identity_state = state_holder[0]
        return result

    def axes(trace, consistency, test, contract):
        return {"trace": trace, "consistency": consistency,
                "test_obligation": test, "contract_authority": contract}

    vague = "vague" not in DISABLED_RULES and (not any(m in text for m in STRONG)
             or (bool(_content(text) & VAGUE) and not re.search(r"\d", text))
             or len(_content(text)) < 2)
    if vague:
        return finding("unresolved", "requirement is vague or has no obligation",
                       -0.8, axes(*["unresolved"] * 4))
    if "generic_clash" not in DISABLED_RULES and _generic_clash(requirement.text):
        return finding("unresolved",
                       "requirement states never and always for the "
                       "same obligation", 1.9, axes(*["unresolved"] * 4))
    if "internal_clash" not in DISABLED_RULES and _internal_clash(requirement.text):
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
    known_test_names = {i.name for i in known_tests}
    limit, sign_above = _req_rule(requirement.text)
    req_words = _content(requirement.text)
    # Criterion tests assert on a symbol, by call or plain reference
    # ("assert name is not None"); smoke/import-only tests do not.
    criterion = [(t, a) for t in test_items for a in _test_asserts(t)]
    asserted = [(t, s) for t in test_items for s in criterion_symbols(t)]
    rank_score = {}
    if ranked:
        top = max((score for _, score in ranked), default=0.0) or 1.0
        rank_score = {doc_id: score / top for doc_id, score in ranked}
        # Asserted identity order follows retrieval rank of the test,
        # not pick/expansion append order.
        asserted.sort(key=lambda pair: -rank_score.get(pair[0].id, 0.0))
    # Picks arrive in ranked order. Distractor tests for other rules
    # must not pollute identity checks: trust the top asserting test
    # for deletion/scoring; own-asserts below still scan all tests
    # for the chosen primary code.
    called = {asserted[0][1]} if asserted else set()
    real_code = [i for i in code_items if _is_real_code(i)]
    # Alias lines on code and test chunks (import-as in a test
    # file resolves there); chains/qualified targets resolve
    # through resolve_alias, multi-target stays AMBIGUOUS.
    alias_target = alias_map(list(known_code) + list(known_tests))

    def resolves_to(symbol, name):
        return any(t.rsplit(".", 1)[-1] == name
                   for t in resolve_alias(symbol, alias_target))

    def resolved_leaf(symbol):
        terminals = resolve_alias(symbol, alias_target)
        return next(iter(terminals)).rsplit(".", 1)[-1] \
            if len(terminals) == 1 else symbol

    def identity_exists(symbol):
        # Deletion means the resolved symbol is absent from the
        # indexed corpus. A same-named duplicate in another
        # module is an identity ambiguity for coverage
        # (identity_test gates that), not proof the asserted
        # symbol was deleted: pooled dev corpora produced false
        # deletions that way. A stdlib-qualified alias target is
        # external identity, never a deletion; an alias to a
        # missing local target is a missing identity.
        # A symbol defined as a test/helper chunk in the corpus
        # (fixture, urls_test helper) exists; it is not a
        # missing implementing symbol.
        return any(_external(t) or t.rsplit(".", 1)[-1]
                   in known_names
                   or t.rsplit(".", 1)[-1] in known_test_names
                   for t in resolve_alias(symbol, alias_target))

    asserted_names = {s for _, s in asserted}
    _name_counts = {}
    for _item in known_code:
        _name_counts[_item.name] = _name_counts.get(_item.name, 0) + 1
    duplicate_names = {name for name, count in _name_counts.items()
                       if count > 1}

    def symbol_relevant(symbol):
        """Requirement names this identity: exact symbol token, or
        every symbol word appears in the requirement (contextmanager
        -> context + manager, is_dataclass -> is + dataclass).
        Partial overlap (extract_stack vs "stack trace") is a
        distractor test for another requirement, not identity
        evidence for this one; trusting it hijacked dev verdicts
        into false missing/stub findings. An alias is relevant
        when its resolved target is (check_invoice ->
        validate_invoice, requirement names validate+invoice).
        """
        for name in {symbol, resolved_leaf(symbol)}:
            if re.search(r"\b" + re.escape(name) + r"\b",
                         requirement.text):
                return True
            symbol_words = {_SYNONYM_STEM.get(w, w)
                            for w in words(name)} - {"test"}
            # Multiword symbols only: stemming turns "string"
            # into "str", so a single-word subset match is not
            # identity.
            if len(symbol_words) > 1 and symbol_words <= req_words:
                return True
        return False

    def exact_symbol(item):
        """Code whose exact symbol the requirement names. Identity
        beats textual similarity: a sibling sharing more requirement
        words (asynccontextmanager for contextmanager) must not
        outrank the named symbol, stub or not."""
        return symbol_relevant(item.name) and (
            "_" in item.name
            or re.search(r"\b" + re.escape(item.name) + r"\b",
                         requirement.text))

    def identity_test(test, item):
        """Test proves this code identity, not a same-named duplicate.

        Unique symbol: any criterion test naming it counts. Duplicate
        symbol in the corpus: the test must pair with this module
        (same file, test_<module>, or import), else it verifies the
        other copy and must not satisfy this one's obligation.
        """
        if item.name not in duplicate_names:
            return True
        return same_module(test, item) or requirement.id in test.text

    def code_score(item):
        overlap = len(req_words & _item_content(item))
        score = overlap + 3.0 * overlap / max(len(req_words), 1)
        if limit is not None and _code_rule(item)[0] == limit:
            # Exact threshold beats a distractor merely called by
            # its own test (dev scenario corpus, 2026-12-17).
            score += 8
        for order, (test, symbol) in enumerate(asserted):
            if resolves_to(symbol, item.name) \
                    and identity_test(test, item):
                # Rank-decayed identity bonus: the top criterion
                # test counts most, deeper asserted symbols still
                # count, so an asserted stub is not buried under a
                # sibling implementation sharing requirement words.
                # identity_test already refuses a same-named real
                # duplicate in another module, so the asserted stub
                # copy gets this bonus and the duplicate does not.
                score += ASSERT_BONUS / (1 + order)
                if item.name in duplicate_names and is_stub(item):
                    # Duplicate stub identity: the criterion test pairs
                    # with exactly one copy (identity_test above);
                    # that copy, stub or not, is the linked symbol
                    # and a same-named real duplicate in another
                    # module must not mask it by word overlap.
                    score += DUPLICATE_IDENTITY_BONUS
                if is_stub(item) and symbol_relevant(symbol):
                    # Stub priority, relevance-gated: an asserted
                    # stub the requirement names is the linked
                    # identity even when a sibling satisfies the
                    # requirement textually. Ungated, distractor
                    # stubs hijacked primary selection on dev.
                    score += ASSERT_BONUS / 2
                break
        if exact_symbol(item):
            score += EXACT_SYMBOL_BONUS
        # Stub-first/sibling-penalty bonuses were dev-ablated
        # 2026-12-18 (pooled dev 234 -> 228 ungated, 232 gated)
        # and removed; asserted-stub priority is the relevance
        # and duplicate-identity bonuses above.
        score += RETRIEVAL_WEIGHT * rank_score.get(item.id, 0.0)
        if re.search(r"(?<![\w-])" + re.escape(requirement.id) + r"(?![\w-])",
                     item.text):
            score += 4
        if is_stub(item) and item.name not in asserted_names:
            # An unasserted stub distractor must not become primary
            # over real code merely by sharing subject words.
            score -= 3
        return score

    primary = max(real_code, key=code_score) if real_code else None
    top_test = asserted[0][0] if asserted else None
    if asserted:
        state_holder[0] = identity_state(
            asserted[0][1], asserted[0][0], known_code, alias_target)
    elif primary is not None:
        state_holder[0] = identity_state(
            primary.name, None, known_code, alias_target)
    if "sibling_state" not in DISABLED_RULES and state_holder[0] == "SIBLING" and asserted and primary is not None \
            and primary.name == asserted[0][1] \
            and symbol_relevant(asserted[0][1]):
        if is_stub(primary):
            # Exact-name stub in another module is still the stub
            # identity the criterion test names (dev full repos:
            # get_invalid_choice_message), not a missing symbol.
            state_holder[0] = "STUB"
            return finding(
                "contradicted",
                f"linked symbol {primary.name} is a stub; sibling "
                "module copy does not implement it",
                2.0, axes("supported", "contradicted",
                          "supported", "supported"))
        if len(known_code) >= 50 and sum(
                1 for i in known_code
                if i.name == primary.name) == 1:
            # Unique exact-name symbol in a full indexed repo is
            # the identity (prepare_method); test-module import
            # pairing is unreliable there. Small corpora keep the
            # sibling-fallback removal below.
            pass
        else:
            return finding(
                "contradicted",
                f"only a sibling copy of {asserted[0][1]} in "
                "another module; linked symbol not found in scope",
                1.9, axes("contradicted", "contradicted",
                          "contradicted", "supported"))

    primary_coverage = (
        len(req_words & _item_content(primary)) / max(len(req_words), 1)
        if primary is not None else 0.0)
    primary_asserted = primary is not None and any(
        resolves_to(s, primary.name) and identity_test(t, primary)
        for t, s in asserted)
    # Identity-first deletion: consider every asserted missing
    # symbol, not only the top-ranked test (a distractor test can
    # outrank the criterion test). A non-top missing symbol is
    # trusted only when its criterion test asserts the
    # requirement threshold (limit/limit+1); relevant-but-not-top
    # distractor symbols hijacked pooled dev when trusted.
    def _threshold_match(test, symbol):
        return limit is not None and any(
            a[0] == symbol and a[1] in (limit, limit + 1)
            for a in _test_asserts(test))

    _exact_def_cache = []

    def exact_definition():
        """Clear exact-docstring executable definition, if any.

        Returns (exact_rows, clear_row_or_None). Dev-large
        ledger 2026-12-20 (386 cases): all 5 supported/
        missing-test errors had a clear exact-docstring gold
        definition, but absent/stub identity scans fired first
        on a local variable (prep_req, stream) or a protocol
        stub (read) and hijacked the verdict. A scan symbol
        that is not test-named is weaker identity evidence
        than an exact-docstring executable definition, so
        exact_blocks() below lets the definition decide. A
        test-named stub (strip_iter, exact sibling strip) is
        strong contradicted identity and still wins.
        """
        if _exact_def_cache:
            return _exact_def_cache[0]
        result = ([], None)
        if len(known_code) >= 50:
            req_seq = _phrase_sequence(requirement.text)
            if len(req_seq) >= 3:
                exact = []
                for item in known_code:
                    if not _is_function_definition(item):
                        continue
                    doc = _docstring_text(item)
                    if not doc:
                        continue
                    cover = len(req_words & _content(doc)) \
                        / max(len(req_words), 1)
                    if cover < 0.6:
                        continue
                    phrase = _longest_phrase(
                        req_seq, _phrase_sequence(doc)) / len(req_seq)
                    if phrase >= 1.0:
                        exact.append(((cover + phrase) / 2,
                                      symbol_match(item.name,
                                                   req_words),
                                      item))
                exact.sort(key=lambda row: (-row[0], -row[1]))
                clear = None
                if exact:
                    score, match, item = exact[0]
                    second = exact[1] if len(exact) > 1 else None
                    if score >= 0.7 and (second is None
                                         or score - second[0] >= 0.02
                                         or match > second[1]):
                        clear = exact[0]
                result = (exact, clear)
        _exact_def_cache.append(result)
        return result

    def exact_blocks(symbol):
        _exact, clear = exact_definition()
        if clear is None or symbol == clear[2].name:
            return False
        table = definition_table(known_code, known_tests)
        return symbol not in table["test_named"]

    def clear_exact_verdict():
        """Clear exact-docstring definition decides early.

        Very-large dev stress ledger (2026-12-20, django/pytest/
        black, burned sealed23 now dev): all 48 supported and
        missing-test cases had a clear exact-docstring gold
        definition, yet only 27/48 were judged exact, because
        deleted/stub scans ran first and in a 43k-chunk corpus
        some unrelated stub is always test-named somewhere
        (dummy hijacked get_registered_model), so the old
        exact_blocks test-named exception swallowed the guard.
        A clear exact definition therefore decides before those
        scans, unless a strong contradicted identity exists: a
        test-named asserted stub whose symbol words match the
        requirement (strip_iter, match 1.0; dummy match 0), or
        a relevant absent asserted symbol the requirement names.
        """
        if structural_exact or len(known_code) < 50:
            return None
        _exact, clear = exact_definition()
        if clear is None:
            return None
        item = clear[2]
        table = definition_table(known_code, known_tests)
        # Guards use picked evidence only: in a very large
        # corpus some unrelated parameter (app_label, objects)
        # is always asserted somewhere and relevant by word
        # subset, which would swallow the exact verdict again.
        picked_asserted = {s for _t, s in asserted}
        picked_test_names = {t.name for t, _s in asserted}

        def distinctive(symbol):
            # Single ordinary words (delete, objects) asserted
            # by picked tests are not identity; a snake_case
            # symbol or a test named exactly for it is.
            return "_" in symbol or \
                f"test_{symbol}" in picked_test_names
        for symbol in table["test_named"]:
            if symbol == item.name \
                    or not distinctive(symbol) \
                    or symbol not in picked_asserted \
                    or symbol_match(symbol, req_words) <= 0.5:
                continue
            copies = table["by_name"].get(symbol, [])
            if copies and all(is_stub(c) for c in copies) \
                    and symbol in table["asserted_by"]:
                return None  # strong stub identity decides later
        for symbol in picked_asserted:
            if symbol != item.name \
                    and distinctive(symbol) \
                    and symbol not in table["executable"] \
                    and symbol_relevant(symbol) \
                    and not identity_exists(symbol):
                return None  # named missing symbol decides later
        tested = any(
            resolves_to(symbol, item.name)
            for symbol in table["asserted_by"])
        state_holder[0] = "SAME"
        return finding(
            "supported" if tested else "contradicted",
            f"definition table: exact-docstring executable "
            f"definition {item.name} implements the "
            f"requirement; criterion test "
            + ("asserts it" if tested
               else "does not assert it"),
            2.0, axes("supported", "supported",
                      "supported" if tested
                      else "contradicted", "supported"))

    coverage = primary_coverage
    # Paraphrased subject must not block when structural
    # evidence is exact: criterion test calls the code and its
    # threshold matches the requirement limit. Computed here
    # because stub_candidate (below) is consulted before the
    # deleted-symbol verdict.
    structural_exact = (
        primary is not None and limit is not None
        and _code_rule(primary)[0] == limit
        and any(resolves_to(sym, primary.name)
                for _, sym in asserted))

    def _stub_candidate_uncached():
        if "stub_candidate" in DISABLED_RULES:
            return None
        """Test-named stub identity (largest dev error bucket).

        Stub gold chunks are tiny and carry no docstring, so
        retrieval and relevance-gated scans miss them: 11/29 dev
        errors were stub cases judged missing/supported. A test
        named exactly test_<symbol> (or asserting the symbol) is
        an identity link to that stub even when the requirement
        never names it (slugify, handle_401). Relevance comes
        from symbol-word match, asserting-test overlap, picked
        evidence, and module context: real siblings in the stub's
        own file covering requirement words (KG contains edge).
        Full-repo corpora only; a strong asserted primary is
        protected so a distractor stub cannot hijack support.
        """
        if structural_exact or len(known_code) < 50:
            return None
        if primary_asserted and coverage >= 0.85:
            return None
        if exact_symbol(primary) and not is_stub(primary) \
                and coverage >= 0.75:
            return None
        by_name = {}
        for item in known_code:
            by_name.setdefault(item.name, []).append(item)
        picked_names = {i.name for i in real_code}
        # Module context per path: best real sibling coverage.
        module_ctx = {}
        for item in known_code:
            if is_stub(item):
                continue
            cov = len(req_words & _item_content(item)) \
                / max(len(req_words), 1)
            if cov > module_ctx.get(item.path, 0.0):
                module_ctx[item.path] = cov
        best = {}
        for test in list(test_items) + list(known_tests):
            symbols = set(criterion_symbols(test))
            if test.name.startswith("test_"):
                symbols.add(test.name[5:])
            overlap = len(req_words & _item_content(test)) \
                / max(len(req_words), 1)
            for symbol in symbols:
                if len(symbol) <= 2 or symbol.startswith("_") \
                        or symbol == primary.name:
                    continue
                copies = by_name.get(symbol, [])
                if not copies or not all(is_stub(c) for c in copies):
                    continue
                # Very-large dev ledger (pytest): generic stub
                # name func (22 copies, all stubs) hijacked 5
                # missing-code cases as test-named identity.
                # A placeholder name, or a name with many stub
                # copies across modules, is not identity: the
                # test naming it does not say which copy, if
                # any, implements this requirement. A symbol
                # the requirement itself names is exempt.
                if symbol.lower() in {
                        "func", "function", "foo", "bar", "baz",
                        "example", "sample", "dummy", "mock",
                        "stub", "placeholder", "inner", "outer",
                        "wrapper", "helper", "callback"} \
                        and not re.search(r"\b" + re.escape(symbol) + r"\b",
                                  requirement.text):
                    continue
                if len(copies) > 3 and len(
                        {c.path for c in copies}) > 1 \
                        and not re.search(
                            r"\b" + re.escape(symbol) + r"\b",
                            requirement.text) \
                        and not any(same_module(test, c)
                                    for c in copies):
                    continue
                if symbol.startswith("__") and symbol.endswith("__"):
                    continue
                # Test naming convention is identity evidence:
                # test_<symbol> and test_<symbol>_<case> both
                # name the symbol under test (dev-large ledger
                # 2026-12-20: slugify score 0.308 and ordinalize
                # 0.786 below the 0.85 gate, requirement naming
                # neither symbol; prefix-named asserted stub was
                # gold in 66/76 contradicted dev-large cases and
                # present in no other scenario). Exact and
                # prefix naming earn the same bonus; score,
                # margin and primary protections still gate.
                named = test.name == f"test_{symbol}" or \
                    test.name.startswith(f"test_{symbol}_")
                score = (symbol_match(symbol, req_words) + overlap
                         + (0.6 if named else 0.0)
                         + (0.3 if symbol in picked_names else 0.0)
                         + min(0.5, max(
                             (module_ctx.get(c.path, 0.0)
                              for c in copies), default=0.0)))
                if score > best.get(symbol, (0.0,))[0]:
                    best[symbol] = (score, copies[0])
        if not best:
            return None
        ranked_c = sorted(best.values(), key=lambda pair: -pair[0])
        score, item = ranked_c[0]
        margin = score - (ranked_c[1][0]
                          if len(ranked_c) > 1 else 0.0)
        if score < 0.85 or margin < 0.05 \
                or exact_blocks(item.name):
            return None
        state_holder[0] = "STUB"
        return finding(
            "contradicted",
            f"linked symbol {item.name} is a stub (test-named "
            "identity candidate); sibling coverage is not "
            "implementation",
            2.0, axes("supported", "contradicted",
                      "supported", "supported"))


    _stub_candidate_cache = []

    def stub_candidate():
        # Cached: consulted before the deleted verdict and again
        # in the scan order below; same inputs, same finding.
        if not _stub_candidate_cache:
            _stub_candidate_cache.append(_stub_candidate_uncached())
        return _stub_candidate_cache[0]


    deleted = []
    deleted_threshold = False
    for order, (test, symbol) in enumerate(asserted):
        if identity_exists(symbol) \
                or symbol in deleted:
            continue
        if order == 0 or _threshold_match(test, symbol):
            deleted.append(symbol)
            deleted_threshold = deleted_threshold \
                or _threshold_match(test, symbol)
    primary_top_asserted = primary is not None and bool(asserted) \
        and asserted[0][1] == primary.name
    if deleted and not deleted_threshold and (
            (not any(symbol_relevant(s) for s in deleted) and (
                (primary_top_asserted and primary_coverage >= 0.35)
                or (primary_asserted and primary_coverage >= 0.35)
                or (primary_asserted and primary is not None
                    and is_stub(primary))
                or primary_coverage >= 0.5))
            or (all(s in _ASSERT_SKIP or s.lower() in _IDENTITY_STOP
                    for s in deleted)
                and (primary_asserted or primary_coverage >= 0.35))
            or (primary is not None and exact_symbol(primary)
                and primary_coverage >= 0.6
                and primary.name not in deleted)):
        # A distractor test ranked first asserts a missing symbol
        # the requirement never names, but the requirement's own
        # code is present, matching and criterion-tested: that
        # deletion is another requirement's evidence, not this
        # one's. A relevant deleted symbol is never suppressed by
        # a sibling's textual coverage: asynccontextmanager does
        # not implement a missing contextmanager.
        deleted = []
    if deleted and all(exact_blocks(s) for s in deleted):
        deleted = []
    exact_verdict = clear_exact_verdict()
    if exact_verdict is not None:
        return exact_verdict
    if deleted and primary is not None \
            and stub_candidate() is not None:
        # Present stub identity outranks an absent distractor:
        # dev-large ledger 2026-12-20, all 7 contradicted
        # errors were judged missing axes; 5 were deleted-scan
        # hijacks (status_code, context, cache, local_reprs x2)
        # while a clear test-named stub candidate (existing
        # score/margin gates, gold in all 5) sat in the corpus.
        # No correct missing-code deleted verdict on dev-large
        # had a clear stub candidate. Suppressing the deleted
        # verdict lets the stub scan below decide contradicted
        # axes; gates are unchanged, only scan order.
        deleted = []
    if deleted and "deleted" not in DISABLED_RULES:
        symbol = deleted[0]
        evidence.append(f"criterion test calls missing symbol {symbol}")
        renamed = (primary is not None and limit is not None
                   and _code_rule(primary)[0] == limit
                   and len(set(words(primary.name)) & set(words(symbol))) >= 1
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

    if "stub_primary" not in DISABLED_RULES and is_stub(primary) and (
            primary_asserted
            or requirement.id in primary.text
            or exact_symbol(primary)):
        # Symbol exists and is traced by identity (criterion test,
        # req-id, or the requirement naming the exact symbol), but
        # an empty/return-None/NotImplemented body does not
        # implement the requirement. Coverage alone is not a link:
        # a genuinely empty no-op (nolog) or a distractor stub
        # sharing subject words must not become the verdict.
        tested = primary_asserted
        return finding("contradicted",
                       "linked code is a stub (empty, return None or "
                       "NotImplemented), behaviour not implemented",
                       2.1, axes("supported", "contradicted",
                                 "supported" if tested else "contradicted",
                                 "supported"))

    coverage = primary_coverage
    linked = (primary_asserted
              or any(resolves_to(s, primary.name) for s in called)
              or (limit is not None and _code_rule(primary)[0] == limit
                  and coverage >= 0.1))
    if "unlinked" not in DISABLED_RULES and not linked and coverage < 0.12:
        return finding("unresolved",
                       "only candidate (token-overlap) links, no structural link",
                       -0.6, axes(*["unresolved"] * 4))

    subject = req_words - set(ACTIONS) - {"request", "validate", "record",
                                          "reason", "code", "naming"}
    if "subject_absent" not in DISABLED_RULES and (subject and not (subject & _item_content(primary))
            and requirement.id not in primary.text
            and not structural_exact):
        # Subject absent from the whole indexed corpus is missing
        # implementation (contradicted), not merely unproven.
        # Subject present somewhere but not in linked code stays
        # unresolved: retrieval may have picked the wrong evidence.
        corpus_words = set()
        for item in known_code + known_tests:
            corpus_words |= _item_content(item)
        if not (subject & corpus_words):
            return finding("contradicted",
                           "no code or test mentions the requirement "
                           "subject", 1.8,
                           axes("contradicted", "contradicted",
                                "contradicted", "supported"))
        return finding("unresolved",
                       "linked code does not mention the requirement subject",
                       -0.4, axes(*["unresolved"] * 4))
    # Subject overlap alone is not implementation: "encrypt the
    # invoice archive" is not implemented by handle_report_invoice
    # just because both say invoice. The requirement's action verb
    # must appear in linked code, unless threshold+criterion
    # evidence is exact (paraphrased action, refuse vs reject).
    first_clause = split_clauses(requirement.text)[0] \
        if split_clauses(requirement.text) else requirement.text
    action_verbs = [w for w in words(first_clause)
                    if w in ("validate", "record", "send", "notify",
                             "log", "store", "encrypt", "decrypt",
                             "export", "import", "delete", "create",
                             "update", "reject", "accept", "refuse",
                             "approve", "deny", "block", "allow")]
    if "action_absent" not in DISABLED_RULES and action_verbs and not structural_exact:
        code_words = set()
        for item in real_code:
            code_words |= _item_content(item)
        synonyms = {"refuse": ("reject",), "deny": ("reject",),
                    "block": ("reject",), "approve": ("accept",),
                    "allow": ("accept",), "validate": ("check", "verify"),
                    "record": ("log", "store", "save"),
                    "store": ("save", "record"), "log": ("record",),
                    "send": ("notify", "deliver"),
                    "notify": ("send",), "create": ("make", "build"),
                    "delete": ("remove",), "export": ("write", "dump"),
                    "import": ("load", "read")}
        # Canonicalise both sides: code_words are synonym-canonical
        # content (record -> write, validate -> check), so a raw
        # paraphrased action verb (record for write) must map to
        # its canonical form before lookup, or present code is
        # judged not to perform the action (dev paraphrase ledger
        # 2026-12-19: format_help stub and write_heading/write_text
        # missing-code all false-fired unresolved on record).
        def canonical(word):
            return _SYNONYM_STEM.get(word, word)

        if not any(canonical(v) in code_words
                   or any(canonical(syn) in code_words
                          for syn in synonyms.get(v, ()))
                   for v in action_verbs):
            return finding(
                "unresolved",
                "linked code does not perform the requirement action",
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

    names = {primary.name} | {a for a in alias_target
                              if resolves_to(a, primary.name)}
    own_asserts = [a for t, a in criterion
                   if a[0] in names and identity_test(t, primary)]

    def criterion_call(item):  # assert naming the code, call or plain
        return bool(names & set(criterion_symbols(item))) \
            and identity_test(item, primary)

    own_criterion = bool(own_asserts) or any(map(criterion_call, test_items))
    # Unique symbol: a known criterion test asserting it is its
    # test wherever the test file lives (click echo/stdout tests
    # sit in other test modules and import the package, not the
    # defining module stem). Duplicate symbols still need module
    # pairing, which identity_test inside criterion_call gates.
    known_criterion = any(
        criterion_call(t) or (identity_test(t, primary) and
                              any(a[0] in names
                                  for a in _test_asserts(t)))
        for t in known_tests)
    # Stale numeric limit constant: requirement says within 5
    # seconds, linked code carries LIMIT_SECONDS = 30. The trace
    # and test exist; consistency is contradicted.
    unit_limit = re.search(
        r"\bwithin\s+(\d+)\s*(seconds?|minutes?|hours?|days?)\b",
        requirement.text.lower())
    if unit_limit and "unit_limit" not in DISABLED_RULES:
        wanted = int(unit_limit.group(1))
        constants = [int(v) for item in real_code
                     for v in re.findall(
                         r"\bLIMIT\w*\s*=\s*(\d+)", item.text)]
        if constants and wanted not in constants:
            return finding(
                "contradicted",
                f"code limit constant {constants[0]} differs from "
                f"requirement limit {wanted} {unit_limit.group(2)}",
                2.0, axes("supported", "contradicted",
                          "supported" if own_criterion else "contradicted",
                          "supported"))
    if code_clash and "code_clash" not in DISABLED_RULES:
        # Code breaks the contract; the requirement stays authoritative.
        return finding("contradicted",
                       "code threshold/polarity differs from requirement",
                       2.0, axes("supported", "contradicted",
                                 "contradicted", "supported"))
    if "stale_test" not in DISABLED_RULES and own_asserts and limit is not None and sign_above is not None:
        stale = any((sign_above if value > limit else -sign_above) != sign
                    for _, value, sign in own_asserts if sign is not None)
        if stale:
            return finding("unresolved",
                           "test asserts a stale limit, code matches requirement",
                           1.9, axes("supported", "unresolved",
                                     "unresolved", "supported"))
    def weak_identity():
        if "weak_identity" in DISABLED_RULES:
            return None
        """Asserted stub/missing identity in the indexed corpus.

        Weak primary coverage plus a criterion test (picked or
        known) asserting a relevant stub/missing symbol is trace
        evidence for that identity, not for the sibling primary.
        Relevance gate: requirement names the symbol exactly or
        contains all its symbol words; unrelated distractor stubs
        in a full repo must not become the verdict.
        """
        if not WEAK_SCAN or coverage >= SUPPORT_COVERAGE \
                or structural_exact:
            return None
        by_name = {}
        for item in known_code:
            by_name.setdefault(item.name, []).append(item)
        candidates = []
        seen = set()
        for test in list(test_items) + list(known_tests):
            # Fast relevance pre-filter on test_<symbol> names so a
            # full-repo corpus does not scan every criterion test.
            if test.name.startswith("test_"):
                suffix = test.name[5:]
                suffix_words = set(words(suffix))
                if suffix not in requirement.text and not (
                        suffix_words and suffix_words <= req_words):
                    continue
            for symbol in criterion_symbols(test):
                if symbol == primary.name or symbol in seen:
                    continue
                # symbol_relevant, not bare subset: a single
                # stemmed word (hooks -> hook) inside the
                # requirement is a distractor attribute, not
                # identity (requests deregister_hook dev case).
                if not symbol_relevant(symbol):
                    continue
                seen.add(symbol)
                candidates.append(
                    (-rank_score.get(test.id, 0.0), symbol))
        for _neg, symbol in sorted(candidates):
            copies = by_name.get(resolved_leaf(symbol), [])
            if copies and all(is_stub(item) for item in copies):
                return finding(
                    "contradicted",
                    f"linked symbol {symbol} is a stub and code "
                    "coverage is weak", 1.9,
                    axes("supported", "contradicted",
                         "supported", "supported"))
            if not copies and not identity_exists(symbol):
                return finding(
                    "contradicted",
                    f"implementing symbol {symbol} is missing/deleted "
                    "and linked code coverage is weak", 1.9,
                    axes("contradicted", "contradicted",
                         "contradicted", "supported"))
        return None

    def _strong_real_chunk():
        """A real chunk covering the requirement exists in the
        indexed corpus: primary selection missed it, so the
        implementing symbol is not missing (supported wrap_trace
        on dev). Sibling top coverage alone does not trigger
        this when the primary itself is that chunk."""
        return any(
            not is_stub(item) and item.name != primary.name
            and len(req_words & _item_content(item))
            / max(len(req_words), 1) >= 0.75
            for item in known_code)


    def stub_identity():
        if "stub_identity" in DISABLED_RULES:
            return None
        """Symbol-table stub lookup (identity-first, dev real repos).

        Retrieval buries the tiny stub chunk under sibling
        implementations, and the docstring requirement rarely
        names the symbol, so relevance-gated scans missed it:
        stub exact was 4/31 on dev full repos. Scan every stub in
        the indexed corpus instead, scored by prefix-aware symbol
        match plus the best asserting test's requirement overlap.
        Dunder protocol stubs (__call__, __exit__) are natural
        no-ops, not missing behaviour. A real copy of the same
        name masks the stub. A strongly covered, criterion-tested
        primary whose own symbol matches is protected, so a
        distractor stub cannot hijack a supported verdict.
        """
        if structural_exact or (coverage >= 0.85
                                and (primary_asserted
                                     or known_criterion)):
            return None
        by_name = {}
        for item in known_code:
            by_name.setdefault(item.name, []).append(item)
        stubs = [i for i in known_code if is_stub(i)
                 and not (i.name.startswith("__")
                          and i.name.endswith("__"))
                 and i.name != primary.name
                 and all(is_stub(c) for c in by_name[i.name])]
        if not stubs:
            return None
        stub_names = {i.name for i in stubs}
        test_overlap = {}
        for test in list(test_items) + list(known_tests):
            named = [s for s in criterion_symbols(test)
                     if s in stub_names]
            if not named:
                continue
            overlap = len(req_words & _item_content(test)) \
                / max(len(req_words), 1)
            for symbol in named:
                if overlap > test_overlap.get(symbol, -1.0):
                    test_overlap[symbol] = overlap
        best = None
        for item in stubs:
            # A stub no criterion test asserts is not linked
            # identity, however well its name matches the
            # requirement words: dev-large remaining-errors
            # ledger 2026-12-20, unasserted stub sibling
            # add_header (symbol match 1.0, no asserting test)
            # was claimed as the contradicted implementation
            # of a missing add_headers, and unasserted protocol
            # stub read matched five other requirements. Every
            # stub_identity candidate with an asserting test on
            # dev-large was the gold stub; every unasserted
            # candidate was a sibling. Word match alone does
            # not link a stub to a requirement.
            if item.name not in test_overlap:
                continue
            match = symbol_match(item.name, req_words)
            score = match + test_overlap.get(item.name, 0.0)
            # Partial symbol match only under a weak primary: a
            # strong sibling plus a partial-match distractor stub
            # (cookiejar_from_dict for keys) hijacked dev verdicts.
            if match >= 0.5 and score >= 0.75 and (
                    match >= 0.99 or coverage < 0.75) and (
                    best is None or score > best[0]):
                best = (score, item)
        if best is None:
            return None
        if primary_asserted and coverage >= 0.75 \
                and symbol_match(primary.name, req_words) >= 0.99 \
                and best[0] < 1.1:
            # Protected supported primary; only a stub identity
            # with asserting-test overlap on top of a full symbol
            # match (strip_iter) overrides it.
            return None
        item = best[1]
        if exact_blocks(item.name):
            return None
        state_holder[0] = "STUB"
        tested = item.name in test_overlap
        return finding(
            "contradicted",
            f"linked symbol {item.name} is a stub (symbol-table "
            "identity scan); sibling coverage is not implementation",
            2.0, axes("supported", "contradicted",
                      "supported" if tested else "contradicted",
                      "supported"))

    def missing_identity():
        if "missing_identity" in DISABLED_RULES:
            return None
        """Absent-symbol identity scan (dev full repos).

        Missing-code gold has no chunk to retrieve, so a sibling
        with high textual coverage was claimed supported. Known
        criterion tests still assert the absent symbol; score it
        by symbol-word match plus asserting-test requirement
        overlap, like stub_identity. Conservative gates: exact
        primary, strong asserted primary, private/ordinary names
        and low-overlap distractor tests cannot hijack support.
        """
        if structural_exact or exact_symbol(primary):
            return None
        if coverage >= 0.9 and primary_asserted:
            return None
        best = None
        for test in list(test_items) + list(known_tests):
            overlap = len(req_words & _item_content(test)) \
                / max(len(req_words), 1)
            if overlap < 0.5:
                continue
            for symbol in criterion_symbols(test):
                if identity_exists(symbol) \
                        or symbol == primary.name \
                        or symbol.startswith("_"):
                    continue
                if (symbol.startswith("test_")
                        or symbol.endswith("_test")) \
                        and not symbol_relevant(symbol):
                    continue  # test helper/fixture, not identity
                match = symbol_match(symbol, req_words)
                score = match + overlap
                if match >= 0.66 and score >= 1.2 and (
                        best is None or score > best[0]):
                    best = (score, symbol)
        if best is None or exact_blocks(best[1]):
            return None
        state_holder[0] = "NOT_FOUND"
        return finding(
            "contradicted",
            f"implementing symbol {best[1]} is missing/deleted "
            "(absent-symbol identity scan); sibling coverage is "
            "not implementation",
            2.0, axes("contradicted", "contradicted",
                      "contradicted", "supported"))


    def missing_phrase_identity():
        if "missing_phrase_identity" in DISABLED_RULES:
            return None
        """Docstring phrase identity absent (missing-code bucket).

        Dev ledger 2026-12-19: the 9 remaining missing-code
        errors had no asserting test for the gold symbol, and a
        sibling docstring covered at least 0.875 of requirement
        words, so word coverage claimed the sibling. Identity
        is phrase level, not word level: present gold docstrings
        contain the requirement word sequence contiguously
        (phrase ratio 1.0 on all 64 supported/missing-test dev
        cases), while the sibling docstrings in 7 of the 9
        errors share the words scattered (phrase ratio below
        0.8). The other 2 share an identical or near-identical
        docstring with the sibling and stay errors. Gate: full
        repo only, some docstring covers at least 0.65 of
        requirement words (format_commands sibling covers 0.667,
        short requirements text/option have 3 content words),
        no docstring reaches phrase 0.8, and no strong asserted
        primary. An exact-named sibling mentioned in passing
        (keys seealso items) does not block: if its docstring
        contained the phrase, best_phrase would be 1.0. Stub scans run first,
        so a stub verdict is never replaced by this scan. This
        is docstring-derived protocol evidence; a paraphrased
        natural requirement with high word coverage but a
        reordered phrase could false-fire, stated in the paper.
        """
        if structural_exact or len(known_code) < 50:
            return None
        req_seq = _phrase_sequence(requirement.text)
        req_set = set(req_seq)
        if len(req_seq) < 3:
            return None
        best_coverage = 0.0
        best_phrase = 0.0
        candidate_docs = []
        for item in known_code:
            if not _is_function_definition(item):
                continue
            doc = _docstring_text(item)
            if not doc:
                continue
            doc_seq = _phrase_sequence(doc)
            if not doc_seq:
                continue
            cover = len(req_set & set(doc_seq)) / len(req_set)
            if cover > best_coverage:
                best_coverage = cover
            if cover >= 0.4:
                candidate_docs.append(doc)
            if cover >= 0.6:
                phrase = _longest_phrase(req_seq, doc_seq) \
                    / len(req_seq)
                if phrase > best_phrase:
                    best_phrase = phrase
        if best_coverage < 0.5 or best_phrase >= 1.0:
            return None
        # Semantic guard (2026-12-19 paraphrase ledger): a
        # paraphrased requirement whose implementing docstring is
        # present has high MiniLM cosine to that docstring even
        # when no canonical phrase matches; a missing-code
        # sibling docstring is about a different function and
        # scores lower. Only when an embedder is configured
        # (VIGILANT_EMBED_MODEL); otherwise phrase evidence alone
        # decides, as before. Threshold dev-tuned, see ledger.
        vectors = _embed([requirement.text] + candidate_docs[:40]) \
            if candidate_docs else None
        if vectors:
            req_vec = vectors[0]
            best_cos = max(
                sum(req_vec.get(k, 0.0) * v for k, v in vec.items())
                for vec in vectors[1:])
            if best_cos >= 0.5:
                return None
        if exact_symbol(primary) and (best_phrase >= 0.7
                                      or primary_asserted):
            # Requirement names the present primary and it is
            # asserted or its docstring nearly contains the
            # phrase (distractor-stub regression: clean_text
            # named and asserted, paraphrased keyword
            # requirement, phrase 0.5). A named sibling merely
            # mentioned in passing and unasserted (keys seealso
            # values/items, option/command, wraps/update_wrapper
            # on dev) does not block missing identity.
            return None
        state_holder[0] = "NOT_FOUND"
        return finding(
            "contradicted",
            "no docstring contains the requirement phrase; "
            "sibling docstring word coverage is not identity, "
            "implementing symbol is missing/deleted",
            2.0, axes("contradicted", "contradicted",
                      "contradicted", "supported"))


    def doc_identity():
        if "doc_identity" in DISABLED_RULES:
            return None
        """Docstring identity in a full repo (next dev bucket).

        A real chunk whose docstring covers the requirement and
        beats every other docstring by a margin is the linked
        implementation, even when whole-chunk coverage is diluted
        or a sibling outranks it. Test obligation then follows
        criterion tests asserting that exact symbol (alias
        resolved), not distractor asserts on siblings. Stub and
        missing identity scans run before this, so a sibling
        docstring cannot mask a stub/missing verdict they found.

        Score is word coverage plus phrase ratio over the FULL
        docstring. First-line-only reading diluted multi-line
        docstrings (click exit: requirement carries the
        versionchanged tail, first-line coverage 0.235 vs full
        0.882), and word coverage alone ties siblings whose
        docstrings share the words scattered (dateutil exrule
        vs exdate both 0.8 coverage, phrase 1.0 vs 0.625).
        Dev ledger 2026-12-19, missing-test bucket.
        """
        if structural_exact or len(known_code) < 50:
            return None
        req_seq = _phrase_sequence(requirement.text)
        scored = []
        for item in known_code:
            if not _is_function_definition(item):
                continue
            doc = _docstring_text(item)
            if not doc:
                continue
            doc_words = _content(doc)
            if not doc_words:
                continue
            cover = len(req_words & doc_words) \
                / max(len(req_words), 1)
            if cover < 0.4:
                continue
            phrase = (_longest_phrase(req_seq,
                                      _phrase_sequence(doc))
                      / max(len(req_seq), 1)) if req_seq else 0.0
            scored.append(((cover + phrase) / 2, item))
        if not scored:
            return None
        scored.sort(key=lambda pair: -pair[0])
        score, item = scored[0]
        second = scored[1][0] if len(scored) > 1 else 0.0
        if score < 0.6 or score - second < 0.1:
            return None
        table = definition_table(known_code, known_tests)
        tested = any(
            resolves_to(symbol, item.name)
            for symbol in table["asserted_by"])
        state_holder[0] = "SAME"
        return finding(
            "supported" if tested else "contradicted",
            f"docstring identity {item.name} implements the "
            "requirement; criterion test "
            + ("asserts it" if tested else "does not assert it"),
            2.0, axes("supported", "supported",
                      "supported" if tested else "contradicted",
                      "supported"))



    def definition_identity():
        if "definition_identity" in DISABLED_RULES:
            return None
        """Definition-table identity (large-corpus ledger).

        Sealed16 (pydantic/fastapi/redis-py) missing-code was
        6/20 and missing-test 11/20 while dev repos were near
        ceiling: in a large corpus near-duplicate sibling
        docstrings shrink the doc_identity margin below its
        gate, class chunks pose as implementations, and the
        absent-symbol scan gates (test overlap 0.5, symbol
        match 0.66) miss criterion tests diluted by large test
        chunks. Dev-large ledger (386 cases, limit 200/repo):
        exact-docstring executable definition is gold in
        supported/missing-test and absent in missing-code
        except identical sibling docstrings; absent asserted
        gold appears in 21/76 missing-code cases.

        Gate, full repo only: (1) a unique or clearly leading
        exact-docstring executable function definition is the
        linked implementation, test obligation by whether any
        criterion test asserts that exact symbol in the
        definition table (margin relaxed from doc_identity
        when the phrase is exact); (2) otherwise, a symbol
        asserted by a criterion test (or named by its test)
        with no executable definition in the table is missing
        code, when its test overlaps the requirement and it
        clearly leads other absent asserted symbols. Class
        chunks, stubs, references and re-exports are not
        executable definitions. Stub scans run first.
        """
        if structural_exact or len(known_code) < 50:
            return None
        table = definition_table(known_code, known_tests)
        exact, clear = exact_definition()
        if exact:
            if clear is not None:
                _score, _match, item = clear
                tested = any(
                    resolves_to(symbol, item.name)
                    for symbol in table["asserted_by"])
                state_holder[0] = "SAME"
                return finding(
                    "supported" if tested else "contradicted",
                    f"definition table: exact-docstring executable "
                    f"definition {item.name} implements the "
                    f"requirement; criterion test "
                    + ("asserts it" if tested
                       else "does not assert it"),
                    2.0, axes("supported", "supported",
                              "supported" if tested
                              else "contradicted", "supported"))
            return None  # exact-phrase tie: doc_identity decides
        # No exact-docstring executable definition: absent asserted
        # symbol with no definition in the table is missing.
        candidates = []
        # Asserted symbols only (dev-large missing-code ledger
        # 2026-12-20): a descriptive test name
        # (test_option_names) is not an asserted symbol, yet
        # test-named pool entries outranked the genuinely
        # asserted absent gold (get_help_option_names) and
        # shrank its margin. Asserted-only pool: missing-code
        # top candidate is gold 10/76 vs 4/76, false tops in
        # other scenarios roughly halve. Test-named status
        # still adds its bonus to an asserted symbol.
        symbols = set(table["asserted_by"])
        for symbol in symbols:
            leaf = resolved_leaf(symbol)
            if leaf in table["executable"] \
                    or identity_exists(symbol) \
                    or symbol == primary.name \
                    or symbol.startswith("_") \
                    or symbol in _ASSERT_SKIP \
                    or symbol.lower() in _IDENTITY_STOP:
                continue
            tests_for = table["asserted_by"].get(symbol, [])
            named = symbol in table["test_named"]
            if not tests_for and not named:
                continue
            overlap = max(
                (len(req_words & _item_content(t))
                 / max(len(req_words), 1)
                 for t in tests_for + table["test_named"].get(
                     symbol, [])), default=0.0)
            match = symbol_match(symbol, req_words)
            if overlap < 0.25 or (match < 0.5 and not named):
                continue
            score = match + overlap + (0.5 if named else 0.0)
            candidates.append((score, symbol, match, overlap,
                               named))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        score, symbol, match, overlap, named = candidates[0]
        margin = score - (candidates[1][0]
                          if len(candidates) > 1 else 0.0)
        if score < 1.0 or margin < 0.1:
            return None
        if exact_symbol(primary) and primary_asserted:
            # A sibling whose name words are a subset of the
            # requirement is weaker identity than a test named
            # exactly test_<absent symbol> asserting that
            # symbol with clear margin (dev-large
            # get_help_option_names vs sibling help_option).
            # Diagnostic on dev-large: this strong form
            # (named, match at least 0.75, overlap at least
            # 0.5, margin at least 0.3) occurred only as
            # missing-code gold, never in other scenarios.
            strong = named and match >= 0.75 \
                and overlap >= 0.5 and margin >= 0.3
            if not strong:
                return None
        state_holder[0] = "NOT_FOUND"
        return finding(
            "contradicted",
            f"definition table: criterion test asserts {symbol} "
            f"but no executable definition exists in the corpus; "
            f"sibling coverage is not implementation",
            2.0, axes("contradicted", "contradicted",
                      "contradicted", "supported"))

    if not own_criterion:
        stubbed = stub_candidate()
        if stubbed is not None:
            return stubbed
        missing = missing_identity()
        if missing is not None:
            return missing
        stubbed = stub_identity()
        if stubbed is not None:
            return stubbed
        weak = weak_identity()
        if weak is not None:
            return weak
        defined = definition_identity()
        if defined is not None:
            return defined
        missing = missing_phrase_identity()
        if missing is not None:
            return missing
        doc = doc_identity()
        if doc is not None:
            return doc
        if known_criterion:  # criterion test exists, retrieval missed it
            return finding("unresolved", "criterion test not in retrieved evidence",
                           0.0, axes("supported", "supported",
                                     "unresolved", "supported"))
        if "weak_coverage_missing" not in DISABLED_RULES and coverage < 0.72 and len(known_code) >= 50 \
                and not exact_symbol(primary) \
                and not _strong_real_chunk():
            # Weak sibling coverage, no criterion test for the
            # primary, no stub identity: the implementing symbol
            # is missing, not merely untested. Dev full repos
            # 2026-12-19: threshold 0.72 gave pooled dev
            # 128/157 vs 119/157 baseline (missing-code and
            # supported up, missing-test flat overall).
            state_holder[0] = "NOT_FOUND"
            return finding(
                "contradicted",
                "no implementing symbol found; sibling coverage "
                "is weak and no criterion test calls the linked code",
                1.9, axes("contradicted", "contradicted",
                          "contradicted", "supported"))
        return finding("contradicted",
                       "no criterion test calls the linked code "
                       "(smoke/import-only tests do not count)",
                       2.0, axes("supported", "supported",
                                 "contradicted", "supported"))
    stubbed = stub_identity()
    if stubbed is not None:
        return stubbed
    stubbed = stub_candidate()
    if stubbed is not None:
        return stubbed
    missing = missing_identity()
    if missing is not None:
        return missing
    defined = definition_identity()
    if defined is not None:
        return defined
    missing = missing_phrase_identity()
    if missing is not None:
        return missing
    doc = doc_identity()
    if doc is not None:
        return doc
    # Multi-clause obligation: every clause's action/object must
    # appear in the linked code (union of picked code). Validating
    # payment without recording the audit is partial, not supported
    # (dev scenario, 2026-12-17).
    clauses = split_clauses(requirement.text)
    if len(clauses) > 1 and "multi_clause" not in DISABLED_RULES:
        code_words = set()
        for item in real_code:
            code_words |= _item_content(item)
        for clause in clauses:
            clause_words = _content(clause) - {"system"}
            if clause_words and not (clause_words & code_words):
                return finding(
                    "contradicted",
                    f"requirement clause not implemented: {clause}",
                    1.9, axes("supported", "contradicted",
                              "supported", "supported"))
            # A clause whose action verb is absent is unimplemented
            # even if its object word appears elsewhere.
            verbs = [w for w in words(clause)
                     if w in ("validate", "record", "send", "notify",
                              "log", "store", "encrypt", "export",
                              "import", "delete", "create", "update")]
            if verbs and not any(
                    v in code_words
                    or _SYNONYM_STEM.get(v, v) in code_words
                    for v in verbs):
                return finding(
                    "contradicted",
                    f"requirement clause not implemented: {clause}",
                    1.9, axes("supported", "contradicted",
                              "supported", "supported"))
    asserted_named = (ASSERTED_EXEMPT and primary_asserted
                      and coverage >= 0.5
                      and set(words(primary.name)) <= req_words)
    if "weak_coverage" not in DISABLED_RULES and coverage < SUPPORT_COVERAGE and not structural_exact \
            and not asserted_named \
            and requirement.id not in primary.text:
        # Weak textual evidence: a sibling implementation sharing
        # subject words is not proof this requirement is met.
        # If picked tests assert a missing/stub symbol the
        # requirement actually names, that is the trace evidence;
        # a distractor test asserting an unrelated missing/stub
        # symbol (matmul, formatyearpage) must not hijack the
        # verdict. Otherwise abstain unresolved.
        by_name = {}
        for item in known_code:
            by_name.setdefault(item.name, []).append(item)
        # Relevant identities first; an irrelevant asserted
        # missing/stub is still evidence when coverage is weak and
        # no relevant identity exists, because docstring
        # requirements often never name the symbol (dev ablation:
        # relevance-only gating lost far more gold cases than the
        # distractor hijacks it prevented).
        for test, symbol in sorted(
                asserted, key=lambda pair: not symbol_relevant(pair[1])):
            leaf = resolved_leaf(symbol)
            if leaf not in by_name and not symbol_relevant(symbol) \
                    and (primary_asserted or exact_symbol(primary)
                         or symbol_match(symbol, req_words) < 0.5):
                continue  # distractor local/helper, not this identity
            if leaf not in by_name:
                if identity_exists(symbol):
                    continue  # external alias target, not missing
                return finding(
                    "contradicted",
                    f"implementing symbol {symbol} is missing/deleted "
                    "and linked code coverage is weak",
                    1.9, axes("contradicted", "contradicted",
                              "contradicted", "supported"))
            paired = [item for item in by_name[leaf]
                      if same_module(test, item)]
            copies = paired or by_name[leaf]
            if all(is_stub(item) for item in copies):
                # Identity-paired copies decide: a real duplicate in
                # another module does not mask the asserted stub.
                return finding(
                    "contradicted",
                    f"linked symbol {symbol} is a stub and code "
                    "coverage is weak",
                    1.9, axes("supported", "contradicted",
                              "supported", "supported"))
        if coverage < 0.72 and len(known_code) >= 50 \
                and not exact_symbol(primary) \
                and not _strong_real_chunk():
            state_holder[0] = "NOT_FOUND"
            return finding(
                "contradicted",
                "no implementing symbol found; sibling coverage "
                "is weak", 1.9,
                axes("contradicted", "contradicted",
                     "contradicted", "supported"))
        return finding("unresolved",
                       "linked code coverage too weak to claim support",
                       -0.3, axes(*["unresolved"] * 4))
    raw = 1.8 + coverage + (0.4 if limit is not None else 0.0)
    return finding("supported", "requirement, code and criterion test agree",
                   raw, axes(*["supported"] * 4))
