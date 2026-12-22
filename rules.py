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
_qualified_cache = {}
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
    # missing symbols on dev dateutil. A multi-line docstring
    # header value also leaves continuation lines behind
    # (fresh6 decorator: doctest lines before the def broke
    # parsing, and the regex fallback then scanned the 45KB
    # constants doc string, counting prose words such as
    # "lists"/"implementation" as criterion symbols). When a
    # symbol header opens the chunk, drop the whole header
    # block up to the definition itself; a class chunk has
    # no definition body, so nothing remains. Plain chunks
    # without a symbol header are unchanged.
    lines = item.text.splitlines()
    if lines and lines[0].startswith("symbol "):
        for index, line in enumerate(lines):
            if re.match(r"(@|async def |def |class )", line):
                lines = lines[index:]
                break
        else:
            return ""
    return "\n".join(
        line for line in lines
        if not re.match(r"(symbol|docstring|calls|imports|alias|constants|requires|methods|bases|attributes) ", line))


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

    assertion_roots = list(_assertion_subtrees(tree))
    for root in assertion_roots:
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
    # Assigned-result assertions (fresh7 chardet
    # detect_magic): "result = detect_magic(data); assert
    # result is not None; assert result.mime_type == x"
    # checks the callee exactly as a direct assertion call
    # does, but only the direct "assert detect_magic(data)
    # is None" tests were counted, and those are excluded
    # as intentional-noop form, so the stub gold had no
    # criterion test and was judged missing. A variable
    # assigned from a call and then asserted on (other than
    # solely "assert var is None", the no-op proof) makes
    # the callee a criterion symbol. Locals/stdlib/skip
    # guards in accept() still apply.
    assigned = {}
    for node in ast.walk(tree):
        targets = []
        value = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value:
            targets, value = [node.target], node.value
        if not isinstance(value, ast.Call):
            continue
        func = value.func
        if isinstance(func, ast.Name):
            callee, qualified = func.id, False
        elif isinstance(func, ast.Attribute):
            callee = qualified_leaf(func)
            qualified = True
        else:
            continue
        if not callee:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                assigned.setdefault(target.id, []).append(
                    (callee, qualified))
    for var, callees in assigned.items():
        mentions = []
        for root in assertion_roots:
            if any(isinstance(n, ast.Name) and n.id == var
                   and isinstance(n.ctx, ast.Load)
                   for n in ast.walk(root)):
                mentions.append(root)
        if not mentions:
            continue
        def _qualifying(root):
            # Result value/attribute check, not calling the
            # result as a function (boltons fully_wrapped(1)
            # == x proved update_wrapper sibling, masking
            # missing wraps on dev) and not dunder metadata
            # (wrapped.__name__ == 'g').
            if isinstance(root, ast.Name) and root.id == var:
                return True
            if isinstance(root, ast.UnaryOp) \
                    and isinstance(root.operand, ast.Name) \
                    and root.operand.id == var:
                return True
            if not isinstance(root, ast.Compare):
                return False
            left = root.left
            if isinstance(left, ast.Name) and left.id == var:
                return not (
                    len(root.ops) == 1
                    and isinstance(root.ops[0], ast.Is)
                    and len(root.comparators) == 1
                    and isinstance(root.comparators[0],
                                   ast.Constant)
                    and root.comparators[0].value is None)
            return isinstance(left, ast.Attribute) \
                and isinstance(left.value, ast.Name) \
                and left.value.id == var \
                and not left.attr.startswith("__")
        if not any(_qualifying(root) for root in mentions):
            continue
        for callee, qualified in callees:
            accept(callee, plain=False, qualified=qualified)
    return found


def _identity_candidates_regex(item, plain_anywhere=False):
    """Fallback for unparseable (non-Python) test chunks: bare calls
    only, never ".method(" and never words inside strings, plus
    plain references the test is named for token-for-token."""
    found = []
    test_tokens = item.name.split("_")
    # Metadata headers are not assertions: scanning raw chunk
    # text counted prose inside a constants doc string as
    # criterion symbols (fresh6 decorator).
    for line in _test_source(item).splitlines():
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


def _qualified_leaf_ok(item, leaf):
    exact_test = item.name == f"test_{leaf}"
    return bool(leaf) and leaf != item.name and len(leaf) > 2 \
        and (exact_test or not leaf.startswith("_")) \
        and (exact_test or leaf not in _ASSERT_SKIP) \
        and (exact_test or leaf.lower() not in _IDENTITY_STOP) \
        and (exact_test or not leaf.endswith(("Error", "Exception")))


def qualified_asserted_symbols(item, include_mock=True):
    """Qualified asserted symbols, qualifier kept.

    criterion_symbols returns leaf names only, so a duplicate
    leaf in another module could borrow the test obligation
    (billing.compute_invoice proving other.compute_invoice).
    This companion keeps the chain for module/class matching:
    assertion calls/references (mod.func, Service.method),
    mock string targets (patch("pkg.mod.func"),
    patch.object(mod, "func"), monkeypatch.setattr targets).
    Locals, self/cls, stdlib roots and ordinary methods on a
    local object (result.strip) never count. Cached per chunk.
    """
    cache_key = (id(item), include_mock)
    cached = _qualified_cache.get(cache_key)
    if cached is not None and cached[0] is item.text \
            and cached[1] == item.name:
        return list(cached[2])
    result = _qualified_asserted_symbols(item, include_mock)
    if len(_qualified_cache) < 20000:
        _qualified_cache[cache_key] = (item.text, item.name,
                                       tuple(result))
    return result


def _qualified_asserted_symbols(item, include_mock=True):
    source = _test_source(item)
    try:
        tree = ast.parse(source)
    except (SyntaxError, MemoryError, RecursionError):
        return []
    locals_ = _local_names(tree) - {item.name}
    imported, stdlib_roots = set(), set()
    import_alias = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                bound = a.asname or a.name.split(".")[0]
                imported.add(bound)
                if a.asname:
                    # import pkg.billing as bill: bill.compute is
                    # pkg.billing.compute, not a sibling qualifier.
                    import_alias[bound] = a.name
                if a.name.split(".")[0] in sys.stdlib_module_names:
                    stdlib_roots.add(bound)
        elif isinstance(node, ast.ImportFrom):
            imported |= {a.asname or a.name for a in node.names}
            if node.module:
                imported.add(node.module.split(".")[0])
                for a in node.names:
                    if a.asname:
                        # from pkg import billing as bill.
                        import_alias[a.asname] = \
                            f"{node.module}.{a.name}"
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
    for alias, target in re.findall(
            r"(?m)^alias (\w+) = ([\w.]+)", item.text):
        # Import-as alias rides on the chunk (import billing as
        # bill); the import statement itself is outside the test
        # chunk source.
        import_alias.setdefault(alias, target)
        imported.add(alias)
    found = []

    def add(chain):
        if not chain or "." not in chain or chain in found:
            return
        parts = chain.split(".")
        if not all(re.fullmatch(r"[A-Za-z_]\w*", p) for p in parts):
            return
        if parts[0] in stdlib_roots \
                or parts[0] in sys.stdlib_module_names:
            return
        if _qualified_leaf_ok(item, parts[-1]):
            found.append(chain)

    def chain_of(node, plain=False):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not parts or not isinstance(node, ast.Name):
            return None
        root, leaf = node.id, parts[0]
        if root in ("self", "cls") or root in stdlib_roots:
            return None
        if root in locals_ and root not in imported \
                and not root[:1].isupper():
            return None  # method/property on a local object
        if "_" in leaf:
            pass
        elif root not in imported and not root[:1].isupper():
            return None
        root = import_alias.get(root, root)
        return ".".join([root] + list(reversed(parts)))

    for root in _assertion_subtrees(tree):
        for node in ast.walk(root):
            if isinstance(node, ast.Call) \
                    and isinstance(node.func, ast.Attribute):
                add(chain_of(node.func))
            elif isinstance(node, ast.Attribute) \
                    and isinstance(node.ctx, ast.Load):
                add(chain_of(node, plain=True))
    if not include_mock:
        return found
    # Mock/string targets name a symbol whose existence is
    # identity evidence, but mocking replaces the implementation:
    # it is not a criterion test of that symbol's behaviour and
    # must not satisfy its test obligation (burned gunicorn
    # missing-test ledger: mock.patch('gunicorn.sock.create_
    # sockets') and mock.patch('gunicorn.http.get_parser')
    # remained after criterion tests were removed and were
    # counted as asserting the gold). item_tested therefore
    # asks for include_mock=False.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        called = func.id if isinstance(func, ast.Name) else (
            func.attr if isinstance(func, ast.Attribute) else "")
        first = node.args[0]
        text = first.value if isinstance(first, ast.Constant) \
            and isinstance(first.value, str) else None
        if called == "patch" and text and "." in text:
            add(text)
        elif called == "setattr" and text and "." in text:
            add(text)
        elif called in ("object", "setattr") \
                and len(node.args) >= 2:
            second = node.args[1]
            name = second.value if isinstance(
                second, ast.Constant) \
                and isinstance(second.value, str) else None
            if not name or "." in name:
                continue
            # patch.object(mod, "func") / monkeypatch.setattr(
            # mod, "func", value): qualifier is the target chain.
            target = chain_of(first) if isinstance(
                first, ast.Attribute) else (
                first.id if isinstance(first, ast.Name) else None)
            if target and target not in ("self", "cls") \
                    and target.split(".")[0] not in stdlib_roots:
                add(f"{target}.{name}")
    return found


def qualified_matches_item(qualified, item):
    """True when a qualified asserted name resolves to this chunk.

    Leaf must match, and the qualifier must name this chunk's
    module stem, its class/qualified id suffix, or a parent
    package of that module. billing.compute_invoice therefore
    matches billing.py and pkg/billing.py, never other.py.
    """
    if "." not in qualified:
        return qualified == item.name
    qualifier, leaf = qualified.rsplit(".", 1)
    if leaf != item.name:
        return False
    suffix = item.id.split(":", 1)[-1]
    if suffix == qualified or suffix.endswith("." + qualified):
        return True
    parts = qualifier.split(".")
    if parts[-1] == _stem(item.path):
        return True
    # Package re-export: click.echo defined in click/utils.py.
    if parts[-1] in re.split(r"[/\\]", item.path or ""):
        return True
    # Class-qualified: Service.method in any module, id suffix
    # carries the class chain (Service.method / Outer.Service.m).
    if parts[-1][:1].isupper() and (
            suffix == f"{parts[-1]}.{leaf}"
            or suffix.endswith(f".{parts[-1]}.{leaf}")):
        return True
    return False


def qualified_absence(candidates, known_code, alias_target=None):
    """Qualified target absent while a same-leaf sibling exists.

    Import-chain identity only: candidates are qualified names a
    criterion test asserts (billing.compute_invoice), or alias /
    import terminals resolving to one. Alias chains and re-exports
    resolve first, so billing.compute re-exported from impl.py is
    present. Ambiguous multi-target aliases, stdlib targets, star
    imports (filtered by caller) and a class qualifier with base
    classes (inherited method may live on the base) fail open.
    Returns (target, sibling_copies) or None. A leaf with no copy
    at all is ordinary deletion, handled elsewhere, not here:
    this guard exists so a sibling copy cannot mask absence.
    """
    for candidate in candidates:
        if "." not in candidate:
            continue
        terminals = resolve_alias(candidate, alias_target)
        if len(terminals) != 1:
            continue
        target = next(iter(terminals))
        if "." not in target or _external(target):
            continue
        leaf = target.rsplit(".", 1)[-1]
        copies = [i for i in known_code if i.name == leaf]
        if not copies:
            continue
        if any(qualified_matches_item(target, i) for i in copies):
            continue
        qualifier = target.rsplit(".", 1)[0].rsplit(".", 1)[-1]
        if qualifier[:1].isupper():
            classes = [i for i in known_code
                       if i.name == qualifier]
            if any(re.search(r"(?m)^bases\s+(?!object\s*$).+",
                             i.text)
                   or re.search(r"(?m)^class\s+"
                                + re.escape(qualifier)
                                + r"\s*\((?!\s*object\s*\))"
                                r"[^)]+\)", i.text)
                   for i in classes):
                continue  # inherited method: fail open
        return target, copies
    return None


def _exact_token(name, text):
    """1 when the requirement names the symbol token-for-token."""
    return 1 if re.search(r"\b" + re.escape(name) + r"\b",
                          text) else 0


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


def _module_names(item):
    """Importable module names for a chunk's file.

    A package ``__init__.py`` is imported by its package name
    (``from pkg import symbol``), not as ``__init__``; without
    the parent name a definition there looks like an unrelated
    sibling copy to a test importing the package.
    """
    stem = _stem(item.path)
    names = {stem} if stem else set()
    if stem == "__init__":
        parts = (item.path or "").replace("\\", "/").split("/")
        if len(parts) >= 2 and parts[-2]:
            names.add(parts[-2])
    return names


def same_module(first, second):
    """Same symbol identity needs the same module, not just the name.

    A same-named function in another file/case is a different symbol:
    it neither covers a deletion nor satisfies a test obligation.
    Test files pair with their module (test_x.py with x.py), and a
    test importing the module counts too. A package __init__.py
    pairs by package name only, so a same-named symbol in another
    package's __init__.py stays a sibling.
    """
    a_names, b_names = _module_names(first), _module_names(second)
    if not a_names or not b_names:
        return True
    for a in a_names:
        for b in b_names:
            if a == b or a == f"test_{b}" or b == f"test_{a}" \
                    or a == f"{b}_test" or b == f"{a}_test":
                return True
    return bool(any(re.search(rf"^imports .*\b{re.escape(b)}\b",
                              first.text, flags=re.M)
                    for b in b_names)
                or any(re.search(rf"^imports .*\b{re.escape(a)}\b",
                                 second.text, flags=re.M)
                       for a in a_names))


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
                     if module in _module_names(i)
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
_qualifier_cache = {}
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
    # Python 3.12 generic syntax def name[T](...) is still an
    # executable definition (fresh dev5 jsonschema checks[F]);
    # requiring "(" immediately after the name hid it from the
    # definition table and exact-docstring identity.
    result = not is_stub(item) and bool(re.search(
        r"(?m)^\s*(?:async\s+)?def\s+" + re.escape(item.name)
        + r"\s*(?:\(|\[)", item.text))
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
    asserted_by, test_named, qualified_by = {}, {}, {}
    duplicate_leaves = {name for name, copies in by_name.items()
                        if len(copies) > 1}
    for test in known_tests:
        symbols = criterion_symbols(test)
        for symbol in symbols:
            asserted_by.setdefault(symbol, []).append(test)
        # Qualifier only changes the verdict for duplicate leaves
        # or mock/string targets (leaf absent from assertions);
        # parsing every test again per case is too slow in a
        # full repo and changes nothing for a unique leaf.
        if duplicate_leaves & set(symbols) or "patch" in test.text \
                or "setattr" in test.text:
            for qualified in qualified_asserted_symbols(test):
                qualified_by.setdefault(qualified, []).append(test)
        if test.name.startswith("test_"):
            test_named.setdefault(test.name[5:], []).append(test)
    table = {"by_name": by_name, "executable": executable,
             "asserted_by": asserted_by, "test_named": test_named,
             "qualified_asserted_by": qualified_by}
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

    def item_tested(item, table):
        """Criterion test obligation for this exact chunk.

        A qualified assertion (billing.compute_invoice) proves
        only the matching module/class copy; a duplicate leaf in
        another module must not borrow it. Bare assertions and
        mock/string qualified targets resolving here count.
        """
        for qualified, tests_for in table.get(
                "qualified_asserted_by", {}).items():
            if qualified_matches_item(qualified, item) and any(
                    qualified in qualified_asserted_symbols(
                        test, include_mock="mock_obligation" in DISABLED_RULES)
                    for test in tests_for):
                return True
        sole_executable = table["executable"].get(item.name, [])
        for symbol, tests_for in table["asserted_by"].items():
            if not resolves_to(symbol, item.name):
                continue
            if len(sole_executable) == 1 \
                    and sole_executable[0] is item:
                # Re-export qualifier (tz.gettz defined in
                # zoneinfo/__init__.py): no other executable
                # copy can borrow or lose the obligation.
                return True
            for test in tests_for:
                qualified = [q for q in
                             qualified_asserted_symbols(
                                 test, include_mock="mock_obligation" in DISABLED_RULES)
                             if q.rsplit(".", 1)[-1] == symbol]
                if not qualified:
                    return True
                if any(qualified_matches_item(q, item)
                       for q in qualified):
                    return True
                if re.search(r"(?<![\w.])" + re.escape(symbol)
                             + r"\s*\(", test.text):
                    return True  # bare call beside qualified use
        return False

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
        top_symbol = asserted[0][1]
        for qualified in qualified_asserted_symbols(asserted[0][0]):
            if qualified.rsplit(".", 1)[-1] == top_symbol:
                top_symbol = qualified  # qualifier resolves copy
                break
        state_holder[0] = identity_state(
            top_symbol, asserted[0][0], known_code, alias_target)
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
        if len(known_code) >= 20 and sum(
                1 for i in known_code
                if i.name == primary.name) == 1:
            # Unique exact-name symbol in a full indexed repo is
            # the identity (prepare_method); test-module import
            # pairing is unreliable there. Fresh6 decorator
            # (33 code chunks) and mccabe (40) are full small
            # repos whose unique fix/make/complexity copies were
            # claimed sibling-only under the old 50 gate. Small
            # scenario corpora keep the sibling-fallback
            # removal below.
            pass
        else:
            return finding(
                "contradicted",
                f"only a sibling copy of {asserted[0][1]} in "
                "another module; linked symbol not found in scope",
                1.9, axes("contradicted", "contradicted",
                          "contradicted", "supported"))

    if "qualified_absence" not in DISABLED_RULES and asserted:
        # Import-chain qualified absence (Claude next fix, dev
        # only): a criterion test asserts billing.compute_invoice
        # (directly, via import-as alias, alias assignment, or a
        # from-import recorded on the test), the requirement names
        # compute_invoice, only other.compute_invoice exists, and
        # the billing module/class itself is in the corpus. The
        # sibling copy must not mask the missing qualified target.
        # Mock/string targets excluded (patch-where-used is not
        # definition identity); star imports fail open; qualifier
        # absent from corpus fails open (external package).
        _qkey = (len(known_code),
                 id(known_code[0]) if known_code else 0,
                 id(known_code[-1]) if known_code else 0)
        _qualifiers_present = _qualifier_cache.get(_qkey)
        if _qualifiers_present is None:
            _qualifiers_present = set()
            for _i in known_code:
                _qualifiers_present.add(_stem(_i.path))
                _qualifiers_present.update(
                    re.split(r"[/\\]", _i.path or ""))
                _qualifiers_present.add(_i.name)
            if len(_qualifier_cache) >= 2:
                _qualifier_cache.clear()
            _qualifier_cache[_qkey] = _qualifiers_present
        for _test, _symbol in asserted:
            if not symbol_relevant(_symbol):
                continue
            if "_" not in _symbol and \
                    _test.name != f"test_{_symbol}":
                continue
            _imports = " ".join(
                line[8:] for line in _test.text.splitlines()
                if line.startswith("imports "))
            if ".*" in _imports or _imports.strip() == "*":
                continue
            if re.search(r"getattr|importlib|__getattr__|"
                         r"__import__|globals\(\)|locals\(\)",
                         _test.text):
                continue  # dynamic identity: fail open
            _candidates = [
                q for q in qualified_asserted_symbols(
                    _test, include_mock=False)
                if q.rsplit(".", 1)[-1] == _symbol]
            _candidates += [
                t for t in resolve_alias(_symbol, alias_target)
                if "." in t
                and symbol_relevant(t.rsplit(".", 1)[-1])]
            _candidates += [
                tok for tok in _imports.split()
                if tok.rsplit(".", 1)[-1] == _symbol
                and "." in tok]
            _candidates = [
                c for c in dict.fromkeys(_candidates)
                if c.rsplit(".", 1)[0].rsplit(".", 1)[-1]
                in _qualifiers_present
                or c.rsplit(".", 1)[0].split(".")[0]
                in _qualifiers_present]
            _absent = qualified_absence(
                _candidates, known_code, alias_target)
            if _absent:
                _target, _copies = _absent
                state_holder[0] = "SIBLING"
                return finding(
                    "contradicted",
                    f"qualified symbol {_target} not found; only "
                    f"a same-name sibling in "
                    f"{_copies[0].path} exists",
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
                    # Intentional override hook (starlette
                    # on_receive): empty body is the extension
                    # point, so it is an executable definition
                    # for exact-docstring identity even though
                    # is_stub excludes it generally.
                    if not _is_function_definition(item) and not (
                            is_stub(item)
                            and intentional_override(item)):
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
                # Exact-token tie break: identical sibling
                # docstrings tie on score/match; the symbol the
                # requirement names token-for-token is identity,
                # a substring sibling (strip in strip_iter) is not.
                exact.sort(key=lambda row: (
                    -row[0],
                    -_exact_token(row[2].name, requirement.text),
                    -row[1]))
                clear = None
                if exact:
                    score, match, item = exact[0]
                    second = exact[1] if len(exact) > 1 else None
                    token = _exact_token(item.name, requirement.text)
                    if score >= 0.7 and (second is None
                                         or score - second[0] >= 0.02
                                         or match > second[1]
                                         or token > _exact_token(
                                             second[2].name,
                                             requirement.text)):
                        clear = exact[0]
                result = (exact, clear)
        _exact_def_cache.append(result)
        return result

    def exact_margin_raw():
        """Confidence raw from exact-definition margin.

        Decision unchanged; a clear exact definition with a
        wide margin over the runner-up is more confident than
        a near tie. Raw stays in [1.6, 2.0], so abstention
        behaviour is unchanged.
        """
        exact, clear = exact_definition()
        if clear is None:
            return 2.0
        second = exact[1][0] if len(exact) > 1 else 0.0
        return 1.6 + min(max(clear[0] - second, 0.0), 0.4)

    def exact_presence_guard(exclude=None, picked_only=False):
        """One presence-first guard for exact-docstring identity.

        An asserted, relevant, executable exact-docstring
        definition other than ``exclude`` is present identity:
        an exact sibling must not decide missing-test over it,
        and dangling scans fail open when any exact definition
        implements the requirement. ``picked_only`` restricts
        asserted evidence to retrieved tests (very-large corpus
        guard); otherwise all asserted symbols count. Distinctive
        means snake_case or a test named exactly for the symbol.
        """
        exact, _clear = exact_definition()
        if exclude is None:
            return bool(exact)
        table = definition_table(known_code, known_tests)
        exact_names = {row[2].name for row in exact}
        if picked_only:
            pairs = list(asserted)
            test_names = {t.name for t, _s in pairs}
        else:
            pairs = [(t, symbol) for symbol, tests_for
                     in table["asserted_by"].items()
                     for t in tests_for]
            test_names = {t.name for t, _s in pairs}
        for test, symbol in pairs:
            if symbol == exclude or symbol not in exact_names:
                continue
            if "_" not in symbol and \
                    f"test_{symbol}" not in test_names:
                continue
            if not (symbol_relevant(symbol)
                    or f"test_{symbol}" in test_names):
                continue
            if any(item_tested(copy, table) for copy in
                   table["executable"].get(symbol, [])):
                return True
        return False

    def exact_blocks(symbol):
        _exact, clear = exact_definition()
        if clear is None or symbol == clear[2].name:
            return False
        table = definition_table(known_code, known_tests)
        return symbol not in table["test_named"]

    def absent_counterpart(item, table):
        """Absent asserted prefix variant of an exact sibling.

        An untested exact-docstring sibling must not mask a
        test-named asserted absent prefix variant
        (rstrip/rstrip_iter style). Directional and
        tested-sibling extensions were reverted 22 Dec 2026:
        no dev gain (identical-docstring gold has no asserting
        test in dev), a supported false fire on list/list_paths,
        and final pooled fell one case for the untested form.
        """
        if "exact_variant_missing" in DISABLED_RULES:
            return None
        # Property exact sibling (sanic protocol/debug):
        # asserted ServerProtocol/set_debug are related
        # names, not missing variants of a property.
        if "@property" in item.text:
            return None
        # Fresh dev7b (22 Dec 2026): untested exact sibling
        # execute/create_unique_constraint/_InfoBackup masked
        # absent asserted batch_execute/
        # batch_create_unique_constraint/Info. The absent
        # symbol need not be test-named when one name's tokens
        # contain the other's as a contiguous run with extra
        # token(s) and the absent symbol is requirement
        # relevant (or test-named, the original form).
        item_tokens = words(item.name)
        for symbol in table["asserted_by"]:
            if symbol[:1].isupper() \
                    or symbol == item.name \
                    or symbol in table["by_name"] \
                    or identity_exists(symbol):
                continue
            tokens = words(symbol)
            if not tokens or not item_tokens \
                    or tokens == item_tokens:
                continue
            # Asserted absent variant must strictly contain
            # sibling tokens unless test-named (original
            # prefix form); shorter asserted tokens (get,
            # literal) are ordinary calls inside missing-test
            # gold (fresh7b alembic false fires).
            if symbol in table["test_named"] \
                    and len(tokens) < len(item_tokens):
                # Original prefix form only (rstrip in
                # rstrip_iter); suffix token hooks in
                # deregister_hook is not a variant.
                if item_tokens[:len(tokens)] != tokens:
                    continue
                short, long_ = tokens, item_tokens
            elif len(tokens) > len(item_tokens):
                short, long_ = item_tokens, tokens
            else:
                continue
            # Prefixed variant only (batch_execute): item
            # tokens are the suffix. Suffixed compounds
            # (set_policy over set, check_call over check)
            # are ordinary related names, not missing
            # variants (dev requests false fires).
            contained = long_[-len(short):] == short \
                or (symbol in table["test_named"]
                    and len(tokens) < len(item_tokens))
            if not contained:
                continue
            # Variant itself must be requirement relevant:
            # mssql_drop_check over check is a config option
            # name, match 1/3, not a missing variant.
            if symbol in table["test_named"] \
                    or symbol_match(symbol, req_words) >= 0.5:
                return symbol
        # Referenced variant (fresh dev7b): absent gold has no
        # asserting test, but code still references it in the
        # exact sibling's file (register_operation string
        # "batch_execute" beside execute) or through its
        # module qualifier (inspectutils.Info( beside
        # _InfoBackup). A dangling token-containment variant
        # referenced that way is missing code, not sibling
        # identity. Defined/external names fail open.
        stem = item.path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        for chunk in known_code:
            # Quoted registration names ("batch_execute") count
            # corpus-wide; call references need same file or
            # module qualifier (above).
            # Prefilter: prefixed variant contains
            # _<item name>; qualified variant needs stem.
            if not re.search(
                    r"[A-Za-z0-9]+_" + re.escape(item.name)
                    + r"\b", chunk.text) \
                    and (not stem
                         or f"{stem}." not in chunk.text):
                continue
            # Docstring prose is not a reference
            # (current_timestamp() in a MySQL docstring).
            body = re.sub(
                r"(?ms)^docstring .*?(?=^(?:calls |methods |"
                r"attributes |bases |imports |def |class |@))",
                "", chunk.text)
            body = re.sub(
                r"(?s)(def [^\n]*\n\s*)\"\"\".*?\"\"\"",
                r"\1", body, count=1)
            qualified = re.findall(
                re.escape(stem)
                + r"\.([A-Za-z_][A-Za-z0-9_]*)\s*\(",
                body) if stem else []
            names = [(name, True) for name in qualified]
            if chunk.path == item.path:
                names += [(name, False) for name in re.findall(
                    r"(?:\.|\b)([A-Za-z_][A-Za-z0-9_]*)\s*\(",
                    body)]
            names += [(name, False) for name in re.findall(
                r"['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]",
                body)]
            imported = {name.rsplit(".", 1)[-1]
                        for line in chunk.text.splitlines()
                        if line.startswith("imports ")
                        for name in line.split()[1:]}
            # Parser metadata: class chunk methods/calls lines
            # list referenced names without quotes
            # (CreateUniqueConstraintOp methods ... 
            # batch_create_unique_constraint).
            for line in chunk.text.splitlines():
                if line.startswith(("methods ", "calls ")):
                    names += [(name, False)
                              for name in line.split()[1:]]
            for symbol, is_qualified in names:
                if symbol == item.name or len(symbol) < 3 \
                        or symbol in table["by_name"] \
                        or symbol in imported \
                        or identity_exists(symbol):
                    continue
                tokens = words(symbol)
                if not tokens or tokens == item_tokens:
                    continue
                # Same-file reference: absent variant must
                # strictly contain the sibling tokens
                # (batch_execute over execute); a shorter
                # referenced token (get, literal) is ordinary
                # code inside the gold, not a missing variant
                # (fresh7b alembic missing-test false fires).
                # Module-qualified reference may be shorter
                # (inspectutils.Info over _InfoBackup).
                if is_qualified and item.name.startswith("_"):
                    # Private sibling (_InfoBackup) must not
                    # mask public qualified variant (Info);
                    # public sibling + shorter qualified call
                    # (config.get) is ordinary code.
                    short, long_ = sorted(
                        (tokens, item_tokens), key=len)
                elif is_qualified and len(tokens) > len(item_tokens):
                    short, long_ = item_tokens, tokens
                elif is_qualified:
                    continue
                elif len(tokens) > len(item_tokens):
                    short, long_ = item_tokens, tokens
                else:
                    continue
                # Prefixed variant only, as asserted form:
                # item token in the middle (db_x2_check_q)
                # or suffixed compound is not missing.
                if (long_[-len(short):] == short
                        and symbol_match(symbol, req_words) >= 0.5) \
                        or (is_qualified
                            and item.name.startswith("_")
                            and long_[:len(short)] == short):
                    return symbol
        return None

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
        if exact_presence_guard(item.name, picked_only=True):
            # Presence first: asserted executable gold exists;
            # exact sibling is not missing-test (dev requests
            # add_dict_to_cookiejar vs cookiejar_from_dict).
            return None
        tested = item_tested(item, table)
        if not tested:
            symbol = absent_counterpart(item, table)
            if symbol is not None:
                state_holder[0] = "NOT_FOUND"
                return finding(
                    "contradicted",
                    f"definition table: criterion test "
                    f"asserts {symbol} but no executable "
                    f"definition exists; exact-docstring "
                    f"variant {item.name} is not "
                    f"implementation",
                    2.0, axes("contradicted", "contradicted",
                              "contradicted", "supported"))
        state_holder[0] = "SAME"
        return finding(
            "supported" if tested else "contradicted",
            f"definition table: exact-docstring executable "
            f"definition {item.name} implements the "
            f"requirement; criterion test "
            + ("asserts it" if tested
               else "does not assert it"),
            exact_margin_raw(), axes("supported", "supported",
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

    def intentional_noop_test(test, symbol):
        """Test proves a hook default is meant to do nothing.

        Burned ledger 2026-12-21 (gunicorn/uvicorn): config
        hook defaults post_request/nworkers_changed and protocol
        callback eof_received are intentional no-op extension
        points. Their tests either replace the hook with a
        custom callable (c.set("post_request", custom), then
        assert the custom result) or assert the no-op itself
        (test_eof_received_is_a_no_op, assert call is None).
        That is correct behaviour, not a stub implementation,
        and it hijacked 7/8 gunicorn missing-code cases as
        contradicted. Diagnostic on dev+burned limit-40 repos:
        gold contradicted stub best candidate 51/51 had neither
        form; every hook hijack best candidate had one. Exclude
        only this test-symbol pair; another test asserting real
        behaviour for the same symbol still counts.
        """
        if re.search(r"no_?op", test.name):
            return True
        # Multiline/nested form (fresh dev2 22 Dec 2026, pyjwt
        # redirect_request): assert (handler.redirect_request(
        # mock.Mock(), ...) is None) proves the return-None
        # override is the intended behaviour. The single-line
        # pattern missed nested calls, so the sole asserted
        # stub hijacked unrelated missing-code cases.
        if re.search(re.escape(symbol)
                     + r"\((?:[^()]|\([^()]*\))*\)\s+is\s+None",
                     test.text, flags=re.S):
            # Mixed assertions (fresh dev4 h11
            # maybe_extract_next_line): None for incomplete
            # input plus a real value for complete input is a
            # criterion test, not a no-op proof. Only an
            # all-None assertion set is intentional noop.
            if re.search(
                    r"assert[^\n]*\b" + re.escape(symbol)
                    + r"\s*\((?:[^()]|\([^()]*\))*\)\s*"
                    r"(?:==|!=|<=|>=|<|>|in\b|not\s+in\b)",
                    test.text, flags=re.S):
                return False
            return True
        if re.search(r"\.set\(\s*[\"']" + re.escape(symbol)
                     + r"[\"']", test.text):
            return True
        return bool(re.search(r"\." + re.escape(symbol)
                              + r"\s*=(?!=)", test.text))

    def intentional_override(item):
        """Empty body is the documented extension point itself.

        Burned starlette ledger 2026-12-21: on_receive carries
        docstring "Override to handle an incoming websocket
        message" and an empty body by design; subclasses supply
        the behaviour. Judging it a stub made a supported case
        contradicted. Gate is narrow: the docstring itself must
        declare override/hook/extension-point semantics and the
        requirement words must come from that docstring, so a
        stub whose docstring promises real behaviour (slugify
        style, no override wording) still counts as a stub.
        """
        if "override_hook" in DISABLED_RULES:
            return False
        match = re.search(r"^docstring (.+)$", item.text,
                          flags=re.M)
        if not match:
            return False
        doc = match.group(1).strip().lower()
        if not re.match(r"(override|hook|callback|extension "
                        r"point|subclasses? (should|must|can) "
                        r"(override|implement))", doc):
            return False
        doc_words = set(words(doc))
        content = {w for w in req_words
                   if w != "req" and not any(c.isdigit()
                                             for c in w)}
        return bool(content) and len(
            content & doc_words) / len(content) >= 0.8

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
                        or symbol == primary.name \
                        or intentional_noop_test(test, symbol):
                    continue
                copies = by_name.get(symbol, [])
                if not copies or not all(is_stub(c) for c in copies) \
                        or all(intentional_override(c)
                               for c in copies):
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
        # Unique asserted stub (fresh dev 22 Dec 2026:
        # jinja2/werkzeug/wtforms/pygments, contradicted
        # 24/27): when exactly one stub in the whole corpus
        # is criterion-asserted, there is no runner-up to
        # confuse it with, so a lower score still identifies
        # it. The three fresh errors scored 0.47-0.67 (test
        # not named test_<symbol>, symbol words absent from
        # the docstring requirement) and were the sole
        # candidate; no non-contradicted fresh case had a
        # candidate at 0.5+. Primary/exact protections above
        # still gate supported cases.
        threshold = 0.4 if len(ranked_c) == 1 else 0.85
        if score < threshold or margin < 0.05 \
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

    # Abstract/overload declarations are interface, not a stub
    # implementation, when an executable copy of the same name
    # exists in the corpus (fresh dev2 22 Dec 2026, pyjwt
    # Algorithm.from_jwk/to_jwk hijacking missing-code cases
    # for unrelated symbols). A sole abstract copy still
    # counts: nothing implements it.
    # Exact-docstring stub identity beats an asserted sibling
    # stub primary (dev click add_source: picked primary was
    # the asserted group/command stub, gold add_source stub
    # with the exact requirement docstring sat in the picks,
    # and obligation was judged on the sibling). Promote the
    # exact stub so the stub verdict below judges it.
    if is_stub(primary):
        _req_seq = _phrase_sequence(requirement.text)
        _test_names = {t.name for t in known_tests}
        if len(_req_seq) >= 3:
            for _item in code_items:
                if _item.name == primary.name \
                        or not is_stub(_item) \
                        or intentional_override(_item):
                    continue
                _doc = _docstring_text(_item)
                # Mutation stubs lose the gold docstring, so a
                # distinctive test-named stub whose symbol
                # words all appear in the requirement is the
                # same identity evidence (test_add_source).
                _test_named = "_" in _item.name and (
                    f"test_{_item.name}" in _test_names
                    ) and symbol_match(
                        _item.name, req_words) >= 0.99
                if _test_named or (_doc and len(
                        req_words & _content(_doc))
                        / max(len(req_words), 1) >= 0.6
                        and _longest_phrase(
                            _req_seq,
                            _phrase_sequence(_doc))
                        / len(_req_seq) >= 1.0):
                    primary = _item
                    primary_asserted = any(
                        resolves_to(s, primary.name)
                        and identity_test(t, primary)
                        for t, s in asserted)
                    break
    declaration_stub = is_stub(primary) and (
        "@abstractmethod" in primary.text
        or "@overload" in primary.text) and any(
            i.name == primary.name and not is_stub(i)
            for i in known_code)
    if "stub_primary" not in DISABLED_RULES and is_stub(primary) \
            and not declaration_stub \
            and not intentional_override(primary) and (
            primary_asserted
            or requirement.id in primary.text
            or exact_symbol(primary)):
        # Symbol exists and is traced by identity (criterion test,
        # req-id, or the requirement naming the exact symbol), but
        # an empty/return-None/NotImplemented body does not
        # implement the requirement. Coverage alone is not a link:
        # a genuinely empty no-op (nolog) or a distractor stub
        # sharing subject words must not become the verdict.
        # Obligation is corpus evidence, not pick evidence: a
        # criterion test asserting the stub symbol counts even
        # when retrieval did not pick it (dev click add_source
        # after header-prose symbols were removed; the plain
        # assertion test was in the known corpus, unpicked).
        tested = primary_asserted or any(
            resolves_to(symbol, primary.name)
            and (identity_test(test, primary)
                 or test.name == f"test_{primary.name}")
            for test in known_tests
            for symbol in criterion_symbols(test))
        return finding("contradicted",
                       "linked code is a stub (empty, return None or "
                       "NotImplemented), behaviour not implemented",
                       2.1, axes("supported", "contradicted",
                                 "supported" if tested else "contradicted",
                                 "supported"))

    coverage = primary_coverage
    # Identity-first arbitration (fresh dev4 ledger 2026-12-22):
    # the three lexical gates below (unlinked, subject-absent,
    # action-absent) returned unresolved before the identity
    # scans further down could arbitrate, so segno
    # invert_row_bits and requests-toolbelt dump_response/
    # request stayed unresolved although an asserted absent/
    # stub identity was in the corpus. Child signal audit on
    # 691 dev cases: asserted-stub signal 107/107 contradicted
    # gold, strong asserted non-executable 20/20 gold,
    # referenced-absent 12/14 missing gold. The gates now
    # record a pending unresolved and defer: identity scans
    # decide first, and the pending verdict returns only when
    # no scan fires and support would otherwise be claimed.
    # Gates-off ablation on dev+fresh+fresh2+fresh3+fresh4+
    # fresh4b (691 cases): +5 exact, no loss in any set.
    pending_lexical = None
    linked = (primary_asserted
              or any(resolves_to(s, primary.name) for s in called)
              or (limit is not None and _code_rule(primary)[0] == limit
                  and coverage >= 0.1))
    if "unlinked" not in DISABLED_RULES and not linked and coverage < 0.12:
        pending_lexical = finding(
            "unresolved",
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
        if pending_lexical is None:
            pending_lexical = finding(
                "unresolved",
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
            if pending_lexical is None:
                pending_lexical = finding(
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
    if unit_limit and pending_lexical is None \
            and "unit_limit" not in DISABLED_RULES:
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
    if code_clash and pending_lexical is None \
            and "code_clash" not in DISABLED_RULES:
        # Code breaks the contract; the requirement stays authoritative.
        # Stub-identity deferral of this clash was reverted
        # 22 Dec 2026: scenarios 195/196 to 196/196 and dev/
        # burned neutral, but final pooled fell one case
        # (378 to 377), so it was not kept.
        return finding("contradicted",
                       "code threshold/polarity differs from requirement",
                       2.0, axes("supported", "contradicted",
                                 "contradicted", "supported"))
    if pending_lexical is None and "stale_test" not in DISABLED_RULES and own_asserts and limit is not None and sign_above is not None:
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
                 and not intentional_override(i)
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
                     if s in stub_names
                     and not intentional_noop_test(test, s)]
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


    def dangling_reference_identity():
        if "dangling_reference" in DISABLED_RULES:
            return None
        """Absent symbol still called through an attribute.

        Burned ledger 2026-12-21 (sanic register_futures/head):
        the definition was removed but corpus code still calls
        self.register_futures(...) and tests still decorate
        with @app.head(...), while a sibling (register, get/post
        route decorators) satisfied the requirement text and no
        criterion test asserted the gold symbol. A dangling
        attribute reference is identity evidence a sibling
        cannot mask: the requirement names the symbol (its
        words contiguous, register futures, or the single word
        capitalised, HEAD), no definition exists in the corpus,
        and no exact-docstring definition implements the
        requirement. Diagnostic on dev-large (386) + burned4
        (118): this gate fired only on the two burned
        missing-code errors and one already-correct missing
        case (boltons pdb_on_exception via post_mortem), never
        on supported/missing-test/contradicted cases; vague
        requirements return before this scan. CamelCase class
        names (CookieJar) are excluded by the snake_case
        candidate form, and an exact-docstring definition
        present fails open (presence first).
        """
        if structural_exact or len(known_code) < 50:
            return None
        if exact_presence_guard():
            return None

        def attribute_present(cand):
            """Inheritance/dynamic attribute presence, fail open.

            False-fire audit 2026-12-21: dev-large + burned4
            dangling fires were 3, all true missing-code, none
            false. But an attribute can be present with no def
            chunk: assigned on the caller/receiver class chain
            (self.x = handler, Class.x = ..., class x =
            factory()), bound by alias/setattr/__dict__/globals
            there, synthesised by __getattr__/__getattribute__/
            __init_subclass__ on the caller class or an
            ancestor, inherited from a base outside the corpus,
            or provided by an explicitly constructed external
            receiver. Presence is scoped to that class chain:
            an unrelated self.head = head in a Request class
            does not provide Routes.head, and a class chunk
            methods list is not presence (the mutation corpus
            keeps the list after removing the method chunk).
            Ancestors inside the corpus with no dynamic marker
            keep absence statically closed (sanic Blueprint
            extends in-corpus BaseSanic; register_futures
            still fires). Benign external bases (object,
            Generic, Protocol, ABC, Exception, Enum) do not
            synthesise arbitrary attributes.
            """
            esc = re.escape(cand)
            classes = {}
            for item in known_code:
                # Class chunks carry methods/bases/attributes,
                # never a def line for their own name; an empty
                # class chunk is header only, still a class.
                if item.id.split(":", 1)[-1].rsplit(".", 1)[-1] \
                        == item.name and not re.search(
                            r"(?m)^\s*(?:async\s+)?def\s+"
                            + re.escape(item.name)
                            + r"\s*(?:\(|\[)",
                            item.text):
                    classes.setdefault(item.name, []).append(item)
            benign = {"object", "Generic", "Protocol", "ABC",
                      "ABCMeta", "Exception", "BaseException",
                      "Enum", "IntEnum", "StrEnum", "TypedDict",
                      "NamedTuple"}
            dynamic = ("__getattr__", "__getattribute__",
                       "__init_subclass__")

            def bases_of(chunk):
                m = re.search(r"(?m)^bases\s+([^\n]*)",
                              chunk.text)
                # Generic[config_type, ctx_type]: subscript
                # parameters are not base classes.
                if not m:
                    return []
                cleaned = re.sub(r"\[[^\]]*\]", " ", m.group(1))
                return [b for b in re.findall(
                    r"[A-Za-z_]\w*", cleaned)
                    if b not in benign]

            def ancestors(name, seen=None):
                seen = set() if seen is None else seen
                for chunk in classes.get(name, []):
                    for base in bases_of(chunk):
                        if base not in seen:
                            seen.add(base)
                            ancestors(base, seen)
                return seen

            def class_open(name, seen=None):
                """Dynamic/external presence on this class chain."""
                seen = set() if seen is None else seen
                if name in seen:
                    return False
                seen.add(name)
                for item in known_code:
                    suffix = item.id.split(":", 1)[-1]
                    parts = suffix.split(".")
                    if len(parts) >= 2 and parts[-2] == name \
                            and parts[-1] in dynamic:
                        return True
                for chunk in classes.get(name, []):
                    m = re.search(
                        r"(?m)^attributes\s+([^\n]*)", chunk.text)
                    if m and cand in m.group(1).split():
                        return True
                    for base in bases_of(chunk):
                        if base not in classes:
                            return True  # external base
                        if class_open(base, seen):
                            return True
                return False

            callers = [i for i in known_code + known_tests
                       if f".{cand}(" in i.text]
            caller_classes, receiver_classes = set(), set()
            if primary is not None:
                _parts = primary.id.split(":", 1)[-1].split(".")
                if len(_parts) >= 2:
                    # Sibling primary class (Routes.get for a
                    # missing Routes.head decorator): its class
                    # attribute bindings are presence there.
                    caller_classes.add(_parts[-2])
            for item in callers:
                parts = item.id.split(":", 1)[-1].split(".")
                if len(parts) >= 2:
                    caller_classes.add(parts[-2])
                for receiver in re.findall(
                        r"([A-Za-z_]\w*)\." + esc + r"\s*\(",
                        item.text):
                    if receiver in ("self", "cls"):
                        continue
                    m = re.search(
                        r"\b" + re.escape(receiver)
                        + r"\s*=\s*([A-Za-z_]\w*)\s*\(",
                        item.text)
                    if m:
                        if m.group(1) not in classes:
                            return True  # external receiver type
                        receiver_classes.add(m.group(1))
            relevant = set(caller_classes) | receiver_classes
            for name in list(relevant):
                relevant |= ancestors(name)
            # Descendants: assignment in a subclass __init__
            # provides the attribute on subclass instances.
            for name in classes:
                if relevant & ancestors(name):
                    relevant.add(name)
            if any(class_open(name) for name in
                   caller_classes | receiver_classes):
                return True
            caller_paths = {i.path for i in callers}
            # Alias binding in a caller module is presence.
            if any(re.search(r"(?m)^alias\s+" + esc + r"\s*=",
                             item.text)
                   for item in known_code
                   if item.path in caller_paths):
                return True
            for item in known_code:
                parts = item.id.split(":", 1)[-1].split(".")
                enclosing = parts[-2] if len(parts) >= 2 else None
                # Module attribute binding: receiver is the
                # module itself (blueprints.register_futures).
                m = re.search(r"(?m)^attributes\s+([^\n]*)",
                              item.text)
                if m and cand in m.group(1).split() and (
                        item.name in relevant
                        or any(f"{_stem(item.path)}.{cand}("
                               in c.text for c in callers)):
                    return True
                for receiver in re.findall(
                        r"([A-Za-z_]\w*)\." + esc
                        + r"\s*(?::[^=\n]+)?=(?!=)", item.text):
                    if receiver in ("self", "cls"):
                        if enclosing in relevant:
                            return True
                    elif receiver in relevant:
                        return True
                for target in re.findall(
                        r"setattr\s*\(\s*([A-Za-z_]\w*)\s*,"
                        r"\s*['\"]" + esc + r"['\"]", item.text):
                    if target in ("self", "cls"):
                        if enclosing in relevant:
                            return True
                    elif target in relevant:
                        return True
                if re.search(
                        r"(?:__dict__|globals\(\)|locals\(\)"
                        r"|vars\([^)]*\))\s*\[\s*['\"]"
                        + esc + r"['\"]\s*\]\s*=", item.text) \
                        and (enclosing in relevant
                             or item.path in caller_paths):
                    return True
            for item in callers:
                # Module-level __getattr__ in the caller module
                # synthesises module attributes dynamically.
                if any(i.name == "__getattr__"
                       and i.path == item.path
                       and "." not in i.id.split(":", 1)[1]
                       for i in known_code):
                    return True
            return False

        _scan = {}

        def _dangling_scan():
            """One-pass corpus sets for dangling candidates.

            Per-candidate regex scans over every chunk made
            burned4 time out; sets are built once per decide
            call, only when a candidate reaches this scan.
            """
            if _scan:
                return _scan
            code_text = "\n".join(i.text for i in known_code)
            test_text = "\n".join(i.text for i in known_tests)
            text = code_text + "\n" + test_text
            bound = set()
            for line in text.splitlines():
                if line.startswith("imports "):
                    bound |= {t.rsplit(".", 1)[-1]
                              for t in line.split()[1:]}
                elif line.startswith(("attributes ",
                                      "constants ")):
                    bound |= set(re.findall(r"[A-Za-z_]\w*",
                                            line))
                elif line.startswith("alias "):
                    bound.add(line.split()[1])
            for targets in re.findall(
                    r"(?m)^\s*([A-Za-z_][\w,\s]*?)"
                    r"(?::[^=\n]+)?=(?!=)", text):
                bound |= {t.strip() for t in targets.split(",")}
            for sig in re.findall(
                    r"def\s+\w+\s*(?:\[[^\]]*\])?\s*\(([^)]*)\)",
                    text, re.S):
                for param in sig.split(","):
                    bound.add(param.strip().lstrip("*").split(
                        "=")[0].split(":")[0].strip())
            for params in re.findall(r"lambda\s*([^:]*):", text):
                for param in params.split(","):
                    bound.add(param.strip().lstrip("*").split(
                        "=")[0].strip())
            for targets in re.findall(
                    r"\bfor\s+([\w,\s]+?)\s+in\b", text):
                bound |= {t.strip() for t in targets.split(",")}
            bound |= set(re.findall(r"\bas\s+([A-Za-z_]\w*)",
                                    text))
            for names in re.findall(
                    r"\b(?:global|nonlocal)\s+([^#\n]+)", text):
                bound |= set(re.findall(r"[A-Za-z_]\w*", names))
            for names in re.findall(
                    r"(?m)^\s*(?:from\s+[\w.]+\s+)?import\s+"
                    r"([^#\n]+)", text):
                bound |= set(re.findall(r"[A-Za-z_]\w*", names))
            bound |= set(re.findall(
                r"(?:globals|locals|vars)\s*\([^)]*\)"
                r"\s*\[\s*['\"]([A-Za-z_]\w*)['\"]\s*\]\s*=",
                text))
            bound |= set(re.findall(
                r"setattr\s*\([^)]*['\"]([A-Za-z_]\w*)['\"]",
                text))
            import_refs = {}
            for item in known_code + known_tests:
                for line in item.text.splitlines():
                    if line.startswith("imports "):
                        for token in line.split()[1:]:
                            import_refs.setdefault(
                                token.rsplit(".", 1)[-1],
                                set()).add((token, item.path))
            export_paths = {}
            for item in known_code:
                for line in item.text.splitlines():
                    if line.startswith("exports "):
                        for token in line.split()[1:]:
                            export_paths.setdefault(
                                token, set()).add(item.path)
            patch_refs = {}
            for mod, leaf in re.findall(
                    r"(?:patch|setattr)\s*\(\s*['\"]([\w.]+)"
                    r"\.([a-z_][a-z0-9_]*)['\"]", text):
                patch_refs.setdefault(leaf, set()).add(mod)
            patch_object_refs = {}
            for item in known_code + known_tests:
                if "patch.object" not in item.text and \
                        "monkeypatch." not in item.text:
                    continue
                imported = set()
                for line in item.text.splitlines():
                    if line.startswith("imports "):
                        imported |= set(line.split()[1:])
                for m in re.finditer(
                        r"(?:patch\.object|monkeypatch\."
                        r"(?:setattr|delattr))\s*\(\s*"
                        r"([A-Za-z_][\w.]*)\s*,\s*['\"]"
                        r"([a-z_][a-z0-9_]*)['\"]", item.text):
                    # create=True / raising=False tolerate a
                    # missing attribute: not dangling evidence.
                    tail = item.text[m.end():m.end() + 160]
                    if re.search(r"create\s*=\s*True|raising"
                                 r"\s*=\s*False", tail):
                        continue
                    patch_object_refs.setdefault(
                        m.group(2), set()).add(
                        (m.group(1), frozenset(imported)))
            # Bare value references (not calls): passed as an
            # argument, keyword/default value, in a literal,
            # returned, or used as a bare decorator. A removed
            # definition still referenced this way is a
            # NameError at runtime, same dangling class as a
            # bare call. Underscore names only: candidates are
            # 2-4 word n-grams, always underscored.
            bare_refs = set()
            for m in re.finditer(
                    r"(?:[(,]\s*|=\s*|[\[{]\s*|\breturn\s+"
                    r"|(?:^|\n)\s*@)"
                    r"([a-z_][a-z0-9_]*_[a-z0-9_]*)"
                    r"(?=\s*(?:[,)\]}]|\n|;|$))", text):
                bare_refs.add(m.group(1))
            _scan.update(
                bare_refs=bare_refs,
                patch_object_refs=patch_object_refs,
                patch_refs=patch_refs,
                export_paths=export_paths,
                import_refs=import_refs,
                bare_calls=set(re.findall(
                    r"(?<![\w.])([a-z_][a-z0-9_]*)\s*\(", text)),
                attr_code=set(re.findall(
                    r"\.([a-z_][a-z0-9_]*)\s*\(", code_text)),
                attr_test=set(re.findall(
                    r"\.([a-z_][a-z0-9_]*)\s*\(", test_text)),
                bound=bound,
                getattr_paths={i.path for i in known_code
                               if i.name == "__getattr__"
                               and "." not in
                               i.id.split(":", 1)[1]},
                receiver_classes={})
            for receiver, cls in re.findall(
                    r"\b([A-Za-z_]\w*)\s*=\s*([A-Z]\w*)\s*\(",
                    text):
                _scan["receiver_classes"].setdefault(
                    receiver, set()).add(cls)
            return _scan

        def bare_present(cand, callers):
            """Binding/dynamic presence for a bare-name call.

            Extension diagnostic 2026-12-21 (dev-large 386 +
            burned4 118, snake candidates only): a free bare
            call (default_user_agent() inside its sibling
            caller, definition removed) fired only on 1
            missing-code case and no supported/missing-test/
            contradicted case; parameter/local/imported bare
            calls (object_type, max_len, range_string) are
            bound, not dangling. Fail open on any binding of
            the name anywhere in the corpus (import, parameter,
            assignment, for/with/except/lambda/global binding,
            attributes/constants line), star import or module
            __getattr__ in a caller module, or dynamic
            globals/setattr binding. A keyword argument named
            like the candidate is not a binding. An alias
            target naming the candidate is another dangling
            reference, not presence.
            """
            scan = _dangling_scan()
            if cand in scan["bound"]:
                return True
            for item in callers:
                if ".*" in item.text or re.search(
                        r"import\s+\*", item.text):
                    return True  # star import may bind it
                if re.search(r"\bexec\s*\(", item.text):
                    return True
                if item.path in scan["getattr_paths"]:
                    return True
            return False

        def test_receiver_known(cand):
            """Test attribute call receiver is in-corpus identity.

            Extension diagnostic 2026-12-21: an attribute call
            only in tests (@cli.result_callback(), definition
            removed) fired only on 1 dev-large missing-code
            case, no other scenario. An unknown fixture
            receiver could be an external library object, so
            accept only self/cls, a module-stem receiver, a
            receiver assigned an in-corpus class, or a sibling
            primary inside a class (the removed method's class
            is the receiver's class).
            """
            esc = re.escape(cand)
            stems = {_stem(i.path) for i in known_code}
            classes = {i.name for i in known_code
                       if i.name[:1].isupper()}
            if primary is not None:
                parts = primary.id.split(":", 1)[-1].split(".")
                if len(parts) >= 2 and parts[-2] in classes:
                    return True
            scan = _dangling_scan()
            for item in known_tests:
                if f".{cand}(" not in item.text:
                    continue
                for receiver in re.findall(
                        r"([A-Za-z_]\w*)\." + esc + r"\s*\(",
                        item.text):
                    if receiver in ("self", "cls") \
                            or receiver in stems:
                        return True
                    if scan["receiver_classes"].get(
                            receiver, set()) & classes:
                        return True
            return False

        def dangling_import(cand):
            """Internal from-import of an absent symbol.

            Diagnostic 2026-12-21 (dev-large 386 + burned4
            118): a from-import naming a requirement candidate
            fired only on vague cases (requirement names the
            symbol itself, handled earlier) and one
            contradicted case (functools.total_ordering
            re-exported by boltons.funcutils). So accept only
            a statically closed internal import: relative
            import, or absolute module path matching a corpus
            file and not stdlib, whose source module has no
            definition, alias, assignment, star import,
            module __getattr__ or dynamic binding of the
            candidate. External/unknown modules fail open.
            """
            esc = re.escape(cand)
            code_paths = {i.path for i in known_code}
            for token, importer in _dangling_scan()[
                    "import_refs"].get(cand, ()):
                source_paths = set()
                if token.startswith("."):
                    level = len(token) - len(token.lstrip("."))
                    parts = token[level:].split(".")
                    module = parts[:-1]
                    base = importer.split("/")[:-1]
                    if level > 1:
                        base = base[:-(level - 1)] \
                            if level - 1 <= len(base) else []
                    prefix = "/".join(base + module)
                    source_paths = {
                        (prefix + ".py") if prefix else "",
                        (prefix + "/__init__.py").lstrip("/")}
                else:
                    parts = token.split(".")
                    module = parts[:-1]
                    if not module or module[0] in \
                            sys.stdlib_module_names:
                        continue
                    suffix = "/".join(module)
                    source_paths = {
                        p for p in code_paths
                        if p == suffix + ".py"
                        or p.endswith("/" + suffix + ".py")
                        or p == suffix + "/__init__.py"
                        or p.endswith("/" + suffix
                                      + "/__init__.py")}
                source = [i for i in known_code
                          if i.path in source_paths]
                if not source:
                    continue
                present = False
                for item in source:
                    if item.name in (cand, "__getattr__") and \
                            "." not in item.id.split(":", 1)[1]:
                        present = True
                    if re.search(r"(?m)^alias\s+" + esc + r"\s*=",
                                 item.text) or re.search(
                            r"(?m)^(?:attributes|constants)\b.*\b"
                            + esc + r"\b", item.text) or re.search(
                            r"(?m)^imports\b.*(?:\.\*(?=\s|$)|\b"
                            + esc + r"\b)", item.text) or re.search(
                            r"(?m)^\s*" + esc
                            + r"\s*(?::[^=\n]+)?=(?!=)",
                            item.text) or re.search(
                            r"\bexec\s*\(|setattr\s*\([^)]*['\"]"
                            + esc + r"['\"]|(?:globals|locals|vars)"
                            r"\s*\([^)]*\)\s*\[\s*['\"]" + esc
                            + r"['\"]\s*\]\s*=", item.text):
                        present = True
                if not present:
                    return True
            return False

        def dangling_export(cand):
            """__all__ export with no binding in its module.

            Next class 2026-12-21 (dev/burned only): definition
            removed while the module __all__ still lists the
            symbol and a sibling satisfies the requirement text.
            Accept only a statically closed module: no
            definition, alias, import, assignment, attributes/
            constants binding, star import, module __getattr__
            or dynamic binding of the candidate in the exporting
            module. Any of those fails open (re-export/dynamic
            presence). Candidate already excluded when a
            definition exists anywhere in the corpus.
            """
            esc = re.escape(cand)
            for path in _dangling_scan()["export_paths"].get(
                    cand, ()):
                present = False
                for other in known_code:
                    if other.path != path:
                        continue
                    if other.name in (cand, "__getattr__") and \
                            "." not in other.id.split(":", 1)[1]:
                        present = True
                    if re.search(r"(?m)^alias\s+" + esc + r"\s*=",
                                 other.text) or re.search(
                            r"(?m)^(?:attributes|constants)\b.*\b"
                            + esc + r"\b", other.text) or re.search(
                            r"(?m)^imports\b.*(?:\.\*(?=\s|$)|\b"
                            + esc + r"\b)", other.text) or re.search(
                            r"(?m)^\s*" + esc
                            + r"\s*(?::[^=\n]+)?=(?!=)",
                            other.text) or re.search(
                            r"\bexec\s*\(|setattr\s*\([^)]*['\"]"
                            + esc + r"['\"]|(?:globals|locals|vars)"
                            r"\s*\([^)]*\)\s*\[\s*['\"]" + esc
                            + r"['\"]\s*\]\s*=", other.text):
                        present = True
                if not present:
                    return True
            return False

        def dangling_patch(cand):
            """Mock patch string target in a closed module.

            Next class 2026-12-21 (dev/burned only): definition
            removed while a test still patches it by dotted
            string (patch("pkg.billing.compute_invoice") or
            monkeypatch.setattr("pkg.billing.compute_invoice",
            ...)) and a sibling satisfies the requirement text.
            Diagnostic on dev-large (386) + burned4 (118):
            this signal fired on no case in any scenario, so
            no false-fire class there. Accept only a module
            path matching a corpus file, not stdlib, whose
            source module is statically closed (no definition,
            alias, import, assignment, attributes/constants
            binding, star import, module __getattr__ or dynamic
            binding). External, unknown and class-qualified
            targets fail open.
            """
            esc = re.escape(cand)
            code_paths = {i.path for i in known_code}
            for mod in _dangling_scan()["patch_refs"].get(
                    cand, ()):
                if mod.split(".")[0] in sys.stdlib_module_names:
                    continue
                suffix = "/".join(mod.split("."))
                source = [i for i in known_code
                          if i.path == suffix + ".py"
                          or i.path.endswith("/" + suffix + ".py")
                          or i.path == suffix + "/__init__.py"
                          or i.path.endswith(
                              "/" + suffix + "/__init__.py")]
                if not source:
                    continue
                present = False
                for other in source:
                    if other.name in (cand, "__getattr__") and \
                            "." not in other.id.split(":", 1)[1]:
                        present = True
                    if re.search(r"(?m)^alias\s+" + esc + r"\s*=",
                                 other.text) or re.search(
                            r"(?m)^(?:attributes|constants)\b.*\b"
                            + esc + r"\b", other.text) or re.search(
                            r"(?m)^imports\b.*(?:\.\*(?=\s|$)|\b"
                            + esc + r"\b)", other.text) or re.search(
                            r"(?m)^\s*" + esc
                            + r"\s*(?::[^=\n]+)?=(?!=)",
                            other.text) or re.search(
                            r"\bexec\s*\(|setattr\s*\([^)]*['\"]"
                            + esc + r"['\"]|(?:globals|locals|vars)"
                            r"\s*\([^)]*\)\s*\[\s*['\"]" + esc
                            + r"['\"]\s*\]\s*=", other.text):
                        present = True
                if not present:
                    return True
            return False

        def dangling_patch_object(cand):
            """Object-form patch string target in closed module.

            Next class 2026-12-21 (dev/burned only): definition
            removed while a test still patches it by object
            form (patch.object(billing, "compute_invoice"),
            monkeypatch.setattr(billing, "compute_invoice",
            fake) or monkeypatch.delattr(...)) and a sibling
            satisfies the requirement text. Diagnostic on
            dev-large (386) + burned4 (118): this signal fired
            only on 1 vague case (handled earlier), never on
            supported/missing-test/contradicted/missing-code;
            bare-reference had a supported false fire and was
            not implemented. Accept only a module receiver
            imported in the calling chunk whose path/stem
            matches a corpus file, is not stdlib, and whose
            source module is statically closed (no definition,
            alias, import, assignment, attributes/constants
            binding, star import, module __getattr__ or
            dynamic binding). Unknown, class and instance
            receivers fail open; create=True / raising=False
            refs are excluded in the scan.
            """
            esc = re.escape(cand)
            for receiver, imported in _dangling_scan()[
                    "patch_object_refs"].get(cand, ()):
                parts = receiver.split(".")
                if parts[0] in sys.stdlib_module_names:
                    continue
                if len(parts) > 1:
                    suffix = "/".join(parts)
                    source = [i for i in known_code
                              if i.path == suffix + ".py"
                              or i.path.endswith(
                                  "/" + suffix + ".py")
                              or i.path == suffix + "/__init__.py"
                              or i.path.endswith(
                                  "/" + suffix + "/__init__.py")]
                    imported_ok = any(
                        t == parts[0]
                        or t.startswith(parts[0] + ".")
                        or t.lstrip(".").startswith(
                            parts[0] + ".")
                        for t in imported)
                else:
                    source = [i for i in known_code
                              if _stem(i.path) == receiver]
                    imported_ok = any(
                        t == receiver
                        or t.endswith("." + receiver)
                        for t in imported)
                if not source or not imported_ok:
                    continue
                present = False
                for other in source:
                    if other.name in (cand, "__getattr__") and \
                            "." not in other.id.split(":", 1)[1]:
                        present = True
                    if re.search(r"(?m)^alias\s+" + esc + r"\s*=",
                                 other.text) or re.search(
                            r"(?m)^(?:attributes|constants)\b.*\b"
                            + esc + r"\b", other.text) or re.search(
                            r"(?m)^imports\b.*(?:\.\*(?=\s|$)|\b"
                            + esc + r"\b)", other.text) or re.search(
                            r"(?m)^\s*" + esc
                            + r"\s*(?::[^=\n]+)?=(?!=)",
                            other.text) or re.search(
                            r"\bexec\s*\(|setattr\s*\([^)]*['\"]"
                            + esc + r"['\"]|(?:globals|locals|vars)"
                            r"\s*\([^)]*\)\s*\[\s*['\"]" + esc
                            + r"['\"]\s*\]\s*=", other.text):
                        present = True
                if not present:
                    return True
            return False

        raw = [w.lower() for w in
               re.findall(r"[A-Za-z]+", requirement.text)]
        # Natural docstrings insert articles/prepositions inside
        # a symbol name ("compute the invoice total" for
        # compute_invoice_total), so exact contiguous n-grams
        # never generate the candidate. Also scan the sequence
        # with stopwords removed; a candidate still needs a
        # dangling reference and every presence guard below, so
        # widening generation alone cannot fire.
        _stop = {"the", "a", "an", "of", "for", "to", "in",
                 "on", "with", "from", "by", "at", "into",
                 "over", "under", "per", "via"}
        _seqs = [raw, [w for w in raw if w not in _stop]]
        candidates = []
        for size in (4, 3, 2):
            _cands = []
            for _seq in _seqs:
                for i in range(len(_seq) - size + 1):
                    _c = "_".join(_seq[i:i + size])
                    if _c not in _cands:
                        _cands.append(_c)
            for cand in _cands:
                if cand in known_names or cand in known_test_names \
                        or identity_exists(cand):
                    continue
                scan = _dangling_scan()
                # Necessary-condition prefilter: every dangling
                # form below needs a reference in one of these
                # indexes, so skip the expensive per-candidate
                # module scans when none exists.
                if not (cand in scan["import_refs"]
                        or cand in scan["export_paths"]
                        or cand in scan["patch_refs"]
                        or cand in scan["patch_object_refs"]
                        or cand in scan["attr_code"]
                        or cand in scan["attr_test"]
                        or cand in scan["bare_calls"]
                        or cand in scan["bare_refs"]):
                    continue
                if "dangling_import" not in DISABLED_RULES \
                        and dangling_import(cand):
                    candidates.append(cand)
                    continue
                if "dangling_export" not in DISABLED_RULES \
                        and dangling_export(cand):
                    candidates.append(cand)
                    continue
                if "dangling_patch" not in DISABLED_RULES \
                        and dangling_patch(cand):
                    candidates.append(cand)
                    continue
                if "dangling_patch_object" not in \
                        DISABLED_RULES \
                        and dangling_patch_object(cand):
                    candidates.append(cand)
                    continue
                attr_code = cand in scan["attr_code"]
                attr_test = "dangling_test_attr" not in \
                    DISABLED_RULES \
                    and cand in scan["attr_test"] \
                    and test_receiver_known(cand)
                if (attr_code or attr_test) \
                        and not attribute_present(cand):
                    candidates.append(cand)
                    continue
                if "dangling_bare" not in DISABLED_RULES \
                        and cand in scan["bare_calls"]:
                    callers = [item for item in
                               known_code + known_tests
                               if f"{cand}(" in item.text
                               and re.search(r"(?<![\w.])"
                                             + re.escape(cand)
                                             + r"\s*\(", item.text)]
                    if callers and not bare_present(
                            cand, callers):
                        candidates.append(cand)
                        continue
                # Bare value reference: register(compute_invoice),
                # callback=compute_invoice, [compute_invoice],
                # return compute_invoice, @compute_invoice with
                # the definition removed. Diagnostic 2026-12-22
                # (dev-large 386 + burned4 118): this signal
                # fired on no supported/missing-test/
                # contradicted case, only missing-code/vague.
                # Same presence guards as a bare call: any
                # binding, star import, exec or module
                # __getattr__ in a referencing chunk fails open.
                if "dangling_bare_ref" in DISABLED_RULES:
                    continue
                if cand not in scan["bare_refs"]:
                    continue
                referrers = [item for item in
                             known_code + known_tests
                             if cand in item.text]
                if referrers and not bare_present(
                        cand, referrers):
                    candidates.append(cand)
            if candidates:
                break
        if not candidates:
            for upper in re.findall(r"\b[A-Z]{2,}\b",
                                    requirement.text):
                cand = upper.lower()
                if cand in known_names or attribute_present(cand):
                    continue
                pattern = re.compile(
                    r"@[\w.]+\." + re.escape(cand) + r"\s*\(")
                if any(pattern.search(item.text)
                       for item in known_tests + known_code):
                    candidates.append(cand)
                    break
        if not candidates:
            return None
        symbol = candidates[0]
        state_holder[0] = "NOT_FOUND"
        return finding(
            "contradicted",
            f"implementing symbol {symbol} is missing/deleted "
            "(dangling reference in corpus, no "
            "definition); sibling coverage is not implementation",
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
        if best_phrase >= 1.0:
            return None
        if best_coverage < 0.5 and (primary_asserted
                                    or coverage >= 0.72):
            # Low sibling docstring coverage alone is not
            # missing identity when the linked primary is
            # criterion-asserted or strongly covers the
            # requirement (docstring-less implementation).
            # Burned dev ledger 2026-12-21 (starlette/uvicorn/
            # sanic/gunicorn, pre-M-R28): supported/missing-test
            # never had best coverage below 0.5 with phrase
            # below 1.0 (0/207 dev+burned), missing-code did
            # in 16/99, and those weak unasserted siblings were
            # claimed as trace support (S,S,C,S). A weak
            # unasserted sibling with no phrase identity is
            # not implementation evidence.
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
        scored.sort(key=lambda pair: (
            -pair[0],
            -_exact_token(pair[1].name, requirement.text),
            -symbol_match(pair[1].name, req_words)))
        score, item = scored[0]
        second = scored[1][0] if len(scored) > 1 else 0.0
        token_break = len(scored) > 1 and _exact_token(
            item.name, requirement.text) > _exact_token(
            scored[1][1].name, requirement.text)
        if score < 0.6 or (score - second < 0.1
                           and not token_break):
            return None
        table = definition_table(known_code, known_tests)
        tested = item_tested(item, table)
        state_holder[0] = "SAME"
        return finding(
            "supported" if tested else "contradicted",
            f"docstring identity {item.name} implements the "
            "requirement; criterion test "
            + ("asserts it" if tested else "does not assert it"),
            1.6 + min(max(score - second, 0.0), 0.4),
            axes("supported", "supported",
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
                tested = item_tested(item, table)
                if not tested:
                    symbol = absent_counterpart(item, table)
                    if symbol is not None:
                        state_holder[0] = "NOT_FOUND"
                        return finding(
                            "contradicted",
                            f"definition table: criterion test "
                            f"asserts {symbol} but no executable "
                            f"definition exists; exact-docstring "
                            f"variant {item.name} is not "
                            f"implementation",
                            2.0, axes("contradicted",
                                      "contradicted",
                                      "contradicted",
                                      "supported"))
                if not tested and exact_presence_guard(item.name):
                    # Presence first: asserted executable gold
                    # exists; exact sibling is not missing-test.
                    return None
                state_holder[0] = "SAME"
                return finding(
                    "supported" if tested else "contradicted",
                    f"definition table: exact-docstring executable "
                    f"definition {item.name} implements the "
                    f"requirement; criterion test "
                    + ("asserts it" if tested
                       else "does not assert it"),
                    exact_margin_raw(),
                    axes("supported", "supported",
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
            # Single ordinary word asserted in a test is usually
            # a parameter/variable, not missing identity
            # (burned gunicorn peer, starlette websocket,
            # 2026-12-21): it hijacked contradicted/supported
            # verdicts as missing-code. A snake_case symbol, a
            # test named for it, or code-like naming in the
            # requirement (backticks/call) is identity; a plain
            # noun in prose is not.
            if "absent_ordinary" not in DISABLED_RULES \
                    and "_" not in symbol and not named \
                    and not re.search(
                        r"[`(]" + re.escape(symbol) + r"[`(]"
                        r"|\b" + re.escape(symbol) + r"\s*\(",
                        requirement.text):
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

    def near_docstring_identity():
        if "near_docstring" in DISABLED_RULES:
            return None
        """Near-duplicate sibling docstring is not identity.

        Fresh dev3 ledger (2026-12-22): a sibling whose
        docstring differs from the requirement in exactly one
        content token (validate the domain part vs the local
        part) or by a swapped pair (convert a number to a
        string vs convert a string to a number) satisfied the
        requirement textually while the implementing symbol
        was a stub or absent. Audit across dev + fresh +
        fresh2 + fresh3 (437 cases, declared dev only): an
        executable docstring window at Hamming distance one
        (substitution or swap) from the requirement phrase,
        with no exact docstring window anywhere, fired only
        on missing-code (16) and contradicted-code (15),
        never on supported, missing-test or vague. An
        asserted/test-named stub carrying the differing token
        (or sharing the sibling prefix) separated the stub
        cases (13/15, plus isfile by substring) from missing
        (0/16). Presence first: any exact docstring window,
        a structural-exact primary, or a strongly covered
        asserted exact-symbol primary fails open.
        """
        if structural_exact or len(known_code) < 10:
            return None
        if primary_asserted and exact_symbol(primary) \
                and coverage >= 0.85:
            return None
        seq = _phrase_sequence(requirement.text)
        if len(seq) < 4:
            return None
        near = []
        for item in known_code:
            if not _is_function_definition(item):
                continue
            doc = _docstring_text(item)
            if not doc:
                continue
            if len(req_words & _content(doc)) \
                    / max(len(req_words), 1) < 0.5:
                continue
            dseq = _phrase_sequence(doc)
            for start in range(max(1, len(dseq) - len(seq) + 1)):
                window = dseq[start:start + len(seq)]
                if len(window) != len(seq):
                    continue
                diff = [k for k in range(len(seq))
                        if window[k] != seq[k]]
                if not diff:
                    return None  # exact identity present
                if len(diff) == 1:
                    near.append((item, seq[diff[0]]))
                elif len(diff) == 2 \
                        and window[diff[0]] == seq[diff[1]] \
                        and window[diff[1]] == seq[diff[0]]:
                    near.append((item, seq[diff[0]]))
                    near.append((item, seq[diff[1]]))
        if not near:
            return None
        table = definition_table(known_code, known_tests)
        diff_tokens = {token for _item, token in near}
        near_first = {item.name.split("_")[0]
                      for item, _token in near}
        for name, copies in table["by_name"].items():
            if not all(is_stub(copy) for copy in copies):
                continue
            if name not in table["asserted_by"] \
                    and name not in table["test_named"]:
                continue
            if diff_tokens & set(words(name)) \
                    or any(token in name for token in diff_tokens
                           if len(token) >= 4) \
                    or name.split("_")[0] in near_first:
                state_holder[0] = "STUB"
                return finding(
                    "contradicted",
                    f"linked symbol {name} is a stub; "
                    f"near-duplicate sibling {near[0][0].name} "
                    f"docstring differs in one token and is "
                    f"not implementation",
                    2.0, axes("supported", "contradicted",
                              "supported", "supported"))
        state_holder[0] = "NOT_FOUND"
        return finding(
            "contradicted",
            f"no exact docstring implements the requirement; "
            f"near-duplicate sibling {near[0][0].name} "
            f"docstring differs in one token, implementing "
            f"symbol is missing/deleted",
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
        dangling = dangling_reference_identity()
        if dangling is not None:
            return dangling
        defined = definition_identity()
        if defined is not None:
            return defined
        missing = missing_phrase_identity()
        if missing is not None:
            return missing
        near = near_docstring_identity()
        if near is not None:
            return near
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
    dangling = dangling_reference_identity()
    if dangling is not None:
        return dangling
    defined = definition_identity()
    if defined is not None:
        return defined
    missing = missing_phrase_identity()
    if missing is not None:
        return missing
    near = near_docstring_identity()
    if near is not None:
        return near
    doc = doc_identity()
    if doc is not None:
        return doc
    # Multi-clause obligation: every clause's action/object must
    # appear in the linked code (union of picked code). Validating
    # payment without recording the audit is partial, not supported
    # (dev scenario, 2026-12-17).
    clauses = split_clauses(requirement.text)
    # Identity scans already arbitrated; a deferred lexical
    # verdict skips the clause heuristic (live
    # remove-validation hijack) but weak-coverage asserted
    # identity below may still decide (fresh2 bleach).
    if pending_lexical is None and len(clauses) > 1 \
            and "multi_clause" not in DISABLED_RULES:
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
        if pending_lexical is not None:
            return pending_lexical
        return finding("unresolved",
                       "linked code coverage too weak to claim support",
                       -0.3, axes(*["unresolved"] * 4))
    if pending_lexical is not None:
        # No identity scan fired: the deferred lexical gate
        # stands, support is not claimed on overlap alone.
        return pending_lexical
    raw = 1.8 + coverage + (0.4 if limit is not None else 0.0)
    return finding("supported", "requirement, code and criterion test agree",
                   raw, axes(*["supported"] * 4))
