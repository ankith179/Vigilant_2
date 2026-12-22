"""Regression tests for identity failure classes (2026-12-18).

Each test names the failure it guards: false identity symbols from
assertion words, duplicate real code masking an asserted stub,
sibling textual coverage masking a missing/stub identity,
distractor tests hijacking missing-test verdicts, and rerank
demoting exact-symbol evidence. If a future change reintroduces
one of these, the matching test fails.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import Artifact
from parser import chunk_python, parse_python
from rules import (alias_map, criterion_symbols, decide,
                   identity_state, is_stub,
                   qualified_asserted_symbols,
                   qualified_matches_item, resolve_alias,
                   symbol_match)


def _req(text):
    return Artifact("REQ-1", "requirement", "REQ-1", text, "r.md", 1)


def _items(path, code, test=""):
    items = parse_python(path, code + "\n" + test)
    return ([i for i in items if i.kind == "code"],
            [i for i in items if i.kind == "test"])


def test_false_identity_words_are_not_symbols():
    # with/yields/result/default/strip/mutable inside assertions
    # were reported as missing implementing symbols.
    _code, tests = _items(
        "case.py", "",
        "def test_compute_invoice():\n"
        "    result = compute_invoice(2)\n"
        "    assert result.strip() == 'default'\n"
        "    assert compute_invoice(2) == result\n"
        "    with raises(ValueError):\n"
        "        compute_invoice(-1)\n"
        "    assert mutable is not None\n")
    # mutable is a plain single word, not named by the test: no.
    assert criterion_symbols(tests[0]) == ["compute_invoice"]


def test_plain_reference_token_not_substring():
    # "test" is a substring of test_test_rgb; it is not a symbol.
    _code, tests = _items(
        "case.py", "",
        "def test_test_rgb():\n    assert test_rgb is not None\n")
    assert criterion_symbols(tests[0]) == ["test_rgb"]


def test_locals_and_parameters_are_not_symbols():
    _code, tests = _items(
        "case.py", "",
        "def test_total(default=3):\n"
        "    value = compute_total(default)\n"
        "    assert value == default\n"
        "    assert compute_total(1) == 1\n")
    assert criterion_symbols(tests[0]) == ["compute_total"]


def test_duplicate_real_code_does_not_mask_asserted_stub():
    # Same symbol in two modules: the test pairs with the stub
    # copy; the real duplicate sharing requirement words must not
    # turn the verdict supported.
    stub, tests = _items(
        "queue_case.py",
        "def get_nowait():\n    return None\n",
        "def test_get_nowait():\n"
        "    assert get_nowait is not None\n")
    real, _ = _items(
        "other_case.py",
        "def get_nowait():\n"
        "    '''Remove and return an item from the queue "
        "without blocking.'''\n"
        "    return 'item from queue without blocking'\n")
    code = real + stub
    finding = decide(
        _req("The system must remove and return an item from "
             "the queue without blocking"),
        code, tests, known_code=code, known_tests=tests,
        ranked=[(tests[0].id, 1.0), (real[0].id, 0.9),
                (stub[0].id, 0.8)])
    assert finding.axes["consistency"] == "contradicted", finding
    assert "stub" in finding.reason
    assert finding.identity_state == "STUB"


def test_missing_relevant_symbol_not_masked_by_sibling():
    # Sibling satisfies the text; the named symbol is missing.
    code, _ = _items(
        "case.py",
        "def asynccontextmanager(func):\n"
        "    '''Decorator to turn a function into a context "
        "manager with setup and cleanup.'''\n"
        "    return func\n")
    _c, tests = _items(
        "case.py", "",
        "def test_contextmanager():\n"
        "    assert contextmanager is not None\n")
    finding = decide(
        _req("The system must provide a contextmanager decorator "
             "to turn a function into a context manager with "
             "setup and cleanup"),
        code, tests, known_code=code, known_tests=tests,
        ranked=[(tests[0].id, 1.0), (code[0].id, 0.9)])
    assert finding.axes["trace"] == "contradicted", finding
    assert finding.identity_state == "NOT_FOUND"


def test_distractor_missing_symbol_does_not_hijack_missing_test():
    # Gold code present, its test missing; a distractor test
    # asserting an unrelated missing symbol must not flip trace.
    code, _ = _items(
        "case.py",
        "def parseline(line):\n"
        "    '''Parse the line into a command name and a string "
        "containing the arguments.'''\n"
        "    return line.split()\n")
    _c, tests = _items(
        "other.py", "",
        "def test_str():\n    assert str is not None\n")
    finding = decide(
        _req("The system must parse the line into a command name "
             "and a string containing the arguments"),
        code, tests, known_code=code, known_tests=tests,
        ranked=[(tests[0].id, 1.0), (code[0].id, 0.9)])
    assert finding.axes["trace"] == "supported", finding
    assert finding.axes["test_obligation"] == "contradicted"


def test_stub_needs_identity_link_not_coverage():
    # A genuinely empty no-op with no criterion test and no exact
    # symbol naming is not automatically a stub verdict.
    code, tests = _items(
        "case.py",
        "def nolog(message):\n"
        "    '''Log a message to the audit record.'''\n"
        "    pass\n",
        "def test_smoke():\n    assert True\n")
    finding = decide(
        _req("The system must log a message to the audit record"),
        code, tests, known_code=code, known_tests=tests)
    assert "stub" not in finding.reason, finding


def test_identity_states():
    real, tests = _items(
        "mod.py", "def compute_total(x):\n    return x + 1\n",
        "def test_compute_total():\n"
        "    assert compute_total(1) == 2\n")
    stub, _ = _items("mod.py",
                     "def compute_total(x):\n    return None\n")
    other, _ = _items("other.py",
                      "def compute_total(x):\n    return x\n")
    assert identity_state("compute_total", tests[0], real) == "SAME"
    assert identity_state("compute_total", tests[0], stub) == "STUB"
    assert identity_state("compute_total", tests[0],
                          other) == "SIBLING"
    assert identity_state("compute_total", tests[0], []) == "NOT_FOUND"
    assert identity_state("check_total", tests[0], real,
                          {"check_total": ["compute_total",
                                           "other_total"]}) \
        == "AMBIGUOUS"
    assert identity_state("compute_total", None,
                          real + other) == "AMBIGUOUS"


def test_ast_stub_detector_named_function_and_notimplemented():
    code, _ = _items(
        "case.py",
        "def helper():\n    pass\n"
        "def compute_total(x):\n    return x + helper()\n")
    by_name = {i.name: i for i in code}
    assert is_stub(by_name["helper"])
    assert not is_stub(by_name["compute_total"])
    code, _ = _items(
        "case.py",
        "def compute_total(x):\n    return NotImplemented\n")
    assert is_stub(code[0])


def test_alias_qualified_and_import_as():
    items = chunk_python(
        "mod.py",
        "from other import validate_invoice as check_invoice\n"
        "def validate_invoice(x):\n    return bool(x)\n"
        "check_again = validate_invoice\n"
        "check_qualified = other.validate_invoice\n")
    text = "\n".join(i.text for i in items)
    # Qualified target kept whole: identity pairs with the
    # other module, not a same-named sibling.
    assert "alias check_invoice = other.validate_invoice" in text
    assert "alias check_again = validate_invoice" in text
    assert "alias check_qualified = other.validate_invoice" in text


def test_alias_forms_annassign_tuple_class_partial_reexport():
    items = chunk_python(
        "pkg/__init__.py",
        "from impl import validate_invoice\n"
        "from functools import partial\n"
        "def screen_invoice(x):\n    return bool(x)\n"
        "check_invoice: object = screen_invoice\n"
        "verify_invoice, audit_invoice = screen_invoice, "
        "validate_invoice\n"
        "fast_invoice = partial(screen_invoice, strict=True)\n"
        "class Service:\n"
        "    check = screen_invoice\n")
    text = "\n".join(i.text for i in items)
    assert "alias validate_invoice = impl.validate_invoice" in text
    assert "alias check_invoice = screen_invoice" in text
    assert "alias verify_invoice = screen_invoice" in text
    assert "alias audit_invoice = validate_invoice" in text
    assert "alias fast_invoice = screen_invoice" in text
    assert "alias check = screen_invoice" in text


def test_alias_chain_and_qualified_identity_state():
    code, tests = _items(
        "impl.py",
        "def validate_invoice(x):\n    return bool(x)\n",
        "def test_check_invoice():\n"
        "    assert check_invoice(1)\n")
    other, _ = _items(
        "other.py",
        "def validate_invoice(x):\n    return False\n")
    alias = {"check_invoice": {"verify_invoice"},
             "verify_invoice": {"impl.validate_invoice"}}
    assert resolve_alias("check_invoice", alias) == {
        "impl.validate_invoice"}
    # Qualified copy in impl.py is the identity even with a
    # same-named sibling in other.py.
    assert identity_state("check_invoice", tests[0],
                          code + other, alias) == "SAME"
    # Only the sibling copy: not this identity.
    assert identity_state("check_invoice", tests[0],
                          other, alias) == "SIBLING"
    # Stdlib-qualified alias is external, never a deletion.
    assert identity_state("check_path", tests[0], [],
                          {"check_path": {"os.path.exists"}}) \
        == "SAME"


def test_alias_to_stub_and_missing_decide():
    # Criterion test asserts the alias; the target is a stub.
    code, tests = _items(
        "mod.py",
        "def validate_invoice(x):\n    return None\n"
        "check_invoice = validate_invoice\n",
        "def test_check_invoice():\n"
        "    assert check_invoice(1)\n")
    finding = decide(
        _req("The system must validate the invoice amount"),
        code, tests, known_code=code, known_tests=tests)
    assert finding.axes["consistency"] == "contradicted", finding
    assert "stub" in finding.reason
    # Alias to a missing local target is a missing identity,
    # not silently skipped because an alias line exists.
    code, tests = _items(
        "mod.py",
        "def helper_invoice(x):\n    return bool(x)\n"
        "check_invoice = validate_invoice\n",
        "def test_check_invoice():\n"
        "    assert check_invoice(1)\n")
    finding = decide(
        _req("The system must validate the invoice amount"),
        code, tests, known_code=code, known_tests=tests)
    assert finding.axes["trace"] == "contradicted", finding
    assert finding.identity_state == "NOT_FOUND"


def test_qualified_criterion_symbols():
    _code, tests = _items(
        "test_case.py", "",
        "import utils\n"
        "def test_validate_invoice(client, result):\n"
        "    assert utils.validate(1)\n"
        "    assert Service.validate(1)\n"
        "    assert client.compute_invoice(1) == 1\n"
        "    assert mod.Class.method_name(1) == 1\n"
        "    assert utils.compute_invoice is not None\n"
        "    assert result.total_amount == 5\n"
        "    assert result.strip() == 'x'\n")
    assert criterion_symbols(tests[0]) == [
        "validate", "compute_invoice", "method_name"]


def test_constants_header_does_not_break_ast_scans():
    # Module constants ride on every chunk; the metadata line
    # must not break AST parsing in criterion/stub scans
    # (regex fallback counted locals like dt_exp as missing
    # symbols and missed stubs on dev dateutil).
    code, tests = _items(
        "case.py",
        "LIMIT_SECONDS = 30\n"
        "def compute_total(x):\n    return None\n",
        "def test_compute_total():\n"
        "    dt_exp = 2\n"
        "    assert compute_total(1) == dt_exp\n")
    assert criterion_symbols(tests[0]) == ["compute_total"]
    assert is_stub(code[0])


def test_with_raises_block_is_criterion():
    _code, tests = _items(
        "test_case.py", "",
        "def test_validate_invoice():\n"
        "    with raises(ValueError):\n"
        "        validate_invoice(-1)\n")
    assert criterion_symbols(tests[0]) == ["validate_invoice"]


def test_stub_qualified_notimplemented():
    code, _ = _items(
        "case.py",
        "def compute_total(x):\n"
        "    raise errors.NotImplementedError\n"
        "def compute_tax(x):\n"
        "    return builtins.NotImplemented\n")
    assert all(is_stub(item) for item in code)


def test_symbol_match_substring_needs_half_coverage():
    # format inside formatyearpage is a distractor stub, not
    # identity; lower inside lowercase is the gold stub.
    assert symbol_match("formatyearpage",
                        {"format", "year", "page"}) == 0.0
    assert symbol_match("lower_items",
                        {"lowercase", "iteritem", "key"}) == 1.0


def test_expand_picks_criterion_test_first():
    # The one criterion test asserting picked code must enter
    # before calling-test neighbours fill the cap (click echo).
    from agents import call_graph, expand_picks
    code, _ = _items(
        "mod.py", "def echo(message):\n    return message\n")
    tests = []
    for index in range(12):
        _c, found = _items(
            f"test_{index}.py", "",
            f"def test_caller_{index}():\n"
            "    echo('x')\n    assert True\n")
        tests += found
    _c, criterion = _items(
        "test_echo.py", "",
        "def test_echo():\n    assert echo('x') == 'x'\n")
    tests += criterion
    graph = call_graph(code, tests)
    _picked_code, picked_tests = expand_picks(
        code, [], graph, code, tests, cap=4)
    assert "test_echo" in {t.name for t in picked_tests}


def test_known_criterion_unique_symbol_other_module():
    # Criterion test exists in the corpus but was not picked
    # and lives in another test module: unresolved test
    # obligation, not contradicted missing-test.
    code, _ = _items(
        "utils.py",
        "def echo(message):\n"
        "    '''Print a message and newline to stdout.'''\n"
        "    return message\n")
    _c, tests = _items(
        "test_termui.py", "",
        "def test_echo():\n    assert echo('x') == 'x'\n")
    finding = decide(
        _req("The system must print a message and newline "
             "to stdout"),
        code, [], known_code=code, known_tests=tests)
    assert finding.axes["test_obligation"] == "unresolved", finding


def test_rerank_keeps_exact_symbol_evidence():
    # Rerank ablation on pooled dev kept rerank (it helps); this
    # guards the exact-symbol chunk staying at the head.
    from retrieval import rerank
    docs = {"a.py:get_nowait": "symbol get_nowait remove item queue",
            "b.py:put_nowait": "symbol put_nowait add item queue "
                               "without blocking remove return"}
    ranked = [("b.py:put_nowait", 1.0), ("a.py:get_nowait", 0.9)]
    out = rerank("must get_nowait remove item from queue",
                 ranked, docs, limit=2)
    assert out[0][0] == "a.py:get_nowait", out


def test_stdlib_import_guard():
    # from os import path: path is stdlib, not the symbol.
    _code, tests = _items(
        "case.py", "",
        "from os import path\n"
        "def test_compute_invoice():\n"
        "    assert path.exists('x')\n"
        "    assert compute_invoice(1) == 1\n")
    assert criterion_symbols(tests[0]) == ["compute_invoice"]


def test_alias_multi_target_ambiguous():
    code, tests = _items(
        "mod.py",
        "def validate_invoice(x):\n    return bool(x)\n"
        "def screen_invoice(x):\n    return bool(x)\n"
        "check_invoice = validate_invoice\n"
        "check_invoice = screen_invoice\n",
        "def test_check_invoice():\n"
        "    assert check_invoice(1)\n")
    alias = {}
    import re as _re
    for item in code:
        for m in _re.finditer(r"alias (\w+) = (\w+)", item.text):
            alias.setdefault(m.group(1), set()).add(m.group(2))
    assert alias["check_invoice"] == {"validate_invoice",
                                      "screen_invoice"}
    assert identity_state("check_invoice", tests[0], code,
                          alias) == "AMBIGUOUS"


def test_sibling_fallback_removed():
    # Only a same-named copy in another module: not coverage.
    code, _ = _items(
        "other.py",
        "def compute_invoice(x):\n"
        "    '''Compute the invoice total amount.'''\n"
        "    return x\n")
    _c, tests = _items(
        "case.py", "",
        "def test_compute_invoice():\n"
        "    assert compute_invoice(1) == 1\n")
    finding = decide(
        _req("The system must compute the invoice total amount"),
        code, tests, known_code=code, known_tests=tests,
        ranked=[(tests[0].id, 1.0), (code[0].id, 0.9)])
    assert finding.identity_state == "SIBLING", finding
    assert finding.axes["trace"] == "contradicted", finding


def test_contains_edges_not_expanded_as_evidence():
    # CONTAINS is structure for traversal, never promoted
    # evidence in expand_picks.
    from agents import call_graph, expand_picks
    code, tests = _items(
        "mod.py",
        "def compute_invoice(x):\n    return x\n"
        "def helper_a(x):\n    return x\n"
        "def helper_b(x):\n    return x\n",
        "def test_compute_invoice():\n"
        "    assert compute_invoice(1) == 1\n")
    graph = call_graph(code, tests)
    picked_code, picked_tests = expand_picks(
        [], tests, graph, code, tests)
    names = {i.name for i in picked_code}
    assert "helper_a" not in names and "helper_b" not in names


def test_stub_identity_scan_beats_sibling_coverage():
    # Full-repo failure: gold stub buried, sibling satisfies the
    # docstring text, requirement never names the symbol exactly
    # (lower_items vs "lowercase keys"). Symbol-table scan must
    # find the stub; sibling coverage is not implementation.
    sibling, _ = _items(
        "jar.py",
        "def iteritems():\n"
        "    '''Like iteritems, but with all lowercase keys.'''\n"
        "    return []\n")
    stub, tests = _items(
        "jar.py", "def lower_items():\n    return None\n",
        "def test_lower_items():\n"
        "    assert lower_items is not None\n")
    code = sibling + stub
    finding = decide(
        _req("The system must like iteritems(), but with all "
             "lowercase keys"),
        sibling, [], known_code=code, known_tests=tests,
        ranked=[(sibling[0].id, 1.0)])
    assert finding.identity_state == "STUB", finding
    assert finding.axes == {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding


def test_distractor_stub_does_not_hijack_supported():
    # Supported gold code, strong coverage, criterion test; a
    # distractor stub whose symbol words match must not flip it.
    code, tests = _items(
        "mod.py",
        "def isolation():\n"
        "    '''Isolate the command context for testing.'''\n"
        "    return True\n"
        "def command():\n    return None\n",
        "def test_isolation():\n"
        "    assert isolation() is True\n")
    finding = decide(
        _req("The system must isolate the command context "
             "for testing"),
        code, tests, known_code=code, known_tests=tests,
        ranked=[(tests[0].id, 1.0), (code[0].id, 0.9)])
    assert finding.axes["consistency"] == "supported", finding


def test_weak_sibling_coverage_is_missing_not_untested():
    # Missing-code in a full repo: sibling covers little of the
    # requirement and no criterion test calls it. That is a
    # missing implementing symbol, not missing-test axes.
    code, _ = _items(
        "mod.py",
        "def write_usage():\n"
        "    '''Write the usage line.'''\n"
        "    return 'usage'\n")
    filler, _ = _items(
        "filler.py",
        "\n".join(f"def filler_{i}(x):\n    return x + {i}"
                  for i in range(60)))
    finding = decide(
        _req("The system must write a definition list into "
             "the buffer with terms and descriptions"),
        code, [], known_code=code + filler, known_tests=[],
        ranked=[(code[0].id, 1.0)])
    assert finding.identity_state == "NOT_FOUND", finding
    assert finding.axes["trace"] == "contradicted", finding
    assert finding.axes["consistency"] == "contradicted", finding


def test_pick_evidence_candidate_union_adds_stub():
    # Candidate union: stub never ranked, symbol named by the
    # requirement words, so pick_evidence adds it and its test.
    from agents import pick_evidence
    code, tests = _items(
        "jar.py",
        "def iteritems():\n    return []\n"
        "def lower_items():\n    return None\n",
        "def test_lower_items():\n"
        "    assert lower_items is not None\n")
    req = _req("The system must like iteritems(), but with all "
               "lowercase keys")
    picked_code, picked_tests = pick_evidence(
        [(code[0].id, 1.0)], code, tests, requirement=req)
    assert "lower_items" in {i.name for i in picked_code}
    assert "test_lower_items" in {i.name for i in picked_tests}


def test_private_helper_is_not_implementing_symbol():
    _code, tests = _items(
        "case.py", "",
        "def test_today():\n"
        "    assert _get_ambig_error_tzinfo() is not None\n"
        "    assert today() is not None\n")
    assert criterion_symbols(tests[0]) == ["today"]


def test_exact_name_stub_other_module_is_stub_not_missing():
    stub, _ = _items(
        "core.py",
        "def get_invalid_choice_message(choice):\n"
        "    '''Get the error message when the given choice "
        "is invalid.'''\n"
        "    return None\n")
    _c, tests = _items(
        "test_cli.py", "",
        "def test_get_invalid_choice_message():\n"
        "    assert get_invalid_choice_message('x')\n")
    req = _req("REQ-1 The system must get the error message "
               "when the given choice is invalid")
    finding = decide(req, stub, tests, known_code=stub,
                     known_tests=tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}


def test_exact_gate_boosts_named_and_penalises_sibling():
    # Claude/Gemini consensus 2026-12-19: requirement names
    # parse_limit; sibling parse_limits sharing words must not
    # outrank the named stub/test identity.
    import agents
    from agents import exact_gate
    agents.EXACT_GATE = True  # opt-in stage, pruned off by default
    code, tests = _items(
        "limits.py",
        "def parse_limit(value):\n    return None\n"
        "def parse_limits(values):\n"
        "    '''Parse limit values from text.'''\n"
        "    return [int(v) for v in values]\n",
        "def test_parse_limit():\n"
        "    assert parse_limit is not None\n")
    req = _req("REQ-1 The system must parse_limit from text")
    items = code + tests
    ranked = [(items[1].id, 10.0), (items[0].id, 9.0),
              (tests[0].id, 8.0)]
    try:
        gated = exact_gate(req, ranked, items, tau=0.6, gamma=0.5)
    finally:
        agents.EXACT_GATE = False
    assert gated[0][0] in (items[0].id, tests[0].id)
    sibling = dict(gated)[items[1].id]
    assert sibling == 5.0


def test_exact_gate_no_named_symbol_unchanged():
    # Absence evidence stays in rules: no named corpus symbol,
    # ranking untouched (missing-code must not be gated away).
    from agents import exact_gate
    code, _tests = _items(
        "limits.py",
        "def parse_limits(values):\n    return list(values)\n")
    req = _req("REQ-1 The system must validate invoice totals")
    ranked = [(code[0].id, 3.0)]
    assert exact_gate(req, ranked, code) == ranked


def _full_repo(code, tests):
    # Pad indexed corpus past the full-repo gate with unrelated
    # real chunks, as in a real repository.
    filler, _ = _items(
        "filler.py",
        "\n".join(f"def filler_{i}(x):\n    return x + {i}\n"
                  for i in range(55)))
    return code + filler, tests


def test_test_named_stub_identity_full_repo():
    # Largest dev bucket: stub gold (slugify-like) never named by
    # the requirement, tiny chunk, sibling covers the words.
    # test_<symbol> plus module context is the identity link.
    code, tests = _items(
        "strutils.py",
        "def slugify(text):\n    return None\n"
        "def clean_text(text):\n"
        "    '''Turn text with punctuation and whitespace into "
        "a safe string.'''\n"
        "    return text.strip().lower()\n",
        "def test_slugify():\n"
        "    assert slugify('Hello World') == 'hello-world'\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must turn text full of "
               "punctuation and whitespace into a safe string")
    sibling = [i for i in code if i.name == "clean_text"]
    finding = decide(req, sibling, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}


def test_distractor_stub_does_not_hijack_strong_primary():
    code, tests = _items(
        "strutils.py",
        "def slugify(text):\n    return None\n"
        "def clean_text(text):\n"
        "    '''Turn text with punctuation and whitespace into "
        "a safe string.'''\n"
        "    return text.strip().lower()\n",
        "def test_slugify():\n"
        "    assert slugify('Hello World') == 'hello-world'\n"
        "def test_clean_text():\n"
        "    assert clean_text(' A B ') == 'a b'\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must clean_text turn text "
               "punctuation whitespace safe string")
    sibling = [i for i in code if i.name == "clean_text"]
    finding = decide(req, sibling, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["consistency"] == "supported"


def test_docstring_identity_missing_test_full_repo():
    # Gold docstring matches, whole-chunk coverage diluted and
    # no criterion test asserts it: missing-test, not missing.
    code, tests = _items(
        "tz.py",
        "def nocache():\n"
        "    '''Return a non-cached version of gettz.'''\n"
        "    return gettz\n"
        "def gettz(name=None):\n"
        "    '''Get a time zone by name.'''\n"
        "    return name\n",
        "def test_gettz():\n    assert gettz('UTC') == 'UTC'\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must return a non-cached "
               "version of gettz")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "supported",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}



def test_missing_phrase_identity_sibling_word_coverage():
    # Missing-code bucket: gold absent, no asserting test, a
    # sibling docstring covers every requirement word scattered
    # in another order. Word coverage is not identity; no
    # docstring contains the requirement phrase, so missing.
    code, tests = _items(
        "cookies.py",
        "def values(self):\n"
        "    '''Values of cookies from the jar in a dict-like "
        "list with names that returns keys.'''\n"
        "    return list(self.values())\n",
        "def test_values():\n"
        "    assert values is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-R39 The system must dict-like keys that "
               "returns a list of names of cookies from the jar")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    assert "phrase" in finding.reason
    assert finding.identity_state == "NOT_FOUND"


def test_present_phrase_identity_not_missing():
    # Present gold docstring contains the requirement phrase
    # contiguously: phrase scan must not fire, even with no
    # criterion test asserting the gold symbol.
    code, tests = _items(
        "cookies.py",
        "def keys(self):\n"
        "    '''Return a list of names of cookies from the "
        "jar.'''\n"
        "    return list(self.keys())\n"
        "def values(self):\n"
        "    '''Return a list of values of cookies from the "
        "jar with names.'''\n"
        "    return list(self.values())\n",
        "def test_values():\n"
        "    assert values is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-R39 The system must return a list of names "
               "of cookies from the jar")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["trace"] == "supported", finding
    assert "phrase" not in finding.reason


def test_missing_phrase_near_identical_asserted_sibling():
    # Missing-code: gold absent, sibling docstring differs in
    # one word (phrase below 1.0) and the sibling is asserted
    # by its own criterion test. Asserted sibling is not
    # identity; exact requirement phrase is absent, so missing.
    code, tests = _items(
        "sock.py",
        "def getsockopt(self):\n"
        "    '''Convenience function passing through to the "
        "wrapped socket get option.'''\n"
        "    return self.sock.getsockopt()\n",
        "def test_getsockopt():\n"
        "    assert getsockopt is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must convenience function "
               "passing through to the wrapped socket set option")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    assert "phrase" in finding.reason


def test_docstring_identity_multiline_tail_missing_test():
    # click exit: requirement carries the docstring tail
    # (versionchanged...), first-line coverage dilutes below
    # gate. Full docstring identity, no criterion test:
    # missing-test, not unresolved.
    code, tests = _items(
        "core.py",
        "def exit_app(code=0):\n"
        "    '''Exits the application with a given exit code.\n\n"
        "    .. versionchanged:: 8.2\n"
        "        Callbacks and context managers registered with\n"
        "        call_on_close are invoked before exiting.\n"
        "    '''\n"
        "    raise SystemExit(code)\n"
        "def close_app():\n"
        "    '''Close the application resources.'''\n"
        "    return 1\n",
        "def test_close_app():\n"
        "    assert close_app() == 1\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must exits the application "
               "with a given exit code. .. versionchanged:: 8.2 "
               "Callbacks and context managers registered with "
               "call_on_close are invoked before exiting")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "supported",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding


def test_docstring_identity_phrase_breaks_coverage_tie():
    # dateutil exrule vs exdate: sibling docstring covers the
    # same requirement words scattered. Phrase ratio, not word
    # coverage alone, picks the linked implementation.
    code, tests = _items(
        "rrule.py",
        "def exrule(rule):\n"
        "    '''Include the given rrule instance in the "
        "recurrence set exclusion list.'''\n"
        "    return rule\n"
        "def exdate(when):\n"
        "    '''Exclusion list for the recurrence set given "
        "the rrule instance include.'''\n"
        "    return when\n",
        "def test_exdate():\n"
        "    assert exdate(1) == 1\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must include the given rrule "
               "instance in the recurrence set exclusion list")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "supported",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    assert "exrule" in finding.reason


def test_parser_unicode_offset_does_not_crash():
    # Sealed13 charset-normalizer: byte offsets landing
    # mid-character after errors="ignore" reads crashed
    # chunk_python with UnicodeDecodeError.
    code, _tests = _items(
        "uni.py",
        "def deco(fn):\n    return fn\n"
        "@deco\n"
        "def greet():\n"
        "    '''Greet in many languages.'''\n"
        "    return 'héllo wörld ünïcode'\n")
    assert any(i.name == "greet" for i in code)


def test_phrase_sequence_synonym_canonical():
    # Paraphrase ledger 2026-12-19: synonym swaps must not break
    # phrase identity on either side.
    from rules import _phrase_sequence
    assert _phrase_sequence(
        "REQ-1 The system must give back the amount") == \
        _phrase_sequence("Return the value")
    assert _phrase_sequence(
        "REQ-2 The system must verify the document title") == \
        _phrase_sequence("Check the file name")


def test_paraphrased_present_code_not_missing():
    # Present gold with paraphrased requirement: phrase scan
    # must not false-fire missing (dev supported collapse).
    code, tests = _items(
        "calc.py",
        "def total_value(items):\n"
        "    '''Return the value of all items in the file.'''\n"
        "    return sum(items)\n",
        "def test_total_value():\n"
        "    assert total_value([1]) == 1\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must give back the amount of "
               "all items in the document")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["trace"] == "supported", finding
    assert "missing" not in finding.reason, finding


def test_phrase_sequence_inflected_synonym_canonical():
    # Paraphrase missing-test ledger 2026-12-19: words() stems
    # provided -> provid, so unstemmed synonym keys never
    # canonicalised it to given and phrase identity false-fired
    # missing on present gold.
    from rules import _content, _phrase_sequence
    assert _phrase_sequence(
        "REQ-1 The system must provided a url delete the "
        "fragment") == _phrase_sequence(
            "Given a url remove the fragment")
    assert "given" in _content("provided a url")
    assert _phrase_sequence(
        "REQ-2 The system must verify whether a provided "
        "encoding is ascii") == _phrase_sequence(
            "Check if a given encoding is ascii")


def test_paraphrased_action_verb_performed_by_code():
    # Dev paraphrase ledger 2026-12-19: requirement action
    # "record" paraphrases docstring "write", but code_words are
    # synonym-canonical (record -> write) while the action gate
    # looked up the raw verb, so present code false-fired
    # "does not perform the requirement action" unresolved
    # (format_help stub, write_heading/write_text missing-code).
    code, tests = _items(
        "fmt.py",
        "def format_help(formatter):\n"
        "    '''Write the help into the formatter.'''\n"
        "    return formatter.write('help')\n",
        "def test_format_help():\n"
        "    assert format_help('x') is not None\n")
    req = _req("REQ-1 The system must record the help into "
               "the formatter")
    finding = decide(req, code, tests, known_code=code,
                     known_tests=tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "supported",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding


def test_absent_action_verb_still_unresolved():
    # Guard for the canonical action gate: canonicalising the
    # verb must not invent the action when no picked code
    # performs it under any synonym.
    code, tests = _items(
        "pay.py",
        "def validate_payment(amount):\n"
        "    '''Check the payment amount.'''\n"
        "    return amount > 0\n",
        "def test_validate_payment():\n"
        "    assert validate_payment(1) is True\n")
    req = _req("REQ-2 The system must record the payment audit")
    finding = decide(req, code, tests, known_code=code,
                     known_tests=tests)
    assert finding.axes["trace"] == "unresolved", finding
    assert "does not perform" in finding.reason, finding


def test_definition_table_class_chunk_is_not_implementation():
    # Large-corpus ledger: gold method removed, a class chunk
    # whose docstring contains the exact requirement phrase
    # remains. A class chunk is not an executable function
    # definition, so identity is missing, not supported.
    code, tests = _items(
        "params.py",
        "class ParameterSource:\n"
        "    '''Get the source of a parameter from the "
        "command line.'''\n"
        "    pass\n"
        "def get_source_name(param):\n"
        "    '''Get the name of a parameter source.'''\n"
        "    return param\n",
        "def test_get_source_name():\n"
        "    assert get_source_name('x') == 'x'\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must get the source of a "
               "parameter from the command line")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding


def test_definition_table_exact_phrase_missing_test_margin():
    # Large corpus: near-duplicate sibling docstring shrinks
    # the doc identity margin below 0.1, but only the gold
    # executable definition contains the exact phrase and no
    # criterion test asserts it: missing-test.
    code, tests = _items(
        "iterutils.py",
        "def lstrip_iter(iterable, pred):\n"
        "    '''Strips values from the beginning of an "
        "iterable while the predicate holds.'''\n"
        "    return list(iterable)\n"
        "def rstrip_iter(iterable, pred):\n"
        "    '''Strips values from the end of an iterable "
        "while the predicate holds for the beginning.'''\n"
        "    return list(iterable)\n",
        "def test_rstrip_iter():\n"
        "    assert rstrip_iter([1], bool) == [1]\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must strips values from the "
               "beginning of an iterable while the predicate holds")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "supported",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    assert "definition table" in finding.reason, finding


def test_definition_table_absent_asserted_symbol_missing():
    # Criterion test asserts a symbol with no executable
    # definition in the table; a sibling covering the words
    # is not implementation.
    code, tests = _items(
        "cookies.py",
        "def values_from_jar(jar):\n"
        "    '''Return values of cookies from the jar.'''\n"
        "    return list(jar.values())\n",
        "def test_keys_from_jar():\n"
        "    assert keys_from_jar({'a': 1}) == ['a']\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must return keys of cookies "
               "from the jar")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["trace"] == "contradicted", finding
    assert finding.axes["test_obligation"] == "contradicted", finding


def test_exact_definition_not_hijacked_by_absent_local():
    # Dev-large supported error: gold exact-docstring definition
    # present and asserted, but a test local variable (prep_req
    # style) was reported as the missing implementing symbol.
    code, tests = _items(
        "cookies.py",
        "def prepare_cookies(data):\n"
        "    '''Prepares the given HTTP cookie data.'''\n"
        "    return dict(data)\n",
        "def test_prepare_cookies():\n"
        "    assert prepare_cookies({'a': 1}) == {'a': 1}\n"
        "def test_send():\n"
        "    prep_req = prepare_cookies({'a': 1})\n"
        "    assert isinstance(prep_req, dict)\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must prepares the given "
               "HTTP cookie data")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "supported",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding


def test_exact_definition_not_hijacked_by_protocol_stub():
    # Dev-large missing-test error: gold exact-docstring
    # definition present, no criterion test, but a protocol
    # stub named read was reported as the linked stub.
    code, tests = _items(
        "headers.py",
        "def parse_list_header(value):\n"
        "    '''Parse lists as described by RFC 2068 "
        "Section 2.'''\n"
        "    return value.split(',')\n"
        "class Reader:\n"
        "    def read(self, size=-1): ...\n",
        "def test_read():\n"
        "    assert read is not None\n")
    # read here is asserted but not test-named as test_read for
    # the stub symbol check in exact_blocks via test_named:
    # rename so the stub is not test-named identity.
    tests[0].name = "test_reader_protocol"
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must parse lists as "
               "described by RFC 2068 Section 2")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "supported",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding


def test_test_named_stub_still_beats_exact_sibling():
    # Contradicted identity is stronger when the stub is
    # test-named (strip_iter style): exact sibling docstring
    # must not mask the asserted stub.
    code, tests = _items(
        "iterutils.py",
        "def strip(iterable, value=None):\n"
        "    '''Strips values from both ends of an "
        "iterable.'''\n"
        "    return list(iterable)\n"
        "def strip_iter(iterable, value=None):\n"
        "    return None\n",
        "def test_strip_iter():\n"
        "    assert strip_iter([1, 2]) == [1, 2]\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must strips values from "
               "both ends of an iterable")
    sibling = [i for i in code if i.name == "strip"]
    finding = decide(req, sibling, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["consistency"] == "contradicted", finding


def test_clear_stub_candidate_beats_deleted_distractor():
    # Dev-large contradicted ledger: deleted scan fired on a
    # test local/attribute (status_code, cache, local_reprs)
    # before the stub scan, judging stub cases as missing.
    # A clear test-named stub candidate is present identity
    # evidence and must outrank the absent distractor.
    code, tests = _items(
        "frames.py",
        "def render_frame(frame):\n    return None\n"
        "def format_frame(frame):\n"
        "    '''Render frame as printed traceback text.'''\n"
        "    return str(frame)\n",
        "def test_response():\n"
        "    assert status_code == 200\n"
        "def test_render_frame():\n"
        "    assert render_frame('f') == 'printed traceback'\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must render frame as "
               "printed traceback text")
    sibling = [i for i in code if i.name == "format_frame"]
    finding = decide(req, sibling, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding
    assert "stub" in finding.reason, finding


def test_deleted_gold_still_wins_without_clear_stub():
    # Ordering guard must not mask genuine missing code: no
    # clear stub candidate, deleted asserted symbol decides.
    code, tests = _items(
        "billing.py",
        "def compute_total(items):\n"
        "    '''Tax totals for an invoice, computed.'''\n"
        "    return sum(items)\n",
        "def test_compute_invoice_total():\n"
        "    assert compute_invoice_total([1]) == 1\n")
    stub, stub_tests = _items(
        "headers.py",
        "def parse_header(value):\n    return None\n",
        "def test_header_parsing():\n"
        "    assert parse_header('x') == 'x'\n")
    known_code, known_tests = _full_repo(
        code + stub, tests + stub_tests)
    req = _req("REQ-1 The system must compute invoice "
               "total with tax")
    finding = decide(req, code, tests + stub_tests,
                     known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding


def test_descriptive_test_names_do_not_block_absent_asserted():
    # Dev-large missing-code ledger (get_help_option_names):
    # descriptive test names (test_option_names,
    # test_option_optional) entered the absent-symbol pool as
    # test-named symbols and outranked the genuinely asserted
    # absent gold, shrinking its margin below the gate. A test
    # name is a description, not an asserted symbol; only
    # criterion-asserted symbols are absent identity evidence.
    code, tests = _items(
        "core.py",
        "def get_help_option(ctx):\n"
        "    '''Returns the help option for a command "
        "context parameter.'''\n"
        "    names = ctx.names\n"
        "    source = ctx.source\n"
        "    value = ctx.value\n"
        "    default = ctx.default\n"
        "    return ctx.help_option\n",
        "def test_option_names():\n"
        "    assert get_help_option_names(ctx) == ['--help']\n"
        "def test_option_optional():\n"
        "    assert get_help_option(ctx) is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must returns the names "
               "for the help option of the command context "
               "parameter with source value default")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    assert "get_help_option_names" in finding.reason, finding


def test_strong_absent_asserted_beats_exact_sibling_primary():
    # Dev-large missing-code ledger (get_help_option_names):
    # sibling help_option name words are a subset of the
    # requirement, so exact_symbol(primary) plus asserted
    # blocked the definition-table absent scan, although a
    # test named exactly test_<absent symbol> asserts the
    # absent gold with clear margin. That identity is
    # stronger than a sibling name subset.
    code, tests = _items(
        "core.py",
        "def help_option(ctx):\n"
        "    '''Returns the help option.'''\n"
        "    names = ctx.names\n"
        "    return ctx.help_option\n",
        "def test_get_help_option_names():\n"
        "    assert get_help_option_names(ctx) == ['--help']\n"
        "def test_help_option():\n"
        "    assert help_option(ctx) is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must returns the names "
               "for the help option")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    assert "get_help_option_names" in finding.reason, finding


def test_unasserted_stub_sibling_is_not_linked_identity():
    # Dev-large remaining-errors ledger: missing add_headers
    # was judged contradicted because unasserted stub sibling
    # add_header matches the requirement words (add, headers).
    # No criterion test asserts add_header, so it is not the
    # linked implementation; the asserted gold is absent.
    code, tests = _items(
        "adapters.py",
        "def add_header(request):\n    return None\n"
        "def send_request(request):\n"
        "    '''Send the request over the connection.'''\n"
        "    return request\n",
        "def test_add_headers():\n"
        "    assert add_headers(request) is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must add any headers "
               "needed by the connection")
    sibling = [i for i in code if i.name == "send_request"]
    finding = decide(req, sibling, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    assert "add_header is a stub" not in finding.reason, finding


def test_asserted_stub_still_linked_identity():
    # The asserting-test requirement must not lose genuine
    # stub identity: a criterion test asserting the stub is
    # the link, even when a sibling covers the words.
    code, tests = _items(
        "headers.py",
        "def add_header(request):\n    return None\n"
        "def send_request(request):\n"
        "    '''Add headers and send over the connection.'''\n"
        "    return request\n",
        "def test_add_header():\n"
        "    assert add_header(request) == 'headers'\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must add any headers "
               "needed by the connection")
    sibling = [i for i in code if i.name == "send_request"]
    finding = decide(req, sibling, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding
    assert "stub" in finding.reason, finding


def test_prefix_named_test_links_stub_identity():
    # Dev-large ledger: slugify requirement names neither the
    # symbol nor its root, and its real test is
    # test_slugify_backslash, not test_slugify. Prefix test
    # naming is the same identity convention as exact naming.
    code, tests = _items(
        "strutils.py",
        "def slugify(text):\n    return None\n"
        "def split_punct_ws(text):\n"
        "    '''Split text on punctuation and whitespace "
        "into safe parts.'''\n"
        "    return text.split()\n",
        "def test_slugify_backslash():\n"
        "    assert slugify('a\\\\b') == 'a_b'\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must turns text full of "
               "scary characters punctuation and whitespace "
               "into a relatively safe string")
    sibling = [i for i in code if i.name == "split_punct_ws"]
    finding = decide(req, sibling, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["consistency"] == "contradicted", finding
    assert "slugify is a stub" in finding.reason, finding


def test_prefix_named_stub_does_not_hijack_supported():
    # Naming bonus must not override a strong asserted primary:
    # an unrelated prefix-named stub in another module cannot
    # turn a supported verdict contradicted.
    code, tests = _items(
        "core.py",
        "def compute_total(items):\n"
        "    '''Compute the invoice total with tax.'''\n"
        "    return sum(items)\n",
        "def test_compute_total():\n"
        "    assert compute_total([1]) == 1\n")
    stub, stub_tests = _items(
        "other.py",
        "def render_page(page):\n    return None\n",
        "def test_render_page_home():\n"
        "    assert render_page('home') == 'html'\n")
    known_code, known_tests = _full_repo(
        code + stub, tests + stub_tests)
    req = _req("REQ-1 The system must compute the invoice "
               "total with tax")
    finding = decide(req, code, tests + stub_tests,
                     known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["consistency"] == "supported", finding


def test_clear_exact_not_hijacked_by_test_named_dummy_stub():
    # Very-large dev stress (django): gold exact-docstring
    # definition present, but an unrelated test-named stub
    # (dummy, symbol match 0) hijacked the verdict because in
    # a huge corpus some stub is always test-named somewhere.
    code, tests = _items(
        "registry.py",
        "def get_registered_model(app_label):\n"
        "    '''Similar to get_model, but does not require "
        "that an app exists with the given app_label.'''\n"
        "    return app_label\n"
        "def dummy():\n    return None\n",
        "def test_get_registered_model():\n"
        "    assert get_registered_model('x') == 'x'\n"
        "def test_dummy():\n"
        "    assert dummy() == 'dummy'\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must similar to get_model, "
               "but does not require that an app exists with "
               "the given app_label")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "supported",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding


def test_clear_exact_missing_test_not_hijacked_by_stub_primary():
    # Very-large dev stress (django delete_selected): exact
    # gold present, no criterion test, picked stub sibling
    # must not turn missing-test into contradicted-code.
    code, tests = _items(
        "actions.py",
        "def delete_selected(modeladmin, request, queryset):\n"
        "    '''Default action which deletes the selected "
        "objects.'''\n"
        "    return queryset\n"
        "def dummy_action():\n    return None\n",
        "def test_dummy_action():\n"
        "    assert dummy_action() == 'x'\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must default action which "
               "deletes the selected objects")
    stub = [i for i in code if i.name == "dummy_action"]
    finding = decide(req, stub, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "supported",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding


def test_generic_func_stub_does_not_hijack_missing_code():
    # Very-large dev ledger (pytest): 22 stub copies named
    # func; a test asserting func must not turn missing code
    # into contradicted-code identity.
    code, tests = _items(
        "core.py",
        "def read_text(path):\n"
        "    '''Read and return text from the path.'''\n"
        "    return path\n"
        "def func():\n    return None\n",
        "def test_func():\n    assert func() == 1\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must return the current "
               "process real user id or none")
    finding = decide(req, code[:1], tests,
                     known_code=known_code,
                     known_tests=known_tests)
    assert "func is a stub" not in finding.reason, finding


def test_ambiguous_stub_name_many_copies_not_identity():
    # Same name stubbed in many modules: test naming alone
    # does not identify which copy implements the requirement.
    code, tests = _items(
        "core.py",
        "def read_text(path):\n"
        "    '''Read and return text from the path.'''\n"
        "    return path\n",
        "def test_process_item():\n"
        "    assert process_item() == 1\n")
    stubs = []
    for index in range(5):
        items, _t = _items(
            f"mod{index}.py",
            "def process_item():\n    return None\n", "")
        stubs.extend(items)
    known_code, known_tests = _full_repo(code + stubs, tests)
    req = _req("REQ-1 The system must return the current "
               "process real user id or none")
    finding = decide(req, code, tests,
                     known_code=known_code,
                     known_tests=known_tests)
    assert "process_item is a stub" not in finding.reason, finding


def test_compact_search_derive_matches_fresh():
    # Memory-scale ledger: compact vectors/lengths must give
    # identical rankings to a fresh Search, including derive.
    from retrieval import Search
    docs = [(f"d{i}", f"symbol func_{i} kind code\n"
             f"docstring Process record {i} and return value\n"
             f"def func_{i}(x):\n    return x\n")
            for i in range(60)]
    base = Search(docs)
    changed = docs[:-1] + [("d999", "symbol other kind code\n"
                            "docstring Delete record and return value\n")]
    derived = base._derive(changed)
    fresh = Search(changed)
    assert derived is not None
    assert derived.hybrid("process record return value", 20) == \
        fresh.hybrid("process record return value", 20)
    assert not hasattr(base, "tokens")


def test_slots_dataclasses_have_no_dict():
    # Memory-scale ledger: per-chunk/per-edge __dict__ was a
    # large share of very-large repository RSS.
    from models import Artifact, Edge, Node
    item = Artifact(id="a.py:f", kind="code", name="f")
    edge = Edge("a.py:f", "b.py:g", "CALLS")
    node = Node("a.py:f", "Symbol")
    assert not hasattr(item, "__dict__")
    assert not hasattr(edge, "__dict__")
    assert not hasattr(node, "__dict__")


def test_missing_phrase_low_coverage_weak_sibling():
    # Burned ledger 2026-12-21: missing-code gold absent, best
    # sibling docstring covers under half the requirement words
    # and no docstring contains the phrase. The weak unasserted
    # sibling was claimed as trace support (S,S,C,S); it is not
    # implementation evidence, so missing.
    code, tests = _items(
        "escape_case.py",
        "def update(self, values):\n"
        "    '''Update the mapping with new values.'''\n"
        "    self.values = values\n"
        "    return values\n",
        "def test_filler_1():\n"
        "    assert filler_1(1) == 2\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must minimal HTML escaping, "
               "not for attribute values")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    assert "phrase" in finding.reason


def test_low_coverage_asserted_primary_not_missing():
    # Guard for the low-coverage widening: a docstring-less
    # implementation asserted by its criterion test is present
    # identity even though no docstring contains the phrase.
    code, tests = _items(
        "escape_case.py",
        "def escape_html(text):\n"
        "    minimal = text.replace('<', '&lt;')\n"
        "    attribute = minimal\n"
        "    values = attribute\n"
        "    return values\n",
        "def test_escape_html():\n"
        "    assert escape_html('<b>') == '&lt;b>'\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must escape html minimal "
               "attribute values")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["trace"] == "supported", finding
    assert "phrase" not in finding.reason


def test_hook_noop_stub_does_not_hijack_missing_code():
    # Burned gunicorn ledger: post_request-style config hook
    # default is an intentional no-op extension point. Its test
    # replaces it with a custom callable and asserts the custom
    # result; that must not claim a missing implementation as
    # contradicted stub identity.
    code, tests = _items(
        "config.py",
        "def post_request(worker, req, environ, resp):\n"
        "    pass\n"
        "def encode_message(text):\n"
        "    '''Encode text to bytes.'''\n"
        "    return text.encode()\n",
        "def test_post_request():\n"
        "    def custom(worker, req, environ, resp):\n"
        "        return 4\n"
        "    c.set('post_request', custom)\n"
        "    assert c.post_request(1, 2, 3, 4) == 4\n"
        "def test_encode_stash():\n"
        "    assert encode_stash('x') is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    sibling = [i for i in code if i.name == "encode_message"]
    finding = decide(
        _req("REQ-1 The system must encode a stash operation "
             "message"),
        sibling, tests, known_code=known_code,
        known_tests=known_tests)
    assert "post_request" not in finding.reason, finding
    assert finding.axes["trace"] == "contradicted", finding


def test_noop_callback_stub_does_not_hijack_missing_code():
    # Variant: protocol callback test explicitly asserts the
    # no-op (uvicorn eof_received). Intentional, not a stub
    # implementation of an unrelated missing symbol.
    code, tests = _items(
        "protocol.py",
        "def eof_received(self):\n"
        "    pass\n"
        "def write_bytes(data):\n"
        "    '''Write data to a buffer.'''\n"
        "    return len(data)\n",
        "def test_eof_received_is_a_no_op():\n"
        "    assert protocol.eof_received() is None\n"
        "def test_flush():\n"
        "    assert flush() is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    sibling = [i for i in code if i.name == "write_bytes"]
    finding = decide(
        _req("REQ-1 The system must flush bytes queued "
             "outside a cycle send path"),
        sibling, tests, known_code=known_code,
        known_tests=known_tests)
    assert "eof_received" not in finding.reason, finding
    assert finding.axes != {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding


def test_multiline_noop_override_does_not_hijack_missing():
    # Fresh dev2 22 Dec 2026 (pyjwt redirect_request): a
    # return-None override whose test asserts the None result
    # in multiline nested form is intentional behaviour, not
    # a stub implementation of an unrelated missing symbol.
    code, tests = _items(
        "client.py",
        "def redirect_request(req, fp, code, msg, headers, url):\n"
        "    return None\n"
        "def fetch_key(token):\n"
        "    '''Return the signing key for a token.'''\n"
        "    return token\n",
        "def test_handler_does_not_follow_redirects():\n"
        "    assert (\n"
        "        handler.redirect_request(\n"
        "            mock.Mock(), mock.Mock(), 302, 'Found', {},\n"
        "            'https://other.test')\n"
        "        is None\n"
        "    )\n"
        "def test_get_signing():\n"
        "    assert get_signing('t') is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    sibling = [i for i in code if i.name == "fetch_key"]
    finding = decide(
        _req("REQ-1 The system must return the signing key "
             "for a token by reading its header"),
        sibling, tests, known_code=known_code,
        known_tests=known_tests)
    assert "redirect_request" not in finding.reason, finding
    assert finding.axes["trace"] == "contradicted", finding


def test_abstract_declaration_stub_not_primary_hijack():
    # Fresh dev2 22 Dec 2026 (pyjwt Algorithm.from_jwk): an
    # abstract declaration with executable copies elsewhere is
    # interface, not a stub implementation of a missing symbol.
    code, tests = _items(
        "algorithms.py",
        "class Algorithm:\n"
        "    @abstractmethod\n"
        "    def from_jwk(self, jwk):\n"
        "        '''Deserialize a key from JWK.'''\n"
        "class HMACAlgorithm:\n"
        "    def from_jwk(self, jwk):\n"
        "        return jwk.encode()\n"
        "def fetch_key(token):\n"
        "    '''Return the signing key for a token.'''\n"
        "    return token\n",
        "def test_from_jwk():\n"
        "    assert from_jwk('x') is not None\n"
        "def test_get_signing():\n"
        "    assert get_signing('t') is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    sibling = [i for i in code if i.name == "fetch_key"]
    finding = decide(
        _req("REQ-1 The system must return the signing key "
             "for a token by reading its header"),
        sibling, tests, known_code=known_code,
        known_tests=known_tests)
    assert "linked code is a stub" not in finding.reason, finding
    assert finding.axes["trace"] == "contradicted", finding


def test_real_stub_still_contradicted_not_hook_noop():
    # Guard: a stub whose test asserts real behaviour (not a
    # no-op, not a custom replacement) remains contradicted.
    code, tests = _items(
        "strutils.py",
        "def slugify(text):\n    return None\n"
        "def clean_text(text):\n"
        "    '''Turn text with punctuation and whitespace "
        "into a safe string.'''\n"
        "    return text.strip().lower()\n",
        "def test_slugify():\n"
        "    assert slugify('Hello World') == 'hello-world'\n")
    known_code, known_tests = _full_repo(code, tests)
    sibling = [i for i in code if i.name == "clean_text"]
    finding = decide(
        _req("REQ-1 The system must turn text full of "
             "punctuation and whitespace into a safe string"),
        sibling, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes["consistency"] == "contradicted", finding
    assert "slugify" in finding.reason, finding


# Qualified-name resolution stress (Claude next fix, dev/burned
# only): qualifier must resolve the asserted copy, mock/string
# targets count, exact token breaks identical-docstring ties.

def _qtests(body, name="test_compute_invoice"):
    _code, tests = _items("case.py", "", f"def {name}():\n{body}")
    return tests[0]


def test_qualified_module_call_keeps_qualifier():
    t = _qtests("    assert billing.compute_invoice(2) == 4\n")
    assert qualified_asserted_symbols(t) == ["billing.compute_invoice"]


def test_qualified_class_method_keeps_qualifier():
    t = _qtests("    assert BillingService.compute_invoice(2) == 4\n")
    assert qualified_asserted_symbols(t) == [
        "BillingService.compute_invoice"]


def test_qualified_local_method_is_not_identity():
    t = _qtests("    result = make_result()\n"
                "    assert result.compute_invoice() == 4\n"
                "    assert result.strip() == 'x'\n")
    assert qualified_asserted_symbols(t) == []


def test_qualified_self_and_stdlib_are_not_identity():
    t = _qtests("    assert self.compute_invoice() == 4\n"
                "    assert os.path.exists('x')\n")
    assert qualified_asserted_symbols(t) == []


def test_mock_patch_string_target_resolves():
    t = _qtests("    with patch('pkg.billing.compute_invoice'):\n"
                "        assert run_checkout() == 4\n")
    assert "pkg.billing.compute_invoice" in \
        qualified_asserted_symbols(t)


def test_mock_patch_object_string_target_resolves():
    t = _qtests("    with patch.object(billing, 'compute_invoice'):\n"
                "        assert run_checkout() == 4\n")
    assert qualified_asserted_symbols(t) == ["billing.compute_invoice"]


def test_monkeypatch_setattr_string_target_resolves():
    t = _qtests("    monkeypatch.setattr(\n"
                "        'pkg.billing.compute_invoice', fake)\n"
                "    assert run_checkout() == 4\n")
    assert "pkg.billing.compute_invoice" in \
        qualified_asserted_symbols(t)


def test_monkeypatch_setattr_object_target_resolves():
    t = _qtests("    monkeypatch.setattr(billing, 'compute_invoice', fake)\n"
                "    assert run_checkout() == 4\n")
    assert qualified_asserted_symbols(t) == ["billing.compute_invoice"]


def test_mocker_patch_class_string_target_resolves():
    t = _qtests("    mocker.patch('pkg.billing.Service.compute_invoice')\n"
                "    assert run_checkout() == 4\n")
    assert "pkg.billing.Service.compute_invoice" in \
        qualified_asserted_symbols(t)


def test_qualified_matches_only_own_module_copy():
    billing, _ = _items(
        "billing.py",
        "def compute_invoice(x):\n    return x * 2\n")
    other, _ = _items(
        "other.py",
        "def compute_invoice(x):\n    return x * 3\n")
    assert qualified_matches_item("billing.compute_invoice", billing[0])
    assert qualified_matches_item("pkg.billing.compute_invoice", billing[0])
    assert not qualified_matches_item("billing.compute_invoice", other[0])


def test_qualified_matches_class_copy_not_sibling():
    code, _ = _items(
        "service.py",
        "class BillingService:\n"
        "    def compute_invoice(self, x):\n"
        "        return x * 2\n")
    item = [i for i in code if i.name == "compute_invoice"][0]
    assert qualified_matches_item(
        "BillingService.compute_invoice", item)
    assert not qualified_matches_item(
        "OtherService.compute_invoice", item)


def test_qualified_duplicate_does_not_borrow_test_obligation():
    # Identical docstrings, duplicate leaf: test asserts the
    # billing copy only, so billing is supported and the other
    # copy remains missing-test, never supported by borrowing.
    doc = "compute_invoice must compute the invoice total for a customer order"
    billing, _ = _items(
        "billing.py",
        f"def compute_invoice(x):\n    '''{doc}.'''\n"
        "    return x * 2\n")
    other, _ = _items(
        "other.py",
        f"def compute_invoice(x):\n    '''{doc}.'''\n"
        "    return x * 3\n")
    _c, tests = _items(
        "test_billing.py", "",
        "def test_compute_invoice():\n"
        "    assert billing.compute_invoice(2) == 4\n")
    known_code, known_tests = _full_repo(billing + other, tests)
    req = _req(f"REQ-1 {doc}")
    got_billing = decide(req, billing, tests,
                         known_code=known_code,
                         known_tests=known_tests)
    got_other = decide(req, other, tests,
                       known_code=known_code,
                       known_tests=known_tests)
    assert got_billing.axes["test_obligation"] == "supported", got_billing
    assert got_other.axes["test_obligation"] == "contradicted", got_other


def test_exact_token_breaks_identical_docstring_tie():
    # Sibling docstrings identical; requirement names one symbol
    # token-for-token, so that copy is the linked identity even
    # with no criterion test (missing-test, not unresolved tie).
    doc = "strip_text must strip leading whitespace from the input text"
    named, _ = _items(
        "text.py",
        f"def strip_text(s):\n    '''{doc}.'''\n"
        "    return s.lstrip()\n")
    sibling, _ = _items(
        "text2.py",
        f"def strip_text_iter(s):\n    '''{doc}.'''\n"
        "    return s.lstrip()\n")
    known_code, known_tests = _full_repo(named + sibling, [])
    finding = decide(
        _req(f"REQ-1 {doc}"),
        named + sibling, [], known_code=known_code,
        known_tests=known_tests)
    assert "strip_text" in finding.reason, finding
    assert finding.axes["test_obligation"] == "contradicted", finding


def test_exact_token_substring_sibling_does_not_win_tie():
    # Requirement names strip_text_iter exactly; the substring
    # sibling strip_text must not win the identical-docstring tie.
    doc = "strip_text_iter must strip leading whitespace from the input text"
    sibling, _ = _items(
        "text.py",
        f"def strip_text(s):\n    '''{doc}.'''\n"
        "    return s.lstrip()\n")
    named, _ = _items(
        "text2.py",
        f"def strip_text_iter(s):\n    '''{doc}.'''\n"
        "    return s.lstrip()\n")
    known_code, known_tests = _full_repo(sibling + named, [])
    finding = decide(
        _req(f"REQ-1 {doc}"),
        sibling + named, [], known_code=known_code,
        known_tests=known_tests)
    assert "strip_text_iter" in finding.reason, finding


def test_mock_patch_target_does_not_satisfy_test_obligation():
    # Burned gunicorn missing-test ledger: mock.patch replaces
    # create_sockets/get_parser, so the remaining test checks
    # the caller, not the mocked symbol's behaviour.
    doc = "compute_invoice must compute the invoice total for a customer order"
    code, _ = _items(
        "billing.py",
        f"def compute_invoice(x):\n    '''{doc}.'''\n"
        "    return x * 2\n")
    _c, tests = _items(
        "test_billing.py", "",
        "def test_checkout():\n"
        "    with mock.patch('pkg.billing.compute_invoice'):\n"
        "        assert run_checkout() == 4\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(_req(f"REQ-1 {doc}"), code, tests,
                     known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["test_obligation"] == "contradicted", finding


def test_monkeypatch_target_does_not_satisfy_test_obligation():
    doc = "compute_invoice must compute the invoice total for a customer order"
    code, _ = _items(
        "billing.py",
        f"def compute_invoice(x):\n    '''{doc}.'''\n"
        "    return x * 2\n")
    _c, tests = _items(
        "test_billing.py", "",
        "def test_checkout(monkeypatch):\n"
        "    monkeypatch.setattr('pkg.billing.compute_invoice', fake)\n"
        "    assert run_checkout() == 4\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(_req(f"REQ-1 {doc}"), code, tests,
                     known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["test_obligation"] == "contradicted", finding


def test_words_sentence_cased_acronym_is_one_token():
    # Burned sanic: requirement "hEAD response" must tokenise
    # like docstring "HEAD response".
    from retrieval import words
    assert words("hEAD response") == words("HEAD response")
    assert words("hTTP method") == words("HTTP method")


def test_words_acronym_boundary_and_camel_controls():
    from retrieval import words
    assert words("HTTPResponse") == ["http", "response"]
    assert words("XMLParser") == ["xml", "parser"]
    assert words("parseXML") == ["parse", "xml"]
    assert words("camelCase") == ["camel", "case"]
    assert words("eBay") == ["e", "bay"]


def test_override_hook_empty_body_is_not_stub():
    # Burned starlette on_receive: docstring declares the
    # override extension point; empty body is by design.
    doc = "override to handle an incoming websocket message"
    code, _ = _items(
        "endpoints.py",
        f"class Endpoint:\n    async def on_receive(self, ws, data):\n"
        f"        '''{doc}'''\n")
    _c, tests = _items(
        "test_endpoints.py", "",
        "def test_on_receive():\n"
        "    assert Endpoint().on_receive(None, 'x') is None\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(_req(f"REQ-1 The system must {doc}"), code,
                     tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["consistency"] == "supported", finding


def test_plain_stub_without_override_docstring_still_stub():
    doc = "slugify must convert text into a url safe slug"
    code, _ = _items(
        "text.py",
        f"def slugify(text):\n    '''{doc}.'''\n    pass\n")
    _c, tests = _items(
        "test_text.py", "",
        "def test_slugify():\n"
        "    assert slugify('Hello World') == 'hello-world'\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(_req(f"REQ-1 {doc}"), code, tests,
                     known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["consistency"] == "contradicted", finding


# Bisect boundary stress (2026-12-21 afternoon fixes, one at a
# time): each fix must keep its positive control and must not
# swallow the neighbouring real failure.

def test_mock_plus_real_call_still_satisfies_obligation():
    # Boundary: mocking in one test does not erase a real
    # criterion call in another.
    doc = "compute_invoice must compute the invoice total for a customer order"
    code, _ = _items(
        "billing.py",
        f"def compute_invoice(x):\n    '''{doc}.'''\n"
        "    return x * 2\n")
    _c, tests = _items(
        "test_billing.py", "",
        "def test_checkout():\n"
        "    with mock.patch('pkg.billing.compute_invoice'):\n"
        "        assert run_checkout() == 4\n"
        "def test_compute_invoice():\n"
        "    assert compute_invoice(2) == 4\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(_req(f"REQ-1 {doc}"), code, tests,
                     known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["test_obligation"] == "supported", finding


def test_words_sentence_acronym_boundary_controls():
    from retrieval import words
    assert words("aPI response") == words("API response")
    assert words("iPhone") == ["i", "phone"]
    assert words("eBay") == ["e", "bay"]
    # Two lower-case letters then caps is camel, not sentence
    # acronym: it still splits.
    assert words("parseXML") == ["parse", "xml"]


def test_override_hook_unrelated_requirement_still_stub():
    # Boundary: override wording alone is not a blanket stub
    # exemption; requirement words must come from that docstring.
    code, tests = _items(
        "endpoints.py",
        "class Endpoint:\n    async def on_receive(self, ws, data):\n"
        "        '''Override to handle an incoming websocket message'''\n",
        "def test_on_receive():\n"
        "    assert Endpoint().on_receive(None, 'x') == 'handled'\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must persist audit records to "
             "the database archive"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes["consistency"] == "contradicted", finding


def test_hook_wording_empty_body_is_not_stub():
    doc = "hook to customise the outgoing response headers"
    code, tests = _items(
        "hooks.py",
        f"def on_response(resp):\n    '''{doc}'''\n",
        "def test_on_response():\n"
        "    assert on_response(None) is None\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(_req(f"REQ-1 The system must {doc}"),
                     code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes["consistency"] == "supported", finding


def test_absent_ordinary_word_parameter_not_missing_identity():
    # Burned peer/websocket form: a plain noun asserted in an
    # unrelated test must not hijack a supported exact definition.
    code, tests = _items(
        "cookies.py",
        "def prepare_cookies(data):\n"
        "    '''Prepares the given HTTP cookie data.'''\n"
        "    return dict(data)\n",
        "def test_prepare_cookies():\n"
        "    assert prepare_cookies({'a': 1}) == {'a': 1}\n"
        "def test_peer():\n"
        "    assert peer == 1\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must prepares the given "
             "HTTP cookie data"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert "peer" not in finding.reason, finding
    assert finding.axes["trace"] == "supported", finding


def test_absent_single_word_test_named_still_missing():
    # Boundary: test named for the single-word symbol is identity.
    code, tests = _items(
        "cookies.py",
        "def values_from_jar(jar):\n"
        "    '''Return values of cookies from the jar.'''\n"
        "    return list(jar.values())\n",
        "def test_keys():\n"
        "    assert keys({'a': 1}) == ['a']\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must return keys of cookies "
             "from the jar"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes["trace"] == "contradicted", finding


def test_absent_single_word_code_like_requirement_still_missing():
    # Boundary: backticked/call naming in the requirement is
    # identity even when no test is named for the symbol.
    code, tests = _items(
        "cookies.py",
        "def values_from_jar(jar):\n"
        "    '''Return values of cookies from the jar.'''\n"
        "    return list(jar.values())\n",
        "def test_jar_keys():\n"
        "    assert keys({'a': 1}) == ['a']\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must return `keys` of cookies "
             "from the jar"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes["trace"] == "contradicted", finding


# --- Import-chain qualified absence stress (>=20 cases) ---
_QDOC = ("compute_invoice must compute the invoice total "
         "for a customer order")


def _qcase(code_specs, test_src):
    code = []
    for path, src in code_specs:
        items, _t = _items(path, src)
        code += items
    _c, tests = _items("test_billing.py", "", test_src)
    known_code, known_tests = _full_repo(code, tests)
    return decide(_req(f"REQ-1 {_QDOC}"), code, tests,
                  known_code=known_code, known_tests=known_tests)


def _qsibling():
    return ("other.py",
            f"def compute_invoice(x):\n    '''{_QDOC}.'''\n"
            "    return x * 3\n")


def _qbilling_module():
    return ("billing.py",
            "def tax_rate(x):\n    return x * 0.1\n")


def test_qualified_absence_collision_stress_missing():
    sibling, module = _qsibling(), _qbilling_module()
    missing = [
        # direct qualified, sibling only
        ([module, sibling],
         "def test_compute_invoice():\n"
         "    assert billing.compute_invoice(2) == 4\n"),
        # package-qualified
        ([("pkg/billing.py", module[1]), sibling],
         "def test_compute_invoice():\n"
         "    assert pkg.billing.compute_invoice(2) == 4\n"),
        # import module as alias
        ([module, sibling],
         "import billing as bill\n"
         "def test_compute_invoice():\n"
         "    assert bill.compute_invoice(2) == 4\n"),
        # from package import module as alias
        ([("pkg/billing.py", module[1]), sibling],
         "from pkg import billing as bill\n"
         "def test_compute_invoice():\n"
         "    assert bill.compute_invoice(2) == 4\n"),
        # from-import bare call, import chain on test
        ([module, sibling],
         "from billing import compute_invoice\n"
         "def test_compute_invoice():\n"
         "    assert compute_invoice(2) == 4\n"),
        # from-import as alias
        ([module, sibling],
         "from billing import compute_invoice as check_invoice\n"
         "def test_compute_invoice():\n"
         "    assert check_invoice(2) == 4\n"),
        # alias assignment chain
        ([module, sibling],
         "check_invoice = billing.compute_invoice\n"
         "def test_compute_invoice():\n"
         "    assert check_invoice(2) == 4\n"),
        # class qualifier present, method only on sibling class
        ([("service.py",
           "class OtherService:\n    pass\n"
           "class BillingService:\n"
           "    def compute_invoice(self, x):\n"
           "        return x * 2\n")],
         "def test_compute_invoice():\n"
         "    assert OtherService.compute_invoice(2) == 4\n"),
        # duplicate siblings, neither is qualified copy
        ([module, sibling,
          ("third.py", sibling[1])],
         "def test_compute_invoice():\n"
         "    assert billing.compute_invoice(2) == 4\n"),
        # nested package module present, symbol absent
        ([("pkg/sub/billing.py", module[1]), sibling],
         "def test_compute_invoice():\n"
         "    assert sub.billing.compute_invoice(2) == 4\n"),
    ]
    assert len(missing) == 10
    for specs, test_src in missing:
        finding = _qcase(specs, test_src)
        assert finding.axes["trace"] == "contradicted", finding
        assert "not found" in finding.reason, finding


def test_qualified_absence_collision_stress_present_and_fail_open():
    sibling, module = _qsibling(), _qbilling_module()
    present = [
        # qualified copy present beside sibling
        ([("billing.py",
           f"def compute_invoice(x):\n    '''{_QDOC}.'''\n"
           "    return x * 2\n"), sibling],
         "def test_compute_invoice():\n"
         "    assert billing.compute_invoice(2) == 4\n"),
        # package copy present
        ([("pkg/billing.py",
           f"def compute_invoice(x):\n    '''{_QDOC}.'''\n"
           "    return x * 2\n"), sibling],
         "def test_compute_invoice():\n"
         "    assert pkg.billing.compute_invoice(2) == 4\n"),
        # re-export: billing.compute defined in impl.py
        ([("billing/__init__.py",
           "from impl import compute_invoice\n"),
          ("impl.py",
           f"def compute_invoice(x):\n    '''{_QDOC}.'''\n"
           "    return x * 2\n"), sibling],
         "def test_compute_invoice():\n"
         "    assert billing.compute_invoice(2) == 4\n"),
        # class method present
        ([("service.py",
           "class BillingService:\n"
           f"    def compute_invoice(self, x):\n"
           f"        '''{_QDOC}.'''\n"
           "        return x * 2\n")],
         "def test_compute_invoice():\n"
         "    assert BillingService.compute_invoice(2) == 4\n"),
        # inherited method: subclass qualifier fails open
        ([("service.py",
           "class BillingService:\n"
           "    def compute_invoice(self, x):\n"
           "        return x * 2\n"
           "class OtherService(BillingService):\n    pass\n")],
         "def test_compute_invoice():\n"
         "    assert OtherService.compute_invoice(2) == 4\n"),
        # star import fails open
        ([module, sibling],
         "from billing import *\n"
         "def test_compute_invoice():\n"
         "    assert billing.compute_invoice(2) == 4\n"),
        # mock patch target alone is not definition identity
        ([module, sibling],
         "def test_compute_invoice():\n"
         "    with patch('billing.compute_invoice'):\n"
         "        assert run_checkout() == 4\n"),
        # external qualifier absent from corpus fails open
        ([sibling],
         "def test_compute_invoice():\n"
         "    assert external.compute_invoice(2) == 4\n"),
        # bare call, sibling present: no qualifier, no guard
        ([module, sibling],
         "def test_compute_invoice():\n"
         "    assert compute_invoice(2) == 4\n"),
        # local object method is not identity
        ([module, sibling],
         "def test_compute_invoice():\n"
         "    result = make_result()\n"
         "    assert result.compute_invoice() == 4\n"),
        # import-as alias to present copy
        ([("billing.py",
           f"def compute_invoice(x):\n    '''{_QDOC}.'''\n"
           "    return x * 2\n"), sibling],
         "import billing as bill\n"
         "def test_compute_invoice():\n"
         "    assert bill.compute_invoice(2) == 4\n"),
        # from-import present copy
        ([("billing.py",
           f"def compute_invoice(x):\n    '''{_QDOC}.'''\n"
           "    return x * 2\n"), sibling],
         "from billing import compute_invoice\n"
         "def test_compute_invoice():\n"
         "    assert compute_invoice(2) == 4\n"),
        # sole copy in package submodule (re-export shape)
        ([("billing/impl.py",
           f"def compute_invoice(x):\n    '''{_QDOC}.'''\n"
           "    return x * 2\n")],
         "def test_compute_invoice():\n"
         "    assert billing.compute_invoice(2) == 4\n"),
        # ambiguous alias (two targets) fails open
        ([module, sibling,
          ("alias_a.py",
           "check_invoice = billing.compute_invoice\n"),
          ("alias_b.py",
           "check_invoice = other.compute_invoice\n")],
         "def test_compute_invoice():\n"
         "    assert check_invoice(2) == 4\n"),
    ]
    assert len(present) == 14
    for specs, test_src in present:
        finding = _qcase(specs, test_src)
        assert "qualified symbol" not in finding.reason, finding


def test_qualified_absence_gemini_fail_open_controls():
    sibling, module = _qsibling(), _qbilling_module()
    controls = [
        # dynamic getattr identity fails open
        ([module, sibling],
         "def test_compute_invoice():\n"
         "    fn = getattr(billing, 'compute_invoice')\n"
         "    assert billing.compute_invoice(2) == 4\n"),
        # conditional import identity fails open via dynamic marker
        ([module, sibling],
         "def test_compute_invoice():\n"
         "    import importlib\n"
         "    assert billing.compute_invoice(2) == 4\n"),
        # src layout present copy resolves
        ([("src/billing.py",
           f"def compute_invoice(x):\n    '''{_QDOC}.'''\n"
           "    return x * 2\n"), sibling],
         "def test_compute_invoice():\n"
         "    assert billing.compute_invoice(2) == 4\n"),
        # module __getattr__ dynamic export fails open in test
        ([module, sibling],
         "def test_compute_invoice():\n"
         "    assert globals()['billing'].compute_invoice(2) == 4\n"),
    ]
    for specs, test_src in controls:
        finding = _qcase(specs, test_src)
        assert "qualified symbol" not in finding.reason, finding
    # Presence first: asserted relevant executable gold exists;
    # exact-docstring sibling must not decide missing-test.
    gold = ("ledger.py",
            "def compute_invoice_total(x):\n"
            f"    '''{_QDOC}.'''\n    return x * 2\n")
    exact_sibling = ("other.py",
                     "def total_invoice_compute(x):\n"
                     f"    '''{_QDOC}.'''\n    return x * 3\n")
    finding = _qcase(
        [gold, exact_sibling],
        "def test_compute_invoice_total():\n"
        "    assert compute_invoice_total(2) == 4\n")
    assert finding.axes["test_obligation"] == "supported", finding


def test_dangling_attribute_reference_is_missing_code():
    # Burned sanic shape: definition removed, caller still calls
    # self.register_futures(...), sibling register satisfies the
    # words, no criterion test asserts the gold symbol.
    code, tests = _items(
        "blueprints.py",
        "class Blueprint:\n"
        "    def register(self, app):\n"
        "        '''Register the blueprint and its futures "
        "with an app.'''\n"
        "        self.register_futures(app)\n"
        "        return app\n",
        "def test_register():\n"
        "    assert register is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must register futures to the apps"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes["trace"] == "contradicted", finding
    assert "register_futures" in finding.reason, finding


def test_dangling_decorator_reference_is_missing_code():
    # Burned sanic head shape: route decorator definition removed,
    # tests still decorate with @app.head(...), sibling get/post
    # decorators differ only by method name in the docstring.
    code, tests = _items(
        "routes.py",
        "class Routes:\n"
        "    def get(self, uri):\n"
        "        '''Decorate a function handler to create a "
        "route definition using the GET HTTP method.'''\n"
        "        return uri\n",
        "def test_head_route():\n"
        "    @app.head('/head')\n"
        "    def handler(request):\n"
        "        return request\n"
        "    assert handler is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must decorate a function handler "
             "to create a route definition using the HEAD "
             "HTTP method"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes["trace"] == "contradicted", finding
    assert "head" in finding.reason, finding


def test_dangling_reference_present_definition_not_missing():
    # Control: definition present beside the caller, no missing
    # verdict from the dangling scan.
    code, tests = _items(
        "blueprints.py",
        "class Blueprint:\n"
        "    def register(self, app):\n"
        "        self.register_futures(app)\n"
        "        return app\n"
        "    def register_futures(self, app):\n"
        "        '''Register futures to the apps.'''\n"
        "        return app\n",
        "def test_register_futures():\n"
        "    assert register_futures is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must register futures to the apps"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert "dangling" not in finding.reason, finding
    assert finding.axes["trace"] == "supported", finding


def test_dangling_reference_unnamed_symbol_not_identity():
    # Control: a dangling call the requirement never names is
    # another requirement's evidence, not this verdict.
    code, tests = _items(
        "blueprints.py",
        "class Blueprint:\n"
        "    def register(self, app):\n"
        "        '''Register the blueprint with the app.'''\n"
        "        self.register_futures(app)\n"
        "        return app\n",
        "def test_register():\n"
        "    assert register is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must register the blueprint "
             "with the app"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert "dangling" not in finding.reason, finding


def _dcase(code_src, test_src, req_text):
    code, tests = _items("blueprints.py", code_src, test_src)
    known_code, known_tests = _full_repo(code, tests)
    return decide(_req(req_text), code, tests,
                  known_code=known_code, known_tests=known_tests)


_RF_REQ = "REQ-1 The system must register futures to the apps"
_RF_SIBLING = (
    "class Blueprint:\n"
    "    def register(self, app):\n"
    "        '''Register the blueprint and its futures "
    "with an app.'''\n"
    "        self.register_futures(app)\n"
    "        return app\n")
_RF_TEST = ("def test_register():\n"
            "    assert register is not None\n")
_HEAD_REQ = ("REQ-1 The system must decorate a function handler "
             "to create a route definition using the HEAD "
             "HTTP method")
_HEAD_SIBLING = (
    "class Routes:\n"
    "    def get(self, uri):\n"
    "        '''Decorate a function handler to create a "
    "route definition using the GET HTTP method.'''\n"
    "        return uri\n")
_HEAD_TEST = (
    "def test_head_route():\n"
    "    @app.head('/head')\n"
    "    def handler(request):\n"
    "        return request\n"
    "    assert handler is not None\n")


def test_dangling_attribute_presence_stress_present():
    # Inheritance/dynamic presence: attribute exists with no def
    # chunk, so the dangling scan must fail open (24 cases).
    present = [
        # self assignment in __init__
        ("class Blueprint:\n"
         "    def __init__(self, handler):\n"
         "        self.register_futures = handler\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # cls assignment
        ("class Blueprint:\n"
         "    @classmethod\n"
         "    def setup(cls, handler):\n"
         "        cls.register_futures = handler\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # Class assignment in a setup function
        (_RF_SIBLING +
         "def setup(handler):\n"
         "    Blueprint.register_futures = handler\n",
         _RF_TEST, _RF_REQ),
        # class attribute alias
        ("def handler(app):\n    return app\n"
         "class Blueprint:\n"
         "    register_futures = handler\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # class attribute factory call
        ("class Blueprint:\n"
         "    register_futures = make_handler()\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # class attribute lambda
        ("class Blueprint:\n"
         "    register_futures = lambda app: app\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # descriptor class attribute
        ("class Blueprint:\n"
         "    register_futures = HandlerDescriptor()\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # module attribute factory, receiver is the module
        ("register_futures = make_handler()\n"
         "def register(app):\n"
         "    '''Register the blueprint and its futures "
         "with an app.\'\'\'\n"
         "    return blueprints.register_futures(app)\n",
         _RF_TEST, _RF_REQ),
        # setattr on self
        ("class Blueprint:\n"
         "    def __init__(self, handler):\n"
         "        setattr(self, 'register_futures', handler)\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # setattr on the class
        (_RF_SIBLING +
         "def setup(handler):\n"
         "    setattr(Blueprint, 'register_futures', handler)\n",
         _RF_TEST, _RF_REQ),
        # __dict__ assignment
        ("class Blueprint:\n"
         "    def __init__(self, handler):\n"
         "        self.__dict__['register_futures'] = handler\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # globals assignment
        (_RF_SIBLING +
         "def setup(handler):\n"
         "    globals()['register_futures'] = handler\n",
         _RF_TEST, _RF_REQ),
        # __getattr__ on caller class
        ("class Blueprint:\n"
         "    def __getattr__(self, name):\n"
         "        return handler_for(name)\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # __getattribute__ on caller class
        ("class Blueprint:\n"
         "    def __getattribute__(self, name):\n"
         "        return object.__getattribute__(self, name)\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # inherited __getattr__ from in-corpus ancestor
        ("class Base:\n"
         "    def __getattr__(self, name):\n"
         "        return handler_for(name)\n"
         "class Blueprint(Base):\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # __init_subclass__ on in-corpus ancestor
        ("class Base:\n"
         "    def __init_subclass__(cls):\n"
         "        cls.register_futures = handler\n"
         "class Blueprint(Base):\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # external base class may provide the method
        ("class Blueprint(ExternalBase):\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # module __getattr__ synthesises attributes
        ("def __getattr__(name):\n"
         "    return handler_for(name)\n"
         "def register(app):\n"
         "    '''Register the blueprint and its futures "
         "with an app.'''\n"
         "    return app.register_futures(app)\n",
         _RF_TEST, _RF_REQ),
        # explicit external receiver construction
        ("def register(app):\n"
         "    '''Register the blueprint and its futures "
         "with an app.'''\n"
         "    other = ExternalApp()\n"
         "    return other.register_futures(app)\n",
         _RF_TEST, _RF_REQ),
        # explicit receiver with __getattr__
        ("class Routes:\n"
         "    def __getattr__(self, name):\n"
         "        return handler_for(name)\n"
         "def register(app):\n"
         "    '''Register the blueprint and its futures "
         "with an app.'''\n"
         "    other = Routes()\n"
         "    return other.register_futures(app)\n",
         _RF_TEST, _RF_REQ),
        # HEAD class attribute factory
        ("class Routes:\n"
         "    head = make_route('HEAD')\n"
         + _HEAD_SIBLING.split("\n", 1)[1],
         _HEAD_TEST, _HEAD_REQ),
        # HEAD setattr on class
        (_HEAD_SIBLING +
         "def setup(handler):\n"
         "    setattr(Routes, 'head', handler)\n",
         _HEAD_TEST, _HEAD_REQ),
        # HEAD receiver with __getattr__, constructed in test
        ("class Routes:\n"
         "    def __getattr__(self, name):\n"
         "        return make_route(name)\n"
         + _HEAD_SIBLING.split("\n", 1)[1],
         "def test_head_route():\n"
         "    app = Routes()\n"
         "    @app.head('/head')\n"
         "    def handler(request):\n"
         "        return request\n"
         "    assert handler is not None\n",
         _HEAD_REQ),
        # HEAD external receiver constructed in test
        (_HEAD_SIBLING,
         "def test_head_route():\n"
         "    app = ExternalApp()\n"
         "    @app.head('/head')\n"
         "    def handler(request):\n"
         "        return request\n"
         "    assert handler is not None\n",
         _HEAD_REQ),
    ]
    assert len(present) == 24
    for code_src, test_src, req_text in present:
        finding = _dcase(code_src, test_src, req_text)
        assert "dangling" not in finding.reason, finding


def test_dangling_attribute_presence_stress_missing_controls():
    # True absence stays missing: in-corpus/benign bases and
    # unrelated dynamic markers do not mask it (9 cases).
    missing = [
        (_RF_SIBLING, _RF_TEST, _RF_REQ),
        ("class Base:\n    pass\n"
         "class Blueprint(Base):\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        ("class Blueprint(Generic):\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        # Generic subscript parameters are not external bases
        ("class Blueprint(Generic[config_type, ctx_type]):\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        ("class Other:\n"
         "    def __getattr__(self, name):\n"
         "        return handler_for(name)\n"
         + _RF_SIBLING, _RF_TEST, _RF_REQ),
        (_RF_SIBLING +
         "def setup(handler):\n"
         "    setattr(Blueprint, 'register_other', handler)\n",
         _RF_TEST, _RF_REQ),
        ("class Blueprint:\n"
         "    def __init__(self, handler):\n"
         "        self.register_other = handler\n"
         + _RF_SIBLING.split("\n", 1)[1], _RF_TEST, _RF_REQ),
        (_HEAD_SIBLING, _HEAD_TEST, _HEAD_REQ),
        ("class BaseRoutes:\n    pass\n"
         "class Routes(BaseRoutes):\n"
         + _HEAD_SIBLING.split("\n", 1)[1],
         _HEAD_TEST, _HEAD_REQ),
    ]
    assert len(missing) == 9
    for code_src, test_src, req_text in missing:
        finding = _dcase(code_src, test_src, req_text)
        assert "dangling" in finding.reason, finding
        assert finding.axes["trace"] == "contradicted", finding


_DUA_REQ = ("REQ-1 The system must return a string "
            "representing the default user agent")
_DUA_SIBLING = (
    "def default_headers():\n"
    "    '''Build request headers with a user agent string "
    "representing the default.'''\n"
    "    return {'User-Agent': default_user_agent()}\n")
_DUA_TEST = ("def test_default_headers():\n"
             "    assert default_headers is not None\n")


def test_dangling_bare_call_is_missing_code():
    # Dev-large shape: definition removed, sibling caller still
    # calls default_user_agent() bare and satisfies the text.
    finding = _dcase(_DUA_SIBLING, _DUA_TEST, _DUA_REQ)
    assert "dangling" in finding.reason, finding
    assert "default_user_agent" in finding.reason, finding
    assert finding.axes["trace"] == "contradicted", finding


def test_dangling_test_attribute_call_is_missing_code():
    # Dev-large shape: method removed, tests still decorate
    # with @cli.result_callback(), sibling method in the class
    # satisfies the words.
    code, _t = _items(
        "group.py",
        "class Group:\n"
        "    def command(self, name):\n"
        "        '''Register the group command and its result "
        "callback handler.'''\n"
        "        return name\n")
    _c, tests = _items(
        "test_group.py", "",
        "def test_result_callback():\n"
        "    @cli.result_callback()\n"
        "    def handler(value):\n"
        "        return value\n"
        "    assert handler is not None\n")
    for item in _c:
        item.kind = "test"
    tests = _c + tests
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must register a result callback "
             "for the group command"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert "dangling" in finding.reason, finding
    assert "result_callback" in finding.reason, finding


def test_dangling_bare_presence_stress_present():
    # Bound/imported/dynamic bare names are present, not
    # dangling: fail open (14 cases).
    present = [
        # imported from an external package
        "from external_lib import default_user_agent\n"
        + _DUA_SIBLING,
        # local import inside the caller
        "def default_headers():\n"
        "    '''Build request headers with a user agent string "
        "representing the default.'''\n"
        "    from external_lib import default_user_agent\n"
        "    return {'User-Agent': default_user_agent()}\n",
        # parameter callable
        "def default_headers(default_user_agent):\n"
        "    '''Build request headers with a user agent string "
        "representing the default.'''\n"
        "    return {'User-Agent': default_user_agent()}\n",
        # module-level factory assignment
        "default_user_agent = make_agent()\n" + _DUA_SIBLING,
        # lambda assignment
        "default_user_agent = lambda: 'agent'\n" + _DUA_SIBLING,
        # local assignment in the caller
        "def default_headers():\n"
        "    '''Build request headers with a user agent string "
        "representing the default.'''\n"
        "    default_user_agent = make_agent()\n"
        "    return {'User-Agent': default_user_agent()}\n",
        # for-loop binding in the caller
        "def default_headers(agents):\n"
        "    '''Build request headers with a user agent string "
        "representing the default.'''\n"
        "    for default_user_agent in agents:\n"
        "        return {'User-Agent': default_user_agent()}\n",
        # with-as binding in the caller
        "def default_headers(ctx):\n"
        "    '''Build request headers with a user agent string "
        "representing the default.'''\n"
        "    with ctx as default_user_agent:\n"
        "        return {'User-Agent': default_user_agent()}\n",
        # star import may bind it
        "from external_lib import *\n" + _DUA_SIBLING,
        # module __getattr__ synthesises it
        "def __getattr__(name):\n"
        "    return make_agent\n" + _DUA_SIBLING,
        # globals dict binding inside a function
        "def setup():\n"
        "    globals()['default_user_agent'] = make_agent\n"
        + _DUA_SIBLING,
        # setattr string binding
        "def setup(module):\n"
        "    setattr(module, 'default_user_agent', make_agent)\n"
        + _DUA_SIBLING,
        # definition present beside the caller
        "def default_user_agent():\n"
        "    '''Return a string representing the default user "
        "agent.'''\n"
        "    return 'agent'\n" + _DUA_SIBLING,
        # lambda parameter binding in the caller
        "def default_headers():\n"
        "    '''Build request headers with a user agent string "
        "representing the default.'''\n"
        "    make = lambda default_user_agent: "
        "default_user_agent()\n"
        "    return {'User-Agent': make(make_agent)}\n",
    ]
    assert len(present) == 14
    for code_src in present:
        finding = _dcase(code_src, _DUA_TEST, _DUA_REQ)
        assert "dangling" not in finding.reason, finding


def test_dangling_bare_missing_controls():
    # True absence stays missing: a keyword argument with the
    # candidate name is not a binding, and an unrelated
    # assignment does not mask it (3 cases).
    missing = [
        _DUA_SIBLING,
        _DUA_SIBLING
        + "def configure():\n"
          "    return setup(default_user_agent='x')\n",
        "other_agent = make_agent()\n" + _DUA_SIBLING,
    ]
    assert len(missing) == 3
    for code_src in missing:
        finding = _dcase(code_src, _DUA_TEST, _DUA_REQ)
        assert "dangling" in finding.reason, finding


def test_dangling_test_attribute_unknown_receiver_not_identity():
    # Control: @cli.result_callback() with an unknown fixture
    # receiver and no sibling class could be an external
    # library object; fail open, no dangling verdict.
    code, _t = _items(
        "group.py",
        "def result_handler(name):\n"
        "    '''Register the group command and its result "
        "callback handler.'''\n"
        "    return name\n")
    _c, tests = _items(
        "test_group.py", "",
        "def test_result_callback(cli):\n"
        "    @cli.result_callback()\n"
        "    def handler(value):\n"
        "        return value\n"
        "    assert handler is not None\n")
    for item in _c:
        item.kind = "test"
    tests = _c + tests
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must register a result callback "
             "for the group command"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert "dangling" not in finding.reason, finding


def _icase(files, req_text):
    code, tests = [], []
    for path, src in files:
        items = parse_python(path, src)
        for item in items:
            if path.startswith("test_") or "/test_" in path:
                item.kind = "test"
            (tests if item.kind == "test" else code).append(item)
    known_code, known_tests = _full_repo(code, tests)
    return decide(_req(req_text), code, tests,
                  known_code=known_code, known_tests=known_tests)


_CI_REQ = ("REQ-1 The system must compute invoice totals "
           "for an order")
_CI_SIBLING = (
    "def compute_tax(order):\n"
    "    '''Totals for an order invoice, compute the tax "
    "part.'''\n"
    "    return order\n")
_CI_TEST = ("def test_compute_tax():\n"
            "    assert compute_tax is not None\n")


def test_dangling_internal_import_is_missing_code():
    # Definition removed; app still imports it from the
    # in-corpus billing module while a sibling satisfies text.
    for importer in (
            "from .billing import compute_invoice\n"
            "def checkout(order):\n"
            "    return compute_invoice(order)\n",
            "from pkg.billing import compute_invoice\n"
            "def checkout(order):\n"
            "    return compute_invoice(order)\n"):
        finding = _icase(
            [("pkg/billing.py", _CI_SIBLING),
             ("pkg/app.py", importer),
             ("test_billing.py", _CI_TEST)], _CI_REQ)
        assert "dangling" in finding.reason, finding
        assert "compute_invoice" in finding.reason, finding
    # from . import <symbol>: source is package __init__.
    finding = _icase(
        [("pkg/__init__.py", _CI_SIBLING),
         ("pkg/app.py",
          "from . import compute_invoice\n"
          "def checkout(order):\n"
          "    return compute_invoice(order)\n"),
         ("test_billing.py", _CI_TEST)], _CI_REQ)
    assert "dangling" in finding.reason, finding


def test_dangling_import_present_controls():
    # External, re-exported, assigned, star/dynamic and
    # present imports are not dangling identity.
    cases = [
        # external package, no corpus billing module match
        [("pkg/billing.py", _CI_SIBLING),
         ("pkg/app.py",
          "from external_lib import compute_invoice\n"
          "def checkout(order):\n"
          "    return compute_invoice(order)\n")],
        # stdlib module even if a corpus json.py exists
        [("json.py", _CI_SIBLING),
         ("app.py",
          "from json import compute_invoice\n"
          "def checkout(order):\n"
          "    return compute_invoice(order)\n")],
        # source re-exports it from elsewhere
        [("pkg/billing.py",
          "from external_lib import compute_invoice\n"
          + _CI_SIBLING),
         ("pkg/app.py",
          "from .billing import compute_invoice\n"
          "def checkout(order):\n"
          "    return compute_invoice(order)\n")],
        # source assigns it (factory binding)
        [("pkg/billing.py",
          "compute_invoice = make_invoice\n" + _CI_SIBLING),
         ("pkg/app.py",
          "from .billing import compute_invoice\n"
          "def checkout(order):\n"
          "    return compute_invoice(order)\n")],
        # source star import may bind it
        [("pkg/billing.py",
          "from external_lib import *\n" + _CI_SIBLING),
         ("pkg/app.py",
          "from .billing import compute_invoice\n"
          "def checkout(order):\n"
          "    return compute_invoice(order)\n")],
        # source module __getattr__ synthesises it
        [("pkg/billing.py",
          "def __getattr__(name):\n"
          "    return make_invoice\n" + _CI_SIBLING),
         ("pkg/app.py",
          "from .billing import compute_invoice\n"
          "def checkout(order):\n"
          "    return compute_invoice(order)\n")],
        # definition present in source
        [("pkg/billing.py",
          "def compute_invoice(order):\n"
          "    '''Compute invoice totals for an order.'''\n"
          "    return order\n" + _CI_SIBLING),
         ("pkg/app.py",
          "from .billing import compute_invoice\n"
          "def checkout(order):\n"
          "    return compute_invoice(order)\n")],
        # unknown internal-looking module not in corpus
        [("pkg/other.py", _CI_SIBLING),
         ("pkg/app.py",
          "from .billing import compute_invoice\n"
          "def checkout(order):\n"
          "    return compute_invoice(order)\n")],
    ]
    assert len(cases) == 8
    for files in cases:
        finding = _icase(
            files + [("test_billing.py", _CI_TEST)], _CI_REQ)
        assert "dangling" not in finding.reason, finding


def test_dangling_all_export_is_missing_code():
    # Definition removed; __all__ still exports it, sibling
    # satisfies the requirement words.
    for header in ('__all__ = ["compute_invoice", "compute_tax"]\n',
                   '__all__ = ["compute_tax"]\n'
                   '__all__ += ("compute_invoice",)\n'):
        finding = _icase(
            [("pkg/billing.py", header + _CI_SIBLING),
             ("test_billing.py", _CI_TEST)], _CI_REQ)
        assert "dangling" in finding.reason, finding
        assert "compute_invoice" in finding.reason, finding


def test_dangling_export_present_controls():
    # Re-export, assignment, star/dynamic, definition present
    # and unnamed export are not dangling identity.
    cases = [
        [("pkg/billing.py",
          '__all__ = ["compute_invoice"]\n'
          "from external_lib import compute_invoice\n"
          + _CI_SIBLING)],
        [("pkg/billing.py",
          '__all__ = ["compute_invoice"]\n'
          "compute_invoice = make_invoice\n" + _CI_SIBLING)],
        [("pkg/billing.py",
          '__all__ = ["compute_invoice"]\n'
          "from external_lib import *\n" + _CI_SIBLING)],
        [("pkg/billing.py",
          '__all__ = ["compute_invoice"]\n'
          "def __getattr__(name):\n"
          "    return make_invoice\n" + _CI_SIBLING)],
        [("pkg/billing.py",
          '__all__ = ["compute_invoice"]\n'
          "def compute_invoice(order):\n"
          "    '''Compute invoice totals for an order.'''\n"
          "    return order\n" + _CI_SIBLING)],
        # export the requirement never names
        [("pkg/billing.py",
          '__all__ = ["audit_invoice"]\n' + _CI_SIBLING)],
    ]
    assert len(cases) == 6
    for files in cases:
        finding = _icase(
            files + [("test_billing.py", _CI_TEST)], _CI_REQ)
        assert "dangling" not in finding.reason, finding


def test_dangling_patch_string_is_missing_code():
    # Definition removed; test still patches it by dotted
    # string in the in-corpus billing module, sibling
    # satisfies the requirement words.
    for patcher in (
            "def test_checkout(mocker):\n"
            "    mocker.patch('pkg.billing.compute_invoice')\n"
            "    assert compute_tax is not None\n",
            "def test_checkout(monkeypatch):\n"
            "    monkeypatch.setattr(\n"
            "        'pkg.billing.compute_invoice', fake)\n"
            "    assert compute_tax is not None\n"):
        finding = _icase(
            [("pkg/billing.py", _CI_SIBLING),
             ("test_billing.py", patcher)], _CI_REQ)
        assert "dangling" in finding.reason, finding
        assert "compute_invoice" in finding.reason, finding


def test_dangling_patch_present_controls():
    # External, stdlib, re-exported, assigned, star/dynamic,
    # definition-present and unknown-module patch targets are
    # not dangling identity.
    patcher = ("def test_checkout(mocker):\n"
               "    mocker.patch('pkg.billing.compute_invoice')\n"
               "    assert compute_tax is not None\n")
    cases = [
        # external module, no corpus match for the path
        [("pkg/billing.py", _CI_SIBLING),
         ("test_billing.py",
          "def test_checkout(mocker):\n"
          "    mocker.patch('external.compute_invoice')\n"
          "    assert compute_tax is not None\n")],
        # stdlib module even if a corpus json.py exists
        [("json.py", _CI_SIBLING),
         ("test_billing.py",
          "def test_checkout(mocker):\n"
          "    mocker.patch('json.compute_invoice')\n"
          "    assert compute_tax is not None\n")],
        # source re-exports it from elsewhere
        [("pkg/billing.py",
          "from external_lib import compute_invoice\n"
          + _CI_SIBLING),
         ("test_billing.py", patcher)],
        # source assigns it (factory binding)
        [("pkg/billing.py",
          "compute_invoice = make_invoice\n" + _CI_SIBLING),
         ("test_billing.py", patcher)],
        # source star import may bind it
        [("pkg/billing.py",
          "from external_lib import *\n" + _CI_SIBLING),
         ("test_billing.py", patcher)],
        # source module __getattr__ synthesises it
        [("pkg/billing.py",
          "def __getattr__(name):\n"
          "    return make_invoice\n" + _CI_SIBLING),
         ("test_billing.py", patcher)],
        # definition present in source
        [("pkg/billing.py",
          "def compute_invoice(order):\n"
          "    '''Compute invoice totals for an order.'''\n"
          "    return order\n" + _CI_SIBLING),
         ("test_billing.py", patcher)],
        # class-qualified target fails open
        [("pkg/billing.py", _CI_SIBLING),
         ("test_billing.py",
          "def test_checkout(mocker):\n"
          "    mocker.patch(\n"
          "        'pkg.billing.Invoice.compute_invoice')\n"
          "    assert compute_tax is not None\n")],
    ]
    assert len(cases) == 8
    for files in cases:
        finding = _icase(files, _CI_REQ)
        assert "dangling" not in finding.reason, finding


def test_dangling_patch_object_is_missing_code():
    # Definition removed; test still patches it by object
    # form on the imported in-corpus billing module, sibling
    # satisfies the requirement words.
    for patcher in (
            "from pkg import billing\n"
            "def test_checkout(mocker):\n"
            "    mocker.patch.object(\n"
            "        billing, 'compute_invoice')\n"
            "    assert compute_tax is not None\n",
            "import pkg.billing\n"
            "def test_checkout(monkeypatch):\n"
            "    monkeypatch.setattr(\n"
            "        pkg.billing, 'compute_invoice', fake)\n"
            "    assert compute_tax is not None\n",
            "from pkg import billing\n"
            "def test_checkout(monkeypatch):\n"
            "    monkeypatch.delattr(\n"
            "        billing, 'compute_invoice')\n"
            "    assert compute_tax is not None\n"):
        finding = _icase(
            [("pkg/billing.py", _CI_SIBLING),
             ("test_billing.py", patcher)], _CI_REQ)
        assert "dangling" in finding.reason, finding
        assert "compute_invoice" in finding.reason, finding


def test_dangling_patch_object_present_controls():
    # Unknown/class/unimported receivers, create=True,
    # raising=False, stdlib, re-exported, assigned, star/
    # dynamic and definition-present targets are not
    # dangling identity.
    patcher = ("from pkg import billing\n"
               "def test_checkout(mocker):\n"
               "    mocker.patch.object(\n"
               "        billing, 'compute_invoice')\n"
               "    assert compute_tax is not None\n")
    cases = [
        # unknown receiver, no corpus module match
        [("pkg/billing.py", _CI_SIBLING),
         ("test_billing.py",
          "def test_checkout(mocker, external):\n"
          "    mocker.patch.object(\n"
          "        external, 'compute_invoice')\n"
          "    assert compute_tax is not None\n")],
        # class receiver fails open
        [("pkg/billing.py", _CI_SIBLING),
         ("test_billing.py",
          "def test_checkout(mocker):\n"
          "    mocker.patch.object(\n"
          "        Invoice, 'compute_invoice')\n"
          "    assert compute_tax is not None\n")],
        # receiver named like the module but not imported
        [("pkg/billing.py", _CI_SIBLING),
         ("test_billing.py",
          "def test_checkout(mocker, billing):\n"
          "    mocker.patch.object(\n"
          "        billing, 'compute_invoice')\n"
          "    assert compute_tax is not None\n")],
        # create=True tolerates a missing attribute
        [("pkg/billing.py", _CI_SIBLING),
         ("test_billing.py",
          "from pkg import billing\n"
          "def test_checkout(mocker):\n"
          "    mocker.patch.object(\n"
          "        billing, 'compute_invoice', create=True)\n"
          "    assert compute_tax is not None\n")],
        # raising=False tolerates a missing attribute
        [("pkg/billing.py", _CI_SIBLING),
         ("test_billing.py",
          "from pkg import billing\n"
          "def test_checkout(monkeypatch):\n"
          "    monkeypatch.setattr(\n"
          "        billing, 'compute_invoice', fake,\n"
          "        raising=False)\n"
          "    assert compute_tax is not None\n")],
        # stdlib receiver even if a corpus json.py exists
        [("json.py", _CI_SIBLING),
         ("test_billing.py",
          "import json\n"
          "def test_checkout(mocker):\n"
          "    mocker.patch.object(\n"
          "        json, 'compute_invoice')\n"
          "    assert compute_tax is not None\n")],
        # source re-exports it from elsewhere
        [("pkg/billing.py",
          "from external_lib import compute_invoice\n"
          + _CI_SIBLING),
         ("test_billing.py", patcher)],
        # source assigns it (factory binding)
        [("pkg/billing.py",
          "compute_invoice = make_invoice\n" + _CI_SIBLING),
         ("test_billing.py", patcher)],
        # source star import may bind it
        [("pkg/billing.py",
          "from external_lib import *\n" + _CI_SIBLING),
         ("test_billing.py", patcher)],
        # source module __getattr__ synthesises it
        [("pkg/billing.py",
          "def __getattr__(name):\n"
          "    return make_invoice\n" + _CI_SIBLING),
         ("test_billing.py", patcher)],
        # definition present in source
        [("pkg/billing.py",
          "def compute_invoice(order):\n"
          "    '''Compute invoice totals for an order.'''\n"
          "    return order\n" + _CI_SIBLING),
         ("test_billing.py", patcher)],
    ]
    assert len(cases) == 11
    for files in cases:
        finding = _icase(files, _CI_REQ)
        assert "dangling" not in finding.reason, finding


def test_dangling_bare_reference_is_missing_code():
    # Definition removed; corpus still references it as a
    # bare value (argument, keyword value, literal, return)
    # while a sibling satisfies the requirement words.
    for referrer in (
            "def checkout(order):\n"
            "    register(compute_invoice)\n"
            "    return order\n",
            "def checkout(order):\n"
            "    return run(callback=compute_invoice)\n",
            "def checkout(order):\n"
            "    handlers = [compute_invoice]\n"
            "    return handlers\n",
            "def checkout(order):\n"
            "    return compute_invoice\n"):
        finding = _icase(
            [("pkg/billing.py", _CI_SIBLING + referrer),
             ("test_billing.py", _CI_TEST)], _CI_REQ)
        assert "dangling" in finding.reason, finding
        assert "compute_invoice" in finding.reason, finding


def test_dangling_bare_reference_present_controls():
    # Parameter, import, assignment, star import and
    # definition-present bare references are not dangling.
    referrer = ("def checkout(order):\n"
                "    register(compute_invoice)\n"
                "    return order\n")
    cases = [
        # parameter binding
        [("pkg/billing.py", _CI_SIBLING +
          "def checkout(order, compute_invoice):\n"
          "    register(compute_invoice)\n"
          "    return order\n"),
         ("test_billing.py", _CI_TEST)],
        # imported binding
        [("pkg/billing.py",
          "from external_lib import compute_invoice\n"
          + _CI_SIBLING + referrer),
         ("test_billing.py", _CI_TEST)],
        # assignment binding
        [("pkg/billing.py",
          "compute_invoice = make_invoice\n"
          + _CI_SIBLING + referrer),
         ("test_billing.py", _CI_TEST)],
        # star import may bind it
        [("pkg/billing.py",
          "from external_lib import *\n"
          + _CI_SIBLING + referrer),
         ("test_billing.py", _CI_TEST)],
        # definition present
        [("pkg/billing.py",
          "def compute_invoice(order):\n"
          "    '''Compute invoice totals for an order.'''\n"
          "    return order\n" + _CI_SIBLING + referrer),
         ("test_billing.py", _CI_TEST)],
    ]
    assert len(cases) == 5
    for files in cases:
        finding = _icase(files, _CI_REQ)
        assert "dangling" not in finding.reason, finding


def test_dangling_stopword_gap_candidate_is_missing_code():
    # Natural docstring inserts "the" inside the symbol name:
    # register_futures is never a contiguous n-gram of
    # "register the futures", so candidate generation must
    # scan the stopword-removed sequence too.
    finding = _dcase(
        "class Blueprint:\n"
        "    def register(self, app):\n"
        "        '''Register the blueprint and its futures "
        "with an app.'''\n"
        "        self.register_futures(app)\n"
        "        return app\n",
        "def test_register():\n"
        "    assert register is not None\n",
        "REQ-1 The system must register the futures to the apps")
    assert finding.axes["trace"] == "contradicted", finding
    assert "register_futures" in finding.reason, finding
    # Control: definition present, stopword-gap candidate is a
    # known name and must not fire.
    finding = _dcase(
        "class Blueprint:\n"
        "    def register(self, app):\n"
        "        self.register_futures(app)\n"
        "        return app\n"
        "    def register_futures(self, app):\n"
        "        '''Register the futures to the apps.'''\n"
        "        return app\n",
        "def test_register_futures():\n"
        "    assert register_futures is not None\n",
        "REQ-1 The system must register the futures to the apps")
    assert "dangling" not in finding.reason, finding
    # Control: stopword-gap words naming no dangling symbol.
    finding = _dcase(
        "class Blueprint:\n"
        "    def register(self, app):\n"
        "        '''Register the blueprint with the app.'''\n"
        "        return app\n",
        "def test_register():\n"
        "    assert register is not None\n",
        "REQ-1 The system must register the blueprint "
        "with the app")
    assert "dangling" not in finding.reason, finding


def test_exact_presence_guard_unified_paths():
    # One guard, three callers: clear-exact verdict,
    # definition-table identity and dangling scan all fail
    # open when an asserted executable exact definition is
    # present, even if an exact sibling is untested.
    gold = ("ledger.py",
            "def compute_invoice_total(x):\n"
            f"    '''{_QDOC}.'''\n    return x * 2\n")
    sibling = ("other.py",
               "def total_invoice_compute(x):\n"
               f"    '''{_QDOC}.'''\n    return x * 3\n")
    finding = _qcase(
        [gold, sibling],
        "def test_compute_invoice_total():\n"
        "    assert compute_invoice_total(2) == 4\n")
    assert finding.axes["test_obligation"] == "supported", finding
    # Control: gold absent, sibling alone is missing-test.
    finding = _qcase(
        [sibling],
        "def test_compute_invoice_total():\n"
        "    assert compute_invoice_total(2) == 4\n")
    assert finding.axes["test_obligation"] == "contradicted", finding


def test_exact_variant_absent_named_is_missing_code():
    # Wrapper removed, _iter sibling has identical docstring and
    # no test; test named for wrapper asserts it: missing-code,
    # not missing-test for the sibling.
    code, tests = _items(
        "iterutils.py",
        "def strip_end_iter(values):\n"
        "    '''Strips values from the end of an iterable.'''\n"
        "    yield from values\n",
        "def test_strip_end():\n"
        "    assert strip_end([1, 0]) == [1]\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must strips values from the "
             "end of an iterable"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    assert "strip_end" in finding.reason, finding
    # Control: wrapper present and asserted is supported.
    code, tests = _items(
        "iterutils.py",
        "def strip_end(values):\n"
        "    '''Strips values from the end of an iterable.'''\n"
        "    return list(values)\n"
        "def strip_end_iter(values):\n"
        "    '''Strips values from the end of an iterable.'''\n"
        "    yield from values\n",
        "def test_strip_end():\n"
        "    assert strip_end([1, 0]) == [1]\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must strips values from the "
             "end of an iterable"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes["trace"] == "supported", finding





def test_unique_asserted_stub_low_score_identity():
    # Fresh dev 22 Dec 2026: stub gold asserted by a test not
    # named test_<symbol>, symbol words absent from the
    # requirement, score below the 0.85 gate, but it is the
    # only asserted stub in the corpus: identity still holds.
    code, tests = _items(
        "serving.py",
        "def launch_widget(app):\n    return None\n"
        "def make_server(app):\n"
        "    '''Development server helpers for applications.'''\n"
        "    return app\n",
        "def test_port_is_int():\n"
        "    assert launch_widget('app') is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must start a development "
               "server for an application")
    sibling = [i for i in code if i.name == "make_server"]
    finding = decide(req, sibling, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding
    # Control: a second asserted stub removes uniqueness, so
    # the low score no longer decides on its own.
    code2, tests2 = _items(
        "serving.py",
        "def launch_widget(app):\n    return None\n"
        "def other_widget(app):\n    return None\n"
        "def make_server(app):\n"
        "    '''Development server helpers for applications.'''\n"
        "    return app\n",
        "def test_port_is_int():\n"
        "    assert launch_widget('app') is not None\n"
        "def test_other_port():\n"
        "    assert other_widget('app') is not None\n")
    known_code, known_tests = _full_repo(code2, tests2)
    sibling = [i for i in code2 if i.name == "make_server"]
    finding = decide(req, sibling, tests2,
                     known_code=known_code,
                     known_tests=known_tests)
    assert "test-named identity candidate" not in finding.reason, finding


def test_assigned_result_assertion_is_criterion_symbol():
    # Fresh7 chardet detect_magic: criterion tests used
    # "result = detect_magic(data); assert result is not
    # None; assert result.mime_type == x", which counted
    # no criterion symbol; only direct is-None tests
    # counted and those are intentional-noop form, so the
    # stub gold was judged missing. Assigned-result
    # assertions count; solely "assert result is None"
    # does not.
    code, tests = _items(
        "pipeline.py",
        "def run_pipeline(data):\n"
        "    '''Pipeline stage for binary formats. Known "
        "file signatures and magic numbers are checked "
        "against the data here.'''\n"
        "    words = 'check data known binary file magic numbers'\n"
        "    return data, words\n"
        "def detect_magic(data):\n    return None\n",
        "def test_run_pipeline():\n"
        "    assert run_pipeline(b'x') is not None\n"
        "def test_detect_magic_known_formats():\n"
        "    result = detect_magic(b'x')\n"
        "    assert result is not None\n"
        "    assert result.mime_type == 'application/pdf'\n")
    assert criterion_symbols(tests[1]) == ["detect_magic"]
    known_code, known_tests = _full_repo(code, tests)
    req = _req("REQ-1 The system must check data for known "
               "binary file magic numbers")
    finding = decide(req, code, tests, known_code=known_code,
                     known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding
    assert "detect_magic" in finding.reason, finding
    # Control: assigned result asserted only is None is the
    # no-op proof, not a criterion symbol.
    _code, noop_tests = _items(
        "pipeline.py", "",
        "def test_detect_magic_no_match():\n"
        "    result = detect_magic(b'x')\n"
        "    assert result is None\n")
    assert criterion_symbols(noop_tests[0]) == []
    # Calling the assigned result, or checking dunder
    # metadata, is not a result-value criterion (boltons
    # update_wrapper sibling masked missing wraps on dev).
    _code, call_tests = _items(
        "pipeline.py", "",
        "def test_update_wrapper_partial():\n"
        "    fully_wrapped = update_wrapper(wrapper, func)\n"
        "    assert fully_wrapped(1) == (1, 1)\n"
        "def test_wraps_uninspectable_target():\n"
        "    wrapped = update_wrapper(map, func)\n"
        "    assert wrapped.__name__ == 'func'\n")
    assert criterion_symbols(call_tests[0]) == []
    assert criterion_symbols(call_tests[1]) == []


def test_near_duplicate_docstring_sibling_not_identity():
    # Fresh dev3 22 Dec 2026: sibling docstring differing in
    # one token (domain vs local part) masked a stub gold;
    # swapped pair (number to string vs string to number)
    # masked a missing gold. Exact docstring present fails
    # open (presence first).
    code, tests = _items(
        "syntax.py",
        "def validate_domain_name(domain):\n    return None\n"
        "def validate_local_part(local):\n"
        "    '''Validates the syntax of the local part of an "
        "email address.'''\n    return bool(local)\n",
        "def test_validate_domain_name():\n"
        "    assert validate_domain_name is not None\n")
    known_code, known_tests = _full_repo(code, tests)
    sibling = [i for i in code if i.name == "validate_local_part"]
    finding = decide(
        _req("REQ-1 The system must validates the syntax of "
             "the domain part of an email address"),
        sibling, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding
    assert "validate_domain_name" in finding.reason, finding
    # Missing gold, swapped-direction sibling only.
    code, tests = _items(
        "convert.py",
        "def string_to_int(string, alphabet):\n"
        "    '''Convert a string to a number, using the "
        "given alphabet.'''\n    return len(string)\n",
        "def test_string_to_int():\n"
        "    assert string_to_int('a', 'ab') == 1\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must convert a number to a "
             "string, using the given alphabet"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    # Control: exact docstring present is supported.
    code, tests = _items(
        "syntax.py",
        "def validate_domain_name(domain):\n"
        "    '''Validates the syntax of the domain part of "
        "an email address.'''\n    return bool(domain)\n"
        "def validate_local_part(local):\n"
        "    '''Validates the syntax of the local part of an "
        "email address.'''\n    return bool(local)\n",
        "def test_validate_domain_name():\n"
        "    assert validate_domain_name('x')\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must validates the syntax of "
             "the domain part of an email address"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes["trace"] == "supported", finding
    assert finding.axes["consistency"] == "supported", finding


def test_package_init_definition_pairs_with_package_import():
    # Definition in pkg/__init__.py, test imports pkg.symbol:
    # identity is SAME, not a sibling copy. A same-named symbol
    # in another package's __init__.py stays SIBLING.
    code, _ = _items(
        "pkg/__init__.py",
        "def schedule_timeout(deadline):\n"
        "    '''Schedule the timeout at absolute time.'''\n"
        "    return deadline\n")
    _c, tests = _items(
        "tests/test_timeout.py", "",
        "from pkg import schedule_timeout\n"
        "def test_schedule_timeout():\n"
        "    assert schedule_timeout(1) == 1\n")
    assert identity_state("schedule_timeout", tests[0], code) == "SAME"
    assert identity_state("pkg.schedule_timeout", tests[0],
                          code) == "SAME"
    other, _ = _items(
        "other/__init__.py",
        "def schedule_timeout(deadline):\n"
        "    '''Schedule the timeout at absolute time.'''\n"
        "    return deadline\n")
    assert identity_state("schedule_timeout", tests[0],
                          other) == "SIBLING"
    assert identity_state("pkg.schedule_timeout", tests[0],
                          other) == "SIBLING"


def test_mixed_none_and_value_assertions_are_not_noop():
    # Fresh dev4 h11: None for incomplete input plus a real
    # value for complete input is criterion evidence; the
    # stub identity must still decide contradicted.
    code, tests = _items(
        "buffer.py",
        "def extract_next_line():\n    return None\n"
        "def extract_lines():\n"
        "    '''Extract lines from the buffer.'''\n    return []\n",
        "def test_extract_next_line():\n"
        "    assert extract_next_line() is None\n"
        "    assert extract_next_line() == b'123'\n")
    known_code, known_tests = _full_repo(code, tests)
    sibling = [i for i in code if i.name == "extract_lines"]
    finding = decide(
        _req("REQ-1 The system must extract the first line, "
             "if it is completed in the buffer"),
        sibling, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding


def test_identity_first_arbitration_before_lexical_gates():
    # Fresh dev4 segno invert_row_bits / toolbelt dump_response:
    # lexical gates returned unresolved before identity scans
    # could arbitrate an asserted absent symbol. The gate now
    # defers; the absent-symbol identity decides missing axes.
    code, tests = _items(
        "grid.py",
        "def render_grid(rows):\n"
        "    '''Render the grid rows for display.'''\n"
        "    return list(rows)\n",
        "def test_invert_row_bits():\n"
        "    assert invert_row_bits([0, 1]) == [1, 0]\n")
    known_code, known_tests = _full_repo(code, tests)
    finding = decide(
        _req("REQ-1 The system must inverts the row bits "
             "0 -> 1, 1 -> 0"),
        code, tests, known_code=known_code,
        known_tests=known_tests)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    # Control: no identity scan fires (small corpus, action
    # absent from linked code): deferred gate stands as
    # unresolved, support is not claimed on overlap alone.
    code, tests = _items(
        "grid.py",
        "def archive_invoice(invoice):\n"
        "    '''Store the invoice archive entry.'''\n"
        "    return invoice\n",
        "def test_archive_invoice():\n"
        "    assert archive_invoice(1) == 1\n")
    finding = decide(
        _req("REQ-1 The system must send the invoice archive "
             "entry"),
        code, tests, known_code=code, known_tests=tests)
    assert finding.axes == {
        "trace": "unresolved", "consistency": "unresolved",
        "test_obligation": "unresolved",
        "contract_authority": "unresolved"}, finding


def test_generic_function_definition_is_executable_identity():
    # Fresh dev5 jsonschema: def checks[F](...) was not an
    # executable definition, so exact-docstring identity missed
    # the present gold and missing-phrase claimed it missing.
    from rules import _is_function_definition, definition_table
    code, tests = _items(
        "formats.py",
        "def register_format[F](name):\n"
        "    '''Register a decorated function as validating "
        "a new format.'''\n"
        "    return name\n"
        "def register_other(name):\n"
        "    '''Register another format handler.'''\n"
        "    return name\n",
        "def test_register_format():\n"
        "    assert register_format('x') == 'x'\n")
    gold = [i for i in code if i.name == "register_format"][0]
    assert _is_function_definition(gold)
    table = definition_table(code, tests)
    assert gold in table["executable"]["register_format"]
    # Control: a generic stub is still a stub, not executable.
    stub, _ = _items(
        "formats.py",
        "def register_format[F](name):\n    return None\n")
    assert not _is_function_definition(stub[0])


def test_header_metadata_prose_is_not_criterion_symbol():
    # Fresh dev6 decorator: a multi-line docstring header broke
    # parsing and the regex fallback scanned the constants doc
    # string, counting prose words (lists, implementation) as
    # criterion symbols and claiming them missing/deleted.
    item = Artifact(
        "tests/documentation.py:test_ancestors", "test",
        "test_ancestors",
        "symbol test_ancestors kind test file "
        "tests/documentation.py line 1\n"
        "docstring >>> lists = ancestors(A, B)\n"
        "... assert lists == [[A], [B]]\n"
        "calls ancestors\n"
        "def test_ancestors():\n"
        "    assert ancestors(A, B) == [[A], [B]]\n"
        "imports decorator\n"
        "constants doc = 'assert implementation (lists of "
        "functions) and assert function (implementation)'\n",
        "tests/documentation.py", 1)
    assert criterion_symbols(item) == ["ancestors"]
    # Control: a class chunk (header + methods line, no def
    # body) yields no criterion symbols from its metadata.
    klass = Artifact(
        "tests/documentation.py:Future", "test", "Future",
        "symbol Future kind test file tests/documentation.py "
        "line 2\n"
        "docstring A class converting blocking functions\n"
        "into asynchronous functions by using threads.\n"
        "methods __init__ result\n"
        "bases threading.Thread\n"
        "constants doc = 'assert implementation (lists)'\n",
        "tests/documentation.py", 2)
    assert criterion_symbols(klass) == []


def test_unique_copy_in_small_full_repo_is_identity():
    # Fresh6 decorator/mccabe: unique fix/make/complexity copy
    # in a full small repo (33-40 code chunks) was claimed
    # sibling-only because test-module pairing failed and the
    # unique-copy gate required 50 chunks. Small scenario
    # corpora keep sibling removal (test_sibling_fallback_
    # removed, one chunk).
    fillers = "".join(
        f"def helper_{n}(x):\n    return x + {n}\n"
        for n in range(24))
    code, tests = _items(
        "pkg/__init__.py",
        "def fix_args(args):\n"
        "    '''Fix args to be consistent with the signature.'''\n"
        "    return args\n" + fillers,
        "def test_fix_args():\n"
        "    assert fix_args(1) == 1\n")
    finding = decide(
        _req("The system must fix args to be consistent with "
             "the signature"),
        code, tests, known_code=code, known_tests=tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "supported",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding


def test_stub_obligation_counts_known_unpicked_test():
    # Dev click add_source: criterion test asserting the stub
    # was in the known corpus but not picked as evidence, so
    # test_obligation was contradicted instead of supported.
    code, tests = _items(
        "core.py",
        "def add_source(group):\n"
        "    '''Add a group as a source of commands.'''\n"
        "    return None\n",
        "def test_add_source():\n"
        "    assert add_source(1) is not None\n")
    finding = decide(
        _req("The system must add a group as a source of "
             "commands"),
        code, [], known_code=code, known_tests=tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding
    # Control: no known criterion test, obligation unmet.
    finding = decide(
        _req("The system must add a group as a source of "
             "commands"),
        code, [], known_code=code, known_tests=[])
    assert finding.axes["test_obligation"] == "contradicted", \
        finding


def test_test_named_stub_beats_asserted_sibling_stub():
    # Dev click add_source: asserted sibling stub (group) was
    # primary, gold test-named stub add_source sat in picks.
    code, tests = _items(
        "core.py",
        "def group(name):\n"
        "    '''Create a group of commands.'''\n"
        "    return None\n"
        "def add_source(group):\n"
        "    return None\n",
        "def test_group():\n"
        "    assert group(1) is not None\n"
        "def test_add_source():\n"
        "    assert add_source(1) is not None\n")
    finding = decide(
        _req("The system must add a group as a source of "
             "commands"),
        code, tests[:1], known_code=code, known_tests=tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "contradicted",
        "test_obligation": "supported",
        "contract_authority": "supported"}, finding


def test_referenced_variant_absent_is_missing_code():
    # Fresh7b alembic/fire: untested exact sibling execute /
    # _InfoBackup masked absent batch_execute / Info, which
    # code still references (registration string, module
    # qualifier) though no test asserts the absent symbol.
    fillers = "".join(
        f"def helper_{n}(x):\n    return x + {n}\n"
        for n in range(55))
    code, tests = _items(
        "ops.py",
        "def register():\n    return ('execute', 'batch_execute')\n"
        "def execute(sql):\n"
        "    '''Execute the given SQL using the current "
        "migration context.'''\n"
        "    return sql\n" + fillers,
        "def test_other():\n    assert helper_1(1) == 2\n")
    finding = decide(
        _req("The system must execute the given SQL using "
             "the current migration context"),
        code, tests, known_code=code, known_tests=tests)
    assert finding.axes == {
        "trace": "contradicted",
        "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
    # Control: quoted constraint name with the sibling token
    # in the middle is not a missing variant; exact gold is
    # present but untested (missing-test axes).
    code, tests = _items(
        "ops.py",
        "def register():\n    return ('db_x2_execute_q',)\n"
        "def execute(sql):\n"
        "    '''Execute the given SQL using the current "
        "migration context.'''\n"
        "    return sql\n" + fillers,
        "def test_other():\n    assert helper_1(1) == 2\n")
    finding = decide(
        _req("The system must execute the given SQL using "
             "the current migration context"),
        code, tests, known_code=code, known_tests=tests)
    assert finding.axes == {
        "trace": "supported", "consistency": "supported",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding
