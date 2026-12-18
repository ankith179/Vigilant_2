import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import Artifact
from parser import parse_python
from rules import decide


def _req(text):
    return Artifact("REQ-1", "requirement", "REQ-1", text, "r.md", 1)


def _items(code, test=""):
    items = parse_python("case.py", code + "\n" + test)
    return ([i for i in items if i.kind == "code"],
            [i for i in items if i.kind == "test"])


def test_never_always_conflicting_unresolved():
    code, tests = _items(
        "def format_week():\n    return 'week'\n",
        "def test_format_week():\n    assert format_week()\n")
    finding = decide(_req(
        "The system must return a week and must never do this "
        "and must always do this"), code, tests)
    assert set(finding.axes.values()) == {"unresolved"}


def test_stale_limit_constant_contradicted():
    code, tests = _items(
        "LIMIT_SECONDS = 30\n"
        "def format_week():\n    return 'week'\n",
        "def test_format_week():\n    assert format_week()\n")
    finding = decide(_req(
        "The system must return a week within 5 seconds"),
        code, tests)
    assert finding.axes["consistency"] == "contradicted"
    assert finding.axes["trace"] == "supported"


def test_no_link_subject_absent_contradicted():
    code, tests = _items(
        "def format_week():\n    return 'week'\n",
        "def test_format_week():\n    assert format_week()\n")
    finding = decide(_req(
        "The system must launch the orbital telemetry uplink"),
        code, tests)
    assert finding.axes["trace"] == "contradicted"


def test_weak_coverage_sibling_not_supported():
    code, tests = _items(
        "def format_month():\n    return 'month calendar'\n",
        "def test_format_month():\n    assert format_month()\n")
    finding = decide(_req(
        "The system must print a month calendar with weekday "
        "headers and holiday markers for every region"), code, tests)
    assert finding.decision != "supported"


def test_realworld_case_builder_shape(tmp_path):
    import realworld
    root = tmp_path / "repo"
    root.mkdir()
    (root / "mod.py").write_text(
        'def greet_user(name):\n'
        '    """Return a greeting message for the named user."""\n'
        '    return "hello " + name\n')
    code, tests, cases = realworld.build_cases(
        str(root), "repo", limit=5)
    assert code and cases
    assert cases[0]["symbol"] == "greet_user"
    assert cases[0]["expected"] == realworld.PROTOCOL["supported"]
