"""Held-out evaluation from real code, not synthetic templates.

Cases are mined from real Python source: Vigilant_2's own modules and
CPython stdlib modules. A requirement is written from the function's
docstring before any run, the code artifact is the real function source,
and the test artifact is a plain call assertion naming the function.
Scenario labels follow the fixed protocol in PROTOCOL below and were
set before running the system. Split is by project (source file):
dev projects and test projects never overlap, and nothing is tuned
on the test split. Labels are provisional (one author, no second
reviewer), so this is a held-out diagnostic, not gold, and the 95%
gate is judged on frozen gold only.
"""
import ast
import hashlib
import json
import os
import sys

PROTOCOL = {
    "supported": {"trace": "supported", "consistency": "supported",
                  "test_obligation": "supported",
                  "contract_authority": "supported"},
    "missing-test": {"trace": "supported", "consistency": "supported",
                     "test_obligation": "contradicted",
                     "contract_authority": "supported"},
    "contradicted-code": {"trace": "supported",
                          "consistency": "contradicted",
                          "test_obligation": "supported",
                          "contract_authority": "supported"},
    "missing-code": {"trace": "contradicted",
                     "consistency": "contradicted",
                     "test_obligation": "contradicted",
                     "contract_authority": "supported"},
    "vague": {"trace": "unresolved", "consistency": "unresolved",
              "test_obligation": "unresolved",
              "contract_authority": "unresolved"},
}
SCENARIOS = tuple(PROTOCOL)

# Split by project. Dev may be inspected; test is run once, no tuning.
DEV_PROJECTS = ("parser", "retrieval", "textwrap", "fnmatch")
TEST_PROJECTS = ("evaluation", "rules", "agents", "diagnostics",
                 "graph", "shlex", "encoder", "decoder")
# Fresh round after rule fixes: new projects/functions, disjoint from
# the first round. Dev may be inspected/tuned; test runs once.
FRESH_DEV_PROJECTS = ("calendar", "heapq", "statistics")
FRESH_TEST_PROJECTS = ("difflib", "posixpath", "parse", "base64")
# Round 3 after retrieval sprint: stdlib projects unused in rounds
# 1-2, test only, run once, no tuning on it.
ROUND3_TEST_PROJECTS = ("bisect", "fractions", "plistlib", "quopri",
                        "uuid", "weakref", "sched", "pprint")
# Round 4 after KG reserved-slot fix (tuned on dev only): stdlib
# projects unused in rounds 1-3, test only, run once, no tuning.
ROUND4_TEST_PROJECTS = ("argparse", "configparser", "csv", "decimal",
                        "glob", "random", "string", "tarfile")


def _source_files():
    here = os.path.dirname(os.path.abspath(__file__))
    files = {os.path.splitext(name)[0]: os.path.join(here, name)
             for name in sorted(os.listdir(here)) if name.endswith(".py")}
    stdlib = os.path.dirname(os.__file__)
    for name in ("textwrap.py", "fnmatch.py", "shlex.py",
                 "calendar.py", "heapq.py", "statistics.py",
                 "difflib.py", "posixpath.py", "base64.py",
                 "bisect.py", "fractions.py", "plistlib.py",
                 "quopri.py", "uuid.py", "weakref.py", "sched.py",
                 "pprint.py", "argparse.py", "configparser.py",
                 "csv.py", "decimal.py", "glob.py", "random.py",
                 "string.py", "tarfile.py",
                 os.path.join("urllib", "parse.py"),
                 os.path.join("json", "encoder.py"),
                 os.path.join("json", "decoder.py")):
        files[os.path.splitext(os.path.basename(name))[0]] = \
            os.path.join(stdlib, name)
    return files


def _functions(path):
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    tree = ast.parse(text)
    found = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            found.extend(n for n in node.body
                         if isinstance(n, ast.FunctionDef))
        elif isinstance(node, ast.FunctionDef):
            found.append(node)
    out = []
    for node in found:
        doc = ast.get_docstring(node) or ""
        if len(doc.split()) >= 4 and not node.name.startswith("_"):
            out.append((node.name, doc.split(".")[0].strip(),
                        ast.get_source_segment(text, node) or ""))
    return out


def build_cases(limit=60, dev_projects=DEV_PROJECTS,
                test_projects=TEST_PROJECTS, prefix="heldout",
                origin="real-code-mined-v1"):
    """Cases, scenario assigned by fixed cycle, split by project.

    The cycle starts at "supported", so every set contains supported
    cases alongside each error scenario.
    """
    files = _source_files()
    pool = []
    for project in dev_projects + test_projects:
        split = "dev" if project in dev_projects else "test"
        for name, doc, source in _functions(files[project]):
            pool.append((project, split, name, doc, source))
    # Even spread across projects, deterministic order.
    pool.sort(key=lambda row: (row[0], row[2]))
    cases, index = [], 0
    while len(cases) < limit and pool:
        project, split, name, doc, source = pool.pop(
            (index * 7) % len(pool))
        scenario = SCENARIOS[index % len(SCENARIOS)]
        requirement = f"REQ-H{index + 1:02d} The system must {doc[0].lower()}{doc[1:]}"
        code = source
        test = (f"def test_{name}():\n"
                f"    assert {name} is not None\n")
        if scenario == "missing-test":
            test = ""
        elif scenario == "contradicted-code":
            code = f"def {name}(*args, **kwargs):\n    return None\n"
        elif scenario == "missing-code":
            code = ""
        elif scenario == "vague":
            requirement = f"REQ-H{index + 1:02d} Make {name} better and nicer"
            code, test = "", ""
        cases.append({
            "id": f"{prefix}-{index + 1:02d}", "project": project,
            "split": split, "scenario": scenario, "symbol": name,
            "source": origin,
            "input_artifacts": {"requirement": requirement,
                                "code": code, "test": test},
            "provisional_decision": dict(PROTOCOL[scenario]),
            "reviewer1": None, "reviewer2": None, "adjudicated": None,
        })
        index += 1
    return cases


def build_fresh(limit=60):
    """Fresh dev/test from projects unused in the first round."""
    return build_cases(limit=limit, dev_projects=FRESH_DEV_PROJECTS,
                       test_projects=FRESH_TEST_PROJECTS,
                       prefix="fresh", origin="real-code-mined-v2")


def build_round3(limit=40):
    """Round-3 test only: new stdlib projects, run once."""
    return build_cases(limit=limit, dev_projects=(),
                       test_projects=ROUND3_TEST_PROJECTS,
                       prefix="round3", origin="real-code-mined-v3")


def build_round4(limit=40):
    """Round-4 test only: new stdlib projects, run once."""
    return build_cases(limit=limit, dev_projects=(),
                       test_projects=ROUND4_TEST_PROJECTS,
                       prefix="round4", origin="real-code-mined-v4")


def _report(cases):
    from evaluation import format_ladder, run_ladder
    digest = hashlib.sha256(json.dumps(
        cases, sort_keys=True).encode()).hexdigest()
    print(f"held-out cases {len(cases)} sha256 {digest}")
    print("labels provisional one-author, not gold; test run once, "
          "no tuning on test")
    for split in ("dev", "test"):
        part = [c for c in cases if c["split"] == split]
        if not part:
            continue
        projects = sorted({c["project"] for c in part})
        print(f"\n{split}: n={len(part)} projects={projects}")
        summary = run_ladder(part)
        print(format_ladder(summary))
        off = summary["bm25+rerank"]       # KG off arm
        on = summary["bm25+kg+rerank"]     # KG on arm
        print(f"KG off axis-exact {off['axis_exact_match']:.3f} "
              f"R@10 {off['recall_at_10']:.3f}")
        print(f"KG on  axis-exact {on['axis_exact_match']:.3f} "
              f"R@10 {on['recall_at_10']:.3f}")
        print(f"KG delta axis-exact "
              f"{on['axis_exact_match'] - off['axis_exact_match']:+.3f} "
              f"R@10 {on['recall_at_10'] - off['recall_at_10']:+.3f} "
              f"complete@10 "
              f"{on['complete_recall_at_10'] - off['complete_recall_at_10']:+.3f}")
    print("\n95 gate: NOT measured here. Needs frozen gold n>=300, "
          "two reviewers, held-out projects.")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "fresh":
        _report(build_fresh())
        return
    if len(sys.argv) > 1 and sys.argv[1] == "round3":
        _report(build_round3())
        return
    if len(sys.argv) > 1 and sys.argv[1] == "round4":
        _report(build_round4())
        return
    cases = build_cases()
    _report(cases)


if __name__ == "__main__":
    main()
