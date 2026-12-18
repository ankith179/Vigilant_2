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
# Round 5 after 2026-12-17 dev tuning (dense 0.05, pick floor 0.0,
# header weighting, identity): stdlib projects unused in rounds
# 1-4, test only, run once, no tuning on it.
ROUND5_TEST_PROJECTS = ("linecache", "mimetypes", "secrets",
                        "shutil", "tokenize", "warnings")
# Round 6 after 2026-12-17 header-weight tuning + paper-limitation
# fixes: stdlib projects unused in rounds 1-5, test only, run once.
ROUND6_TEST_PROJECTS = ("gzip", "bz2", "lzma", "hashlib", "hmac",
                        "ipaddress", "codecs")
# Round 7 (2026-12-17 late): new dev projects may be inspected and
# tuned on; test projects are sealed until tuning freezes, then run
# once. Neither set overlaps rounds 1-6 projects.
ROUND7_DEV_PROJECTS = ("locale", "pickletools", "traceback", "queue",
                       "cmd")
ROUND7_TEST_PROJECTS = ("platform", "tempfile", "pathlib", "doctest",
                        "ast", "dis", "optparse", "sysconfig")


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
                 "linecache.py", "mimetypes.py", "secrets.py",
                 "shutil.py", "tokenize.py", "warnings.py",
                 "gzip.py", "bz2.py", "lzma.py", "hashlib.py",
                 "hmac.py", "ipaddress.py", "codecs.py",
                 "locale.py", "pickletools.py", "traceback.py",
                 "queue.py", "cmd.py",
                 "platform.py", "tempfile.py", "pathlib.py",
                 "doctest.py", "ast.py", "dis.py", "optparse.py",
                 "sysconfig.py",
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
            # First sentence, but a dot inside a name (ASP.NET) or
            # abbreviation is not a sentence end: require ". " plus
            # a capital, or end of text. Splitting on every dot
            # turned "ASP.NET ..." into the requirement "aSP".
            first = doc.strip()
            for index in range(len(first) - 2):
                if first[index] == "." and first[index + 1] == " " \
                        and first[index + 2].isupper():
                    first = first[:index]
                    break
            first = " ".join(first.split()).rstrip(".")
            if len(first.split()) >= 4:
                out.append((node.name, first,
                            ast.get_source_segment(text, node) or ""))
    return out


def build_cases(limit=60, dev_projects=DEV_PROJECTS,
                test_projects=TEST_PROJECTS, prefix="heldout",
                origin="real-code-mined-v1", scenarios=SCENARIOS):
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
        scenario = scenarios[index % len(scenarios)]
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


def build_round5(limit=40):
    """Round-5 test only: new stdlib projects, run once."""
    return build_cases(limit=limit, dev_projects=(),
                       test_projects=ROUND5_TEST_PROJECTS,
                       prefix="round5", origin="real-code-mined-v5")


def build_round6(limit=40):
    """Round-6 test only: new stdlib projects, run once."""
    return build_cases(limit=limit, dev_projects=(),
                       test_projects=ROUND6_TEST_PROJECTS,
                       prefix="round6", origin="real-code-mined-v6")


def build_round7_dev(limit=50):
    """Round-7 dev only: new stdlib projects, may tune on these."""
    return build_cases(limit=limit, dev_projects=ROUND7_DEV_PROJECTS,
                       test_projects=(), prefix="round7dev",
                       origin="real-code-mined-v7-dev")


def build_round7(limit=60):
    """Round-7 test only: sealed projects, run once after freeze."""
    return build_cases(limit=limit, dev_projects=(),
                       test_projects=ROUND7_TEST_PROJECTS,
                       prefix="round7", origin="real-code-mined-v7")


# Harder dev diagnostic: requirement paraphrased with synonym swaps
# and the symbol name removed, so lexical overlap with the gold
# docstring/header drops. Same scenario protocol and labels, dev
# projects only; never used to claim held-out accuracy.
_PARAPHRASE = {"return": "give back", "print": "display",
               "check": "validate", "create": "build",
               "remove": "delete", "get": "fetch", "save": "store",
               "format": "render", "parse": "read",
               "calculate": "compute", "determine": "decide"}


def build_hard(limit=40):
    cases = build_cases(limit=limit, dev_projects=DEV_PROJECTS
                        + FRESH_DEV_PROJECTS, test_projects=(),
                        prefix="hard", origin="real-code-mined-hard")
    for case in cases:
        text = case["input_artifacts"]["requirement"]
        for word, swap in _PARAPHRASE.items():
            text = text.replace(f" {word} ", f" {swap} ")
            text = text.replace(f" {word}s ", f" {swap} ")
        case["input_artifacts"]["requirement"] = text
    return cases


# Extra harder dev diagnostic (paper protocol scenarios the main
# cycle lacks): no-link/irrelevant, stale limit, conflicting clauses.
# Dev projects only, labels by the same fixed protocol logic, never
# used to claim held-out accuracy.
EXTRA_PROTOCOL = {
    "no-link": {"trace": "contradicted", "consistency": "contradicted",
                "test_obligation": "contradicted",
                "contract_authority": "supported"},
    "stale-limit": {"trace": "supported",
                    "consistency": "contradicted",
                    "test_obligation": "supported",
                    "contract_authority": "supported"},
    "conflicting": {"trace": "unresolved",
                    "consistency": "unresolved",
                    "test_obligation": "unresolved",
                    "contract_authority": "unresolved"},
}


def build_extra(limit=30):
    # Supported base for every case: inheriting the main cycle's
    # missing/stub/vague mutations made the extra labels wrong
    # (oracle exact was 0.400), a label bug, not a system result.
    cases = build_cases(limit=limit, dev_projects=DEV_PROJECTS
                        + FRESH_DEV_PROJECTS, test_projects=(),
                        prefix="extra", origin="real-code-mined-extra",
                        scenarios=("supported",))
    kinds = tuple(EXTRA_PROTOCOL)
    for index, case in enumerate(cases):
        kind = kinds[index % len(kinds)]
        case["scenario"] = kind
        case["provisional_decision"] = dict(EXTRA_PROTOCOL[kind])
        art = case["input_artifacts"]
        if kind == "no-link":
            art["requirement"] = (f"REQ-X{index + 1:02d} The system must "
                                  "launch the orbital telemetry uplink "
                                  "and archive satellite imagery")
            art["code"] = art["test"] = ""
        elif kind == "stale-limit":
            art["requirement"] += " within 5 seconds"
            if art["code"]:
                art["code"] += "\nLIMIT_SECONDS = 30\n"
        else:
            art["requirement"] += (" and must never do this and must "
                                   "always do this")
    return cases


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
    if len(sys.argv) > 1 and sys.argv[1] == "round5":
        _report(build_round5())
        return
    if len(sys.argv) > 1 and sys.argv[1] == "round6":
        _report(build_round6())
        return
    if len(sys.argv) > 1 and sys.argv[1] == "round7dev":
        _report(build_round7_dev())
        return
    if len(sys.argv) > 1 and sys.argv[1] == "round7":
        _report(build_round7())
        return
    if len(sys.argv) > 1 and sys.argv[1] == "extra":
        _report(build_extra())
        return
    if len(sys.argv) > 1 and sys.argv[1] == "hard":
        _report(build_hard())
        return
    cases = build_cases()
    _report(cases)


if __name__ == "__main__":
    main()
