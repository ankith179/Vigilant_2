"""Real GitHub project evaluation, dev/held-out split by repository.

Cases are mined from real Python functions in public repositories:
the requirement is the function's docstring first sentence, the
corpus is every parsed chunk of the repository (not case snippets),
and the scenario protocol matches heldout.PROTOCOL. Mutations are
applied to the corpus per case: missing-test removes tests asserting
the symbol, contradicted-code replaces the gold chunk with a stub,
missing-code removes it, vague replaces the requirement. A real
test chunk asserting the symbol is used when the repo has one,
otherwise a plain assertion chunk is added for supported/stub cases
(the same convention as heldout.py, stated here so nobody reads it
as a real test).

Split discipline: DEV_REPOS may be cloned, inspected and tuned on.
HELDOUT_REPOS are sealed: they are cloned and run once, after
tuning freezes, and their errors are reported, never tuned on.
Labels are provisional protocol labels, not two-reviewer gold, so
this is a held-out diagnostic toward the 95% gate, not the gate.
"""
import ast
import hashlib
import json
import os
import subprocess
import sys

from heldout import PROTOCOL, SCENARIOS

DEV_REPOS = (
    ("requests", "https://github.com/psf/requests"),
    ("click", "https://github.com/pallets/click"),
    ("dateutil", "https://github.com/dateutil/dateutil"),
    ("boltons", "https://github.com/mahmoud/boltons"),
)
# Sealed until tuning freezes. Do not clone or inspect these for
# tuning; run once with `python realworld.py heldout`.
HELDOUT_REPOS = (
    ("more-itertools", "https://github.com/more-itertools/more-itertools"),
    ("attrs", "https://github.com/python-attrs/attrs"),
    ("flask", "https://github.com/pallets/flask"),
)
SKIP_DIRS = {".git", "docs", "doc", "examples", "example", "test",
             "tests", "__pycache__", "build", "dist", ".tox", "venv",
             ".venv", "node_modules", "benchmarks", "scripts"}
PARAPHRASE = {"return": "give back", "print": "display",
              "check": "validate", "create": "build",
              "remove": "delete", "get": "fetch", "save": "store",
              "format": "render", "parse": "read",
              "calculate": "compute", "determine": "decide"}


def clone(url, path):
    if os.path.isdir(os.path.join(path, ".git")):
        return True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    result = subprocess.run(
        ["git", "clone", "--depth", "1", "-q", url, path],
        capture_output=True, text=True, timeout=300)
    return result.returncode == 0


def _source_files(root):
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in sorted(filenames):
            if name.endswith(".py") and name != "conftest.py" \
                    and not name.startswith("test_"):
                found.append(os.path.join(dirpath, name))
    return found


def _test_files(root):
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in sorted(filenames):
            if name.endswith(".py") and (
                    name.startswith("test_") or name.endswith("_test.py")
                    or "tests" in dirpath.split(os.sep)):
                found.append(os.path.join(dirpath, name))
    return found


def _first_sentence(doc):
    text = " ".join(doc.strip().split())
    for index in range(len(text) - 2):
        if text[index] == "." and text[index + 1] == " " \
                and text[index + 2].isupper():
            text = text[:index]
            break
    # Sphinx field lists are not requirement text.
    for marker in (":param", ":return", ":rtype", ":type", ":raises"):
        if marker in text:
            text = text.split(marker)[0]
    return text.rstrip(" .")


def load_repo(root, repo_name):
    """(code_items, test_items, candidates) for one repository."""
    from parser import parse_python
    code_items, candidates = [], []
    for path in _source_files(root):
        rel = os.path.relpath(path, root)
        try:
            text = open(path, encoding="utf-8", errors="ignore").read()
            items = parse_python(rel, text)
            tree = ast.parse(text)
        except (OSError, SyntaxError):
            continue
        code_items.extend(i for i in items if i.kind == "code")
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef,
                                     ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_") or node.name.startswith("test_"):
                continue
            doc = ast.get_docstring(node) or ""
            first = _first_sentence(doc)
            if len(first.split()) < 5 or len(first.split()) > 40:
                continue
            if ">>>" in first or "http" in first:
                continue
            candidates.append((rel, node.name, first))
    test_items = []
    for path in _test_files(root):
        rel = os.path.relpath(path, root)
        try:
            text = open(path, encoding="utf-8", errors="ignore").read()
            items = parse_python(rel, text)
        except (OSError, SyntaxError):
            continue
        for item in items:
            item.kind = "test"
        test_items.extend(items)
    # Deterministic spread: sort, then stride through candidates.
    candidates = sorted(set(candidates))
    return code_items, test_items, candidates


def build_cases(root, repo_name, limit=40, paraphrase=False):
    code_items, test_items, candidates = load_repo(root, repo_name)
    by_name = {}
    for item in code_items:
        by_name.setdefault(item.name, []).append(item)
    cases, index, seen = [], 0, set()
    while len(cases) < limit and candidates:
        rel, name, doc = candidates.pop((index * 13) % len(candidates))
        index += 1
        if name in seen or len(by_name.get(name, [])) != 1:
            continue  # unique symbol: identity is unambiguous
        seen.add(name)
        scenario = SCENARIOS[len(cases) % len(SCENARIOS)]
        requirement = (f"REQ-R{len(cases) + 1:02d} The system must "
                       f"{doc[0].lower()}{doc[1:]}")
        if paraphrase:
            for word, swap in PARAPHRASE.items():
                requirement = requirement.replace(f" {word} ",
                                                  f" {swap} ")
                requirement = requirement.replace(f" {word}s ",
                                                  f" {swap} ")
        if scenario == "vague":
            requirement = (f"REQ-R{len(cases) + 1:02d} Make {name} "
                           "better and nicer")
        cases.append({
            "id": f"{repo_name}-{len(cases) + 1:02d}",
            "project": repo_name, "split": "test",
            "scenario": scenario, "symbol": name, "path": rel,
            "requirement": requirement,
            "expected": dict(PROTOCOL[scenario]),
        })
    return code_items, test_items, cases


def run_repo(root, repo_name, limit=40, paraphrase=False):
    """Full-corpus retrieval + rules per case, scenario mutations."""
    from agents import call_graph, expand_picks, pick_evidence, retrieve
    from models import Artifact
    from parser import called_names
    from rules import criterion_symbols, decide
    code_items, test_items, cases = build_cases(
        root, repo_name, limit=limit, paraphrase=paraphrase)
    results = []
    for case in cases:
        name = case["symbol"]
        gold_code = [i for i in code_items if i.name == name]
        gold_tests = [t for t in test_items
                      if name in criterion_symbols(t)]
        code = list(code_items)
        tests = list(test_items)
        scenario = case["scenario"]
        if scenario == "missing-code":
            code = [i for i in code if i.name != name]
        elif scenario == "contradicted-code":
            stub = Artifact(
                id=gold_code[0].id, kind="code", name=name,
                text=(f"symbol {name} kind code file {case['path']} "
                      f"line {gold_code[0].line}\n"
                      f"def {name}(*args, **kwargs):\n"
                      "    return None\n"),
                path=case["path"], line=gold_code[0].line)
            code = [stub if i.name == name else i for i in code]
        if scenario == "missing-test":
            # Remove every test that asserts on or calls the symbol;
            # a calling test left behind is real coverage, and the
            # label would be wrong, not the system.
            tests = [t for t in tests
                     if name not in criterion_symbols(t)
                     and name not in called_names(t.text)]
        if scenario in ("supported", "contradicted-code") \
                and not gold_tests:
            tests = tests + [Artifact(
                id=f"test_{name}.py:test_{name}", kind="test",
                name=f"test_{name}",
                text=(f"symbol test_{name} kind test file "
                      f"test_{name}.py line 1\n"
                      f"def test_{name}():\n"
                      f"    assert {name} is not None\n"),
                path=f"test_{name}.py", line=1)]
        if scenario == "vague":
            code = [i for i in code if i.name != name]
            tests = [t for t in tests
                     if name not in criterion_symbols(t)
                     and name not in called_names(t.text)]
        requirement = Artifact(
            id=case["id"], kind="requirement", name=case["id"],
            text=case["requirement"], path="requirements.md", line=1)
        graph = call_graph(code, tests)
        ranked = retrieve(requirement, code, tests, graph, "rerank")
        picked_code, picked_tests = pick_evidence(ranked, code, tests)
        picked_code, picked_tests = expand_picks(
            picked_code, picked_tests, graph, code, tests,
            ranked=ranked)
        finding = decide(requirement, picked_code, picked_tests,
                         known_code=code, known_tests=tests)
        gold_ids = [i.id for i in gold_code] + \
            [t.id for t in gold_tests]
        ranks = {doc_id: rank + 1
                 for rank, (doc_id, _) in enumerate(ranked)}
        results.append({
            **case, "got": finding.axes, "reason": finding.reason,
            "exact": finding.axes == case["expected"],
            "gold_ranks": [ranks.get(g) for g in gold_ids],
            "real_test": bool(gold_tests),
            "corpus_code": len(code), "corpus_test": len(tests),
        })
    return results


def summarise(results):
    total = len(results)
    exact = sum(1 for r in results if r["exact"])
    by_scenario = {}
    for row in results:
        bucket = by_scenario.setdefault(row["scenario"], [0, 0])
        bucket[1] += 1
        bucket[0] += 1 if row["exact"] else 0
    return {"n": total, "exact": exact,
            "rate": exact / total if total else 0.0,
            "by_scenario": {k: f"{v[0]}/{v[1]}"
                            for k, v in sorted(by_scenario.items())}}


def run_split(repos, cache="/tmp/vigilant-realworld", limit=40,
              paraphrase=False, show_errors=False):
    all_results = []
    for name, url in repos:
        path = os.path.join(cache, name)
        if not clone(url, path):
            print(f"{name}: clone failed, skipped")
            continue
        results = run_repo(path, name, limit=limit,
                           paraphrase=paraphrase)
        summary = summarise(results)
        print(f"{name}: exact {summary['exact']}/{summary['n']} "
              f"= {summary['rate']:.3f} {summary['by_scenario']}")
        if show_errors:
            for row in results:
                if not row["exact"]:
                    print(f"  {row['id']} {row['scenario']} "
                          f"{row['symbol']} ranks={row['gold_ranks']} "
                          f"got={row['got']} {row['reason']}")
                    print(f"    req: {row['requirement'][:140]}")
        all_results.extend(results)
    summary = summarise(all_results)
    digest = hashlib.sha256(json.dumps(
        [{k: r[k] for k in ("id", "scenario", "symbol", "exact")}
         for r in all_results], sort_keys=True).encode()).hexdigest()
    print(f"ALL: exact {summary['exact']}/{summary['n']} "
          f"= {summary['rate']:.3f} {summary['by_scenario']} "
          f"sha256 {digest}")
    print("labels provisional protocol, not gold; 95 gate needs "
          "frozen gold n>=300, two reviewers")
    return all_results


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if mode == "dev":
        run_split(DEV_REPOS, show_errors=True)
    elif mode == "dev-hard":
        run_split(DEV_REPOS, paraphrase=True, show_errors=True)
    elif mode == "heldout":
        run_split(HELDOUT_REPOS, limit=50)
    else:
        print("usage: python realworld.py dev|dev-hard|heldout")


if __name__ == "__main__":
    main()
