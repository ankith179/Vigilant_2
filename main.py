import argparse
import os

from agents import investigate
from evaluation import build_manifest, format_ladder, load_cases, run_ladder
from documents import DocumentStore
from parser import parse_python, parse_requirements

SAMPLE_REQUIREMENTS = """
REQ-001 The system must validate payment request and record audit
REQ-002 The system must validate login request
REQ-003 Make it fast and nice
"""

SAMPLE_CODE = '''
def handle_payment(request):
    """Validate a payment and record the audit trail."""
    validate_payment(request)
    record_audit(request)
    return True

def test_handle_payment():
    assert handle_payment("ok") is True
'''

# Tiny synthetic ladder demo, used only when no cases file is given.
# These labels are hand-written for the demo, not a benchmark.
DEMO_CASES = [
    {"id": "demo-1",
     "input_artifacts": {
         "requirement": "REQ-1 The system must validate payment and record audit",
         "code": "def handle_payment(x):\n    validate_payment(x)\n"
                 "    record_audit(x)\n    return True",
         "test": "def test_handle_payment():\n    assert handle_payment(1)"},
     "provisional_decision": {"trace": "supported", "consistency": "supported",
                              "test_obligation": "supported",
                              "contract_authority": "supported"}},
    {"id": "demo-2",
     "input_artifacts": {
         "requirement": "REQ-2 The system must validate login request",
         "code": "def handle_login(x):\n    validate_login(x)\n    return True",
         "test": ""},
     "provisional_decision": {"trace": "supported", "consistency": "supported",
                              "test_obligation": "contradicted",
                              "contract_authority": "supported"}},
    {"id": "demo-3",
     "input_artifacts": {"requirement": "Make it fast and nice",
                         "code": "", "test": ""},
     "provisional_decision": {"trace": "unresolved",
                              "consistency": "unresolved",
                              "test_obligation": "unresolved",
                              "contract_authority": "unresolved"}},
]


def demo():
    requirements = parse_requirements("requirements.md", SAMPLE_REQUIREMENTS)
    items = parse_python("payments.py", SAMPLE_CODE)
    code_items = [item for item in items if item.kind == "code"]
    test_items = [item for item in items if item.kind == "test"]
    findings, graph = investigate(requirements, code_items, test_items)
    for finding in findings:
        print(finding.requirement_id, finding.decision,
              f"confidence={finding.confidence} abstained={finding.abstained}",
              "-", finding.reason)
        for line in finding.evidence:
            print("  evidence:", line)
        print("  human:", finding.human_level,
              finding.notification.get("action", ""))
        print("  agents:", ",".join(finding.agents_run))
        if finding.suggested_change:
            print("  change:", finding.suggested_change)
    print("graph edges:", len(graph.edges))
    overview = DocumentStore().put_project(
        "demo", requirements + code_items + test_items, graph)
    print()
    print(overview["overview_text"])
    return findings


def evaluate(path=None):
    if path and os.path.exists(path):
        cases = load_cases(path)
        print(f"ladder on {path}: {len(cases)} cases")
        print("WARNING: labels are provisional synthetic, not gold; "
              "rules were debugged on this set, so scores are inflated.")
        print("cases sha256:", build_manifest(path)["sha256"])
    else:
        cases = DEMO_CASES
        print("ladder on tiny synthetic demo (not a benchmark)")
    print(format_ladder(run_ladder(cases)))
    print("strict axis exact-match is the headline; selective is secondary.")
    print("target 95% on frozen held-out gold: not reached / not measured here.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vigilant")
    parser.add_argument("command", choices=["demo", "eval", "bench", "overview", "stores", "cypher", "reverse", "scenarios"], nargs="?",
                        default="demo")
    parser.add_argument("path", nargs="?", default=None,
                        help="cases.jsonl for eval, project dir for reverse")
    parser.add_argument("--out", default=None,
                        help="reverse: output dir for graph exports")
    args = parser.parse_args()
    if args.command == "bench":
        from benchmark import format_ablation, run_ablation
        print(format_ablation(run_ablation()))
    elif args.command == "overview":
        requirements = parse_requirements("requirements.md",
                                          SAMPLE_REQUIREMENTS)
        items = parse_python("payments.py", SAMPLE_CODE)
        code_items = [i for i in items if i.kind == "code"]
        test_items = [i for i in items if i.kind == "test"]
        findings, graph = investigate(requirements, code_items, test_items)
        overview = DocumentStore().put_project(
            "demo", requirements + code_items + test_items, graph)
        print(overview["overview_text"])
        print()
        print(overview["er_mermaid"])
        print()
        print(overview["er_text"])
    elif args.command in ("stores", "cypher"):
        import json as _json
        from adapters import cypher_export, store_status
        if args.command == "stores":
            print(_json.dumps(store_status(), indent=2))
        else:
            requirements = parse_requirements("requirements.md",
                                              SAMPLE_REQUIREMENTS)
            items = parse_python("payments.py", SAMPLE_CODE)
            code_items = [i for i in items if i.kind == "code"]
            test_items = [i for i in items if i.kind == "test"]
            _, graph = investigate(requirements, code_items, test_items)
            overview = DocumentStore().put_project(
                "demo", requirements + code_items + test_items, graph)
            print(cypher_export(overview), end="")
    elif args.command == "reverse":
        from reverse import analyze_project, report_markdown, \
            write_outputs
        analysis = analyze_project(args.path or ".")
        print(report_markdown(analysis))
        if args.out:
            for name, path in write_outputs(analysis, args.out).items():
                print("wrote", name, path)
    elif args.command == "scenarios":
        # path: dev | heldout | tune | real (default: both splits)
        from scenarios import (format_report, real_github_projects,
                               run_scenarios, tune_on_dev)
        if args.path == "tune":
            tuning = tune_on_dev()
            print("tuning on dev only; defaults kept unless a "
                  "frozen choice is adopted deliberately")
            for row in tuning["grid"]:
                print(row)
            print("best:", tuning["best"])
            print("current defaults:", tuning["current_defaults"])
        elif args.path == "real":
            for row in real_github_projects():
                print(row)
        else:
            split = args.path if args.path in ("dev", "heldout") else None
            print(format_report(run_scenarios(split=split)))
    elif args.command == "eval":
        evaluate(args.path)
    else:
        demo()
