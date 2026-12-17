import argparse

from agents import investigate
from evaluation import exact_match
from parser import parse_python, parse_requirements

SAMPLE_REQUIREMENTS = """
REQ-001 The system must validate payment request and record audit
REQ-002 The system must validate login request
REQ-003 Make it fast and nice
"""

SAMPLE_CODE = '''
def handle_payment(request):
    validate_payment(request)
    record_audit(request)
    return True

def test_handle_payment():
    assert handle_payment("ok") is True
'''


def demo():
    requirements = parse_requirements("requirements.md", SAMPLE_REQUIREMENTS)
    items = parse_python("payments.py", SAMPLE_CODE)
    code_items = [item for item in items if item.kind == "code"]
    test_items = [item for item in items if item.kind == "test"]
    findings, graph = investigate(requirements, code_items, test_items)
    for finding in findings:
        print(finding.requirement_id, finding.decision, "-", finding.reason)
        for line in finding.evidence:
            print("  evidence:", line)
    print("graph edges:", len(graph.edges))
    return findings


def evaluate():
    findings = demo()
    expected = ["supported", "contradicted", "unresolved"]
    predicted = [finding.decision for finding in findings]
    print(f"exact-match demo {exact_match(predicted, expected):.3f} (demo only, not gold)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vigilant")
    parser.add_argument("command", choices=["demo", "eval"], nargs="?", default="demo")
    args = parser.parse_args()
    evaluate() if args.command == "eval" else demo()
