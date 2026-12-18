"""Evidence records, human levels, notifications, change previews.

Human levels, what the user is asked to do:
  L0 auto proven      supported, high confidence, structural evidence
  L1 notify           supported but lower confidence, information only
  L2 review           contradicted, human reviews warning and evidence
  L3 approve          contradicted with a suggested test/code change,
                      human must approve before any test run or edit
  L4 manual           unresolved, abstained or agent conflict, human
                      decides; Vigilant makes no claim
Nothing here edits code. Suggested changes are previews only.
"""
from documents import build_overview
from models import Evidence


def evidence_items(items, graph=None, requirement_id=""):
    """Structured evidence: file, line, symbol, revision, KG path."""
    out = []
    for item in items:
        path = []
        if graph is not None and requirement_id:
            path = graph.path(item.id, requirement_id) \
                or graph.path(requirement_id, item.id)
        out.append(Evidence(
            id=item.id, kind=item.kind, path=item.path, line=item.line,
            symbol=item.name, revision=item.revision, kg_path=path,
            text=item.text[:240]))
    return out


def human_level(finding):
    if finding.decision == "unresolved" or finding.abstained:
        return "L4"
    if finding.decision == "contradicted":
        return "L3" if finding.suggested_change else "L2"
    if finding.confidence >= 0.9 and finding.evidence_items:
        return "L0"
    return "L1"


LEVEL_ACTION = {
    "L0": "auto proven, no action",
    "L1": "notify information only",
    "L2": "human review warning",
    "L3": "human approve test or fix before anything runs or changes",
    "L4": "manual decision, unresolved",
}


def suggested_change(finding, code_items, test_items):
    """Preview text for a likely fix. Never applied automatically."""
    reason = finding.reason.lower()
    if finding.decision != "contradicted":
        return ""
    if "no linked test" in reason or "test" in reason and not test_items:
        symbol = code_items[0].name if code_items else "the symbol"
        return (f"preview only: add a criterion test asserting "
                f"{symbol} behaviour for {finding.requirement_id}; "
                f"approve before creating or running it")
    if code_items:
        item = code_items[0]
        return (f"preview only: review {item.path}:{item.line} "
                f"{item.name} against {finding.requirement_id} and "
                f"align code, test or requirement; approve before edit")
    return (f"preview only: implement {finding.requirement_id} or "
            f"update the requirement; approve before edit")


def notify(finding):
    """Notification payload for editor, CLI or API consumers."""
    level = finding.human_level or human_level(finding)
    return {
        "requirement_id": finding.requirement_id,
        "decision": finding.decision,
        "axes": finding.axes,
        "confidence": finding.confidence,
        "human_level": level,
        "action": LEVEL_ACTION[level],
        "reason": finding.reason,
        "evidence": [e.__dict__ for e in finding.evidence_items],
        "kg_path": finding.kg_path,
        "agents": finding.agents_run,
        "suggested_change": finding.suggested_change,
        "auto_edit": False,
    }


def enrich(finding, requirement, code_items, test_items, graph=None,
           agents_run=()):
    """Attach structured evidence, KG path, human level, preview."""
    items = [requirement] + list(code_items) + list(test_items)
    finding.evidence_items = evidence_items(items, graph, requirement.id)
    finding.kg_path = next(
        (e.kg_path for e in finding.evidence_items if len(e.kg_path) > 1),
        [])
    finding.agents_run = list(agents_run)
    if not finding.suggested_change:
        finding.suggested_change = suggested_change(
            finding, code_items, test_items)
    finding.human_level = human_level(finding)
    finding.notification = notify(finding)
    return finding


def project_overview(requirements, code_items, test_items, graph=None,
                     project="project"):
    """Non-relational project overview for report/app consumers:
    entities, relations, layers, impact chains, ER diagrams."""
    return build_overview(list(requirements) + list(code_items)
                          + list(test_items), graph, project=project)
