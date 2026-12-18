"""LangGraph orchestration for the 11-agent investigation flow.

Python is the main language; this module wires the existing agent
stages as a real LangGraph StateGraph when langgraph is installed:
requirement -> retrieval (RAG) -> graph/traceability (KG) ->
consistency (rules) -> diagnostics -> change_impact (only when
changed symbols are given) -> evidence (LLM judge only when the
finding is unresolved or abstained) -> report (always last).

When langgraph is not installed the identical node functions run
sequentially with the identical conditional routing, so behaviour
and scores do not depend on the optional dependency. The graph
never decides by itself: retrieval proposes, KG links, rules
decide, the LLM only advises on abstention.
"""
from agents import (add_requirement, expand_picks, pick_evidence,
                    retrieve, structural_links)
from diagnostics import check_python
from report import enrich
from rules import decide


def _requirement(state):
    add_requirement(state["graph"], state["req"])
    state["run"] = ["requirement", "code", "test", "retrieval",
                    "graph", "traceability", "consistency",
                    "diagnostics"]
    return state


def _retrieval(state):
    mode = "rerank" if state["use_kg"] else "bm25+rerank"
    state["ranked"] = retrieve(state["req"], state["code_items"],
                               state["test_items"], state["graph"],
                               mode=mode)
    code, tests = pick_evidence(state["ranked"], state["code_items"],
                                state["test_items"])
    if state["use_kg"]:
        code, tests = expand_picks(code, tests, state["graph"],
                                   state["code_items"],
                                   state["test_items"],
                                   ranked=state["ranked"])
    state["code"], state["tests"] = code, tests
    return state


def _traceability(state):
    for edge in structural_links(state["req"], state["code"],
                                 state["tests"], state["ranked"],
                                 use_kg=state["use_kg"]):
        state["graph"].add(*edge)
    return state


def _consistency(state):
    state["finding"] = decide(state["req"], state["code"],
                              state["tests"],
                              known_code=state["code_items"],
                              known_tests=state["test_items"])
    return state


def _diagnostics(state):
    checks = []
    for item in state["code"]:
        lines = item.text.splitlines()
        while lines and lines[0].startswith(("symbol ", "calls ")):
            lines.pop(0)
        checks += check_python(item.path or item.id, "\n".join(lines))
    state["checks"] = checks
    return state


def _change_impact(state):
    state["run"].append("change_impact")
    state["finding"].kg_path = state["graph"].neighbours(
        state["changed_ids"][0], hops=2)
    return state


def _evidence(state):
    state["run"].append("evidence")
    finding = state["finding"]
    if state["use_llm"] and (finding.decision == "unresolved"
                             or finding.abstained):
        client = state["llm_client"]
        if client is None:
            from llm import OllamaClient
            client = OllamaClient()
            state["llm_client"] = client
        by_id = {i.id: i for i in state["code_items"]
                 + state["test_items"]}
        ranked_items = [by_id[d] for d, _ in state["ranked"][:6]
                        if d in by_id]
        verdict = client.judge(
            state["req"],
            state["code"] + state["tests"] or ranked_items)
        finding.llm = verdict
        if verdict["decision"] != "unresolved" \
                and verdict["confidence"] >= 0.8 \
                and verdict["evidence_ids"]:
            finding.decision = verdict["decision"]
            finding.axes = verdict["axes"]
            finding.confidence = verdict["confidence"]
            finding.abstained = False
            finding.reason = "llm judge: " + verdict["reason"]
    return state


def _report(state):
    state["run"].append("report")
    enrich(state["finding"], state["req"], state["code"],
           state["tests"], state["graph"], state["run"])
    state["finding"].notification["diagnostics"] = state["checks"]
    state["finding"].notification["llm"] = state["finding"].llm
    return state


NODES = (("requirement", _requirement), ("retrieval", _retrieval),
         ("traceability", _traceability),
         ("consistency", _consistency),
         ("diagnostics", _diagnostics),
         ("change_impact", _change_impact),
         ("evidence", _evidence), ("report", _report))


def build_graph():
    """Compiled LangGraph StateGraph, or None if not installed."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return None
    builder = StateGraph(dict)
    for name, node in NODES:
        builder.add_node(name, node)
    builder.add_edge(START, "requirement")
    builder.add_edge("requirement", "retrieval")
    builder.add_edge("retrieval", "traceability")
    builder.add_edge("traceability", "consistency")
    builder.add_edge("consistency", "diagnostics")
    builder.add_conditional_edges(
        "diagnostics",
        lambda state: "change_impact" if state["changed_ids"]
        else "evidence",
        {"change_impact": "change_impact", "evidence": "evidence"})
    builder.add_edge("change_impact", "evidence")
    builder.add_edge("evidence", "report")
    builder.add_edge("report", END)
    return builder.compile()


_GRAPH = None
_GRAPH_TRIED = False


def run_requirement(req, code_items, test_items, graph, use_kg=True,
                    changed_ids=(), llm_client=None, use_llm=False):
    """One requirement through the agent graph. Returns the finding.

    Uses the compiled LangGraph graph when available, else the same
    nodes sequentially. Either way the finding is identical.
    """
    global _GRAPH, _GRAPH_TRIED
    state = {"req": req, "code_items": code_items,
             "test_items": test_items, "graph": graph,
             "use_kg": use_kg, "changed_ids": tuple(changed_ids),
             "llm_client": llm_client, "use_llm": use_llm,
             "ranked": [], "code": [], "tests": [], "finding": None,
             "checks": [], "run": []}
    if not _GRAPH_TRIED:
        _GRAPH, _GRAPH_TRIED = build_graph(), True
    if _GRAPH is not None:
        state = _GRAPH.invoke(state)
    else:
        for name, node in NODES:
            if name == "change_impact" and not state["changed_ids"]:
                continue
            state = node(state)
    return state["finding"], state["llm_client"]
