from dataclasses import dataclass, field


@dataclass
class Artifact:
    id: str
    kind: str  # requirement, code, test, file
    name: str
    text: str = ""
    path: str = ""
    line: int = 0
    revision: str = "working-tree"


@dataclass
class Node:
    """Typed knowledge-graph node, separate from the vector index."""

    id: str
    type: str  # Requirement, Clause, Symbol, Test, File, Commit, Diagnostic
    name: str = ""
    revision: str = "working-tree"
    attrs: dict = field(default_factory=dict)


@dataclass
class Edge:
    source: str
    target: str
    kind: str  # IMPLEMENTS, VERIFIES, CALLS, DEPENDS_ON, MODIFIED_IN,
    # COVERS, DERIVED_FROM, CANDIDATE
    confidence: float = 1.0
    evidence: str = ""
    # promoted = structural evidence; candidate = retrieval/token
    # overlap only, never coverage; stale = invalidated, never used.
    status: str = "promoted"
    # deterministic = parsed fact; heuristic = inferred link;
    # llm = model-proposed, never upgraded to deterministic.
    provenance: str = "deterministic"
    revision: str = "working-tree"


@dataclass
class Evidence:
    """One checked evidence span shown to the human."""
    id: str
    kind: str
    path: str = ""
    line: int = 0
    symbol: str = ""
    revision: str = "working-tree"
    kg_path: list = field(default_factory=list)
    text: str = ""


@dataclass
class Finding:
    requirement_id: str
    decision: str  # supported, contradicted, unresolved
    reason: str
    evidence: list[str] = field(default_factory=list)
    confidence: float = 0.0
    # Four decision axes; decision above is the headline (consistency-led).
    axes: dict = field(default_factory=dict)
    # True when confidence is below the abstain threshold. The strict
    # decision is unchanged; abstention only feeds selective accuracy.
    abstained: bool = False

    evidence_items: list = field(default_factory=list)
    kg_path: list = field(default_factory=list)
    agents_run: list = field(default_factory=list)
    human_level: str = ""
    suggested_change: str = ""
    notification: dict = field(default_factory=dict)
    llm: dict = field(default_factory=dict)
