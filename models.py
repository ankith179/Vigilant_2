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
class Edge:
    source: str
    target: str
    kind: str  # implements, tests, calls, imports, affects, candidate
    confidence: float = 1.0
    evidence: str = ""
    # promoted = structural evidence; candidate = retrieval/token
    # overlap only, never counts as coverage evidence.
    status: str = "promoted"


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
