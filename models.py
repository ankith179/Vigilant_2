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
    kind: str  # implements, tests, calls, imports, affects
    confidence: float = 1.0
    evidence: str = ""


@dataclass
class Finding:
    requirement_id: str
    decision: str  # supported, contradicted, unresolved
    reason: str
    evidence: list[str] = field(default_factory=list)
    confidence: float = 0.0
