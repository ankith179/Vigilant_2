import ast
import re

from models import Artifact


def split_clauses(text):
    """Split a requirement into clause-level queries.

    Splits on sentence/semicolon boundaries and on "and" before a new
    modal or action, so each obligation can be retrieved on its own.
    """
    text = re.sub(r"^\s*REQ[-_ ]?\w+\s*[:.-]?\s*", "", text.strip(), flags=re.I)
    clauses = []
    for part in re.split(r"[.;]\s+|\s*;\s*", text):
        pieces = re.split(
            r",?\s+and\s+(?=(?:must|shall|should|will|the|it|they|record|"
            r"validate|send|return|notify|log|store|reject|accept)\b)",
            part.strip(" ."), flags=re.I)
        for piece in pieces:
            piece = piece.strip(" ,.")
            if len(piece.split()) >= 3 and piece.lower() not in [c.lower() for c in clauses]:
                clauses.append(piece)
    return clauses or ([text.strip()] if text.strip() else [])


def _header(path, node, qualified, kind, calls):
    doc = ast.get_docstring(node) or ""
    args = ""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = "(" + ", ".join(a.arg for a in node.args.args) + ")"
    lines = [f"symbol {qualified}{args} kind {kind} file {path} line {node.lineno}"]
    if doc:
        lines.append(f"docstring {doc}")
    if calls:
        lines.append("calls " + " ".join(sorted(set(calls))))
    return "\n".join(lines)


def chunk_python(path, text, revision="working-tree"):
    """AST chunks: one artifact per function/class/method.

    Chunk text starts with a symbol/docstring/calls header so search can
    match names and intent, then the source. A class chunk keeps header,
    docstring and method names; methods are separate chunks.
    """
    tree = ast.parse(text)
    items = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qualified = f"{prefix}.{child.name}" if prefix else child.name
                kind = "test" if child.name.startswith("test_") else "code"
                source = ast.get_source_segment(text, child) or child.name
                header = _header(path, child, qualified, kind, called_names(source))
                if isinstance(child, ast.ClassDef):
                    methods = [n.name for n in child.body if isinstance(
                        n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                    body = "methods " + " ".join(methods) if methods else ""
                else:
                    body = source
                items.append(Artifact(
                    id=f"{path}:{qualified}", kind=kind, name=child.name,
                    text=header + "\n" + body, path=path,
                    line=child.lineno, revision=revision))
                visit(child, qualified)
            else:
                visit(child, prefix)

    visit(tree, "")
    imports = [a.name.split(".")[0] for n in tree.body
               if isinstance(n, (ast.Import, ast.ImportFrom))
               for a in n.names]
    for item in items:  # import is not a call; record it separately
        if imports:
            item.text += "\nimports " + " ".join(imports)
    for node in tree.body:  # module alias: check_x = validate_x_rule
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Name)):
            for item in items:
                if item.name == node.value.id:
                    item.text += (f"\nalias {node.targets[0].id} = "
                                  f"{node.value.id}")
    return items


def parse_file(path, text, revision="working-tree"):
    """(items, problems): syntax errors are recorded, never raised."""
    try:
        return chunk_python(path, text, revision), []
    except SyntaxError as error:
        return [], [f"{path}:{error.lineno} syntax error: {error.msg}"]


def mentions_req(text, req_id):
    """Exact req-id mention: REQ-001 matches, REQ-0010 does not.

    Underscore/space variants of the same id count (REQ_001).
    """
    variants = {req_id, req_id.replace("-", "_"), req_id.replace("-", " ")}
    return any(re.search(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])",
                         text, re.I) for v in variants)


def parse_python(path, text, revision="working-tree"):
    """Old name kept for callers; returns AST chunks."""
    return chunk_python(path, text, revision)


def parse_requirements(path, text, revision="working-tree"):
    """Read lines like REQ-001 The system must validate login."""
    items = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = re.match(r"\s*(REQ(?:[-_][A-Za-z]+)?[-_ ]?\d+[A-Za-z]?)\s*[:.-]?\s*(.+)", line, re.I)
        if match:
            req_id = match.group(1).upper().replace(" ", "-").replace("_", "-")
            items.append(Artifact(
                id=req_id, kind="requirement", name=req_id,
                text=match.group(2).strip(), path=path, line=number,
                revision=revision))
    return items


def called_names(text):
    """Names called inside a code snippet, used for graph edges."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        # AST chunk text starts with a header, so it is not valid Python.
        # Read the header calls line, else fall back to call-like names.
        header = re.search(r"^calls (.+)$", text, flags=re.M)
        if header:
            return header.group(1).split()
        skip = {"if", "for", "while", "return", "assert", "print"}
        return [name for name in re.findall(r"\b([A-Za-z_]\w*)\s*\(", text)
                if name not in skip]
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.append(node.func.attr)
    return names
