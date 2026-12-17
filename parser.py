import ast
import re

from models import Artifact


def parse_python(path, text, revision="working-tree"):
    """Return one artifact per function or class in a Python file."""
    tree = ast.parse(text)
    items = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            kind = "test" if node.name.startswith("test_") else "code"
            items.append(
                Artifact(
                    id=f"{path}:{node.name}",
                    kind=kind,
                    name=node.name,
                    text=ast.get_source_segment(text, node) or node.name,
                    path=path,
                    line=node.lineno,
                    revision=revision,
                )
            )
    return items


def parse_requirements(path, text, revision="working-tree"):
    """Read lines like REQ-001 The system must validate login."""
    items = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = re.match(r"\s*(REQ[-_ ]?\d+)\s*[:.-]?\s*(.+)", line, re.I)
        if match:
            req_id = match.group(1).upper().replace(" ", "-").replace("_", "-")
            items.append(
                Artifact(
                    id=req_id,
                    kind="requirement",
                    name=req_id,
                    text=match.group(2).strip(),
                    path=path,
                    line=number,
                    revision=revision,
                )
            )
    return items


def called_names(text):
    """Names called inside a code snippet, used for graph edges."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.append(node.func.attr)
    return names
