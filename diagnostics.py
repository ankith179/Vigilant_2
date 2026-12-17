import ast


def check_python(path, text):
    """Basic static checks. Real tools like ruff and mypy run in CI/editor."""
    problems = []
    try:
        tree = ast.parse(text)
    except SyntaxError as error:
        return [f"{path}:{error.lineno} syntax error: {error.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            problems.append(f"{path}:{node.lineno} bare except hides errors")
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "eval":
            problems.append(f"{path}:{node.lineno} eval is unsafe")
    return problems
