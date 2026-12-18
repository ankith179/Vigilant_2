import ast
import functools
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
            # Two-word action pieces ("record audit") are real
            # obligations; dropping them hid partial implementations.
            if len(piece.split()) >= 2 and piece.lower() not in [c.lower() for c in clauses]:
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
                # Decorators carry routes (@app.get("/api/tasks"));
                # get_source_segment drops them, so prepend explicitly.
                decorators = [ast.get_source_segment(text, d)
                              for d in getattr(child, "decorator_list", [])]
                if decorators:
                    source = "\n".join(
                        "@" + d for d in decorators if d) + "\n" + source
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
    # Module-level constants (LIMIT_SECONDS = 30) are contract
    # evidence; without them a stale limit is invisible to rules.
    constants = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, (int, float, str)):
            constants.append(
                f"{node.targets[0].id} = {node.value.value!r}")
    for item in items:  # import is not a call; record it separately
        if imports:
            item.text += "\nimports " + " ".join(imports)
        if constants:
            item.text += "\nconstants " + "; ".join(constants)
    for node in tree.body:  # module alias: check_x = validate_x_rule
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Name)):
            for item in items:
                if item.name == node.value.id:
                    item.text += (f"\nalias {node.targets[0].id} = "
                                  f"{node.value.id}")
    return items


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


@functools.lru_cache(maxsize=20000)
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


# --- Full-stack parsers: Java (Spring), C# (ASP.NET), JS/TS (MERN) ---
# Lightweight declaration/brace parsing, not full compilers. Each
# artifact keeps a symbol/calls/routes header plus source body, the
# same shape as Python chunks, so KG, retrieval and overview work
# unchanged. Unsupported syntax degrades to fewer chunks, never a
# crash. Decisions on these stacks are not benchmarked; parsing,
# KG links and impact chains are what is tested.

SUPPORTED_EXTENSIONS = (".py", ".java", ".cs", ".js", ".jsx", ".ts",
                        ".tsx", ".mjs", ".cjs", ".html", ".htm",
                        ".css", ".vue", ".md", ".txt")
_KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "new",
             "throw", "sizeof", "typeof", "function", "else", "do"}


def _line_of(text, index):
    return text.count("\n", 0, index) + 1


def _brace_body(text, start):
    """Balanced {...} block starting at/after start, capped."""
    open_at = text.find("{", start)
    if open_at == -1 or open_at - start > 400:
        return text[start:start + 400]
    depth, index = 0, open_at
    while index < len(text) and index - start < 6000:
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
        index += 1
    return text[start:index]


def _calls_in(body, own=""):
    names = [n for n in re.findall(r"(?<![\w$.])([A-Za-z_]\w*)\s*\(", body)
             if n not in _KEYWORDS and n != own]
    names += [n for n in re.findall(r"\.([A-Za-z_]\w*)\s*\(", body)
              if n not in _KEYWORDS and n != own]
    # Referenced types link a service to its data layer even without
    # a direct call: User.find(), List<User>, a typed field such as
    # "private final UserRepository repository". Bare mentions of
    # every capitalised word over-connect real projects, so only
    # these structural positions count.
    names += re.findall(r"\b([A-Z][A-Za-z0-9_]*)\s*(?:\.|\()", body)
    names += re.findall(r"<\s*([A-Z][A-Za-z0-9_]*)\s*>", body)
    names += re.findall(r"<([A-Z][A-Za-z0-9_]*)[\s/>]", body)  # JSX use
    names += re.findall(
        r"\b(?:private|protected|public|internal|readonly|final|"
        r"static)\s+(?:final\s+|readonly\s+|static\s+)?"
        r"([A-Z][A-Za-z0-9_]*)\s+[A-Za-z_]\w*\s*[;=)]", body)
    names += re.findall(
        r"(?:^|[;{]\s*)([A-Z][A-Za-z0-9_]*)\s+[a-z_]\w*\s*[;=]",
        body, flags=re.M)
    names = [n for n in names if n != own]
    return sorted(set(names))


def _chunk(path, qualified, name, kind, body, line, revision, extra=""):
    header = f"symbol {qualified} kind {kind} file {path} line {line}"
    calls = _calls_in(body, name)
    if calls:
        header += "\ncalls " + " ".join(calls)
    if extra:
        header += "\n" + extra
    return Artifact(id=f"{path}:{qualified}", kind=kind, name=name,
                    text=header + "\n" + body, path=path, line=line,
                    revision=revision)


def _annotations_before(text, index):
    """Annotation/attribute lines directly above a declaration."""
    lines = text[:index].splitlines()[-6:]
    kept = [ln.strip() for ln in lines
            if ln.strip().startswith(("@", "["))]
    return " ".join(kept)


def parse_java(path, text, revision="working-tree"):
    """Spring/Java: classes, methods, @*Mapping routes, JUnit tests."""
    imports = re.findall(r"^\s*import\s+([\w.]+);", text, flags=re.M)
    items, classes = [], []
    for match in re.finditer(
            r"\b(?:class|interface|record|enum)\s+([A-Za-z_]\w*)", text):
        classes.append((match.start(), match.group(1)))
        body = _annotations_before(text, match.start()) + "\n" + \
            _brace_body(text, match.start())
        kind = "test" if "test" in path.lower() else "code"
        items.append(_chunk(path, match.group(1), match.group(1),
                            kind, body, _line_of(text, match.start()),
                            revision))
    method = re.compile(
        r"(?:public|private|protected|static|final|synchronized|"
        r"abstract|\s)+[\w<>\[\],.?]+\s+([A-Za-z_]\w*)\s*\([^;{}]*\)"
        r"\s*(?:throws\s+[\w.,\s]+)?\{")
    for match in method.finditer(text):
        name = match.group(1)
        if name in _KEYWORDS or any(name == cls for _, cls in classes):
            continue
        owner = ""
        for start, cls in classes:
            if start < match.start():
                owner = cls
        qualified = f"{owner}.{name}" if owner else name
        notes = _annotations_before(text, match.start())
        kind = "test" if ("@Test" in notes or name.startswith("test")
                          or "test" in path.lower()) else "code"
        body = notes + "\n" + _brace_body(text, match.start())
        items.append(_chunk(path, qualified, name, kind, body,
                            _line_of(text, match.start()), revision))
    if imports:
        for item in items:
            item.text += "\nimports " + " ".join(
                i.split(".")[-1] for i in imports)
    return items


def parse_csharp(path, text, revision="working-tree"):
    """ASP.NET/C#: classes, methods, [Http*]/[Route] routes, tests."""
    usings = re.findall(r"^\s*using\s+([\w.]+);", text, flags=re.M)
    items, classes = [], []
    for match in re.finditer(
            r"\b(?:class|interface|record|struct)\s+([A-Za-z_]\w*)", text):
        classes.append((match.start(), match.group(1)))
        body = _annotations_before(text, match.start()) + "\n" + \
            _brace_body(text, match.start())
        kind = "test" if "test" in path.lower() else "code"
        items.append(_chunk(path, match.group(1), match.group(1),
                            kind, body, _line_of(text, match.start()),
                            revision))
    method = re.compile(
        r"(?:public|private|protected|internal|static|async|virtual|"
        r"override|sealed|\s)+[\w<>\[\],.?]+\s+([A-Za-z_]\w*)\s*"
        r"\([^;{}]*\)\s*(?:where\s+[^{]+)?\{")
    for match in method.finditer(text):
        name = match.group(1)
        if name in _KEYWORDS or any(name == cls for _, cls in classes):
            continue
        owner = ""
        for start, cls in classes:
            if start < match.start():
                owner = cls
        qualified = f"{owner}.{name}" if owner else name
        notes = _annotations_before(text, match.start())
        kind = "test" if ("[Fact" in notes or "[Test" in notes
                          or "test" in path.lower()) else "code"
        body = notes + "\n" + _brace_body(text, match.start())
        items.append(_chunk(path, qualified, name, kind, body,
                            _line_of(text, match.start()), revision))
    if usings:
        for item in items:
            item.text += "\nimports " + " ".join(
                u.split(".")[-1] for u in usings)
    return items


def parse_javascript(path, text, revision="working-tree"):
    """MERN JS/TS: functions, arrow components, classes, Express
    routes, Mongoose schemas/models, Jest-style tests."""
    imports = re.findall(r"from\s+['\"]([^'\"]+)['\"]", text)
    imports += re.findall(r"require\(\s*['\"]([^'\"]+)['\"]\s*\)", text)
    items, seen = [], set()
    is_test_file = bool(re.search(r"\.(test|spec)\.|/tests?/", path.lower()))

    def add(name, start, kind=None):
        if not name or name in _KEYWORDS or (name, start) in seen:
            return
        seen.add((name, start))
        body = _brace_body(text, start)
        if len(body) < 20:  # arrow with expression body, keep the line
            body = text[start:text.find("\n", start) + 1 or len(text)]
        items.append(_chunk(
            path, name, name,
            kind or ("test" if is_test_file else "code"), body,
            _line_of(text, start), revision))

    for match in re.finditer(
            r"\b(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+"
            r"([A-Za-z_$][\w$]*)\s*\(", text):
        add(match.group(1), match.start())
    for match in re.finditer(
            r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?="
            r"\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>", text):
        add(match.group(1), match.start())
    for match in re.finditer(r"\bclass\s+([A-Za-z_$][\w$]*)", text):
        add(match.group(1), match.start())
    # Express routes: app.get('/api/users', handler) / router.post(...)
    for match in re.finditer(
            r"\b(app|router)\.(get|post|put|delete|patch|use)\s*\(\s*"
            r"['\"`]([^'\"`]+)['\"`]", text):
        name = match.group(2) + "_" + re.sub(
            r"[^A-Za-z0-9]+", "_", match.group(3)).strip("_")
        add(name or match.group(2), match.start())
    # Mongoose schema/model as data-layer entities.
    for match in re.finditer(
            r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
            r"(?:new\s+(?:mongoose\.)?Schema|(?:mongoose\.)?model)\s*\(", text):
        add(match.group(1), match.start())
    # Jest/Mocha tests.
    for match in re.finditer(
            r"\b(?:describe|it|test)\s*\(\s*['\"`]([^'\"`]{1,60})['\"`]",
            text):
        name = "test_" + re.sub(r"[^A-Za-z0-9]+", "_",
                                match.group(1)).strip("_")
        add(name, match.start(), kind="test")
    if not items and text.strip():
        name = re.sub(r"[^A-Za-z0-9_]+", "_",
                      path.replace("\\", "/").split("/")[-1])
        items.append(_chunk(path, name, name,
                            "test" if is_test_file else "code",
                            text[:6000], 1, revision))
    if imports:
        for item in items:
            item.text += "\nimports " + " ".join(
                i.split("/")[-1] for i in imports if i)
    # File-level require bindings, for Express mount resolution:
    # const itemRoutes = require('./routes/api/items')
    bindings = re.findall(
        r"(\w+)\s*=\s*require\(\s*['\"]([^'\"]+)['\"]\s*\)", text)
    bindings += re.findall(
        r"import\s+(\w+)\s+from\s+['\"]([^'\"]+)['\"]", text)
    if bindings:
        for item in items:
            item.text += "\nrequires " + " ".join(
                f"{var}={path}" for var, path in bindings)
    return items


def parse_source(path, text, revision="working-tree"):
    """Dispatch by extension; unknown text becomes one file artifact."""
    lower = path.lower()
    if lower.endswith(".py"):
        return chunk_python(path, text, revision)
    if lower.endswith(".java"):
        return parse_java(path, text, revision)
    if lower.endswith(".cs"):
        return parse_csharp(path, text, revision)
    if lower.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
                       ".vue")):
        return parse_javascript(path, text, revision)
    if lower.endswith((".html", ".htm", ".css", ".scss")):
        name = path.replace("\\", "/").split("/")[-1]
        return [_chunk(path, name, name, "code", text[:6000], 1, revision)]
    return []


def parse_file(path, text, revision="working-tree"):
    """(items, problems): errors are recorded, never raised.

    Dispatches by extension; Python syntax-error behaviour unchanged.
    """
    try:
        return parse_source(path, text, revision), []
    except SyntaxError as error:
        return [], [f"{path}:{error.lineno} syntax error: {error.msg}"]
    except Exception as error:  # parser must never crash a scan
        return [], [f"{path}: parse error: {error}"]
