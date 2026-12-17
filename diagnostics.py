"""Static checks plus a small sandboxed runner for diagnostics.

The runner is for controlled fixtures and editor verify clicks, never
for untrusted code without user confirmation. It runs a fresh Python
subprocess in a temp folder with a timeout, CPU/memory/file limits,
no inherited secrets in the environment, and sockets disabled inside
the child. It is a safety net, not a full container sandbox.
"""
import ast
import importlib.util
import os
import statistics
import subprocess
import sys
import tempfile
import time

_TYPES = {"int": int, "float": (int, float), "str": str, "bool": bool,
          "list": list, "dict": dict, "tuple": tuple, "set": set}


def _literal_type(node):
    if isinstance(node, ast.Constant):
        return type(node.value).__name__
    if isinstance(node, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(node, (ast.Dict, ast.DictComp)):
        return "dict"
    if isinstance(node, ast.Tuple):
        return "tuple"
    if isinstance(node, ast.Set):
        return "set"
    return None


def check_python(path, text):
    """Syntax, simple type, dependency and safety checks."""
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
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) \
                else [node.module or ""]
            for name in names:
                top = name.split(".")[0]
                if top and importlib.util.find_spec(top) is None:
                    problems.append(
                        f"{path}:{node.lineno} missing dependency {top}")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            wanted = getattr(node.returns, "id", None)
            if wanted in _TYPES:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Return) and sub.value is not None:
                        got = _literal_type(sub.value)
                        if got and got != wanted and not (
                                wanted == "float" and got == "int"):
                            problems.append(
                                f"{path}:{sub.lineno} type error: {node.name} "
                                f"returns {got}, declared {wanted}")
            defaults = dict(zip(
                [a.arg for a in node.args.args][-len(node.args.defaults):]
                if node.args.defaults else [], node.args.defaults))
            for arg in node.args.args:
                wanted = getattr(arg.annotation, "id", None)
                if wanted in _TYPES and arg.arg in defaults:
                    got = _literal_type(defaults[arg.arg])
                    if got and got != wanted:
                        problems.append(
                            f"{path}:{node.lineno} type error: {arg.arg} "
                            f"default {got}, declared {wanted}")
    return problems


_CHILD = r"""
import resource, socket, sys, traceback
for res, limit in ((resource.RLIMIT_CPU, 5),
                   (resource.RLIMIT_AS, 512 * 1024 * 1024),
                   (resource.RLIMIT_FSIZE, 1024 * 1024),
                   (resource.RLIMIT_NOFILE, 64)):
    try:
        resource.setrlimit(res, (limit, limit))
    except (ValueError, OSError):
        pass
def _blocked(*args, **kwargs):
    raise OSError("network disabled in Vigilant runner")
socket.socket = _blocked
socket.create_connection = _blocked
source = open("case.py", encoding="utf-8").read()
try:
    exec(compile(source, "case.py", "exec"), {"__name__": "__main__"})
except BaseException:
    traceback.print_exc()
    sys.exit(1)
"""


def run_code(source, timeout=5):
    """Run controlled Python source; return status, output, seconds."""
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="vigilant-run-") as folder:
        with open(os.path.join(folder, "case.py"), "w",
                  encoding="utf-8") as handle:
            handle.write(source)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONNOUSERSITE": "1", "HOME": folder, "TMPDIR": folder}
        try:
            done = subprocess.run(
                [sys.executable, "-I", "-c", _CHILD], cwd=folder, env=env,
                capture_output=True, text=True, timeout=timeout)
            status = "pass" if done.returncode == 0 else "fail"
            output = (done.stdout + done.stderr).strip()
        except subprocess.TimeoutExpired as error:
            status, output = "timeout", f"timed out after {timeout}s"
            if error.stdout:
                output += "\n" + error.stdout.decode(errors="replace")
    return {"status": status, "output": output[-4000:],
            "seconds": round(time.perf_counter() - started, 4)}


def run_tests(source, timeout=5):
    """Run source containing test_* functions; report each failure."""
    try:
        names = [n.name for n in ast.parse(source).body
                 if isinstance(n, ast.FunctionDef)
                 and n.name.startswith("test_")]
    except SyntaxError as error:
        return {"status": "fail", "tests": [],
                "output": f"syntax error: {error.msg}"}
    runner = source + "\n" + "\n".join(
        f"try:\n    {name}()\n    print('PASS {name}')\n"
        f"except BaseException as e:\n    print('FAIL {name}:', repr(e))"
        for name in names)
    result = run_code(runner, timeout=timeout)
    tests = [{"name": line.split()[1].rstrip(":"),
              "status": "pass" if line.startswith("PASS") else "fail"}
             for line in result["output"].splitlines()
             if line.startswith(("PASS ", "FAIL "))]
    failed = [t for t in tests if t["status"] == "fail"]
    result.update(tests=tests,
                  status="fail" if failed or not tests else "pass")
    return result


def check_performance(source, baseline_seconds, repeats=3, factor=2.0,
                      timeout=5):
    """Median runtime versus a recorded baseline; regression if slower."""
    times = []
    for _ in range(max(1, repeats)):
        result = run_code(source, timeout=timeout)
        if result["status"] != "pass":
            return {"status": "fail", "median": None, "output": result["output"]}
        times.append(result["seconds"])
    median = statistics.median(times)
    limit = max(baseline_seconds * factor, baseline_seconds + 0.05)
    return {"status": "regression" if median > limit else "ok",
            "median": round(median, 4), "baseline": baseline_seconds,
            "limit": round(limit, 4), "times": times}


def run_with_fallback(primary, fallback, retries=1):
    """Bounded retry, then fallback; recovery is explicit, never silent."""
    errors = []
    for _ in range(max(1, retries + 1)):
        try:
            return {"status": "ok", "value": primary(), "errors": errors}
        except Exception as error:  # tool failure is the point here
            errors.append(f"{type(error).__name__}: {error}")
    try:
        return {"status": "recovered", "value": fallback(), "errors": errors}
    except Exception as error:
        errors.append(f"{type(error).__name__}: {error}")
        return {"status": "fail", "value": None, "errors": errors}
