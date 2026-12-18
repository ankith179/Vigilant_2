"""Read-only git reader: commits, changed files, diffs.

Only read commands run here (rev-parse, log, diff, status). Nothing
is committed, checked out or fetched by Vigilant.
"""
import json
import os
import re
import subprocess


def _git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, text=True, timeout=10)
    if done.returncode:
        raise ValueError(done.stderr.strip() or "git command failed")
    return done.stdout.strip()


def head(repo):
    return _git(repo, "rev-parse", "HEAD")


def commits(repo, limit=20):
    rows = _git(repo, "log", f"-{limit}", "--format=%H%x09%s")
    return [{"sha": sha, "subject": subject}
            for sha, _, subject in (r.partition("\t")
                                    for r in rows.splitlines() if r)]


def changed_files(repo, old, new="HEAD"):
    rows = _git(repo, "diff", "--name-status", old, new)
    return [{"status": status, "path": path}
            for status, _, path in (r.partition("\t")
                                    for r in rows.splitlines() if r)]


def diff(repo, old, new="HEAD"):
    return _git(repo, "diff", old, new)


def status(repo):
    rows = _git(repo, "status", "--porcelain")
    return [{"status": r[:2].strip(), "path": r[3:]}
            for r in rows.splitlines() if len(r) > 3]


def detect_commit(repo, known_sha):
    """Has HEAD moved since known_sha? What files did it touch?"""
    current = head(repo)
    if current == known_sha:
        return {"changed": False, "head": current, "files": []}
    return {"changed": True, "head": current, "previous": known_sha,
            "files": changed_files(repo, known_sha, current)}


def _fnv1a(data):
    value = 0xCBF29CE484222325
    for byte in data:
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def index(root, binary=None):
    """Index .py files under root: path, hash, symbols, imports.

    Uses the Rust indexer binary when given or found at
    indexer/target/release/vigilant-indexer; otherwise the
    identical Python scan. Rust only indexes, Python decides.
    Hashes match between the two (FNV-1a), so change detection
    works whichever ran.
    """
    binary = binary or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "indexer",
        "target", "release", "vigilant-indexer")
    if os.path.isfile(binary) and os.access(binary, os.X_OK):
        done = subprocess.run([binary, str(root)], capture_output=True,
                              text=True, timeout=60)
        if done.returncode == 0:
            return [json.loads(line) for line in done.stdout.splitlines()
                    if line.strip()]
    rows = []
    skip = {".git", "__pycache__", ".venv", "node_modules", "target"}
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        for name in sorted(names):
            if not name.endswith(".py"):
                continue
            path = os.path.join(folder, name)
            with open(path, "rb") as handle:
                data = handle.read()
            text = data.decode("utf-8", "replace")
            symbols = list(dict.fromkeys(re.findall(
                r"^\s*(?:async\s+)?(?:def|class)\s+(\w+)", text, re.M)))
            imports = list(dict.fromkeys(
                re.findall(r"^\s*(?:import|from)\s+(\w+)", text, re.M)))
            rows.append({
                "path": os.path.relpath(path, root).replace(os.sep, "/"),
                "hash": _fnv1a(data), "symbols": symbols,
                "imports": imports, "lines": len(text.splitlines())})
    return rows
