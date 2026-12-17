"""Read-only git reader: commits, changed files, diffs.

Only read commands run here (rev-parse, log, diff, status). Nothing
is committed, checked out or fetched by Vigilant.
"""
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
