"""Kaggle execution script (.py, no notebook deliverable).

Run on Kaggle as a script kernel with this repo attached as a
dataset, or set VIGILANT_REPO_URL to a public git URL to clone.
Runs bench C01-C36, scenario suite, harder paraphrased dev, and extra dev and round-7 dev,
printing exact scores. No secrets, no private data.
"""
import os
import subprocess
import sys


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isfile(os.path.join(here, "main.py")):
        url = os.environ.get("VIGILANT_REPO_URL", "")
        if not url:
            print("repo files not found and VIGILANT_REPO_URL unset")
            return 1
        subprocess.run(["git", "clone", "--depth", "1", url, "repo"],
                       check=True)
        here = os.path.join(here, "repo")
    for args in (["main.py", "bench"], ["main.py", "scenarios"],
                 ["heldout.py", "hard"],
                 ["heldout.py", "extra"],
                 ["heldout.py", "round7dev"]):
        print("\n===", " ".join(args), "===")
        done = subprocess.run([sys.executable] + args, cwd=here)
        print("exit", done.returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
