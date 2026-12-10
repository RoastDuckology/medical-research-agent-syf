"""Conservative credential/path scan; prints locations, never matching secrets."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(r"sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}")
PRIVATE_PATH = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\s\"']+|/home/(?:leeshu|syf)/")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8", errors="replace")


def main():
    paths = set(git("ls-files", "--cached", "--others", "--exclude-standard").splitlines())
    findings = []
    for name in sorted(paths):
        path = ROOT / name
        if not path.is_file():
            continue
        if path.name == ".env" or name.endswith("secrets.toml") or any(
                part in {".venv", "__pycache__", "vector_db", "runs"} for part in Path(name).parts):
            findings.append(f"Excluded artifact tracked: {name}")
        if path.suffix in {".png", ".jpg", ".jpeg", ".ico"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            if SECRET.search(line):
                findings.append(f"Potential credential: {name}:{number}")
            if PRIVATE_PATH.search(line):
                findings.append(f"Developer path: {name}:{number}")
    if SECRET.search(git("log", "--all", "--format=", "-p")):
        findings.append("Potential credential in reachable Git history; manual remediation required")
    historical_paths = set(git("log", "--all", "--format=", "--name-only").splitlines())
    if any(Path(name).name == ".env" or name.endswith("secrets.toml") for name in historical_paths):
        findings.append("Credential file exists in reachable Git history")
    for finding in findings:
        print(finding)
    print(f"Scanned {len(paths)} current files and reachable history; findings={len(findings)}")
    print("Pattern scanning is not a guarantee; synthetic fixture provenance and manual review still matter.")
    raise SystemExit(bool(findings))


if __name__ == "__main__":
    main()
