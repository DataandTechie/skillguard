"""Triage AI agent skill files. Files are read as text and never executed.

  skillguard scan PATH...    review queue for every SKILL.md found, most urgent first
  skillguard stress FILE     would the review decision survive common disguises?
  skillguard gate            fail if the model does over 3 points worse on a past evasion test

Exit codes: 0 done (whatever was found), 2 bad input, 3 a file or folder could not be read.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

from .intake import MAX_BYTES, Intake, read_bytes
from .policy import load_policies, queue_key
from .predict import DISCLAIMER, assess, model_available
from .rules import ALL_RULES, printable

FAILED = {"unreadable", "folder_unreadable"}


class NotFound(Exception):
    pass


def find_skills(paths: list[str]) -> tuple[list[Path], dict[Path, str]]:
    """SKILL.md files under the given folders, and the folders that were not looked into, with the reason.

    A link to a folder is reported and never followed, even when it is the path itself: a repository being
    scanned could commit that link.
    """
    found: set[Path] = set()
    missed: dict[Path, str] = {}

    def failed(e: OSError) -> None:
        missed[Path(e.filename)] = "folder_unreadable"

    for p in map(Path, paths):
        try:
            if p.is_file():
                found.add(p)
                continue
            if not p.is_dir():
                raise NotFound(printable(str(p)))
            if p.is_symlink():
                missed[p] = "folder_linked"
                continue
        except OSError as e:
            failed(e)
            continue
        for folder, dirs, files in os.walk(p, followlinks=False, onerror=failed):
            for d in dirs:
                try:
                    if (Path(folder) / d).is_symlink():
                        missed[Path(folder) / d] = "folder_linked"
                except OSError as e:
                    failed(e)
            found |= {Path(folder) / f for f in files if f.lower() == "skill.md"}
    return sorted(found), missed


def read_file(path: Path, explicit: bool) -> Intake:
    try:
        if path.is_symlink() and not explicit or not path.is_file():
            return Intake("", ["unreadable"])
        with path.open("rb") as f:
            return read_bytes(f.read(MAX_BYTES + 1))
    except OSError:
        return Intake("", ["unreadable"])


def build_queue(paths: list[str], policy: str, use_model: bool) -> list[dict]:
    """Folders that were not looked into join the queue, so an incomplete scan never looks clean."""
    explicit = {Path(p) for p in paths}
    files, missed = find_skills(paths)
    content = {p: read_file(p, p in explicit) for p in files}
    content |= {p: Intake("", [reason]) for p, reason in missed.items()}
    items = [{"path": printable(p.as_posix(), 300),
              "uri": p.as_uri() if p.is_absolute() else quote(p.as_posix()),
              **assess(c, policy, use_model)} for p, c in content.items()]
    return sorted(items, key=queue_key)


def to_sarif(results: list[dict]) -> dict:
    """SARIF 2.1.0, the format GitHub code scanning reads."""
    rules = [{"id": k, "shortDescription": {"text": r.description}} for k, r in ALL_RULES.items()]
    rules.append({"id": "review_priority", "shortDescription": {"text": "Suggested review priority"}})
    level = {"serious": "warning", "attention": "note", "note": "none"}

    def item(rule: str, text: str, path: str, line: int, severity: str) -> dict:
        loc = {"artifactLocation": {"uri": path}, "region": {"startLine": max(line, 1)}}
        return {"ruleId": rule, "level": severity, "message": {"text": text},
                "locations": [{"physicalLocation": loc}]}

    out = []
    for r in results:
        out += [item(f["rule"], f["description"], r["uri"], f["line"], level[f["severity"]])
                for f in r["findings"]]
        if r["decision"]["level"] != "routine":
            text = r["decision"]["title"] + ": " + " ".join(r["decision"]["reasons"])
            out.append(item("review_priority", text, r["uri"], 1, "warning"))
    return {"version": "2.1.0", "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "runs": [{"tool": {"driver": {"name": "SkillGuard", "rules": rules}}, "results": out}]}


def to_text(results: list[dict]) -> str:
    if not results:
        return "No SKILL.md files found."
    lines = [DISCLAIMER, ""]
    for n, r in enumerate(results, 1):
        score = "" if r["score"] is None else f", score {min(r['score'], 0.99):.0%}"
        lines.append(f"{n}. {r['decision']['title']}: {r['path']}{score}")
        lines += [f"     {reason}" for reason in r["decision"]["reasons"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="skillguard", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("scan", help="build a review queue")
    s.add_argument("paths", nargs="+")
    s.add_argument("--format", choices=["text", "json", "sarif"], default="text")
    s.add_argument("--rules-only", action="store_true", help="do not use the trained model")
    t = sub.add_parser("stress", help="test one file against common disguises")
    t.add_argument("file")
    for q in (s, t):
        q.add_argument("--policy", choices=list(load_policies()), default="personal")
    sub.add_parser("gate", help="run the evasion regression tests")
    a = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):   # a file name the console cannot show must not stop a scan
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")

    if a.command == "gate":
        from .gate import main as gate
        return gate([])
    try:
        if a.command == "stress":
            if not model_available():
                print("Train the model first: python -m skillguard.pipeline", file=sys.stderr)
                return 2
            from .stress import stress_one
            path = Path(a.file)
            if not path.is_file():
                raise NotFound(printable(a.file))
            item = read_file(path, True)
            if not item.readable:
                print("Needs review: this file could not be read as text.")
                return 1
            r = stress_one(item.text, assess, a.policy)
            print(f"Without a disguise: {r['original_level']} (score {r['original_score']:.0%})")
            for row in r["attacks"]:
                print(f"  {row['score']:>4.0%}  {row['level']:<9} {row['title']}")
            print(f"Still sent for review: {r['still_reviewed']} of {r['total']}")
            return 0
        use_model = not a.rules_only and model_available()
        if not use_model and not a.rules_only:
            print("No trained model found, so only the rules are used.", file=sys.stderr)
        results = build_queue(a.paths, a.policy, use_model)
    except NotFound as e:
        print(f"Not found: {e}", file=sys.stderr)
        return 2
    print(to_text(results) if a.format == "text"
          else json.dumps(results if a.format == "json" else to_sarif(results), indent=2))
    return 3 if FAILED & {i["code"] for r in results for i in r["issues"]} else 0


if __name__ == "__main__":
    sys.exit(main())
