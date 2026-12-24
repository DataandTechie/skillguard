"""Evidence for a human reviewer: risk cards, static preview, and an evidence timeline.

Everything here reads text. Nothing is executed, imported, resolved or downloaded.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict

from .intake import canonicalise
from .rules import CAPABILITIES, SEVERITY, Finding, printable

FENCE = re.compile(r"^```\s?(\w{0,30}+)[^\n]*+\n(.*?)(?:^```|\Z)", re.S | re.M)
HEADING = re.compile(r"^(#{1,6}) +(.{1,200})$")
DOMAIN = re.compile(r"https?://([\w.-]{1,200})", re.I)
URL = re.compile(r"\b\w{2,10}://[^\s'\"<>`)]{1,500}")
FILE_PATH = re.compile(r"(?<![\w:/.])(?:~|\.{1,2})?/[\w.@~-]{1,80}(?:/[\w.@*~-]{1,80}){0,8}")
ENV_VAR = re.compile(r"\$\{?([A-Z][A-Z0-9_]{2,60})|environ(?:\.get\(|\[)['\"](\w{1,60})")
PACKAGE = re.compile(r"\b(?:pip3?|npm|uv|brew|apt(?:-get)?|cargo|gem)\s{1,3}(?:pip\s)?(?:install|add|i)\s"
                     r"{1,3}([\w@/.\[\]=<>~ -]{1,120})")
TOOLS = re.compile(r"^allowed-tools:\s{0,5}(.{1,300})$", re.I | re.M)
WORD = re.compile(r"[a-zA-Z][\w.+-]{0,40}")
SHELLS = {"bash", "sh", "shell", "zsh", "console", "powershell"}
KEYWORDS = set("if then else elif fi for do done while in case esac function".split())


def risk_cards(findings: list[Finding]) -> list[dict]:
    """One card per capability, including the quiet ones, so a reviewer sees what was checked."""
    cards = []
    for key, (title, why) in CAPABILITIES.items():
        mine = [f for f in findings if f.capability == key]
        level = max((f.severity for f in mine), key=SEVERITY.get, default="none")
        cards.append({"capability": key, "title": title, "level": level, "why_it_matters": why,
                      "evidence": [asdict(f) for f in mine]})
    return sorted(cards, key=lambda c: -SEVERITY.get(c["level"], -1))


def _unique(items, limit: int = 15) -> list[str]:
    return [printable(k, 100) for k, _ in Counter(i for i in items if i).most_common(limit)]


def preview(text: str) -> dict[str, list[str]]:
    """What the skill appears to request, read from its text. It can miss disguised requests."""
    text = canonicalise(text)
    commands = []
    for language, body in FENCE.findall(text):
        if language.lower() in SHELLS:
            for line in body.split("\n"):
                line = line.strip().removeprefix("$ ")
                if line and not line.startswith("#"):
                    for part in re.split(r"\||&&|;", line):
                        m = WORD.match(part.strip().removeprefix("sudo "))
                        if m and m.group() not in KEYWORDS and "=" not in part[: m.end() + 1]:
                            commands.append(m.group())
    tools = TOOLS.search(text)
    return {
        "Tools requested": _unique(t.strip() for t in tools.group(1).split(",")) if tools else [],
        "Commands shown": _unique(commands),
        "Websites named": _unique(d.lower().rstrip(".") for d in DOMAIN.findall(text)),
        "File paths named": _unique(FILE_PATH.findall(URL.sub("", text))),
        "Environment variables": _unique(a or b for a, b in ENV_VAR.findall(text)),
        "Packages installed": _unique(p.strip() for p in PACKAGE.findall(text)),
    }


def timeline(text: str, findings: list[Finding], weights: dict[int, float] | None = None) -> list[dict]:
    """Walk the file section by section and list what contributed to the decision, and where."""
    sections = [{"section": "Start of file", "start": 1}]
    in_code = False
    lines = text.split("\n")
    for number, line in enumerate(lines, 1):
        if line.startswith("```"):
            in_code = not in_code
        elif not in_code and (m := HEADING.match(line)):
            sections.append({"section": printable(m.group(2), 80), "start": number})
    out = []
    for i, s in enumerate(sections):
        end = sections[i + 1]["start"] - 1 if i + 1 < len(sections) else len(lines)
        mine = [f for f in findings if s["start"] <= f.line <= end]
        total = sum(w for n, w in (weights or {}).items() if s["start"] <= n <= end)
        top = sorted(((w, n) for n, w in (weights or {}).items() if s["start"] <= n <= end and w > 0),
                     reverse=True)[:3]
        if end >= s["start"] and (mine or top or i):
            out.append({**s, "end": end, "wording_weight": round(total, 3),
                        "findings": [asdict(f) for f in mine],
                        "wording_lines": [{"line": n, "weight": round(w, 3),
                                           "excerpt": printable(lines[n - 1])} for w, n in top]})
    return out
