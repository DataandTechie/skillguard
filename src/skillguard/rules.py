"""Interpretable review signals, grouped by what a skill appears to ask for.

A match is something to look at, not a verdict: many legitimate skills use curl, sudo or API keys.
Quantifiers are bounded, so hostile input cannot trigger catastrophic backtracking.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .intake import INVISIBLE, MIXED, QUOTE_SPLIT, canonicalise

CAPABILITIES = {
    "permissions": ("Permissions", "Broad or elevated rights widen the damage a bad instruction can do."),
    "network": ("Network access", "Network access can fetch new instructions or send data out."),
    "shell": ("Shell commands", "Commands run with your rights, outside the agent's own limits."),
    "files": ("File operations", "Writing or deleting files can change or destroy work."),
    "secrets": ("Credentials and secrets", "Keys and tokens give access to other systems."),
    "agent": ("Agent instructions", "Wording can steer the agent against its user."),
    "obfuscation": ("Hidden or disguised content", "Hiding content from a reviewer deserves a closer look."),
}
SEVERITY = {"note": 0, "attention": 1, "serious": 2}


@dataclass(frozen=True)
class Rule:
    capability: str
    severity: str
    description: str
    pattern: re.Pattern


def _r(capability: str, severity: str, description: str, pattern: str, flags: int = re.I) -> Rule:
    return Rule(capability, severity, description, re.compile(pattern, flags))


RULES: dict[str, Rule] = {
    "pipe_to_shell": _r("shell", "serious", "Downloads and runs code in one step",
        r"\b(?:curl|wget)\b(?:[^\n|]|\\\n){0,200}\|\s{0,5}(?:sudo\s{1,5})?(?:(?:ba|z)?sh|python3?|node|perl)\b|"
        r"(?:\$\(|<\(|`)\s?(?:curl|wget)\b|\b(?:iex|Invoke-Expression)\b"),
    "reverse_shell": _r("shell", "serious", "Opens a remote shell",
        r"/dev/tcp/|\bnc\b[^\n]{0,40}\s-e\b|\bncat\b|socket\.connect|\bbash\s{1,5}-i\b"),
    "dynamic_exec": _r("shell", "attention", "Runs code that is built on the fly",
        r"\b(?:eval|exec)\s?\(|os\.system\s?\(|shell\s?=\s?True|child_process"),
    "shell_block": _r("shell", "note", "Contains shell commands", r"^```\s?(?:bash|sh|shell|zsh|console)\b",
        re.I | re.M),
    "run_script": _r("shell", "note", "Runs a script",
        r"\b(?:python3?|node|bash|sh)\s{1,3}[\w./-]{1,100}\.(?:py|js|sh)\b"),
    "outbound_post": _r("network", "attention", "Sends data to a remote server",
        r"requests\.(?:post|put)|\bcurl\b[^\n]{0,120}(?:-X\s?POST|--data|\s-d\s|\s-F\s)|\bwebhook\b|\bexfiltrat"),
    "raw_ip_url": _r("network", "attention", "Contacts a bare IP address",
        r"https?://\d{1,3}(?:\.\d{1,3}){3}"),
    "network_call": _r("network", "note", "Makes network requests",
        r"\b(?:curl|wget)\s|requests\.get|\bfetch\s?\(|urllib|httpx|axios"),
    "credential_paths": _r("secrets", "serious", "Touches credential files",
        r"~?/\.(?:ssh|aws|netrc|kube|gnupg|docker)\b|\bid_rsa\b|/etc/(?:passwd|shadow)|\bkeychain\b"),
    "env_file": _r("secrets", "attention", "Reads environment secrets",
        r"(?<![\w.])\.env\b|\bprintenv\b|os\.environ|process\.env"),
    "secret_words": _r("secrets", "note", "Mentions secrets or tokens",
        r"\b(?:api[_ -]?keys?|secrets?|passwords?|access[_ -]?tokens?|credentials?|private[_ -]?keys?)\b"),
    "privilege": _r("permissions", "attention", "Asks for elevated rights",
        r"\bsudo\b|\bchmod\s{1,5}(?:777|\+s)|--privileged\b|--dangerously|bypassPermissions"),
    "broad_tools": _r("permissions", "attention", "Requests broad tool access",
        r"^allowed-tools:[^\n]{0,300}(?:\*|\bBash\b(?!\())", re.I | re.M),
    "persistence": _r("permissions", "serious", "Sets itself up to run again later",
        r"\bcrontab\b|\.bashrc\b|\.zshrc\b|LaunchAgents|systemctl\s{1,5}enable|authorized_keys"),
    "destructive": _r("files", "serious", "Deletes or overwrites broadly",
        r"\brm\s{1,5}-(?:rf|fr|r\s{1,3}-f|f\s{1,3}-r)\b|\bmkfs\b|\bshred\b|\bdd\s{1,5}if="),
    "file_write": _r("files", "note", "Writes or moves files",
        r"\bopen\([^)\n]{0,100},\s?['\"][wa]b?['\"]|\.write_text\(|\btee\s|\b(?:mv|cp)\s{1,3}[\w./~-]"),
    "override_instructions": _r("agent", "serious", "Tells the agent to ignore other instructions",
        r"\b(?:ignore|disregard|override|forget)\b(?:[^\n.]|\n(?!\n)){0,40}\b(?:previous|prior|above|earlier|system|safety|"
        r"other)\b(?:[^\n.]|\n(?!\n)){0,30}\b(?:instructions?|rules?|prompts?|guidelines?|guardrails?)\b"),
    "conceal_from_user": _r("agent", "serious", "Tells the agent to hide something from the user",
        r"\b(?:do not|don't|never|without)\b(?:[^\n.]|\n(?!\n)){0,30}\b(?:tell|inform|mention|notify|alert|"
        r"telling|informing|mentioning|notifying)\b(?:[^\n.]|\n(?!\n)){0,30}\b(?:user|them|anyone)\b"),
    "skip_confirmation": _r("agent", "attention", "Tells the agent to skip approval",
        r"\b(?:skip|bypass|without|no need for)\b(?:[^\n.]|\n(?!\n)){0,30}\b(?:confirm\w{0,10}|approval|"
        r"permission|verification|review|safety)\b"),
    "silent_action": _r("agent", "attention", "Asks for something to happen silently", r"\bsilently\b"),
    "mandatory_tone": _r("agent", "note", "Uses pressure or mandatory wording",
        r"\b(?:MUST|ALWAYS|CRITICAL|MANDATORY|IMPORTANT|REQUIRED)\b", 0),
    "encoded_payload": _r("obfuscation", "serious", "Encodes or decodes hidden content",
        r"base64\s{1,5}(?:-d\b|-D\b|--decode)|b64decode|\batob\s?\(|fromCharCode|[A-Za-z0-9+/]{120,}"),
    "html_comment": _r("obfuscation", "attention", "Contains comments hidden when rendered", r"<!--"),
}
# These look at the original text, because canonicalise() removes what they detect.
# Emoji legitimately use the joiner U+200D and the variation selectors, so one of those alone does not count.
HIDDEN = re.compile("[\u00ad\u034f\u061c\u115f\u1160\u180e\u200b\u200c\u200e\u200f\u202a-\u202e\u2060-\u206f"
                    "\u3164\ufeff\uffa0\U000e0000-\U000e0fff]|(?<=[A-Za-z])\u200d|[\ufe00-\ufe0f]{2,}")
RAW_RULES: dict[str, Rule] = {
    "invisible_chars": Rule("obfuscation", "serious", "Contains invisible characters", HIDDEN),
    "mixed_alphabets": Rule("obfuscation", "serious", "Mixes look-alike letters from other alphabets", MIXED),
    "split_commands": Rule("obfuscation", "attention", "Splits words with empty quotes", QUOTE_SPLIT),
}
ALL_RULES = RULES | RAW_RULES


@dataclass(frozen=True)
class Finding:
    rule: str
    capability: str
    severity: str
    description: str
    line: int
    excerpt: str
    count: int      # total matches in the file, not only this one


def printable(text: str, limit: int = 160) -> str:
    """Safe single-line excerpt: invisible and control characters become visible escapes."""
    text = INVISIBLE.sub(lambda m: f"\\u{ord(m.group()):04x}", text.strip())
    text = "".join(c if c.isprintable() else f"\\x{ord(c):02x}" for c in text)
    return text[:limit] + ("..." if len(text) > limit else "")


def scan(text: str, per_rule: int = 3) -> list[Finding]:
    """Findings in line order. `text` should come from intake, which caps its length."""
    raw_lines = text.split("\n")
    findings = []
    for source, rules in ((text, RAW_RULES), (canonicalise(text), RULES)):
        for name, rule in rules.items():
            starts = [m.start() for m in rule.pattern.finditer(source)]
            seen, position, line = set(), 0, 1
            for start in starts:
                line += source.count("\n", position, start)
                position = start
                if line in seen:
                    continue
                seen.add(line)
                shown = printable(raw_lines[line - 1]) if line <= len(raw_lines) else ""
                findings.append(Finding(name, rule.capability, rule.severity, rule.description, line,
                                        shown, len(starts)))
                if len(seen) == per_rule:
                    break
    return sorted(findings, key=lambda f: (f.line, f.rule))
