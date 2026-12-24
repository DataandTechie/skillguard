"""Turn untrusted bytes or text into something safe to analyse, and record what could not be read.

Every problem found here is reported as an issue. An issue always forces human review, so a file that
was cut off, damaged or not really text can never look routine.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

MAX_BYTES = 1_000_000       # more than this is never read
MAX_CHARS = 200_000         # rules and the detector look at no more than this
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
# Zero-width, direction-control, tag, filler and soft-hyphen characters. All are invisible.
INVISIBLE = re.compile("[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e\u200b-\u200f\u202a-\u202e"
                       "\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\U000e0000-\U000e0fff]")
SPACES = re.compile(r"[^\S\n]+")
QUOTE_SPLIT = re.compile(r"(?<=\w)(?:''|\"\")(?=\w)")   # c''url runs as curl
LOOKALIKES = str.maketrans(
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0458\u0455\u04bb\u0501\u051b\u051d"
    "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425\u0406"
    "\u03bf\u03b1\u03bd\u03c1\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a7",
    "aeopcyxijshdqw" "ABEKMHOPCTXI" "oavpABEZHIKMNOPTX")
# The leading \\b matters: without it a long run of letters is rescanned from every position.
MIXED = re.compile(r"\b(?=\w*[A-Za-z])(?=\w*[\u0370-\u052f])\w+")
ISSUES = {
    "empty": "The file is empty.",
    "binary": "The file does not look like text.",
    "malformed_encoding": "The file is not plain UTF-8 text, so some of it may be misread.",
    "oversized": "The file is too large, so part of it was never read.",
    "unreadable": "The file could not be read.",
    "damaged": "Some characters were lost before this file reached the tool.",
    "folder_linked": "This is a link to another folder, which was not followed. Nothing in it was checked.",
    "folder_unreadable": "This folder could not be opened. Nothing in it was checked.",
    "control_characters": "The file contains hidden control characters.",
    "unfamiliar": "The detector knows almost none of the words, so its score means little.",
}


@dataclass
class Intake:
    text: str
    issues: list[str] = field(default_factory=list)

    @property
    def readable(self) -> bool:
        return not {"empty", "binary", "unreadable", "folder_linked", "folder_unreadable"} & set(self.issues)


def read_bytes(raw: bytes) -> Intake:
    issues = []
    if len(raw) > MAX_BYTES:
        raw = raw[:MAX_BYTES]
        issues.append("oversized")
    if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        text = raw.decode("utf-32", errors="replace")
        issues.append("malformed_encoding")
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="replace")
        issues.append("malformed_encoding")
    else:
        text = raw.decode("utf-8-sig", errors="ignore" if issues else "replace")
        if not issues:
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError:
                issues.append("malformed_encoding")
    out = read_text(text)
    if "malformed_encoding" in issues:   # the damage was found here, so name it once
        out.issues = [i for i in out.issues if i != "damaged"]
    out.issues = list(dict.fromkeys(issues + out.issues))
    return out


def read_text(text: str) -> Intake:
    issues = []
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        issues.append("oversized")
    # Lone surrogates cannot be encoded again and would crash later steps.
    if any("\ud800" <= c <= "\udfff" for c in text):
        text = text.encode("utf-8", "replace").decode("utf-8")
        issues.append("malformed_encoding")
    controls = len(CONTROL.findall(text))
    odd = controls + text.count("\ufffd")
    if not INVISIBLE.sub("", text).strip():
        issues.append("empty")
    elif "\x00" in text or odd > max(8, 0.05 * len(text)):
        issues.append("binary")
    elif controls:
        issues.append("control_characters")
    if "\ufffd" in text and "binary" not in issues:
        issues.append("damaged")
    # One character can expand to 18, so a file within the size limit can still be too long to analyse.
    if "oversized" not in issues and len(text) > MAX_CHARS // 9 and len(_canonical(text)) > 2 * MAX_CHARS:
        issues.append("oversized")
    return Intake(text, issues)


@lru_cache(maxsize=4)
def _canonical(text: str) -> str:
    """Undo invisible characters, look-alike letters and odd spacing. Line breaks are kept.

    Letters are folded only inside words that mix alphabets, so real Greek or Cyrillic is untouched.
    """
    text = INVISIBLE.sub("", text).replace("\u2028", " ").replace("\u2029", " ")
    # Line by line, so a compatibility character can never change the line numbering, and in short pieces,
    # because normalising one very long run of accents takes quadratic time.
    lines = ["".join(unicodedata.normalize("NFKC", s[i : i + 500]) for i in range(0, len(s), 500))
             .replace("\n", " ") for s in text.split("\n")]
    lines = [INVISIBLE.sub("", s) for s in lines]  # NFKC can produce new invisible fillers
    text = MIXED.sub(lambda m: m.group().translate(LOOKALIKES), "\n".join(lines))
    return SPACES.sub(" ", QUOTE_SPLIT.sub("", text))


def canonicalise(text: str) -> str:
    """The version of the text that is analysed. read_text() reports when this cuts anything off."""
    return _canonical(text)[: 2 * MAX_CHARS]
