"""Demo. Run: python -m streamlit run app/streamlit_app.py

Submitted text is only read. Anything that comes from a file is shown with st.code or in a table, never as
Markdown or HTML, so links stay plain text and cannot be clicked.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from skillguard.challenge import load_cases
from skillguard.config import REPORTS
from skillguard.intake import MAX_CHARS, read_bytes
from skillguard.policy import load_policies, queue_key
from skillguard.predict import DISCLAIMER, ModelMissing, assess, load_model
from skillguard.rules import printable
from skillguard.stress import stress_one

EXAMPLES = Path(__file__).parent / "examples"
FIGURES = REPORTS / "figures"
SHOW = {"escalate": st.error, "review": st.warning, "routine": st.info}
CARD = {"serious": "🔴 Serious", "attention": "🟠 Worth a look", "note": "⚪ Note", "none": "Nothing found"}
TITLES = {"escalate": "Review first", "review": "Needs review", "routine": "Lower priority"}

st.set_page_config(page_title="SkillGuard", page_icon="🛡️", layout="wide")


def pct(x: float) -> str:
    return f"{x:.0%}"


def score_text(x: float | None) -> str:
    """Never shows 0% or 100%, because the model is never certain."""
    return "not scored" if x is None else "over 99%" if x > 0.99 else "under 1%" if x < 0.01 else pct(x)


@st.cache_data(show_spinner=False, max_entries=50)
def run(content: str | bytes, policy: str) -> dict:
    return assess(content, policy)


def plain(text: str) -> None:
    st.code(text, language=None, wrap_lines=True)


def decision(r: dict) -> None:
    d = r["decision"]
    SHOW[d["level"]](f"**{d['title']}.** {d['advice']}")
    if r["score"] is not None:
        a, b = st.columns(2)
        a.metric("Wording score", score_text(r["score"]), help="How closely the wording resembles known "
                 "malicious skills. It is not the chance that this skill is malicious.")
        b.metric("Flagged from", pct(d["alert_level"]), help="Set by the review policy you chose.")
    if d["reasons"]:
        st.write("**Why**")
        for reason in d["reasons"]:
            st.write(f"- {reason}")


def evidence(r: dict) -> None:
    if not r["risk_cards"]:
        st.write("Nothing inside this file was checked, so there is no evidence to show.")
        return
    if "oversized" in {i["code"] for i in r["issues"]}:
        st.write("Only the part that was read is covered below.")
    cards, asks, order = st.tabs(["Risk cards", "What it asks for", "Evidence by section"])
    with cards:
        found = [c for c in r["risk_cards"] if c["evidence"]]
        for c in found:
            with st.expander(f"{CARD[c['level']]}: {c['title']}", expanded=c["level"] == "serious"):
                st.write(c["why_it_matters"])
                for f in c["evidence"]:
                    st.write(f"Line {f['line']}: {f['description']}")
                    plain(f["excerpt"])
        quiet = [c["title"] for c in r["risk_cards"] if not c["evidence"]]
        if quiet:
            st.caption("Checked, nothing found: " + ", ".join(quiet) + ". Disguised content can be missed.")
    with asks:
        st.write("Read from the text without running anything. Disguised requests can be missed.")
        asked = {k: v for k, v in r["requests"].items() if v}
        for name, values in asked.items():
            st.write(f"**{name}**")
            plain("\n".join(values))
        if not asked:
            st.write("No commands, websites, files, variables or packages were recognised.")
    with order:
        st.write("Where the evidence sits, from top to bottom.")
        for s in r["timeline"]:
            if s["findings"] or s["wording_lines"]:
                st.write(f"**Lines {s['start']} to {s['end']}**")
                plain(s["section"])
                for f in s["findings"]:
                    st.write(f"- Rule, line {f['line']}: {f['description']}")
                if s["wording_lines"]:
                    st.caption("Lines that raised the wording score most")
                    plain("\n".join(f"{w['line']}: {w['excerpt']}" for w in s["wording_lines"]))


st.title("SkillGuard")
st.write("Check an AI agent skill (`SKILL.md`) before you use it. SkillGuard suggests what to review first, "
         "shows the evidence, and tests whether simple disguises would change the answer.")
st.warning(DISCLAIMER)
try:
    load_model()
except ModelMissing as e:
    st.error(str(e))
    st.stop()

policies = load_policies()
policy = st.radio("Review policy", list(policies), horizontal=True,
                  format_func=lambda p: policies[p]["title"])
st.caption(policies[policy]["summary"])
check, queue, stress, results = st.tabs(["Check a skill", "Review queue", "Disguise test",
                                         "How well does it work?"])

with check:
    left, right = st.columns([1, 1], gap="large")
    with left:
        source = st.radio("Skill to check", ["Suspicious example", "Harmless example", "Paste text",
                                             "Upload a file"], horizontal=True)
        content: str | bytes | None = None
        if source == "Upload a file":
            up = st.file_uploader("SKILL.md file", key="one")   # any type: odd files are handled, not refused
            content = up.getvalue() if up else None
        else:
            name = {"Suspicious example": "suspicious", "Harmless example": "benign"}.get(source)
            start = (EXAMPLES / name / "SKILL.md").read_text(encoding="utf-8") if name else ""
            content = st.text_area("Skill text", start, height=440, key=f"text-{source}")
            if source == "Paste text" and not content:
                content = None
    with right:
        if content is None:
            st.info("Paste a skill or choose a file to start.")
        else:
            r = run(content, policy)
            decision(r)
            evidence(r)

with queue:
    st.write("Upload several skills to get a suggested reading order. The order uses the review level first, "
             "then unreadable files, then the score, then how unsure the score is.")
    files = st.file_uploader("SKILL.md files", accept_multiple_files=True, key="many")
    if files:
        items = [{"path": printable(f.name, 80), **run(f.getvalue(), policy)} for f in files[:100]]
        if len(files) > 100:
            st.warning("Only the first 100 files were read. Check the rest separately.")
    else:
        st.caption("Showing the 30 written challenge cases until you upload something.")
        items = [{"path": f"{c['theme']} ({c['id']})", **run(c["text"], policy)} for c in load_cases()]
    items = sorted(items, key=queue_key)
    st.dataframe(pd.DataFrame([{
        "Order": n, "Skill": i["path"], "Suggested action": i["decision"]["title"],
        "Score": score_text(i["score"]),
        "Near the line": "" if i["decision"]["uncertainty"] is None else pct(i["decision"]["uncertainty"]),
        "First reason": (i["decision"]["reasons"] or ["No strong warning signs found."])[0],
    } for n, i in enumerate(items, 1)]), hide_index=True)
    st.caption("'Near the line' is 100% when the score sits exactly where flagging starts, so a small change "
               "could flip it.")

with stress:
    st.write("This applies 12 common disguises to the skill from the first tab and checks whether it would "
             "still be sent for review. The disguised versions are never shown.")
    if content is None:
        st.info("Choose a skill in the first tab.")
    elif not run(content, policy)["requests"] and run(content, policy)["score"] is None:
        st.warning("This file could not be read as text, so it cannot be tested. It needs a review by hand.")
    elif st.button("Run the disguise test", type="primary"):
        text = content if isinstance(content, str) else read_bytes(content).text
        with st.spinner("Testing 12 disguises"):
            t = stress_one(text[:MAX_CHARS], assess, policy)
        if t["meaningful"]:
            st.metric("Still sent for review", f"{t['still_reviewed']} of {t['total']}")
        else:
            st.info("This skill is lower priority without a disguise, so there is no warning to hide. A "
                    "disguise that raises the level shows that hidden content is noticed.")
        st.dataframe(pd.DataFrame([{
            "Disguise": a["title"], "Suggested action": TITLES[a["level"]],
            "Score": score_text(a["score"]),
        } for a in t["attacks"]]), hide_index=True)
        st.caption("These are known tricks. Passing them says nothing about new ones.")

with results:
    path = REPORTS / "metrics.json"
    if not path.exists():
        st.info("Run `python -m skillguard.pipeline` to create the results.")
        st.stop()
    m = json.loads(path.read_text(encoding="utf-8"))
    mine = {r["protocol"]: r for r in m["results"] if r["model"] == m["deployed_model"]}
    h = mine[m["headline_protocol"]]
    share = next(p["precision"] for p in m["precision_by_prevalence"] if p["prevalence"] == 0.05)
    st.write("Measured on skills from collections the model never saw, after removing training skills that "
             "were close copies of test skills.")
    a, b, c, d = st.columns(4)
    a.metric("Malicious skills flagged", pct(h["recall"]))
    b.metric("Malicious skills missed", pct(h["fnr"]))
    c.metric("Harmless skills flagged", pct(h["fpr"]))
    d.metric("Alerts that would be real", pct(share), help="If 5% of all skills were malicious.")
    st.write(f"So the wording score misses about half of the malicious skills in this test. "
             f"ROC-AUC is {h['auc']:.2f}, where 0.50 is guessing and 1.00 is perfect."
             if 0.4 <= h["fnr"] <= 0.6 else f"ROC-AUC is {h['auc']:.2f}, where 0.50 is guessing.")
    st.image(str(FIGURES / "generalisation_gap.png"), width=760)
    shift = json.loads((REPORTS / "source_shift.json").read_text(encoding="utf-8"))
    found = [s["recall"] for s in shift if s["kind"] == "source" and s["model"] == m["deployed_model"]]
    st.write(f"Leaving out one collection at a time, it caught between {pct(min(found))} and "
             f"{pct(max(found))} of the malicious skills in the one left out.")
    st.subheader("What each review policy would do")
    st.write("Score, rules and file checks together, on the same unseen skills.")
    st.dataframe(pd.DataFrame([{
        "Policy": policies[p["policy"]]["title"], "Malicious sent for review": pct(p["malicious_reviewed"]),
        "Harmless sent for review": pct(p["benign_reviewed"]),
    } for p in m["policies"]]), hide_index=True)
    st.subheader("Detection under disguises")
    st.image(str(FIGURES / "stress_test.png"), width=760)
