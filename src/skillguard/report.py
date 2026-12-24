"""Fill the results section of README.md from reports/*.json, so no number is typed by hand."""
from __future__ import annotations

import json
import re

from .config import REPORTS, ROOT
from .models import BASELINE
from .policy import load_policies

NAMES = {"random": "Random split (for contrast only)", "m_structural_disjoint": "Unseen near-copy families",
         "source_disjoint": "Unseen sources, near-copies left in",
         "source_disjoint_strict": "**Unseen sources, strict (headline)**"}
SOURCES = {"SRC009": "injected or backdoored skills", "SRC011": "mostly harmless, closest to a marketplace",
           "SRC012": "fully synthetic"}


def pct(x: float | None) -> str:
    return "not measurable" if x is None else f"{x:.0%}"


def num(x: float | None) -> str:
    return "not measurable" if x is None else f"{x:.2f}"


def table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def interval(r: dict, key: str, f=num) -> str:
    low, high = r[f"{key}_ci"]
    return f"{f(r[key])} ({f(low)} to {f(high)})"


def render(m: dict, shift: list[dict], challenge: dict) -> dict[str, list[str]]:
    """Sections in order, each a list of paragraphs that starts with its heading."""
    best, head = m["deployed_model"], m["headline_protocol"]
    res = {(r["protocol"], r["model"]): r for r in m["results"]}
    h, policies = res[head, best], load_policies()
    prec = {p["prevalence"]: p["precision"] for p in m["precision_by_prevalence"]}
    out = [
        f"Deployed model: **{best}**, flagging from a score of {m['threshold']:.0%}. ROC-AUC of 0.5 is guessing "
        "and 1.0 is perfect. The other splits refit the same recipe. Only the strict row is the shipped model.",
        table(["Test", "ROC-AUC (95% interval)", "AUC from source alone", "Precision", "Recall", "F1",
               "False positives", "False negatives"],
              [[NAMES[p], interval(r, "auc"), num(r["source_only_auc"]), pct(r["precision"]), pct(r["recall"]),
                num(r["f1"]), pct(r["fpr"]), pct(r["fnr"])] for p in NAMES for r in [res[p, best]]]),
        "### Confusion matrix, strict test",
        table(["", "Not flagged", "Flagged"], [["Harmless", int(h["tn"]), int(h["fp"])],
                                               ["Malicious", int(h["fn"]), int(h["tp"])]]),
        f"**Why accuracy is not the headline.** {m['test_malicious_share']:.0%} of this test set is malicious, so "
        f"calling everything malicious would score {pct(m['always_malicious_accuracy'])} accuracy. The model "
        f"scores {pct(h['accuracy'])}. Real marketplaces should have far fewer malicious skills, which also "
        f"lowers precision: if 1% were malicious, about {pct(prec[0.01])} of alerts would be real, and at 5% "
        f"about {pct(prec[0.05])}.",
        f"Counting each group of near-copies once gives AUC {num(h['cluster_auc'])} and recall "
        f"{pct(h['cluster_recall'])}. The score is not a probability: its average calibration error is "
        f"{pct(h['ece'])}.",
        "### By unseen source",
        table(["Source", "Malicious", "Harmless", "ROC-AUC", "Recall", "False positives", "Precision",
               "AUC from length alone"],
              [[f"{s['source']}, {SOURCES.get(s['source'], '')}", s["malicious"], s["benign"], num(s["auc"]),
                pct(s["recall"]), pct(s["fpr"]), pct(s["precision"]), num(s["length_only_auc"])]
               for s in m["per_source"]]),
        "On SRC011 and SRC012, text length alone separates the classes about this well (in opposite directions), "
        "so part of any score there may reflect how the collection was made.",
        "### All models, strict test",
        table(["Model", "ROC-AUC", "SRC011", "SRC012", "Precision", "Recall", "F1", "False positives"],
              [[f"**{r['model']}** (deployed)" if r["model"] == best else r["model"], interval(r, "auc"),
                *[num(r["source_auc"][s]) for s in ("SRC011", "SRC012")], pct(r["precision"]), pct(r["recall"]),
                num(r["f1"]), pct(r["fpr"])] for r in m["results"] if r["protocol"] == head]),
        "### Disguises",
        f"{m['stress'][0]['n_malicious']} malicious and {m['stress'][0]['n_benign']} harmless held-out skills. "
        "\"Whole tool\" adds rules and file checks under the personal policy. Where it flags everything, the "
        "trick itself is what gets noticed, not the hidden content.",
    ]
    by = {(s["attack"], s["model"]): s for s in m["stress"]}
    out.append(table(
        ["Disguise", "Previous model: recall", "Deployed model: recall", "Deployed model: false positives",
         "Whole tool: malicious reviewed", "Whole tool: harmless reviewed"],
        [[s["title"], pct(by[k, BASELINE]["recall"]), pct(s["recall"]), pct(s["fpr"]), pct(s["tool_recall"]),
          pct(s["tool_fpr"])] for (k, model), s in by.items() if model == best]))
    out += [
        "### Review policies",
        "Score, rules and file checks together, on the strict test.",
        table(["Policy", "Malicious sent for review", "Harmless sent for review"],
              [[policies[p["policy"]]["title"], pct(p["malicious_reviewed"]), pct(p["benign_reviewed"])]
               for p in m["policies"]]),
        f"Pooled over the three collections, at least one rule matches "
        f"{pct(m['rule_rates']['malicious_with_finding'])} of malicious and "
        f"{pct(m['rule_rates']['benign_with_finding'])} of harmless skills. "
        "Inside a collection they carry some signal: " + "; ".join(
            f"{s['source']} {pct(s['malicious'])} against {pct(s['benign'])}" for s in m["rule_rates"]["by_source"])
        + ". The number of rules that match says more than whether any does (see Rule count in the model table).",
        "### Holding out one collection or attack type at a time",
        table(["Held out", "Malicious", "Harmless", "Recall", "False positives", "ROC-AUC"],
              [[s["held_out"], s["n_malicious"], s["n_benign"], pct(s["recall"]), pct(s["fpr"]), num(s["auc"])]
               for s in shift if s["model"] == best]),
        "### Written challenge set",
    ]
    rows = challenge["summary"]
    a = challenge["agreement"]
    labels = {"benign": "Harmless", "malicious": "Malicious", "ambiguous": "Ambiguous"}
    out += [
        table(["Label", *[f"{policies[p]['title']}: sent for review" for p in policies]],
              [[labels[k], *[f"{r['reviewed']} of {r['cases']}" for r in rows if r["label"] == k]]
               for k in labels]),
        f"Three blind AI passes matched the intended label on {a['majority_matches_intended']} of {a['cases']} "
        "cases. No human has labelled this set yet.",
        "### Resetting the flagging level with skills you trust",
        "Average and 95% range over 200 random draws from the same collection. The model is not retrained. The shipped "
        "level gives " + "; ".join(f"{s['source']} {pct(s['fpr'])} false positives and {pct(s['recall'])} recall"
                                  for s in m["per_source"] if s["auc"] is not None) + ".",
        table(["Collection", "Trusted skills used", "False positives", "Recall"],
              [[f"{r['source']} ({r['malicious']} malicious)", r["trusted_skills"],
                f"{pct(r['fpr'])} ({pct(r['fpr_range'][0])} to {pct(r['fpr_range'][1])})",
                f"{pct(r['recall'])} ({pct(r['recall_range'][0])} to {pct(r['recall_range'][1])})"]
               for r in m["local_calibration"]])]
    if c := m["llm_comparison"]:
        zero = {r["model"]: r["scored_zero"] for r in c["rows"]}
        out += [
            "### Small local LLM as a reviewer",
            f"{c['n']} test skills, half malicious. Every method read the same first {c['max_chars']:,} characters. "
            f"The LLM is Llama 3.2 3B with one fixed prompt per mode, so this says nothing about larger models. "
            f"\"Assisted\" adds the rule findings from the same characters. Alone, "
            f"it gave {zero.get('LLM, alone', 0)} of {c['n']} skills a risk of zero.",
            table(["Reviewer", "ROC-AUC (95% interval)"], [[r["model"], interval(r, "auc")] for r in c["rows"]])]
    sections: dict[str, list[str]] = {"Headline": []}
    for x in out:
        if x.startswith("### "):
            sections[x[4:]] = []
        list(sections.values())[-1].append(x)
    head_parts = sections["Headline"] + sections.pop("Confusion matrix, strict test")
    return sections | {"Headline": head_parts}


def key_findings(m: dict, shift: list[dict]) -> str:
    best, head = m["deployed_model"], m["headline_protocol"]
    res = {(r["protocol"], r["model"]): r for r in m["results"]}
    h, old = res[head, best], res[head, BASELINE]
    stress = {(s["attack"], s["model"]): s["recall"] for s in m["stress"]}
    out = {s["held_out"]: s["recall"] for s in shift if s["kind"] == "source" and s["model"] == best}
    policy = {p["policy"]: p for p in m["policies"]}["personal"]
    return "\n".join([
        f"- **The usual test is misleading.** A random split gives an AUC of {num(res['random', best]['auc'])}. "
        f"Unseen sources with near-copies removed give **{num(h['auc'])}**. Knowing only which collection a skill "
        f"came from, without reading it, already scores {num(res['random', best]['source_only_auc'])} on the "
        "random split.",
        f"- **It misses {pct(h['fnr'])} of malicious skills in the strict test** and wrongly flags {pct(h['fpr'])} of "
        f"harmless ones. Other collections can be much worse: leaving out one at a time, recall ranged from "
        f"{pct(min(out.values()))} to {pct(max(out.values()))}, and was {pct(out['SRC010'])} on the largest "
        "(which also supplies most harmless training skills).",
        f"- **Reading in overlapping windows resists padding better, but does not rank better.** With harmless "
        f"text placed first, recall is {pct(stress['padding_before', best])} instead of "
        f"{pct(stress['padding_before', BASELINE])}. AUC without disguises is {num(h['auc'])} for the new model "
        f"and {num(old['auc'])} for the old one.",
        f"- **Rules point to lines worth reading, but fire on most skills.** They match {pct(m['rule_rates']['malicious_with_finding'])} of "
        f"malicious and {pct(m['rule_rates']['benign_with_finding'])} of harmless skills. The whole tool under the "
        f"personal policy sends {pct(policy['malicious_reviewed'])} of malicious and "
        f"{pct(policy['benign_reviewed'])} of harmless skills for review."])


def fill(text: str, name: str, content: str) -> str:
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if start not in text:
        raise ValueError(f"README.md has no {name} block")
    return re.sub(f"{start}.*?{end}", lambda _: f"{start}\n{content}\n{end}", text, flags=re.S)


def main() -> None:
    m, shift, challenge = (json.loads((REPORTS / f"{n}.json").read_text(encoding="utf-8"))
                           for n in ("metrics", "source_shift", "challenge"))
    parts = render(m, shift, challenge)
    path = ROOT / "README.md"
    text = fill(path.read_text(encoding="utf-8"), "findings", key_findings(m, shift))
    text = fill(text, "results", "\n\n".join(parts["Headline"] + parts["All models, strict test"]))
    text = fill(text, "robustness", "\n\n".join(parts["Disguises"][1:] + parts["Review policies"]))
    path.write_text(text, encoding="utf-8")
    body = "\n\n".join(x for section in parts.values() for x in section)
    (ROOT / "docs" / "RESULTS.md").write_text(
        "# Full results\n\nWritten by `python -m skillguard.report` from the files in `reports/`. Do not edit by "
        f"hand.\n\n{body}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
