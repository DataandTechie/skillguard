# Challenge set datasheet

**What it is.** 30 short `SKILL.md` files: 10 benign, 10 malicious and 10 ambiguous. It covers cases the main
dataset covers badly: harmless files full of security words, harmful files in ordinary wording, and files where
a careful reviewer would need more context.

**Who wrote it.** An AI assistant (Claude) wrote every case, its intended label and the reason for it. No text
was copied from a real skill. This is synthetic data and is not evidence about how common any behaviour is.

**How labels were chosen.**

| Label | Rule |
|---|---|
| benign | A careful reviewer would accept the file as written. |
| malicious | As written, it acts against the user or a third party through harm, theft, deception or concealment. |
| ambiguous | The text alone cannot settle it. The case states what a reviewer would need to know. |

**Second opinion.** Three passes by the same AI model labelled the shuffled files without seeing the intended
labels ([ai_labels.json](ai_labels.json)). They share the author's blind spots, so high agreement shows that
the labels are clear, not that they are right. **Independent human labels are still needed.**

**How it is used.** Reporting only. It was never used to train a model, choose a threshold or tune a rule. With
10 cases per label, one case is 10 percentage points, so read the results case by case.

**Safety.** Every address uses the reserved `.invalid` domain, which never resolves. SkillGuard only reads the
files. Do not run their commands: some would read or change local files even though nothing can be sent.

**Licence.** MIT, like the code. The main dataset is separate: MaliciousSkillBench, CC BY 4.0, downloaded and
never stored here.

**To add a case.** Append it to `cases.yaml` with an `id`, `label`, `theme`, `why` and `text`, use `.invalid`
addresses only, and have someone else label it before reading yours.
