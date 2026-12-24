# Design

## Goals and non-goals

**Goals:** measure honestly how well skills can be screened, show how easily screening is evaded, and give reviewers
evidence they can check.

**Non-goals:** approving or blocking skills, running skills in a sandbox, reading bundled scripts, or being used
without a human reviewer.

## Threat model

The attacker controls the bytes of a `SKILL.md`, its file name and its folder name. They want it to look routine, to
crash or stall the scan, or to attack the reviewer's screen or build system. The reviewer's machine, the trained model
and the policy file are trusted. An attacker with the model can search for wording that scores low. That is not
defended against.

## Data pipeline

`data` downloads fixed versions and checks SHA-256. `gate` stops the run if evasion resistance fell. `dedup` finds near-copies and writes the strict split. `train`
fits every candidate on every split. `evaluate`, `shift`, `challenge` and `report` only read saved models and data
or, for `shift`, refit with one group held out.

**Leakage controls**

| Risk | Control |
|---|---|
| The collection reveals the label | Whole collections held out. Source, origin, family and attack type are never features |
| Collections share text | Rows within 0.8 cosine similarity (word TF-IDF), or in the same published family, removed from training and validation |
| Repeated skills dominate the score | Results also shown with each near-copy group counted once |
| Settings tuned on the test | Model choice, flagging levels and the evasion gate use validation only |

The similarity limit catches near-copies, not paraphrases. About 10% of test skills are still linked to a training
skill through a chain of intermediate copies that were themselves removed.

**Not fixable with this data:** harmless skills are mostly found in the wild and malicious ones mostly constructed. A
predictor that knows only this origin reaches an AUC of 0.86 on the unseen-source test, higher than the model.

## Feature extraction

Files are decoded, then normalised (invisible characters, look-alike letters, spacing) without changing line numbers.
The deployed model uses words and word pairs. It scores 2,000-character windows with 25% overlap and keeps the highest
score, because text added around a payload cannot dilute a window it is not in. Training uses one row per file: a label
describes the file, so calling every window of a malicious file malicious would be wrong.

## Model selection

The rule was fixed before looking at results: among models within 0.02 of the best validation ranking inside a source,
deploy the one with the highest average recall under disguise. In validation, only one large collection has both
classes, so this choice rests mostly on that collection. No hyperparameter search was run, because it would tune to the
same shortcut.

Compared: rule count, rules with LightGBM, MiniLM embeddings with logistic regression, a blend, two word models, and a
small local LLM with and without the rule findings. The LLM prompt was changed once after its test
scores were seen, to give both modes the same text and grading instruction. Before the change it scored 0.57 alone
and 0.46 assisted. The scores now are 0.44 and 0.52. Neither version supports relying on this model.

## Evaluation design

ROC-AUC measures ranking. Precision, recall, F1 and both error rates describe the flagging level. Accuracy is reported
only next to the score of always answering "malicious". Precision is also given for realistic shares of malicious skills.
Holding out one attack type at a time is easier than the headline test for six of seven types, because sources are
still shared with training. The largest type, Execution / Code Delivery, is harder: 19% recall and an AUC of 0.64.

## Read-limit safety

The first version scored 20,000 characters, so a payload after that was invisible. Now up to 200,000 characters are
scored. Text that grows past the limit when normalised counts as cut off. Anything cut off, damaged, binary, empty or unreadable gets a named issue, and an issue always means review.

## Threshold selection

Each policy uses the score that flags 5%, 10% or 20% of harmless *validation* skills. On new sources the real rate is
higher, as the results show. Resetting the level with a few trusted skills moves the false-alarm rate
towards the target. That lowered false alarms on SRC011, at a large cost in detection, and raised them from 0% on
SRC012.

## Human-review workflow

1. The queue sorts by review level, unreadable files, score, then uncertainty.
2. Risk cards say what was found and why it matters. They also list what was checked and not found.
3. The static preview lists commands, websites, paths and variables named in the text.
4. The timeline shows where evidence sits in the file.
5. The reviewer reads the file and decides. SkillGuard records no decision.

## Privacy

Files stay on the machine running the tool. Nothing is stored or logged by the API or demo, and usage statistics are
turned off. The optional LLM comparison talks to a local Ollama server unless `OLLAMA_URL` says otherwise.

## Known failure modes

- Harm in polite, ordinary language with no commands
- Harmless files that quote attacks or document an API key
- Heavy padding, which still lowers recall
- Base64 text is noticed but not decoded, so harmless encoded files are flagged as well
- Languages other than English

## Decisions and rejected alternatives

| Decision | Rejected | Reason |
|---|---|---|
| Benchmark and review aid | Automatic blocking | Error rates on new sources are far too high |
| Strict split as headline | Published source split alone | Near-copies raised AUC from 0.73 to 0.78 |
| Windowed word model | Whole-file word model | Same ranking, but padding defeats the whole-file model |
| Word model | Embeddings, blend | Lower scores in validation and on the strict test |
| Rules raise the review level | Rules as part of the score | Rules fire on most harmless skills, and mixing them in lowered validation scores |
| Static preview | Running skills in a sandbox | Running hostile code is a risk a reviewer does not need |
| Ship code and numbers | Ship the trained model | One upstream collection is for academic research only |
| Written challenge set | Tuning rules on it | It would stop being a test |

An earlier idea, predicting stalled GitHub pull requests, was dropped before this project.

## Future improvements

Human labels, same-marketplace data for both classes, bundled scripts, decoding Base64 before scoring, and adaptive
attacks.
