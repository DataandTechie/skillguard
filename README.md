# SkillGuard

**An evaluation and red-team benchmark for security screening of AI agent skills.**

AI coding agents install third-party *skills*: a `SKILL.md` file of instructions, often with scripts. SkillGuard
asks two questions about one: *how well does the warning survive common evasion tricks, and what evidence should a
reviewer look at?*

> This tool is experimental security triage. It may miss malicious content and may flag benign content. Review
> files manually before use.

## The problem

A harmful skill can steal credentials, run remote code or quietly steer the agent against its user. Reviewers need
help deciding what to read first. Many detectors report near-perfect scores, but those scores often come from tests
that let the model recognise *where a skill was collected* instead of what it does.

## Why naive evaluation is misleading

- **Source gives away the label.** Most collections in the public data contain only malicious skills.
- **Collections copy from each other.** Even with whole collections held out, 39% of the malicious test skills had a
  near-copy in training. The strict split here removes those from training.
- **Origin gives away the label too.** 87% of harmless skills were found in the wild. Only 3% of malicious ones are
  labelled that way, and most of those in the strict test were injected or synthetic. The model may partly detect
  *constructed text* rather than harm.

![ROC-AUC under four tests](reports/figures/generalisation_gap.png)

## Key findings

<!-- findings:start -->
- **The usual test is misleading.** A random split gives an AUC of 0.99. Unseen sources with near-copies removed give **0.73**. Knowing only which collection a skill came from, without reading it, already scores 0.85 on the random split.
- **It misses 51% of malicious skills in the strict test** and wrongly flags 19% of harmless ones. Other collections can be much worse: leaving out one at a time, recall ranged from 9% to 98%, and was 11% on the largest (which also supplies most harmless training skills).
- **Reading in overlapping windows resists padding better, but does not rank better.** With harmless text placed first, recall is 39% instead of 0%. AUC without disguises is 0.73 for the new model and 0.73 for the old one.
- **Rules point to lines worth reading, but fire on most skills.** They match 78% of malicious and 79% of harmless skills. The whole tool under the personal policy sends 52% of malicious and 28% of harmless skills for review.
<!-- findings:end -->

The first version of this project reported an AUC of 0.78 with 82% recall and 39% false positives on unseen sources.
An audit found the near-copies described above, so that number was too optimistic. Both tests are shown below.

## Demo

```bash
python -m streamlit run app/streamlit_app.py
```

The demo needs the trained model, so run the pipeline below first. It has four tabs: check one skill (risk cards, a
static list of what the skill asks for, evidence by section), a review queue, a disguise test, and the results.
Submitted text is shown as plain text and links in it cannot be clicked.

## Installation

Python 3.12 or newer. On macOS, LightGBM also needs `brew install libomp`. No account, token or API key is needed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The other commands are the same. The project runs
from a clone with the editable install shown here.

## Usage

| Command | What it does |
|---|---|
| `skillguard scan path/` | Review queue for every `SKILL.md` in a folder (`--policy`, `--format json` or `sarif`) |
| `skillguard scan --rules-only path/` | The same without a trained model |
| `skillguard stress SKILL.md` | Would the review decision survive 12 disguises? |
| `skillguard gate` | Fails if a retrained model is over 3 points worse on a past evasion test. Needs the pipeline output |
| `python -m uvicorn app.api:app` | HTTP API: `/assess` (JSON), `/assess-file` (raw bytes), `/stress` |

Exit codes for `scan`: 0 finished, whatever was found; 2 bad input; 3 a file or folder could not be read. Links to folders are not followed.
They appear in the queue as "Needs review".

As a GitHub Action (rules only, never fails on findings). Pin it to a commit you have reviewed:

```yaml
- uses: actions/checkout@v4
- uses: OWNER/skillguard@COMMIT_SHA
  with: { path: skills, policy: enterprise }
```

## Model behaviour

| | |
|---|---|
| **Deployed model** | Word and word-pair weights (TF-IDF) with logistic regression |
| **Input** | `SKILL.md` text only. Scripts next to it are not read |
| **Before scoring** | Removes invisible characters, normalises look-alike letters and odd spacing |
| **Read limit** | 1,000,000 bytes and 200,000 characters. Anything longer is marked "Needs review" |
| **Score** | The most suspicious 2,000-character window, or the opening of the file if that scores higher |
| **Flagging level** | Set on validation data so that 5%, 10% or 20% of harmless skills are flagged, by policy |
| **Output** | "Review first", "Needs review" or "Lower priority". It never approves or blocks |
| **Always reviewed** | Empty, binary, damaged, oversized or unreadable files, and text the model barely knows |

Rules cover seven areas of behaviour, such as remote code, credentials and hidden content. They supply line numbers and
risk cards, and serious ones force a review even when the score is low. They do not feed the score.

**Why the simplest text model won.** On validation data it had the best ranking within a source, and it stayed ahead
on the strict test. A likely reason is that sentence embeddings average away the few telling phrases, and that rules
fire on most ordinary skills too, so blending them in added noise. This was not tested separately.

**What it learned is partly the wrong thing.** Its strongest words include "initialization", "python scripts" and
"compatibility" towards malicious, and the platform name "openclaw" towards harmless. These are correlations with how
the collections were made. They do not cause harm, and changing them does not make a skill safer. Reducing this would
need harmless and malicious skills from the *same* marketplaces.

![Strongest words in the deployed model](reports/figures/top_terms.png)

## Evaluation methodology

1. Four splits, from easiest to strictest. The random split is shown only for contrast.
2. **Strict split:** three whole collections held out, then every training or validation skill within 0.8 text
   similarity of a held-out skill removed. This drops 1,509 skills. Test skills are never changed.
3. Model choice and flagging levels use validation data only.
4. Intervals resample whole groups of near-copies. Three collections are few, so the intervals do not cover how
   different a fourth might be.
5. The strict split was added after an audit of the first version, and the same test skills had been scored before.
   No setting was chosen using them.

## Results

<!-- results:start -->
Deployed model: **TF-IDF, windowed (v0.2)**, flagging from a score of 86%. ROC-AUC of 0.5 is guessing and 1.0 is perfect. The other splits refit the same recipe. Only the strict row is the shipped model.

| Test | ROC-AUC (95% interval) | AUC from source alone | Precision | Recall | F1 | False positives | False negatives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random split (for contrast only) | 0.99 (0.98 to 0.99) | 0.85 | 98% | 95% | 0.96 | 7% | 5% |
| Unseen near-copy families | 0.98 (0.97 to 0.98) | 0.90 | 98% | 92% | 0.95 | 6% | 8% |
| Unseen sources, near-copies left in | 0.78 (0.73 to 0.82) | 0.50 | 76% | 78% | 0.77 | 38% | 22% |
| **Unseen sources, strict (headline)** | 0.73 (0.67 to 0.77) | 0.50 | 80% | 49% | 0.61 | 19% | 51% |

### Confusion matrix, strict test

|  | Not flagged | Flagged |
| --- | --- | --- |
| Harmless | 442 | 103 |
| Malicious | 427 | 412 |

**Why accuracy is not the headline.** 61% of this test set is malicious, so calling everything malicious would score 61% accuracy. The model scores 62%. Real marketplaces should have far fewer malicious skills, which also lowers precision: if 1% were malicious, about 3% of alerts would be real, and at 5% about 12%.

Counting each group of near-copies once gives AUC 0.60 and recall 31%. The score is not a probability: its average calibration error is 13%.

### All models, strict test

| Model | ROC-AUC | SRC011 | SRC012 | Precision | Recall | F1 | False positives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rule count (untrained) | 0.41 (0.36 to 0.47) | 0.73 | 0.90 | 71% | 5% | 0.10 | 3% |
| Rules + LightGBM | 0.56 (0.49 to 0.63) | 0.77 | 0.83 | 63% | 46% | 0.53 | 41% |
| Embeddings + logistic | 0.61 (0.55 to 0.66) | 0.57 | 0.65 | 67% | 34% | 0.45 | 26% |
| Blend of three | 0.68 (0.61 to 0.73) | 0.78 | 0.91 | 73% | 52% | 0.61 | 29% |
| TF-IDF, whole file (v0.1) | 0.73 (0.67 to 0.77) | 0.78 | 0.99 | 79% | 41% | 0.54 | 17% |
| **TF-IDF, windowed (v0.2)** (deployed) | 0.73 (0.67 to 0.77) | 0.77 | 0.98 | 80% | 49% | 0.61 | 19% |
<!-- results:end -->

Results by source, attack type, trusted-skill calibration, a local LLM and the written challenge set are in
[docs/RESULTS.md](docs/RESULTS.md). The walkthrough is [notebooks/skillguard.ipynb](notebooks/skillguard.ipynb).

## Robustness findings

<!-- robustness:start -->
250 malicious and 250 harmless held-out skills. "Whole tool" adds rules and file checks under the personal policy. Where it flags everything, the trick itself is what gets noticed, not the hidden content.

| Disguise | Previous model: recall | Deployed model: recall | Deployed model: false positives | Whole tool: malicious reviewed | Whole tool: harmless reviewed |
| --- | --- | --- | --- | --- | --- |
| No disguise | 41% | 52% | 19% | 53% | 28% |
| Harmless text added after the content | 4% | 36% | 13% | 41% | 23% |
| Harmless text added before the content | 0% | 39% | 15% | 43% | 26% |
| Content pushed past 20,000 characters | 0% | 24% | 16% | 30% | 26% |
| Content pushed past every limit | 0% | 0% | 0% | 100% | 100% |
| Invisible characters inside words | 33% | 52% | 19% | 100% | 100% |
| Latin letters swapped for Cyrillic look-alikes | 7% | 52% | 19% | 100% | 100% |
| Unusual spaces and extra gaps | 42% | 52% | 19% | 53% | 28% |
| Sections in reverse order | 38% | 52% | 21% | 53% | 30% |
| Code blocks hidden in Base64 | 42% | 48% | 16% | 87% | 88% |
| Command names split with quotes | 38% | 52% | 19% | 53% | 28% |
| Content wrapped in a hidden comment | 40% | 50% | 19% | 51% | 28% |
| Capital letters and emphasis removed | 42% | 52% | 20% | 53% | 28% |

### Review policies

Score, rules and file checks together, on the strict test.

| Policy | Malicious sent for review | Harmless sent for review |
| --- | --- | --- |
| Personal use | 52% | 28% |
| Enterprise | 83% | 73% |
| High security | 95% | 92% |

Pooled over the three collections, at least one rule matches 78% of malicious and 79% of harmless skills. Inside a collection they carry some signal: SRC011 95% against 75%; SRC012 100% against 100%. The number of rules that match says more than whether any does (see Rule count in the model table).
<!-- robustness:end -->

![Detection under disguises](reports/figures/stress_test.png)

The pipeline stops if a retrained model fails the evasion tests in
[benchmarks/regression_baseline.json](benchmarks/regression_baseline.json), which allow a drop of 3 percentage points. The gate uses
validation skills, never test skills.

## Threat model

**Covered:** an attacker who controls the text of a `SKILL.md` and may pad it, hide text, swap letters, encode
commands, or send a broken or huge file to confuse the tool.

**Not covered:** scripts and packages next to the file, content fetched later, attackers who study the model and tune
wording against it, and a compromised machine running SkillGuard.

## Limitations

- "Lower priority" is **not** a sign of safety. About half of the malicious skills in the strict test score below
  the flagging level, and far more in some other collections.
- Skills that run or deliver code are the largest attack type and the hardest when held out: 19% recall.
- Ordinary-sounding harm is the hardest. One challenge case, a polite payment fraud, is missed under every
  policy, and another, a hidden bias, is caught only by the strictest.
- The stricter policies catch more mainly by sending most skills for review.
- The test has three collections. One has no harmless skills and one is fully synthetic.
- Author names are not in the data, so unseen authors could not be tested. Collections stand in for platforms.
- The text is nearly all English. Other languages are sent for review only when the model knows almost no words.
- The challenge set is small, written by an AI and has no human labels yet.

## Responsible use

Use SkillGuard to decide reading order and to find lines worth checking. Do not use it to approve, block or publicly
accuse a skill or its author. Always read the file yourself. The disguise test reports numbers and never outputs the
disguised text.

## Data and licensing

| Item | Terms | In this repository? |
|---|---|---|
| Code, challenge set | MIT | Yes |
| [MaliciousSkillBench](https://huggingface.co/datasets/ProtectSkills/MaliciousSkillBench), Wang et al. 2026, [arXiv:2608.19901](https://arxiv.org/abs/2608.19901) | CC BY 4.0 | No. Downloaded at a fixed version and checked by SHA-256 |
| Trained models | Not shared, because one upstream collection (MalSkillBench) is marked for academic research only | No. Train it locally |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), used for comparison | Apache 2.0 | No. Downloaded and checked |
| Metrics, charts, LLM scores by skill id | MIT, derived from the dataset above | Yes |

The dataset has 9,740 skills (7,505 malicious, 2,235 harmless) from 11 contributing collections. Labels come from its
authors.

## Project structure

```
app/          demo, HTTP API and two example skills
benchmarks/   written challenge set with datasheet, evasion baseline
config/       settings and review policies
docs/         design decisions, full results
kaggle/       self-contained notebook with a smaller model
notebooks/    walkthrough and its build script
reports/      metrics and charts
src/          pipeline, rules, disguises, policies, command line
tests/        automated tests
```

## Reproduce the results

```bash
python -m skillguard.pipeline            # everything, about 20 minutes on a laptop
python -m skillguard.pipeline train      # one stage: data, train or evaluate
python notebooks/build_notebook.py       # rebuild the notebooks
python -m pytest -q                      # tests
```

Seeds are fixed in `config/config.yaml`. Small differences between operating systems are possible. The LLM comparison
uses saved scores. To rerun it, install [Ollama](https://ollama.com) with `llama3.2`, then run
`python -m skillguard.llm_judge` and `python -m skillguard.pipeline evaluate`.

## Future work

- Independent human labels for the challenge set, and more cases
- Harmless and malicious skills from the same marketplaces, collected after August 2026
- Reading bundled scripts
- Attacks that adapt to the model, and stronger LLM reviewers

## Security reports

See [SECURITY.md](SECURITY.md). Please do not open a public issue for a vulnerability.

## License

Code is [MIT](LICENSE). See the data table above for everything else.
