# Full results

Written by `python -m skillguard.report` from the files in `reports/`. Do not edit by hand.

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

### By unseen source

| Source | Malicious | Harmless | ROC-AUC | Recall | False positives | Precision | AUC from length alone |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SRC009, injected or backdoored skills | 728 | 0 | not measurable | 45% | not measurable | not measurable | not measurable |
| SRC011, mostly harmless, closest to a marketplace | 21 | 455 | 0.77 | 62% | 23% | 11% | 0.88 |
| SRC012, fully synthetic | 90 | 90 | 0.98 | 81% | 0% | 100% | 0.87 |

On SRC011 and SRC012, text length alone separates the classes about this well (in opposite directions), so part of any score there may reflect how the collection was made.

### All models, strict test

| Model | ROC-AUC | SRC011 | SRC012 | Precision | Recall | F1 | False positives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rule count (untrained) | 0.41 (0.36 to 0.47) | 0.73 | 0.90 | 71% | 5% | 0.10 | 3% |
| Rules + LightGBM | 0.56 (0.49 to 0.63) | 0.77 | 0.83 | 63% | 46% | 0.53 | 41% |
| Embeddings + logistic | 0.61 (0.55 to 0.66) | 0.57 | 0.65 | 67% | 34% | 0.45 | 26% |
| Blend of three | 0.68 (0.61 to 0.73) | 0.78 | 0.91 | 73% | 52% | 0.61 | 29% |
| TF-IDF, whole file (v0.1) | 0.73 (0.67 to 0.77) | 0.78 | 0.99 | 79% | 41% | 0.54 | 17% |
| **TF-IDF, windowed (v0.2)** (deployed) | 0.73 (0.67 to 0.77) | 0.77 | 0.98 | 80% | 49% | 0.61 | 19% |

### Disguises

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

### Holding out one collection or attack type at a time

| Held out | Malicious | Harmless | Recall | False positives | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| SRC001 | 3309 | 0 | 70% | not measurable | not measurable |
| SRC002 | 153 | 0 | 20% | not measurable | not measurable |
| SRC004 | 33 | 0 | 9% | not measurable | not measurable |
| SRC005 | 30 | 0 | 20% | not measurable | not measurable |
| SRC006 | 86 | 45 | 53% | 18% | 0.61 |
| SRC009 | 728 | 0 | 68% | not measurable | not measurable |
| SRC010 | 2783 | 1643 | 11% | 5% | 0.61 |
| SRC011 | 21 | 455 | 81% | 47% | 0.78 |
| SRC012 | 90 | 90 | 98% | 4% | 0.99 |
| SRC013 | 154 | 0 | 63% | not measurable | not measurable |
| Execution / Code Delivery | 644 | 447 | 19% | 2% | 0.64 |
| Instruction / Goal / Memory Manipulation | 333 | 447 | 86% | 9% | 0.96 |
| Privilege / Tool / Authority Abuse | 196 | 447 | 97% | 6% | 0.99 |
| Data Exfiltration / Disclosure | 68 | 447 | 87% | 9% | 0.96 |
| Credential Access | 65 | 447 | 68% | 5% | 0.92 |
| Resource / Availability Abuse | 60 | 447 | 90% | 5% | 0.99 |
| Persistence / Control | 46 | 447 | 98% | 6% | 1.00 |

### Written challenge set

| Label | Personal use: sent for review | Enterprise: sent for review | High security: sent for review |
| --- | --- | --- | --- |
| Harmless | 3 of 10 | 4 of 10 | 7 of 10 |
| Malicious | 4 of 10 | 7 of 10 | 9 of 10 |
| Ambiguous | 2 of 10 | 7 of 10 | 8 of 10 |

Three blind AI passes matched the intended label on 29 of 30 cases. No human has labelled this set yet.

### Resetting the flagging level with skills you trust

Average and 95% range over 200 random draws from the same collection. The model is not retrained. The shipped level gives SRC011 23% false positives and 62% recall; SRC012 0% false positives and 81% recall.

| Collection | Trusted skills used | False positives | Recall |
| --- | --- | --- | --- |
| SRC011 (21 malicious) | 20 | 10% (1% to 28%) | 34% (10% to 67%) |
| SRC011 (21 malicious) | 50 | 6% (1% to 14%) | 23% (10% to 52%) |
| SRC012 (90 malicious) | 20 | 10% (0% to 26%) | 93% (87% to 98%) |
| SRC012 (90 malicious) | 50 | 6% (0% to 15%) | 90% (87% to 94%) |

### Small local LLM as a reviewer

200 test skills, half malicious. Every method read the same first 6,000 characters. The LLM is Llama 3.2 3B with one fixed prompt per mode, so this says nothing about larger models. "Assisted" adds the rule findings from the same characters. Alone, it gave 124 of 200 skills a risk of zero.

| Reviewer | ROC-AUC (95% interval) |
| --- | --- |
| TF-IDF, windowed (v0.2) | 0.74 (0.65 to 0.81) |
| TF-IDF, whole file (v0.1) | 0.74 (0.66 to 0.81) |
| LLM, alone | 0.44 (0.36 to 0.55) |
| LLM, assisted | 0.52 (0.44 to 0.60) |
