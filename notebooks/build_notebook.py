"""Build and execute the presentation notebook, plus a Kaggle copy that needs no local package.

    python notebooks/build_notebook.py            # both
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def build(cells, path: Path, run: bool) -> None:
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if run:
        NotebookClient(nb, timeout=300, resources={"metadata": {"path": str(ROOT)}}).execute()
    for i, cell in enumerate(nb.cells):   # stable ids and no timings, so a rebuild gives a small diff
        cell["id"] = f"cell-{i}"
        cell.metadata.pop("execution", None)
    nbf.write(nb, path)
    print("wrote", path.relative_to(ROOT))


MAIN = [
    md("# How far can we trust a detector of malicious AI agent skills?\n\n"
       "AI coding agents install third-party *skills*: Markdown instructions, often with scripts. A bad skill can "
       "steal credentials or steer the agent. This notebook shows how much of a detector's score survives fair "
       "testing and simple disguises.\n\n"
       "Skill text is treated as data. Nothing here runs a skill or opens a link in one. The numbers come from "
       "`reports/`, written by `python -m skillguard.pipeline`, and describe the deployed model unless a table "
       "says otherwise."),
    code("import json\nimport pandas as pd\nfrom IPython.display import Image, display\n"
         "from skillguard.config import FIGURES, REPORTS\nfrom skillguard.data import load_skills\n\n"
         "def read(name):\n    return json.loads((REPORTS / f'{name}.json').read_text(encoding='utf-8'))\n\n"
         "def show(rows, columns, percent=()):\n    t = pd.DataFrame(rows)[list(columns)].rename(columns=columns)\n"
         "    f = {columns[c]: '{:.0%}' for c in percent}\n"
         "    return t.style.format({**{c: '{:.2f}' for c in t.select_dtypes('float')}, **f}, na_rep='not measurable').hide()\n\n"
         "df, m = load_skills(), read('metrics')\nbest, head = m['deployed_model'], m['headline_protocol']\n"
         "print(f'{len(df):,} skills, {df.y.mean():.0%} malicious. Deployed model: {best}')"),
    md("## 1. The label is tangled up with where a skill came from\n\nMost collections hold only malicious "
       "skills. `MULTI` marks skills found in several collections."),
    code("display(Image(FIGURES / 'source_label_mix.png', width=640))"),
    md("The label is also tangled up with *origin*. Most harmless skills were found in the wild. Most malicious ones "
       "with a known origin were built by researchers, so a model may partly detect constructed text."),
    code("pd.crosstab(df.provenance, df.y.map({0: 'harmless', 1: 'malicious'}))"),
    md("## 2. Four tests, from easiest to strictest\n\n- **Random split:** the usual test. For contrast only.\n"
       "- **Unseen near-copy families:** malicious near-copies stay on one side. Attack types are still shared, and "
       "harmless skills have no family label.\n- **Unseen sources:** whole collections held out, but collections "
       "borrow from each other.\n- **Unseen sources, strict:** near-copies of test skills are also removed from "
       "training. **This is the result to trust.**"),
    code("NAMES = {'random': 'Random split', 'm_structural_disjoint': 'Unseen near-copy families',\n"
         "         'source_disjoint': 'Unseen sources, near-copies left in',\n"
         "         'source_disjoint_strict': 'Unseen sources, strict'}\n"
         "mine = [{**r, 'protocol': NAMES[r['protocol']]} for r in m['results'] if r['model'] == best]\n"
         "display(Image(FIGURES / 'generalisation_gap.png', width=720))\n"
         "show(mine, {'protocol': 'Test', 'auc': 'ROC-AUC', 'precision': 'Precision', 'recall': 'Recall', 'f1': 'F1',\n"
         "            'fpr': 'False positives', 'fnr': 'False negatives', 'source_only_auc': 'AUC from source alone'},\n"
         "     ['precision', 'recall', 'fpr', 'fnr'])"),
    md("## 3. The strict test in detail\n\nAccuracy is left out on purpose. Most of this test set is malicious, so "
       "always answering \"malicious\" would look about as accurate as the model."),
    code("h = next(r for r in m['results'] if (r['protocol'], r['model']) == (head, best))\n"
         "print(f\"Model accuracy {h['accuracy']:.0%}, always answering 'malicious' {m['always_malicious_accuracy']:.0%}\")\n"
         "display(Image(FIGURES / 'confusion_matrix.png', width=380), Image(FIGURES / 'roc_unseen_sources.png', width=460))"),
    md("One of the three collections has no harmless skills, so only two can show how well the model *separates* the "
       "classes. The last column shows that text length alone does this well too, which is a warning about the data."),
    code("show(m['per_source'], {'source': 'Source', 'malicious': 'Malicious', 'benign': 'Harmless', 'auc': 'ROC-AUC',\n"
         "     'recall': 'Recall', 'fpr': 'False positives', 'precision': 'Precision',\n"
         "     'length_only_auc': 'AUC from length alone'}, ['recall', 'fpr', 'precision'])"),
    md("Real marketplaces should have few malicious skills. Then most alerts are false alarms:"),
    code("show(m['precision_by_prevalence'], {'prevalence': 'Share of skills that are malicious',\n"
         "     'precision': 'Share of alerts that are real'}, ['prevalence', 'precision'])"),
    md("## 4. Comparing models on the strict test\n\nThe two word models rank best and tie. Embeddings and the blend "
       "do worse. These models are for comparison. Only the windowed word model is deployed."),
    code("show([r for r in m['results'] if r['protocol'] == head], {'model': 'Model', 'auc': 'ROC-AUC', 'recall': 'Recall',\n"
         "     'fpr': 'False positives', 'f1': 'F1'}, ['recall', 'fpr'])"),
    md("## 5. What did it learn, and is the score a probability?\n\nThe strongest words are mostly ordinary phrases and "
       "a platform name. They are associations from how the data was collected, not causes of harm. The score is "
       "also not a probability on new sources."),
    code("display(Image(FIGURES / 'top_terms.png', width=560), Image(FIGURES / 'calibration.png', width=400))"),
    md("## 6. Common disguises\n\nReading in overlapping windows recovers much of what padding used to hide, but not "
       "all of it. This resistance is why the windowed model is deployed, although it ranks no better."),
    code("display(Image(FIGURES / 'stress_test.png', width=760))"),
    md("## 7. What a reviewer would experience\n\nStricter policies find more, mainly by sending almost everything for "
       "review."),
    code("show(m['policies'], {'policy': 'Policy', 'malicious_reviewed': 'Malicious sent for review',\n"
         "     'benign_reviewed': 'Harmless sent for review'}, ['malicious_reviewed', 'benign_reviewed'])"),
    code("display(Image(FIGURES / 'review_budget.png', width=520))"),
    md("The challenge set has 30 synthetic files written by an AI, without human labels. Ordinary-sounding harm is the "
       "hardest part."),
    code("show([r for r in read('challenge')['summary']], {'policy': 'Policy', 'label': 'Label', 'reviewed': 'Sent for review',\n"
         "     'cases': 'Cases'})"),
    md("## Conclusion\n\n1. Random splits say very little here. Hold out whole sources **and** remove near-copies.\n"
       "2. On that test the model is a weak ranking aid. It misses about half of the malicious skills, "
       "and leaving out other collections gives recall from 9% to 98%.\n"
       "3. The windowed model resists padding and look-alike letters better than the first version. It does not "
       "rank better.\n4. Rules help a reviewer find lines to read, but they fire on most harmless skills too.\n"
       "5. Use it to decide what to read first. A person must still read each skill before use."),
]

KAGGLE = [
    md("# Malicious AI agent skills: how a 0.94 score becomes 0.7\n\nA self-contained look at "
       "[MaliciousSkillBench](https://huggingface.co/datasets/ProtectSkills/MaliciousSkillBench) "
       "(Wang et al., 2026, CC BY 4.0). Turn **Internet on** in the notebook settings.\n\n"
       "This uses a smaller model than the full SkillGuard project, so its numbers are slightly different. Skill "
       "text is only read as text. Nothing is executed."),
    code("import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
         "from sklearn.feature_extraction.text import TfidfVectorizer\n"
         "from sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import roc_auc_score\n"
         "from sklearn.pipeline import make_pipeline\n\n"
         "BASE = ('https://huggingface.co/datasets/ProtectSkills/MaliciousSkillBench/resolve/'\n"
         "        'd4b42ce5766a6e0359c987cf59c1007cb3795a90/')\n"
         "p = pd.read_parquet(BASE + 'primary.parquet')\n"
         "df = pd.DataFrame({'id': p.benchmark_id, 'y': p.label.astype(int),\n"
         "    'text': p.skill_text.fillna(p.public_skill_text).str[:20000],\n"
         "    'source': p.source_ids.map(lambda s: s[0] if len(s) == 1 else 'MULTI')})\n"
         "df.groupby('source').y.agg(['size', 'mean']).sort_values('size', ascending=False)"),
    md("Most sources hold only one class, so the source almost gives the answer away. We compare a simple text model "
       "with a 'model' that reads nothing and only knows the source.\n\nSources also copy from each other. The last "
       "test drops every training skill that is a near-copy of a test skill."),
    code("x = TfidfVectorizer(sublinear_tf=True, min_df=2, dtype=np.float32).fit_transform(df.text)\n"
         "rows = []\nfor name in ['random', 'm_structural_disjoint', 'source_disjoint', 'strict']:\n"
         "    file = 'source_disjoint' if name == 'strict' else name\n"
         "    split = df.id.map(pd.read_parquet(BASE + f'splits/{file}.parquet').set_index('benchmark_id').split)\n"
         "    train, test = (split == 'train').to_numpy(copy=True), (split == 'test').to_numpy()\n"
         "    if name == 'strict':\n"
         "        near = np.asarray((x[train] @ x[test].T).max(axis=1).todense()).ravel() >= 0.8\n"
         "        train[np.flatnonzero(train)[near]] = False\n"
         "    model = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=3, max_features=60000),\n"
         "                          LogisticRegression(max_iter=500, class_weight='balanced'))\n"
         "    model.fit(df.text[train], df.y[train])\n"
         "    rate = df.source[test].map(df[train].groupby('source').y.mean()).fillna(df.y[train].mean())\n"
         "    rows.append({'test': name, 'text model': roc_auc_score(df.y[test], model.predict_proba(df.text[test])[:, 1]),\n"
         "                 'source only': roc_auc_score(df.y[test], rate), 'training skills': train.sum()})\n"
         "res = pd.DataFrame(rows).set_index('test')\nres.round(3)"),
    code("ax = res[['text model', 'source only']].plot.bar(rot=0, ylim=(0.5, 1), color=['#2a6fbb', '#8a8f98'], figsize=(8, 4))\n"
         "ax.set(ylabel='ROC-AUC (0.5 = chance)', xlabel='', title='The stricter the test, the lower the score')\n"
         "ax.spines[['top', 'right']].set_visible(False)\nplt.show()"),
    md("**Conclusion:** hold out whole sources, remove near-copies, and report what the source alone would score. A model "
       "like this can help a person decide what to read first. It cannot approve or block a skill.\n\nData: Wang et "
       "al., *MaliciousSkillBench*, arXiv:2608.19901."),
]

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "main"):
        build(MAIN, ROOT / "notebooks" / "skillguard.ipynb", run=True)
    if which in ("all", "kaggle"):
        build(KAGGLE, ROOT / "kaggle" / "skillguard-kaggle.ipynb", run=True)
