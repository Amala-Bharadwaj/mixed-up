"""Train the method classifier, measure it, find look-alikes, and write the site data.

Usage: python train.py ../data_raw.json ../docs/data
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split

TOKEN = re.compile(r"[a-z]+|\d+|[^\sa-z\d]")
SEED = 0


def tokenize(s):
    return TOKEN.findall(s.lower())


def vectorizer():
    return TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 2),
                           sublinear_tf=True, min_df=2, max_features=4000)


def fit(texts, labels):
    vec = vectorizer()
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=10, max_iter=3000)
    clf.fit(X, labels)
    return vec, clf


def evaluate(texts, y, train_idx, test_idx):
    vec, clf = fit([texts[i] for i in train_idx], y[train_idx])
    proba = clf.predict_proba(vec.transform([texts[i] for i in test_idx]))
    classes = clf.classes_
    top = classes[np.argsort(-proba, axis=1)]
    yt = y[test_idx]
    majority = Counter(y[train_idx]).most_common(1)[0][0]
    return {
        "n_train": len(train_idx), "n_test": len(test_idx),
        "top1": float(np.mean(top[:, 0] == yt)),
        "top3": float(np.mean([t in row[:3] for t, row in zip(yt, top)])),
        "majority_baseline": float(np.mean(yt == majority)),
    }


def main(raw_path, out_dir):
    data = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    sections, ex = data["sections"], data["exercises"]
    texts = [e["text"] for e in ex]
    with_instr = [e["instruction_text"] + " " + e["text"] for e in ex]
    y = np.array([e["section"] for e in ex])
    groups = np.array([f'{e["section"]}|{e["kind"]}|{e["instruction_text"]}' for e in ex])
    idx = np.arange(len(ex))

    tr, te = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
    gtr, gte = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(idx, y, groups))
    metrics = {
        "book": "Algebra and Trigonometry 2e (OpenStax)",
        "n_exercises": len(ex), "n_sections": len(sections),
        "random_split": evaluate(texts, y, tr, te),
        "held_out_exercise_sets": evaluate(texts, y, gtr, gte),
        "held_out_exercise_sets_with_instructions": evaluate(with_instr, y, gtr, gte),
        "n_groups": int(len(set(groups))),
    }
    print(json.dumps(metrics, indent=2))

    vec, clf = fit(texts, y)
    X = vec.transform(texts)
    proba = clf.predict_proba(X)
    ranked = clf.classes_[np.argsort(-proba, axis=1)]

    sim = (X @ X.T).toarray()
    sec_arr = y
    has_answer = np.array([e["answer_html"] is not None for e in ex])
    for i, e in enumerate(ex):
        s = sec_arr[i]
        earlier = (sec_arr < s) if s > 0 else (sec_arr != s)
        if earlier.sum() < 5:
            earlier = sec_arr != s
        cand = np.where(earlier)[0]
        order = cand[np.argsort(-(sim[i, cand] + 0.05 * has_answer[cand]))][:6]
        e["look"] = [[int(j), round(float(sim[i, j]), 3)] for j in order]
        e["guess"] = [int(c) for c in ranked[i][:5]]
        del e["instruction_text"]
        for k in ("html", "instruction_html", "answer_html"):
            if e[k]:
                e[k] = re.sub(r"\s+", " ", e[k]).replace("> <", "><").strip()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bank.json").write_text(json.dumps({"sections": sections, "exercises": ex}, separators=(",", ":")),
                                   encoding="utf-8")
    vocab = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
    model = {
        "vocab": vocab,
        "idf": [round(float(v), 4) for v in vec.idf_],
        "classes": [int(c) for c in clf.classes_],
        "coef": [[round(float(v), 3) for v in row] for row in clf.coef_],
        "intercept": [round(float(v), 3) for v in clf.intercept_],
    }
    (out / "model.json").write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
