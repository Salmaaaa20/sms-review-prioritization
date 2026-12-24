"""NB, Word and Char: fit on each source, score every test corpus.

Writes results/lexical.csv (Tables II and III, lexical rows) and keeps raw
scores in results/scores/ for the analyses in analysis.py. Raw scores are
per-message predictions and are not meant for publication.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from baseline import baseline, select
from corpora import R, prepare
from exais import load_exais

SCORES = R / "scores"


def char_model():
    return make_pipeline(
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=120_000,
            sublinear_tf=True,
        ),
        LogisticRegression(
            class_weight="balanced",
            C=1.0,
            solver="liblinear",
            max_iter=1000,
            random_state=42,
        ),
    )


def nb_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        MultinomialNB(alpha=1.0),
    )


MODELS = {"NB": nb_model, "Word": baseline, "Char": char_model}


def score(model, texts):
    """Signed score z: positive predicts spam."""
    if hasattr(model, "decision_function"):
        return model.decision_function(texts)
    lp = model.predict_log_proba(texts)
    return lp[:, 1] - lp[:, 0]


def queue_metrics(y, z):
    """Fixed-budget simulated review queue and its residual errors."""
    y = np.asarray(y)
    pred = (z > 0).astype(int)
    wrong = pred != y
    q = select(z)
    inq = np.zeros(len(y), bool)
    inq[q] = True
    out = ~inq
    return {
        "N": len(y),
        "q": int(inq.sum()),
        "accuracy": float((~wrong).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "E": int(wrong.sum()),
        "H": int((wrong & inq).sum()),
        "FP_left": int((wrong & out & (y == 0)).sum()),
        "FN_left": int((wrong & out & (y == 1)).sum()),
        "left": int((wrong & out).sum()),
        "risk_pct": float(100 * (wrong & out).sum() / out.sum()),
    }


def tests():
    d = prepare()
    ex = load_exais(d)
    return d, {
        "UCI": d["UCI"].loc[d["UCI"].split == "test"],
        "Super": d["Super"].loc[d["Super"].split == "test"],
        "ExAIS": ex,
    }


def run():
    SCORES.mkdir(parents=True, exist_ok=True)
    d, test = tests()
    rows = []
    for src in ("UCI", "Super"):
        tr = d[src].loc[d[src].split == "train"]
        va = d[src].loc[d[src].split == "val"]
        for name, make in MODELS.items():
            m = make().fit(tr.text, tr.y)
            np.save(SCORES / f"{src}_{name}_val.npy", score(m, va.text))
            for tgt, te in test.items():
                z = score(m, te.text)
                np.save(SCORES / f"{src}_{name}_{tgt}.npy", z)
                rows.append(
                    {"train": src, "test": tgt, "model": name, **queue_metrics(te.y, z)}
                )
    out = pd.DataFrame(rows)
    out.to_csv(R / "lexical.csv", index=False)
    return out


if __name__ == "__main__":
    print(run().to_string(index=False))
