"""Phase 1 recipe and simulated review order, common to both corpora."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer


def baseline():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(
            class_weight="balanced",
            C=1.0,
            solver="liblinear",
            max_iter=1000,
            random_state=42,
        ),
    )


def select(scores):
    """Smallest absolute score first, with reproducible random tie breaks."""
    tiebreak = np.random.default_rng(314159).permutation(len(scores))
    return np.lexsort((tiebreak, abs(scores)))[: round(len(scores) * 35 / 774)]
