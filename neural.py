"""Frozen and Tuned DistilBERT for each source, scored on every test corpus.

Reuses the Phase 2 building blocks in phase2.py (feature cache, last-block
fine-tuning, inference). Requires torch and transformers and access to the
Hugging Face checkpoint distilbert/distilbert-base-uncased at revision
12040accade4e8a0f71eabdb258fecc2e7e948be (or a local copy via DISTIL_DIR).

Writes results/scores/{source}_{Frozen|Tuned}_{val|UCI|Super|ExAIS}.npy, which
analysis.py picks up to add Frozen, Tuned and Blend to every table.
Expect roughly 15-30 minutes on a recent multi-core CPU.
"""

import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import phase2 as P
from baseline import select
from corpora import R, prepare
from exais import load_exais
from lexical import SCORES

TARGETS = ("UCI", "Super", "ExAIS")


def frames():
    d = prepare()
    ex = load_exais(d).assign(split="test")
    return d, {"UCI": d["UCI"], "Super": d["Super"], "ExAIS": ex}


def rows(frame, part):
    return frame.index[frame.split == part].to_numpy()


def test_rows(name, frame):
    return frame.index.to_numpy() if name == "ExAIS" else rows(frame, "test")


def run(uci_extra_seeds=(7, 73)):
    torch.set_num_threads(os.cpu_count() or 2)
    SCORES.mkdir(parents=True, exist_ok=True)
    d, F = frames()
    todo = {k: v for k, v in F.items() if not (P.C / f"{k}_pooled.npy").exists()}
    if todo:
        start = time.perf_counter()
        P.extract(todo)  # label-free; one pass per corpus
        print("feature extraction", round(time.perf_counter() - start, 1), "s")
    pooled = {k: np.load(P.C / f"{k}_pooled.npy") for k in F}
    log = []
    for src in ("UCI", "Super"):
        frame = F[src]
        tr, va = rows(frame, "train"), rows(frame, "val")
        # Frozen: standardized mean-pooled final states, balanced logistic regression.
        frozen = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                solver="lbfgs", C=0.1, max_iter=1200,
                class_weight="balanced", random_state=42,
            ),
        ).fit(pooled[src][tr], frame.y.iloc[tr])
        np.save(SCORES / f"{src}_Frozen_val.npy", frozen.decision_function(pooled[src][va]))
        for t in TARGETS:
            np.save(
                SCORES / f"{src}_Frozen_{t}.npy",
                frozen.decision_function(pooled[t][test_rows(t, F[t])]),
            )
        # Tuned: last Transformer block and a linear head, seed 42 for the main run.
        seeds = (42,) + (tuple(uci_extra_seeds) if src == "UCI" else ())
        for seed in seeds:
            net = P.fit(src, frame, seed)
            tag = "Tuned" if seed == 42 else f"Tuned_seed{seed}"
            np.save(SCORES / f"{src}_{tag}_val.npy", P.infer(net, src, frame)[va])
            for t in TARGETS:
                z = P.infer(net, t, F[t])[test_rows(t, F[t])]
                np.save(SCORES / f"{src}_{tag}_{t}.npy", z)
                y = F[t].y.iloc[test_rows(t, F[t])].to_numpy()
                wrong = (z > 0) != y
                q = select(z)
                log.append({"train": src, "model": tag, "test": t,
                            "errors": int(wrong.sum()), "outside": int(wrong.sum() - wrong[q].sum())})
                print(log[-1], flush=True)
    pd.DataFrame(log).to_csv(R / "neural_runs.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        run()
