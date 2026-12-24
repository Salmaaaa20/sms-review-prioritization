"""DistilBERT building blocks used by neural.py (feature cache, last-block
fine-tuning, inference). Running this file directly repeats the original
Phase 2 comparison of Word, Frozen and Tuned on UCI and Super SMS."""

import os, time, pickle, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModel
from safetensors.torch import save_file
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, precision_score, recall_score
from threadpoolctl import threadpool_limits

from baseline import baseline, select
from corpora import prepare, R
import argparse

VERSION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
WEIGHTS = os.getenv("DISTIL_DIR", "distilbert/distilbert-base-uncased")
C = Path("cache")
C.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load():
    return AutoModel.from_pretrained(
        WEIGHTS, revision=VERSION, use_safetensors=True
    ).eval()


def extract(frames):
    """Cache frozen block 5 token states and masked means of block 6. No label input."""
    tok = AutoTokenizer.from_pretrained(WEIGHTS, revision=VERSION)
    model = load().to(DEVICE)
    dtype = (
        torch.bfloat16
        if DEVICE == "cpu" or torch.cuda.is_bf16_supported()
        else torch.float16
    )
    model = model.to(dtype)
    start = time.time()
    for k, x in frames.items():
        enc = tok(
            x.text.tolist(),
            truncation=True,
            max_length=96,
            padding=False,
            return_attention_mask=False,
        )["input_ids"]
        lengths = np.array(list(map(len, enc)), dtype=np.int32)
        print(
            k,
            "tokens incl special",
            int(lengths.sum()),
            "at cap",
            sum(lengths == 96),
            flush=True,
        )
        offsets = np.r_[0, lengths.cumsum()]
        np.save(C / (k + "_offsets.npy"), offsets)
        buf = np.lib.format.open_memmap(
            C / (k + "_hidden.npy"),
            mode="w+",
            dtype=np.float16,
            shape=(int(offsets[-1]), 768),
        )
        pooled = np.empty((len(x), 768), dtype=np.float32)
        order = np.argsort(lengths, kind="stable")
        with torch.inference_mode():
            for j in range(0, len(x), 64):
                ix = order[j : j + 64]
                ids = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(enc[i]) for i in ix], batch_first=True
                ).to(DEVICE)
                mask = ids.ne(0)
                r = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
                last = r.last_hidden_state.float()
                pooled[ix] = (
                    ((last * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True))
                    .cpu()
                    .numpy()
                )
                H = r.hidden_states[-2].half().cpu().numpy()
                for z, i in enumerate(ix):
                    buf[offsets[i] : offsets[i + 1]] = H[z, : lengths[i]]
                if j % 6400 == 0:
                    print(k, j, round(time.time() - start, 1), flush=True)
        buf.flush()
        del buf
        assert np.isfinite(pooled).all()
        np.save(C / (k + "_pooled.npy"), pooled)
        print(k, "done", time.time() - start, flush=True)


class Tail(nn.Module):
    """Recompute block 6 on cached block 5 states and train a binary head."""

    def __init__(self):
        super().__init__()
        self.block = load().transformer.layer[-1]
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(768, 1))

    def forward(self, X, mask):
        # A boolean SDPA mask has True on valid keys. Eager attention takes a 2D mask.
        am = (
            mask[:, None, None, :]
            if "Sdpa" in type(self.block.attention).__name__
            else mask.long()
        )
        x = self.block(X, attn_mask=am)[0]
        rep = (x.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.head(rep).view(-1)


class Features:
    def __init__(self, k):
        self.x = np.load(C / (k + "_hidden.npy"), mmap_mode="r")
        self.off = np.load(C / (k + "_offsets.npy"))
        self.lengths = np.diff(self.off)

    def batches(self, idx, rng=None):
        idx = np.array(idx)
        if rng is not None:
            rng.shuffle(idx)
        # Mix examples of similar lengths, randomize batch order during training.
        order = idx[np.argsort(self.lengths[idx], kind="stable")]
        bs = 64 if rng is not None else 96
        chunks = [order[i : i + bs] for i in range(0, len(order), bs)]
        if rng is not None:
            rng.shuffle(chunks)
        for ix in chunks:
            l = self.lengths[ix]
            mask = np.arange(l.max())[None, :] < l[:, None]
            buf = np.zeros((*mask.shape, 768), np.float16)
            for j, i in enumerate(ix):
                buf[j, : l[j]] = self.x[self.off[i] : self.off[i + 1]]
            yield ix, torch.from_numpy(buf).to(
                DEVICE, dtype=torch.float32
            ), torch.from_numpy(mask).to(DEVICE)


def amp():
    return torch.autocast(
        DEVICE,
        dtype=torch.bfloat16,
        enabled=DEVICE == "cpu" or torch.cuda.is_bf16_supported(),
    )


def fit(k, train, seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Tail().to(DEVICE)
    feats = Features(k)
    y = train.y.to_numpy()
    ids = train.index[train.split == "train"].to_numpy()
    w = (y[ids] == 0).sum() / y[ids].sum()
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([w], device=DEVICE, dtype=torch.float32)
    )
    optim = torch.optim.AdamW(
        [
            {"params": model.block.parameters(), "lr": 5e-5},
            {"params": model.head.parameters(), "lr": 5e-4},
        ],
        weight_decay=0.01,
    )
    st = time.time()
    for epoch in range(2):
        model.train()
        acc = 0.0
        for j, (ix, x, m) in enumerate(feats.batches(ids, rng)):
            optim.zero_grad(set_to_none=True)
            with amp():
                loss = loss_fn(
                    model(x, m), torch.tensor(y[ix], device=DEVICE, dtype=torch.float32)
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            acc += loss.item() * len(ix)
            if j % 150 == 0:
                print(k, epoch, j, round(time.time() - st, 1), flush=True)
        print(
            k,
            "epoch",
            epoch + 1,
            "train loss",
            acc / len(ids),
            time.time() - st,
            flush=True,
        )
    save_file(model.cpu().state_dict(), str(C / f"{k}_{seed}.safetensors"))
    return model.to(DEVICE).eval()


def infer(model, h, df):
    f = Features(h)
    out = np.full(len(df), np.nan)
    with torch.no_grad(), amp():
        for ix, x, m in f.batches(df.index[df.split != "train"]):
            out[ix] = model(x, m).float().cpu().numpy()
    assert np.isfinite(out[df.split != "train"]).all()
    return out


def run(k, examples=False):
    torch.set_num_threads(6)
    d = prepare()[k]
    assert len(d) == {"Super": 62367, "UCI": 5159}[k]
    tr = d.index[d.split == "train"]
    te = d.index[d.split == "test"]
    y = d.y.iloc[te].to_numpy()
    predictions = pd.DataFrame({"row": range(1, len(y) + 1), "reference": y})
    rows = []

    def record(name, z, elapsed, nparams, model_bytes):
        pred = (z > 0).astype(int)
        wrong = pred != y
        queue = select(z)
        hits = wrong[queue].sum()
        predictions[name] = pred
        predictions[name + "_selected"] = np.isin(np.arange(len(y)), queue)
        rows.append(
            dict(
                model=name,
                seconds_fit=elapsed,
                trainable=nparams,
                artifact_bytes=model_bytes,
                accuracy=1 - wrong.mean(),
                macro_f1=f1_score(y, pred, average="macro"),
                precision=precision_score(y, pred),
                recall=recall_score(y, pred),
                fp=sum(wrong & (y == 0)),
                fn=sum(wrong & (y == 1)),
                errors=sum(wrong),
                in_queue=hits,
                outside=sum(wrong) - hits,
            )
        )
        print(rows[-1], flush=True)

    word = baseline()
    start = time.perf_counter()
    word.fit(d.text.iloc[tr], d.y.iloc[tr])
    secs = time.perf_counter() - start
    record(
        "Word",
        word.decision_function(d.text.iloc[te]),
        secs,
        word[-1].coef_.size + 1,
        len(pickle.dumps(word, protocol=5)),
    )
    start = time.perf_counter()
    extract({k: d})
    sec = time.perf_counter() - start
    print("Shared feature extraction, including model loading", sec, flush=True)
    X = np.load(C / f"{k}_pooled.npy")
    frozen = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="lbfgs",
            C=0.1,
            max_iter=1200,
            class_weight="balanced",
            random_state=42,
        ),
    )
    start = time.perf_counter()
    frozen.fit(X[tr], d.y.iloc[tr])
    secs = time.perf_counter() - start
    record(
        "Frozen",
        frozen.decision_function(X[te]),
        secs,
        769,
        66362880 * 4 + len(pickle.dumps(frozen, protocol=5)),
    )
    torch.set_num_threads(6 if k == "Super" else 2)
    start = time.perf_counter()
    net = fit(k, d, 42)
    secs = time.perf_counter() - start
    z = infer(net, k, d)[te]
    record(
        "Tuned", z, secs, sum(p.numel() for p in net.parameters()), (66362880 + 769) * 4
    )
    pd.DataFrame(rows).assign(shared_extraction_s=[0, sec, sec]).to_csv(
        R / f"{k.lower()}.csv", index=False
    )
    predictions.to_csv(R / f"{k.lower()}_predictions.csv", index=False)
    print("Test indices are 1-based. Reference 1 = spam, 0 = ham.")
    if examples:
        # Local inspection only. Never include raw SMS in a public log.
        for j in np.flatnonzero(
            (predictions[["Word", "Frozen", "Tuned"]].values != y[:, None]).any(axis=1)
        ):
            print(j + 1, d.text.iloc[te[j]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", choices=["UCI", "Super", "both"], nargs="?", default="both"
    )
    parser.add_argument(
        "--examples",
        action="store_true",
        help="Display original SMS locally. Do not share the output.",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=2, user_api="blas"):
        for dataset in (["UCI", "Super"] if args.dataset == "both" else [args.dataset]):
            run(dataset, args.examples)
