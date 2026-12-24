"""All analyses after scoring: Tables II-IV, Figs. 2-3 inputs, calibration,
bootstrap intervals, rotations, near duplicates, repeated deliveries and the
surface-cue diagnostic.

Run lexical.py first. If neural.py has also been run, Frozen, Tuned and Blend
are included automatically; otherwise they are skipped.
"""

import json
from collections import Counter, defaultdict
from math import ceil

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from baseline import baseline, select
from corpora import R, template
from exais import deliveries
from lexical import SCORES, char_model, queue_metrics, score, tests

B = 35 / 774
LEXICAL = ["NB", "Word", "Char"]
NEURAL = ["Frozen", "Tuned"]
ORDER = ["NB", "Word", "Char", "Frozen", "Tuned", "Blend"]
TARGETS = ["UCI", "Super", "ExAIS"]
WEB = r"https?://|www\."
OUT = {}


# ---------------------------------------------------------------- scores ---
def load_scores():
    s = {}
    for src in ("UCI", "Super"):
        for m in LEXICAL + NEURAL:
            f = SCORES / f"{src}_{m}_val.npy"
            if not f.exists():
                continue
            s[src, m, "val"] = np.load(f)
            for t in TARGETS:
                s[src, m, t] = np.load(SCORES / f"{src}_{m}_{t}.npy")
    return s


def fit_temperature(z, y):
    """Positive temperature minimizing validation log loss, log T in [-3, 3]."""
    y = np.asarray(y, float)

    def nll(logt):
        a = z / np.exp(logt)
        return np.mean(np.logaddexp(0, a) - y * a)

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def add_blend(s, temps):
    """Equal-weight mean of temperature-scaled Word, Char and Tuned scores."""
    for src in ("UCI", "Super"):
        parts = ("Word", "Char", "Tuned")
        if not all((src, p, "val") in s for p in parts):
            continue
        for t in ["val"] + TARGETS:
            s[src, "Blend", t] = np.mean([s[src, p, t] / temps[src, p] for p in parts], 0)
        temps[src, "Blend"] = 1.0  # no second temperature


# ------------------------------------------------------------- helpers -----
def oracle_left(E, q):
    return max(0, E - q)


def slots_for(E, N, r):
    """Smallest q with max(0, E - q) <= r (N - q) under oracle ranking."""
    return max(0, ceil((E - r * N) / (1 - r) - 1e-9))


def gain(y, z):
    """Extra errors per 100 reviews over uniform sampling (Eq. 2)."""
    wrong = (z > 0) != y
    q = select(z)
    return 100 * (wrong[q].mean() - wrong.mean())


def strat_expected(y, z, strata):
    """Expected errors under random selection that keeps q_g per stratum."""
    wrong = (z > 0) != y
    q = select(z)
    inq = np.zeros(len(y), bool)
    inq[q] = True
    exp = 0.0
    for g in np.unique(strata):
        m = strata == g
        exp += inq[m].sum() * wrong[m].mean()
    return exp, len(q), int(wrong[q].sum())


# ------------------------------------------------------------ bootstrap ----
def bootstrap(units, stat, n=2000, seed=20261212):
    """Percentile interval over resampled clusters; stat(index_array) -> float."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, u in enumerate(units):
        groups[u].append(i)
    keys = list(groups)
    members = [np.array(groups[k]) for k in keys]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        idx = np.concatenate([members[p] for p in pick])
        vals.append(stat(idx))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def risk(y, z):
    wrong = (z > 0) != y
    q = select(z)
    out = np.ones(len(y), bool)
    out[q] = False
    return 100 * wrong[out].mean()


# ------------------------------------------------------------- analyses ----
def tables(s, test):
    rows = []
    for (src, m, t), z in s.items():
        if t == "val":
            continue
        rows.append({"train": src, "test": t, "model": m, **queue_metrics(test[t].y, z)})
    df = pd.DataFrame(rows)
    df["model"] = pd.Categorical(df.model, ORDER, ordered=True)
    df = df.sort_values(["test", "train", "model"])
    df.to_csv(R / "tables_2_3.csv", index=False)
    return df


def cutoff_table(s, val_y, test):
    rows = []
    for src in ("UCI", "Super"):
        for m in ORDER:
            if (src, m, "val") not in s:
                continue
            v = np.abs(s[src, m, "val"])
            qv = round(len(v) * B)
            cut = np.sort(v)[qv]  # (q_v + 1)st smallest absolute score
            row = {"train": src, "model": m, "cutoff": float(cut)}
            for t in TARGETS:
                z, y = s[src, m, t], test[t].y.to_numpy()
                sel = np.abs(z) < cut
                wrong = (z > 0) != y
                row[f"{t}_selected"] = int(sel.sum())
                row[f"{t}_left"] = int((wrong & ~sel).sum())
                row[f"{t}_risk_pct"] = float(100 * (wrong & ~sel).sum() / (~sel).sum())
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(R / "table_4_cutoff.csv", index=False)
    return df


def gains(s, test):
    ex = test["ExAIS"]
    sup = test["Super"]
    rows = []
    for m in ORDER:
        if ("Super", m, "val") not in s:
            continue
        for t, d, unit in (("Super", sup, sup.group.to_numpy()), ("ExAIS", ex, ex.contributor.to_numpy())):
            y, z = d.y.to_numpy(), s["Super", m, t]
            wrong = (z > 0) != y
            q = len(select(z))
            pred = (z > 0).astype(int)
            exp_c, _, H = strat_expected(y, z, pred)
            row = {
                "model": m,
                "test": t,
                "q": q,
                "H": H,
                "random_expected": q * wrong.mean(),
                "G": gain(y, z),
                "G_ci": bootstrap(unit, lambda i: gain(y[i], z[i])),
                "class_matched_expected": exp_c,
                "G_class_matched": 100 * (H - exp_c) / q,
            }
            if t == "ExAIS":
                joint = ex.contributor.astype(str).to_numpy() + "_" + pred.astype(str)
                exp_j, _, _ = strat_expected(y, z, joint)
                row["contributor_class_expected"] = exp_j
                row["G_contributor_class"] = 100 * (H - exp_j) / q

                def g_joint(i):
                    e, qq, h = strat_expected(y[i], z[i], joint[i])
                    return 100 * (h - e) / qq

                row["G_contributor_class_ci"] = bootstrap(unit, g_joint)
                loo = []
                for c in np.unique(unit):
                    k = unit != c
                    loo.append(gain(y[k], z[k]))
                row["G_leave_one_contributor_out"] = [float(min(loo)), float(max(loo))]
            rows.append(row)
    pd.DataFrame(rows).to_json(R / "fig2_gains.json", orient="records", indent=1)
    return rows


def limits(s, test):
    """Oracle bound, slots for 1% risk and the review-fraction curve (Fig. 3)."""
    rows, curve = [], []
    for t in ("Super", "ExAIS"):
        y = test[t].y.to_numpy()
        for m in ORDER:
            if ("Super", m, "val") not in s:
                continue
            z = s["Super", m, t]
            wrong = (z > 0) != y
            N, E, q = len(y), int(wrong.sum()), len(select(z))
            H = int(wrong[select(z)].sum())
            rows.append(
                {
                    "model": m, "test": t, "N": N, "E": E, "q": q, "H": H,
                    "left": E - H,
                    "oracle_left": oracle_left(E, q),
                    "oracle_risk_pct": 100 * oracle_left(E, q) / (N - q),
                    "ranking_recoverable": min(E, q) - H,
                    "slots_for_1pct": slots_for(E, N, 0.01),
                }
            )
        z = s["Super", "Char", t]
        wrong = (z > 0) != y
        order = np.lexsort((np.random.default_rng(314159).permutation(len(z)), abs(z)))
        for f in [0, 0.01, 0.025, B, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30]:
            q = round(len(z) * f)
            inq = np.zeros(len(z), bool)
            inq[order[:q]] = True
            E = wrong.sum()
            curve.append(
                {
                    "test": t, "fraction": f, "q": q,
                    "confidence_risk_pct": 100 * wrong[~inq].mean(),
                    "random_risk_pct": 100 * (E - q * E / len(z)) / (len(z) - q),
                    "oracle_risk_pct": 100 * max(0, E - q) / (len(z) - q),
                    "left": int(wrong[~inq].sum()),
                    "automated": int((~inq).sum()),
                }
            )
    pd.DataFrame(rows).to_csv(R / "oracle.csv", index=False)
    pd.DataFrame(curve).to_csv(R / "fig3_curve.csv", index=False)
    return rows, curve


def calibration(s, temps, val_y, test):
    rows = []
    for m in ORDER:
        if ("Super", m, "val") not in s:
            continue
        T = temps["Super", m]
        for t in ("Super", "ExAIS"):
            y = test[t].y.to_numpy()
            z = s["Super", m, t]
            p0, p1 = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-z / T))
            c = 1 / (1 + np.exp(-np.abs(z) / T))
            q = select(z)
            out = np.ones(len(y), bool)
            out[q] = False
            wrong = (z > 0) != y
            hi = out & (c >= 0.99)
            bal = np.mean([np.mean((p1[y == k] - k) ** 2) for k in (0, 1)])
            rows.append(
                {
                    "model": m, "test": t, "T": T,
                    "brier_raw": float(np.mean((p0 - y) ** 2)),
                    "brier_scaled": float(np.mean((p1 - y) ** 2)),
                    "brier_class_balanced_scaled": float(bal),
                    "expected_errors_automated": float((1 - c[out]).sum()),
                    "observed_errors_automated": int(wrong[out].sum()),
                    "automated_conf_ge_099": int(hi.sum()),
                    "wrong_conf_ge_099": int((hi & wrong).sum()),
                }
            )
    pd.DataFrame(rows).to_csv(R / "calibration.csv", index=False)
    return rows


def intervals(s, test):
    ex, sup = test["ExAIS"], test["Super"]
    res = {}

    def pair(t, a, b, unit_kind):
        d = sup if t == "Super" else ex
        y = d.y.to_numpy()
        za, zb = s["Super", a, t], s["Super", b, t]
        unit = d.group.to_numpy() if unit_kind == "template" else d.contributor.to_numpy()
        point = risk(y, za) - risk(y, zb)
        ci = bootstrap(unit, lambda i: risk(y[i], za[i]) - risk(y[i], zb[i]))
        res[f"{t}: {a} - {b} risk ({unit_kind})"] = [float(point)] + ci

    pair("Super", "Char", "Word", "template")
    pair("ExAIS", "Char", "Word", "contributor")
    if ("Super", "Tuned", "val") in s:
        pair("Super", "Tuned", "Frozen", "template")
    if ("Super", "Blend", "val") in s:
        pair("ExAIS", "Blend", "Tuned", "contributor")
        pair("ExAIS", "Blend", "Word", "contributor")
    y, z = ex.y.to_numpy(), s["Super", "Char", "ExAIS"]
    res["ExAIS: Char risk (template)"] = [risk(y, z)] + bootstrap(ex.group.to_numpy(), lambda i: risk(y[i], z[i]))
    res["ExAIS: Char risk (contributor)"] = [risk(y, z)] + bootstrap(ex.contributor.to_numpy(), lambda i: risk(y[i], z[i]))
    (R / "intervals.json").write_text(json.dumps(res, indent=1))
    return res


def rotations(d):
    """Rotate the Super SMS test fold through all seven positions (Word, Char)."""
    s = d["Super"]
    rows = []
    for i in range(7):
        te = s.loc[s.fold == i]
        va_fold = (i + 1) % 7
        tr = s.loc[(s.fold != i) & (s.fold != va_fold)]
        for name, make in (("Word", baseline), ("Char", char_model)):
            m = make().fit(tr.text, tr.y)
            z = score(m, te.text)
            r = queue_metrics(te.y, z)
            rows.append({"test_fold": i, "model": name, "automated": r["N"] - r["q"], "left": r["left"]})
    df = pd.DataFrame(rows)
    df.to_csv(R / "rotations.csv", index=False)
    return df


def bigrams(text):
    t = template(text).split()
    return set(zip(t, t[1:]))


def near_duplicates(d, s, test):
    """Drop Super test cases with Jaccard >= 0.8 to any training case (both >= 5 pairs)."""
    sup = d["Super"]
    train_sets = [b for b in map(bigrams, sup.loc[sup.split == "train", "text"]) if len(b) >= 5]
    freq = Counter(p for b in train_sets for p in b)
    rank = lambda p: (freq.get(p, 0), p)  # rare first
    index = defaultdict(list)
    for j, b in enumerate(train_sets):
        srt = sorted(b, key=rank)
        for p in srt[: len(b) - ceil(0.8 * len(b)) + 1]:
            index[p].append(j)
    te = test["Super"]
    drop = np.zeros(len(te), bool)
    for i, text in enumerate(te.text):
        a = bigrams(text)
        if len(a) < 5:
            continue
        srt = sorted(a, key=rank)
        cands = {j for p in srt[: len(a) - ceil(0.8 * len(a)) + 1] for j in index.get(p, ())}
        for j in cands:
            b = train_sets[j]
            if len(a & b) / len(a | b) >= 0.8:
                drop[i] = True
                break
    keep = ~drop
    out = {"removed": int(drop.sum())}
    y = te.y.to_numpy()[keep]
    for m in ("Word", "Char", "Tuned", "Blend"):
        if ("Super", m, "Super") in s:
            r = queue_metrics(y, s["Super", m, "Super"][keep])
            out[m] = {"automated": r["N"] - r["q"], "left": r["left"], "risk_pct": r["risk_pct"]}
    return out


def repeated_deliveries(d, test):
    """Score repeated ExAIS deliveries with the Super SMS Char model."""
    rep = deliveries(d)
    sup = d["Super"]
    m = char_model().fit(sup.loc[sup.split == "train", "text"], sup.loc[sup.split == "train", "y"])
    r = queue_metrics(rep.y, score(m, rep.text))
    return {"messages": r["N"], "reviews": r["q"], "automated": r["N"] - r["q"], "left": r["left"], "risk_pct": r["risk_pct"]}


def surface_cues(d, s, test):
    sup = d["Super"]
    tr = sup.loc[sup.split == "train"]
    feats = lambda x: np.c_[
        x.text.str.len(), x.text.str.contains(r"\d"), x.text.str.contains(WEB)
    ].astype(float)
    out = {}
    for cw in (None, "balanced"):
        lr = LogisticRegression(max_iter=1000, class_weight=cw).fit(feats(tr), tr.y)
        out[f"length_digit_web_macroF1_{cw or 'unweighted'}"] = {
            t: float(f1_score(test[t].y, lr.predict(feats(test[t])), average="macro"))
            for t in ("Super", "ExAIS")
        }
    for t in ("Super", "ExAIS"):
        x = test[t]
        w = x.text.str.contains(WEB)
        out[f"{t}_web"] = {"messages": int(w.sum()), "spam": int(x.y[w].sum())}
        out[f"{t}_legit_median_length"] = float(x.text[x.y == 0].str.len().median())
    ex = test["ExAIS"]
    z = s["Super", "Char", "ExAIS"]
    y = ex.y.to_numpy()
    q = select(z)
    auto = np.ones(len(y), bool)
    auto[q] = False
    wrong = (z > 0) != y
    web = ex.text.str.contains(WEB).to_numpy()
    digit = ex.text.str.contains(r"\d").to_numpy()
    fp = auto & wrong & (y == 0)
    fn = auto & wrong & (y == 1)
    out["Char_ExAIS"] = {
        "automated_without_web": int((auto & ~web).sum()),
        "errors_without_web": int((auto & ~web & wrong).sum()),
        "FP": int(fp.sum()), "FP_with_digit": int((fp & digit).sum()),
        "FN": int(fn.sum()), "FN_without_digit": int((fn & ~digit).sum()),
    }
    return out


def main(heavy=True):
    d, test = tests()
    s = load_scores()
    val_y = {src: d[src].loc[d[src].split == "val", "y"].to_numpy() for src in ("UCI", "Super")}
    temps = {(src, m): fit_temperature(s[src, m, "val"], val_y[src])
             for (src, m, t) in list(s) if t == "val"}
    add_blend(s, temps)
    OUT["models"] = sorted({m for (_, m, _) in s}, key=ORDER.index)
    tables(s, test)
    cutoff_table(s, val_y, test)
    gains(s, test)
    limits(s, test)
    calibration(s, temps, val_y, test)
    OUT["intervals"] = intervals(s, test)
    OUT["surface_cues"] = surface_cues(d, s, test)
    if heavy:
        rot = rotations(d)
        OUT["rotations"] = {
            m: {"automated": int(g.automated.sum()), "left": int(g.left.sum()),
                "fold_range": [int(g.left.min()), int(g.left.max())]}
            for m, g in rot.groupby("model")
        }
        OUT["near_duplicates"] = near_duplicates(d, s, test)
        OUT["repeated_deliveries"] = repeated_deliveries(d, test)
    (R / "summary.json").write_text(json.dumps(OUT, indent=1, default=float))
    print(json.dumps(OUT, indent=1, default=float))


if __name__ == "__main__":
    main()
