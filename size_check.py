"""Change only training-set size, preserving class proportions and the Super SMS test."""

from corpora import prepare, R
from baseline import baseline, select
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd


def run():
    d = prepare()["Super"]
    test = d.loc[d.split == "test"]
    tr = d.loc[d.split == "train"]
    rows = []
    for seed in (11, 23, 42, 57, 89):
        rng = np.random.default_rng(seed)
        pools = [rng.permutation(tr.index[tr.y == i]) for i in (0, 1)]
        prev = set()
        for n in (1000, 3611, 10000, 20000, len(tr)):
            n1 = round(n * tr.y.mean())
            ix = np.r_[pools[0][: n - n1], pools[1][:n1]]
            assert prev.issubset(ix) and set(ix).isdisjoint(test.index)
            prev = set(ix)
            if n == len(tr) and seed != 11:
                continue
            a = d.loc[sorted(ix)]
            model = baseline().fit(a.text, a.y)
            z = model.decision_function(test.text)
            wrong = (z > 0) != test.y.to_numpy()
            q = select(z)
            rows.append(
                dict(
                    seed=seed if n < len(tr) else "full",
                    train_n=n,
                    n=len(test),
                    errors=wrong.sum(),
                    reviews=len(q),
                    captured=wrong[q].sum(),
                    remaining=wrong.sum() - wrong[q].sum(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(R / "size.csv", index=False)
    print(df.groupby("train_n")[["errors", "remaining"]].mean())
    return df


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        run()
