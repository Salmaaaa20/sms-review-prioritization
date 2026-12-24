"""Versioned source preparation. Do not publish SMS bodies or fit anything on test."""

from pathlib import Path
import io, hashlib, re, zipfile, json, urllib.request, unicodedata
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedGroupKFold

D = Path("data")
R = Path("results")
R.mkdir(exist_ok=True)
REPO = "a0889f36fb59e23a7f853a6932485d93d18b8afc"
SRC = {
    "sms.zip": (
        "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3",
    ),
    "super_sms_dataset.csv": (
        f"https://raw.githubusercontent.com/smspamresearch/spstudy/{REPO}/Data/super_sms_dataset.csv",
        "ba825b468b59fb229cc56c15a6c2d14d593a88051d54ea2f402166bf2ab894d3",
    ),
}


def source(name):
    D.mkdir(exist_ok=True)
    url, sha = SRC[name]
    path = D / name
    if not path.exists():
        raw = urllib.request.urlopen(url, timeout=120).read()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Download changed: " + name)
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("Data hash mismatch: " + name)
    return path


def norm(s):
    return " ".join(s.lower().split())


def template(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"(?:https?://|www\.)\S+|\S+@\S+\.\S+", " linktoken ", s)
    s = re.sub(r"\d+", " numtoken ", s)
    return " ".join(re.findall(r"[^\W_]+", s)) or "symbolsonly"


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


from functools import lru_cache


@lru_cache(maxsize=1)
def _prepare():
    with zipfile.ZipFile(source("sms.zip")) as z:
        rows = [
            line.split("\t", 1)
            for line in z.read("SMSSpamCollection").decode().splitlines()
        ]
    u = pd.DataFrame(rows, columns=["label", "text"])
    u["y"] = u.label.map({"ham": 0, "spam": 1})
    # Two isolated byte 0x92 occurrences are invalid in this otherwise UTF-8 CSV.
    # Preserve the UTF-8 runs and map only the two invalid bytes to U+2019.
    raw = (
        source("super_sms_dataset.csv")
        .read_bytes()
        .decode("utf-8", errors="surrogateescape")
    )
    bad = [ord(c) - 0xDC00 for c in raw if 0xDC80 <= ord(c) <= 0xDCFF]
    assert bad == [0x92, 0x92], "Unexpected encoding change"
    clean_csv = raw.replace(chr(0xDC92), chr(0x2019))
    s = pd.read_csv(io.StringIO(clean_csv), dtype=str, keep_default_na=False)
    audit = {
        "UCI_raw": len(u),
        "Super_raw": len(s),
        "Super_labels": s.Labels.value_counts().to_dict(),
    }
    s["y"] = s.Labels.str.strip().map({"0": 0, "1": 1})
    s["text"] = s.SMSes

    def clean(x, k):
        x = x.copy()
        x["text"] = x.text.map(norm)
        valid = x.y.notna() & x.text.ne("")
        invalid_byte = x.text.str.contains("�")
        a = {
            "empty_or_unknown": int((~valid).sum()),
            "undecodable_after_valid": int((valid & invalid_byte).sum()),
        }
        x = x.loc[valid & ~invalid_byte, ["text", "y"]].copy()
        x.y = x.y.astype(int)
        conflicts = x.groupby("text").y.transform("nunique") > 1
        a["conflict_rows"] = int(conflicts.sum())
        x = x.loc[~conflicts].copy()
        a["repeats"] = int(x.text.duplicated().sum())
        x = x.drop_duplicates("text").reset_index(drop=True)
        x["group"] = x.text.map(template).map(digest)
        a["unique"] = len(x)
        audit[k] = a
        return x

    u = clean(u, "UCI")
    s = clean(s, "Super")
    overlap = s.text.isin(u.text)
    shared = s.group.isin(u.group)
    assert (~overlap | shared).all()
    audit["exact_overlap"] = int(overlap.sum())
    audit["extra_shared_templates"] = int((shared & ~overlap).sum())
    s = s.loc[~shared].reset_index(drop=True)
    tr, ho = train_test_split(u.index, test_size=0.30, stratify=u.y, random_state=42)
    va, te = train_test_split(
        ho, test_size=0.50, stratify=u.y.iloc[ho], random_state=42
    )
    u = pd.concat(
        [
            u.loc[idx].assign(split=name)
            for idx, name in [(tr, "train"), (va, "val"), (te, "test")]
        ],
        ignore_index=True,
    )
    audit["UCI_test_seen_template_in_train"] = int(
        u.loc[u.split == "test", "group"].isin(u.loc[u.split == "train", "group"]).sum()
    )
    gkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    s["split"] = "train"
    for i, (_, hold) in enumerate(gkf.split(s, s.y, s.group)):
        s.loc[hold, "fold"] = i
        if i < 2:
            s.loc[hold, "split"] = ["test", "val"][i]
    assert s.groupby("group").split.nunique().max() == 1
    assert not set(s.group) & set(u.group)
    assert u.text.is_unique and s.text.is_unique
    for k, x in [("UCI", u), ("Super", s)]:
        x["id"] = np.arange(len(x))
        audit[k]["retained"] = len(x)
        audit[k]["groups"] = x.group.nunique()
        audit[k]["largest_group"] = int(x.group.value_counts().iloc[0])
        audit[k]["splits"] = x.groupby("split").y.agg(["size", "sum"]).T.to_dict()
        x[["id", "split", "group", "y"]].to_csv(R / (k + "_manifest.csv"), index=False)
    (R / "audit.json").write_text(json.dumps(audit, indent=2))
    return {"UCI": u, "Super": s}


def prepare():
    return {k: v.copy() for k, v in _prepare().items()}


if __name__ == "__main__":
    prepare()
    print((R / "audit.json").read_text())
