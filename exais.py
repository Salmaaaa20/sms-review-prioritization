"""ExAIS external test corpus, prepared as described in Section III-A.

Pinned to revision 228408132fe5ab4edd884e8111c693bc1eabe385 of
https://github.com/AbayomiAlli/SMS-Spam-Dataset. The archive is checked by
SHA-256 before use. Used for evaluation only: nothing is fitted on it.
"""

import csv
import hashlib
import io
import json
import re
import urllib.request
import zipfile

import pandas as pd

from corpora import D, R, digest, norm, template

REV = "228408132fe5ab4edd884e8111c693bc1eabe385"
NAME = "ExAIS_SMS Spam Dataset.zip"
URL = (
    "https://raw.githubusercontent.com/AbayomiAlli/SMS-Spam-Dataset/"
    f"{REV}/ExAIS_SMS%20Spam%20Dataset.zip"
)
SHA = "5911f5bb8ec6a6bf29068de1a44f27cad660d2334a446f2e3cf11220d8bdf222"


def archive():
    D.mkdir(exist_ok=True)
    path = D / NAME
    if not path.exists():
        raw = urllib.request.urlopen(URL, timeout=120).read()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("Download changed: " + NAME)
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Data hash mismatch: " + NAME)
    return path


def contributor(name):
    """Contributor number taken from the file name, e.g. '.../7.csv' -> 7."""
    return int(re.findall(r"(\d+)\.csv$", name)[0])


def raw_records():
    """One row per record. Columns 0-6 are metadata; the body may contain
    unquoted commas, so the remaining fields are rejoined and trailing
    separators from empty trailing fields are removed."""
    rows = []
    with zipfile.ZipFile(archive()) as z:
        # Files in lexicographic name order ("1.csv", "10.csv", "11.csv", ...).
        # This order decides which contributor keeps a text repeated across
        # files and the row order used by the bootstrap.
        files = sorted(
            (n for n in z.namelist() if n.lower().endswith(".csv")),
            key=lambda n: n.rsplit("/", 1)[-1],
        )
        for n in files:
            for r in csv.reader(io.StringIO(z.read(n).decode("utf-8"))):
                if not r:
                    continue
                rows.append(
                    {
                        "contributor": contributor(n),
                        "direction": r[1].strip().lower(),
                        "label": r[6].strip().lower(),
                        "text": ",".join(r[7:]).strip(", "),
                    }
                )
    return pd.DataFrame(rows)


def load_exais(prepared):
    """prepared: output of corpora.prepare(), used to drop shared templates."""
    e = raw_records()
    audit = {"records": len(e), "labels": e.label.value_counts().to_dict()}
    x = e.loc[e.direction == "receive"].copy()
    x["text"] = x.text.map(norm)
    x = x.loc[x.text.ne("")]
    x["y"] = x.label.map({"ham": 0, "spam": 1})
    assert x.y.notna().all()
    audit["incoming"] = len(x)
    conflict = x.groupby("text").y.transform("nunique") > 1
    audit["conflict_texts"] = int(x.loc[conflict, "text"].nunique())
    audit["conflict_rows"] = int(conflict.sum())
    x = x.loc[~conflict]
    audit["incoming_after_conflicts"] = len(x)
    # A text repeated across contributors goes to the first file in sorted order.
    x = x.drop_duplicates("text")
    audit["distinct"] = len(x)
    x["group"] = x.text.map(template).map(digest)
    seen = set(prepared["UCI"].group) | set(prepared["Super"].group)
    shared = x.group.isin(seen)
    audit["shared_templates"] = int(shared.sum())
    x = x.loc[~shared, ["contributor", "text", "y", "group"]].reset_index(drop=True)
    audit["retained"] = len(x)
    audit["spam"] = int(x.y.sum())
    (R / "exais_audit.json").write_text(json.dumps(audit, indent=2))
    return x


def deliveries(prepared):
    """Eligible incoming records with repeats kept (Section VI-B)."""
    e = raw_records()
    x = e.loc[e.direction == "receive"].copy()
    x["text"] = x.text.map(norm)
    x = x.loc[x.text.ne("")]
    x["y"] = x.label.map({"ham": 0, "spam": 1})
    x = x.loc[~(x.groupby("text").y.transform("nunique") > 1)]
    keep = set(load_exais(prepared).text)
    return x.loc[x.text.isin(keep), ["contributor", "text", "y"]].reset_index(drop=True)
