"""Compare results/ with the numbers reported in the paper.

Each value is compared at the precision the paper reports. Neural values
(Frozen, Tuned, Blend) are checked only if neural.py has been run.
Exit code 0 when every available check matches.
"""

import json
import sys

import pandas as pd

from corpora import R

checks, missing = [], []


def check(name, got, want, dp=0):
    ok = round(float(got), dp) == round(float(want), dp) if dp else int(round(got)) == int(want)
    checks.append((ok, name, got, want))


def t23():
    t = pd.read_csv(R / "tables_2_3.csv").set_index(["train", "test", "model"])
    table3 = {
        "Super": {"NB": (168, 94, 11, 63, 74, .87), "Word": (130, 78, 12, 40, 52, .61),
                  "Char": (88, 71, 3, 14, 17, .20), "Frozen": (66, 61, 2, 3, 5, .06),
                  "Tuned": (58, 54, 1, 3, 4, .05), "Blend": (56, 43, 1, 12, 13, .15)},
        "ExAIS": {"NB": (1153, 60, 679, 414, 1093, 37.41), "Word": (1050, 59, 645, 346, 991, 33.92),
                  "Char": (1068, 70, 606, 392, 998, 34.15), "Frozen": (1164, 61, 762, 341, 1103, 37.75),
                  "Tuned": (1132, 62, 685, 385, 1070, 36.62), "Blend": (1054, 73, 637, 344, 981, 33.57)},
    }
    for test, rows in table3.items():
        for m, (E, H, FP, FN, left, r) in rows.items():
            key = ("Super", test, m)
            if key not in t.index:
                missing.append(f"Table III {test} {m}")
                continue
            row = t.loc[key]
            for col, want in (("E", E), ("H", H), ("FP_left", FP), ("FN_left", FN), ("left", left)):
                check(f"Table III {test} {m} {col}", row[col], want)
            check(f"Table III {test} {m} R%", row.risk_pct, r, 2)
    table2 = {
        "UCI": {"NB": (15, 24), "Word": (2, 17), "Char": (1, 17), "Frozen": (1, 5), "Tuned": (0, 3), "Blend": (0, 4)},
        "Super": {"NB": (3232, 74), "Word": (1433, 52), "Char": (1344, 17), "Frozen": (507, 5), "Tuned": (433, 4), "Blend": (861, 13)},
        "ExAIS": {"NB": (1385, 1093), "Word": (979, 991), "Char": (1000, 998), "Frozen": (1056, 1103), "Tuned": (1068, 1070), "Blend": (994, 981)},
    }
    for test, rows in table2.items():
        for m, pair in rows.items():
            for src, want in zip(("UCI", "Super"), pair):
                if (src, test, m) not in t.index:
                    missing.append(f"Table II {src}->{test} {m}")
                    continue
                check(f"Table II {src}->{test} {m} left", t.loc[(src, test, m), "left"], want)


def t4():
    c = pd.read_csv(R / "table_4_cutoff.csv").set_index(["train", "model"])
    want = {"NB": (380, 76, .89, 565, 943, 37.80), "Word": (371, 56, .66, 647, 782, 32.41),
            "Char": (365, 20, .23, 1209, 547, 29.55), "Frozen": (395, 6, .07, 954, 755, 35.85),
            "Tuned": (378, 4, .05, 1250, 537, 29.67), "Blend": (379, 13, .15, 1276, 533, 29.88)}
    for m, (s1, l1, r1, s2, l2, r2) in want.items():
        if ("Super", m) not in c.index:
            missing.append(f"Table IV {m}")
            continue
        row = c.loc[("Super", m)]
        check(f"Table IV {m} Super selected", row.Super_selected, s1)
        check(f"Table IV {m} Super left", row.Super_left, l1)
        check(f"Table IV {m} Super R%", row.Super_risk_pct, r1, 2)
        check(f"Table IV {m} ExAIS selected", row.ExAIS_selected, s2)
        check(f"Table IV {m} ExAIS left", row.ExAIS_left, l2)
        check(f"Table IV {m} ExAIS R%", row.ExAIS_risk_pct, r2, 2)
    check("Pilot Word cutoff, UCI test referrals", c.loc[("UCI", "Word"), "UCI_selected"], 33)
    check("Char cutoff (rounded)", c.loc[("Super", "Char"), "cutoff"], 1.336, 3)


def data():
    a = json.loads((R / "audit.json").read_text())
    e = json.loads((R / "exais_audit.json").read_text())
    check("UCI distinct", a["UCI"]["unique"], 5159)
    check("Super distinct", a["Super"]["unique"], 66913)
    check("Super exact UCI overlap", a["exact_overlap"], 4156)
    check("Super shared UCI templates", a["extra_shared_templates"], 390)
    check("Super retained", a["Super"]["retained"], 62367)
    check("Super groups", a["Super"]["groups"], 61258)
    sp = a["Super"]["splits"]
    for part, n in (("train", 44547), ("val", 8910), ("test", 8910)):
        check(f"Super {part} size", sp[part]["size"], n)
    check("Super test spam", sp["test"]["sum"], 3646)
    for k, v in (("incoming", 4195), ("conflict_texts", 40), ("conflict_rows", 185),
                 ("distinct", 3093), ("shared_templates", 33), ("retained", 3060), ("spam", 1394)):
        check(f"ExAIS {k}", e[k], v)


def size():
    s = pd.read_csv(R / "size.csv")
    g = s.groupby("train_n")
    check("Fig. 1 mean errors at 3,611", g.errors.mean()[3611], 218.0, 1)
    check("Fig. 1 mean remaining at 3,611", g.remaining.mean()[3611], 97.0, 1)
    check("Fig. 1 remaining min at 3,611", g.remaining.min()[3611], 93)
    check("Fig. 1 remaining max at 3,611", g.remaining.max()[3611], 100)
    check("Fig. 1 full-set errors", g.errors.mean()[44547], 130)
    check("Fig. 1 full-set remaining", g.remaining.mean()[44547], 52)
    check("3,611 -> 10,000 reduction", g.remaining.mean()[3611] - g.remaining.mean()[10000], 27.2, 1)
    check("20,000 -> 44,547 reduction", g.remaining.mean()[20000] - g.remaining.mean()[44547], 8.8, 1)


def gains():
    g = pd.read_json(R / "fig2_gains.json").set_index(["model", "test"])
    c = g.loc[("Char", "Super")]
    check("Char Super random expected", c.random_expected, 3.98, 2)
    check("Char Super G", c.G, 16.63, 2)
    check("Char Super G CI low", c.G_ci[0], 12.94, 2)
    check("Char Super G CI high", c.G_ci[1], 20.39, 2)
    check("Char Super class-matched G", c.G_class_matched, 16.64, 2)
    c = g.loc[("Char", "ExAIS")]
    check("Char ExAIS random expected", c.random_expected, 48.16, 2)
    check("Char ExAIS G", c.G, 15.82, 2)
    check("Char ExAIS G CI low", c.G_ci[0], 6.16, 2)
    check("Char ExAIS G CI high", c.G_ci[1], 28.33, 2)
    check("Char ExAIS contributor x class expected", c.contributor_class_expected, 43.39, 2)
    check("Char ExAIS contributor x class G", c.G_contributor_class, 19.28, 2)
    check("Char ExAIS contributor x class CI low", c.G_contributor_class_ci[0], 12.21, 2)
    check("Char ExAIS contributor x class CI high", c.G_contributor_class_ci[1], 27.69, 2)
    check("Char ExAIS leave-one-out min", c.G_leave_one_contributor_out[0], 13.23, 2)
    check("Char ExAIS leave-one-out max", c.G_leave_one_contributor_out[1], 19.90, 2)


def oracle_curve_calibration():
    o = pd.read_csv(R / "oracle.csv").set_index(["model", "test"]).loc[("Char", "ExAIS")]
    check("Char ExAIS oracle left", o.oracle_left, 930)
    check("Char ExAIS oracle risk %", o.oracle_risk_pct, 31.83, 2)
    check("Char ExAIS recoverable by ranking", o.ranking_recoverable, 68)
    check("Char ExAIS slots for 1% risk", o.slots_for_1pct, 1048)
    f = pd.read_csv(R / "fig3_curve.csv")
    r = lambda t, fr: f[(f.test == t) & (f.fraction.round(4) == fr)].iloc[0]
    check("Fig. 3 Super 10% left", r("Super", 0.1).left, 10)
    check("Fig. 3 Super 10% automated", r("Super", 0.1).automated, 8019)
    check("Fig. 3 ExAIS 10% left", r("ExAIS", 0.1).left, 922)
    check("Fig. 3 ExAIS 10% automated", r("ExAIS", 0.1).automated, 2754)
    check("Fig. 3 ExAIS 30% risk", r("ExAIS", 0.3).confidence_risk_pct, 30.67, 2)
    k = pd.read_csv(R / "calibration.csv").set_index(["model", "test"])
    for t, b0, b1, bal, exp, n99, w99 in (("Super", .0104, .0075, .0083, 21.1, 7887, 9),
                                          ("ExAIS", .2505, .2900, .2866, 233.1, 1053, 272)):
        row = k.loc[("Char", t)]
        check(f"Char {t} Brier raw", row.brier_raw, b0, 4)
        check(f"Char {t} Brier scaled", row.brier_scaled, b1, 4)
        check(f"Char {t} class-balanced Brier", row.brier_class_balanced_scaled, bal, 4)
        check(f"Char {t} expected automated errors", row.expected_errors_automated, exp, 1)
        check(f"Char {t} automated with confidence >= 0.99", row.automated_conf_ge_099, n99)
        check(f"Char {t} wrong with confidence >= 0.99", row.wrong_conf_ge_099, w99)


def summary():
    s = json.loads((R / "summary.json").read_text())
    iv = s["intervals"]
    for key, want in (("Super: Char - Word risk (template)", (-0.41, -0.56, -0.28)),
                      ("ExAIS: Char - Word risk (contributor)", (0.24, -1.09, 1.78)),
                      ("ExAIS: Char risk (template)", (34.15, 31.63, 36.84)),
                      ("ExAIS: Char risk (contributor)", (34.15, 21.67, 45.54)),
                      ("Super: Tuned - Frozen risk (template)", (-0.012, -0.071, 0.023)),
                      ("ExAIS: Blend - Tuned risk (contributor)", (-3.05, -4.90, -1.69)),
                      ("ExAIS: Blend - Word risk (contributor)", (-0.34, -2.04, 1.62))):
        if key not in iv:
            missing.append(key)
            continue
        dp = 3 if "Tuned - Frozen" in key else 2
        for lab, g, w in zip(("point", "CI low", "CI high"), iv[key], want):
            check(f"{key} {lab}", g, w, dp)
    if "rotations" in s:
        for m, (left, lo, hi) in (("Char", (177, 17, 38)), ("Word", (362, 37, 63))):
            r = s["rotations"][m]
            check(f"Rotations {m} automated", r["automated"], 59546)
            check(f"Rotations {m} left", r["left"], left)
            check(f"Rotations {m} fold min", r["fold_range"][0], lo)
            check(f"Rotations {m} fold max", r["fold_range"][1], hi)
        nd = s["near_duplicates"]
        check("Near duplicates removed", nd["removed"], 454)
        check("Near duplicates Char left", nd["Char"]["left"], 17)
        check("Near duplicates automated", nd["Char"]["automated"], 8074)
        check("Near duplicates Word left", nd["Word"]["left"], 55)
        rd = s["repeated_deliveries"]
        for k, v in (("messages", 3976), ("reviews", 180), ("automated", 3796), ("left", 1470)):
            check(f"Repeated deliveries {k}", rd[k], v)
        # 1,470 / 3,796 = 38.7250%; the paper rounds this up to 38.73.
        check("Repeated deliveries risk % (1 dp)", rd["risk_pct"], 38.73, 1)
    sc = s["surface_cues"]
    check("Cue model macro F1 Super", sc["length_digit_web_macroF1_balanced"]["Super"], 0.862, 3)
    check("Cue model macro F1 ExAIS", sc["length_digit_web_macroF1_balanced"]["ExAIS"], 0.555, 3)
    check("Super web messages", sc["Super_web"]["messages"], 865)
    check("Super web spam", sc["Super_web"]["spam"], 864)
    check("ExAIS web messages", sc["ExAIS_web"]["messages"], 141)
    check("ExAIS web spam", sc["ExAIS_web"]["spam"], 83)
    check("Super legit median length", sc["Super_legit_median_length"], 49)
    check("ExAIS legit median length", sc["ExAIS_legit_median_length"], 128)
    for k, v in (("automated_without_web", 2782), ("errors_without_web", 949), ("FP", 606),
                 ("FP_with_digit", 563), ("FN", 392), ("FN_without_digit", 274)):
        check(f"Char ExAIS {k}", sc["Char_ExAIS"][k], v)


def neural_seeds():
    f = R / "neural_runs.csv"
    if not f.exists():
        missing.append("UCI seeds 7 and 73")
        return
    n = pd.read_csv(f).set_index(["train", "model", "test"])
    check("Tuned seed 7 UCI outside", n.loc[("UCI", "Tuned_seed7", "UCI"), "outside"], 2)
    check("Tuned seed 73 UCI outside", n.loc[("UCI", "Tuned_seed73", "UCI"), "outside"], 0)


if __name__ == "__main__":
    for part in (data, size, t23, t4, gains, oracle_curve_calibration, summary, neural_seeds):
        part()
    bad = [c for c in checks if not c[0]]
    for ok, name, got, want in checks:
        if not ok:
            print(f"DIFF  {name}: got {got}, paper {want}")
    print(f"\n{len(checks) - len(bad)} of {len(checks)} checks match the paper.")
    if missing:
        print(f"{len(missing)} checks skipped (run neural.py for Frozen, Tuned and Blend).")
    sys.exit(1 if bad else 0)
