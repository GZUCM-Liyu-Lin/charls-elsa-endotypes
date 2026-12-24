from pathlib import Path
import sys, fitz, re, csv, collections, itertools, math
import numpy as np
import pandas as pd
import os, json
from PIL import Image

w = Path(os.environ["COHORT_EXPORT"])
stats = Path(os.environ["COHORT_STATS"])
if (w / "companion").exists():
    assert len(list((w / "companion").glob("*.png"))) == 4
    for pane in (w / "companion").glob("*.pdf"):
        with fitz.open(pane) as doc:
            assert len(doc) == 1 and len(doc[0].get_text().strip()) > 35

assert len(list((w / "Aggregates").glob("Table_*.csv"))) == 42
for file in (w / "Aggregates").glob("Table_*.csv"):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        r = list(csv.reader(stream))
        assert len(r) > 1 and all(len(v) == len(r[0]) for v in r), file
for group, count in [("values", 24), ("supplement/values", 27)]:
    assert len(list((w / "Replot" / group).glob("*.csv"))) == count
for name in [
    "Graphical_Abstract",
    *[f"Figure{i}" for i in range(1, 7)],
    *[f"FigureS{i}" for i in range(1, 7)],
]:
    q = w / "preview" / (name + (".qa" if name.startswith("FigureS") else ".log"))
    assert not q.read_text(encoding="utf8").strip(), q.name
    with Image.open(q.with_suffix(".png")) as im:
        im.verify()
preview = not (w / "finalfigs/Graphical_Abstract.pdf").is_file()
if preview:
    print("13 previews, 42 tables and figure inputs verified")
    sys.exit(0)
for f in ["tif", "pdf", "png", "svg"]:
    assert len(list((w / "finalfigs").glob("*." + f))) == 13
for tif in (w / "finalfigs").glob("*.tif"):
    with Image.open(tif) as im:
        assert im.mode == "RGB" and tuple(im.info["dpi"]) == (600, 600)
        im.verify()

sys.path.insert(0, str(w / "Replot"))
from graphics import *

A = w / "Aggregates"


def rows(name):
    with open(
        A / ("Table_" + str(name) + ".csv"), encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.reader(f))[1:]


def strip(s):
    return "".join(s.split()).replace("−", "-")


def matches(a, b):
    global ct
    ct += 1
    if strip(a) != strip(b):
        errors.append((a, b))


def present(i, s):
    global ct
    ct += 1
    if strip(s) not in txt[i]:
        errors.append((i, s, "missing in chart"))


def interval(row):
    return fmt(row.hr_vs_P1, row.ci_low, row.ci_high)


errors = []
ct = 0
txt = {}
for i, n in enumerate(
    ["Graphical_Abstract"] + ["Figure" + str(i) for i in range(1, 7)]
):
    f = fitz.open(w / "finalfigs" / (n + ".pdf"))
    txt[i] = strip(f[0].get_text())
    f.close()
for i in (0, 1):
    for s in ["19,988", "8,628", "9,925", "3,281", "8,358", "2,551"]:
        present(i, s)
for i in (0, 4):
    for s in ["4,168", "1,116", "0.890", "0.899"]:
        present(i, s)
for key in ["38.35%", "19.17%", "0.633"]:
    for i in (0, 2):
        present(i, key)
for d in table("centers").itertuples():
    present(2, f"{d.pct:.1f}%")
for v in table("centers").iloc[:4][["z_" + x for x in AX]].values.ravel():
    present(2, signed(v))
for v in table("axes").itertuples():
    present(1, f"{v.spearman_r:.2f}")
for v in table("similarity").itertuples():
    present(2, f"{v.m3_vs_charls_cosine:.3f}")
for j, co in enumerate(CO):
    ref = rows(2 + j)
    for k, e in enumerate(["cmm", "cvd", "heart", "stroke", "diabetes", "mortality"]):
        for i, pr in enumerate(P[1:], 1):
            r = ref[4 * k + i]
            v3 = hr(model(co, e), pr)
            v1 = hr(model(co, e, 1), pr)
            matches(r[1], pr)
            matches(r[-1], fmt(*v3))
            matches(r[4], fmt(*v1))
            present(3, r[-1])
            present(3, f"{v1[0]:.2f}")
            if e in ("cmm", "cvd", "diabetes") and i == 3:
                present(0, r[-1])
for r in sub("primary", cohort="ELSA").itertuples():
    present(3, f"{r.rate_1000py:.2f}")
    present(0, f"{r.rate_1000py:.2f}")
    present(3, f"{r.py:,.1f}")
for r in sub("incidence", event_type="CMM_Incident").itertuples():
    present(3, f"{r.n_at_risk_t:,}")
for i, (co, ep) in enumerate(itertools.product(CO, ["CMM", "CVD"])):
    d = sub("transition", cohort=co, endpoint=ep)
    for k in [1, 3]:
        g = sub(d, model_tier="Model" + str(k)).sort_values("transition_group")
        for j, r in enumerate(g.itertuples()):
            v = rows(4)[4 * i + j]
            matches(f"{r.events_group:,}/{r.n_group:,}", v[2])
            if j > 0:
                matches(fmt(r.hr, r.ci_low, r.ci_high), v[4 + k])
                if k == 3:
                    present(4, v[7])
    for j, m in enumerate(M):
        g = one("discrimination", cohort=co, endpoint=ep, model=m)
        row = rows("S8a")[5 * i + j]
        matches(f"{g.c_index:.4f} ({g.c_ci_low:.4f}–{g.c_ci_high:.4f})", row[3])
        if j > 0:
            val = f"{signed(g.delta_c_vs_M3, 4)} ({signed(g.delta_c_vs_M3_ci_low, 4)}, {signed(g.delta_c_vs_M3_ci_high, 4)})"
            matches(val, row[4])
            present(6, val)
for i, ((g, st), d) in enumerate(
    table("subgroups").groupby(["subgroup", "stratum"], sort=False)
):
    rr = rows("S6a")[i]
    matches(d.iloc[0].label, rr[0])
    matches(f"{d.events_stratum.iloc[0]:,}/{d.n_stratum.iloc[0]:,}", rr[1])
    for j, p in enumerate(P[1:]):
        item = one(d, profile=p)
        matches(interval(item), rr[4 + j])
        present(5, rr[4 + j])
for k, co in enumerate(CO):
    rr = rows("S4c")[6 + 13 * k]
    for i, pr in enumerate(P[1:]):
        v = one("no_condition", cohort=co, profile=pr)
        matches(interval(v), rr[4 + i])
        present(5, rr[4 + i])
    d = sub("sensitivity", cohort=co)
    for i, j in enumerate([1, 4, 5, 7, 9]):
        r = d.iloc[i]
        row = rows("S4c")[j + 13 * k]
        matches(fmt(*hr(r, "P4")), row[-1])
        present(6, row[-1])
        matches(f"{r.events:,}/{r.n:,}", row[2])
    for i, m in enumerate(M[:2]):
        v = one("calibration", cohort=co, model=m)
        rr = rows("S8b")[8 * k + i]
        for j, field in enumerate(["oe_ratio", "cal_slope", "ipcw_brier"]):
            matches(f"{v[field]:.{5 if j == 2 else 3}f}", rr[6 + j])
            present(6, rr[6 + j])
labels = json.loads((w / "Replot/labels.json").read_text(encoding="utf8"))
present(0, labels["six_year"])
present(3, labels["six_year_p4"])
present(3, labels["death_p3"])
for idx in range(1, 7):
    with fitz.open(w / "finalfigs" / f"FigureS{idx}.pdf") as doc:
        txt[idx + 6] = strip(doc[0].get_text())
for i, keys in [
    (7, ["ch_excluded", "el_excluded"]),
    (8, ["agree_long", "ari_boot"]),
    (12, ["young_note", "interaction_q"]),
]:
    for key in keys:
        present(i, labels[key])
for i in [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]:
    assert "9,843" not in txt[i] and "2,694" not in txt[i]
for j, co in enumerate(CO):
    d = pd.read_csv(w / "Replot/supplement/values/cR16_03.csv")
    for ep, ref in [("diabetes", "S4b"), ("cmm", "S4c")]:
        size = len(rows(ref)) // 2
        for code, i in [
            ("G01_", 0),
            ("G02_", 1),
            ("G03_", 2),
            ("G05_", 4),
            ("G07_", 5 + 2 * int(ep == "cmm")),
        ]:
            f = d[
                d.cohort.eq(co)
                & d.endpoint.eq(ep)
                & d.sensitivity_id.str.startswith(code)
            ]
            assert len(f) == 1
            val = fmt(*hr(f.iloc[0], "P4"))
            matches(val, rows(ref)[j * size + i][-1])
            present(9, val)
with (A / "Table_S12b.csv").open(encoding="utf-8-sig", newline="") as f:
    header, *weight_rows = csv.reader(f)
assert header == ["Cohort", "Weighting", "Events / N", "Effective N", "P2 vs P1", "P3 vs P1", "P4 vs P1"]
assert len(weight_rows) == 6
weights = pd.read_csv(stats / "same_sample_weights.csv").set_index(["cohort", "method"], verify_integrity=True)
weight_methods = [
    ("eligible_unweighted", "Unweighted"),
    ("original", "Blood weights"),
    ("capped", "Capped weights"),
]
for j, co in enumerate(CO):
    subset = sub("sensitivity", cohort=co).iloc[5:8]
    assert len(subset) == 3
    for i, r in enumerate(subset.itertuples()):
        v = weight_rows[j * 3 + i]
        method, label = weight_methods[i]
        source = weights.loc[(co, method)]
        assert len(v) == 7
        matches(v[0], co if not i else "")
        matches(v[1], label)
        matches(v[2], f"{source.events:,.0f} / {source.n:,.0f}")
        matches(v[3], f"{source.ess:,.0f}")
        for col, profile in enumerate(("P2", "P3", "P4"), 4):
            matches(v[col], fmt(*hr(source, profile)))
        matches(f"{r.events:,}/{r.n:,}", v[2])
        matches(fmt(r.P4_hr, r.P4_lo, r.P4_hi), v[-1])
        present(6, v[-1])
        present(7, v[-1])
        present(7, v[3])
    strict = rows("S5b")[2 * j]
    present(11, strict[-1])
    present(11, rows("S5a")[4 * j + 1][-2])
for i, r in enumerate(pd.read_csv(stats / "state_standardization.csv").itertuples()):
    row = rows("S12a")[i]
    matches(row[0], r.profile)
    matches(row[1], f"{r.events:,} / {r.n:,}")
    matches(row[2], fmt(r.crude, r.crude_lo, r.crude_hi))
    matches(row[3], fmt(r.standardized, r.standardized_lo, r.standardized_hi))
    present(10, f"{r.crude:.2f}%")
    present(10, f"{r.standardized:.2f}%")
    if i:
        matches(
            row[4],
            fmt(
                r.standardized_difference,
                r.standardized_difference_lo,
                r.standardized_difference_hi,
            ),
        )
        present(10, row[4])
ec_df = pd.read_csv(stats / "exploratory_contrasts.csv")
from statsmodels.stats.multitest import multipletests as _mt
assert np.allclose(ec_df.q_bh4.to_numpy(), _mt(ec_df.p.to_numpy(), method="fdr_bh")[1], atol=1e-12)
for i, r in enumerate(ec_df.itertuples()):
    row = rows("S12c")[i]
    matches(row[1], r.contrast)
    matches(row[3], fmt(r.hr, r.lo, r.hi))
    matches(row[5], f"{r.q_bh4:.5f}")
for i, r in enumerate(pd.read_csv(stats / "routine_increment.csv").itertuples()):
    row = rows("S12d")[i]
    matches(row[2], f"{r.c_routine:.4f}")
    matches(row[3], f"{r.c_profiles:.4f}")
    matches(row[2], rows("S8a")[5 * i + 3][3].split()[0])
    matches(row[3], rows("S8a")[5 * i + 4][3].split()[0])
    v = float(row[4].split()[0].replace("−", "-"))
    assert abs(v - r.delta) < 0.0000501
for lab in ["adj", "six_year"]:
    present(0, labels[lab])
print("CHECKS", ct, "errors", len(errors), errors[:30])
if not errors:
    (stats / "publication_check.json").write_text(
        json.dumps(
            {
                "verified_numerical_comparisons": ct,
                "main_figures": 6,
                "graphical_abstract": 1,
                "supplement_figures": 6,
                "main_tables": 4,
                "supplement_tables": 38,
                "figure_input_tables": 51,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
assert not errors
