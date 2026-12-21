from pathlib import Path
import os, sys, math, re, json
import numpy as np
import pandas as pd

TMP = Path(__file__).resolve().parents[2] / "preview"
PUB = TMP.parent / "finalfigs"
VALUE = Path(__file__).resolve().parent / "values"
CO = ["CHARLS", "ELSA"]
PRO = ["P1", "P2", "P3", "P4"]
AX = ["hgi", "rcii", "epwv", "whtr", "hgs_bmi"]
LAB = ["HGI", "log-RCII", "ePWV", "WHtR", "HGS/BMI"]
ENDS = ["cmm", "cvd", "heart", "stroke", "diabetes", "mortality"]
ELAB = ["CMM", "CVD", "Heart disease", "Stroke", "Diabetes", "All-cause death"]
mods = ["Crude", "Model1", "Model2", "Model3_Primary"]
cache = {}


def tab(k):
    if k not in cache:
        cache[k] = pd.read_csv(VALUE / (k + ".csv"), float_precision="round_trip")
    return cache[k]


def addfile(k):
    return tab(k)


def sub(d, **kw):
    if isinstance(d, str):
        d = tab(d)
    for k, v in kw.items():
        if isinstance(v, list):
            d = d[d[k].isin(v)]
        elif isinstance(v, str) and v.endswith("*"):
            d = d[d[k].str.startswith(v[:-1], na=False)]
        else:
            d = d[d[k] == v]
    return d


def one(d, **kw):
    ds = sub(d, **kw)
    assert len(ds) == 1, (kw, len(ds))
    return ds.iloc[0]


def cmm(co):
    return sub(
        "b01",
        cohort=co,
        med_rule_family="1_*",
        sample_scope="Same_Complete_M3",
        model_spec="Model3_Primary",
    ).sort_values("profile")


def sens(co, num, pr="P4"):
    return one(
        "b06",
        cohort=co,
        sensitivity_id=("S" if co == "CHARLS" else "E") + f"{num:02d}",
        profile=pr,
    )


def gs(co, e, k):
    return one("cR16_03", cohort=co, endpoint=e, sensitivity_id=k + "*")


def hrf(h, l, u, dec=2):
    if not all(np.isfinite([h, l, u])):
        return "NE"
    return f"{h:.{dec}f} ({l:.{dec}f}–{u:.{dec}f})"


def arr(r, i=4):
    return [float(r["P" + str(i) + "_" + k]) for k in ["hr", "lo", "hi"]]


def subgroup(co, ep="CMM", nested=False):
    f = sub("d03a", cohort=co, endpoint=ep)
    if not nested:
        f = f[~f.subgroup.str.contains("Nested")]
    return list(f.groupby(["subgroup", "stratum"], sort=False))


def sglab(st):
    return {
        "1_Age_lt60": "Age <60 years",
        "2_Age_ge60": "Age ≥60 years",
        "1_Male": "Men",
        "2_Female": "Women",
        "1_Rural": "Rural",
        "2_Urban": "Urban",
        "1_Low_Edu": "Lower education",
        "2_MidHigh_Edu": "Middle/higher education",
        "1_NonSmoker": "Not currently smoking",
        "2_CurrentSmoker": "Current smoker",
        "1_0CMD": "No condition",
        "2_DM_only": "Diabetes only",
        "3_Heart_only": "Heart disease only",
        "4_Stroke_only": "Stroke only",
        "1_Stage0_1_Low": "CKM stages 0–1",
        "2_Stage2_MetRenal": "CKM stage 2",
        "2_Stage2_Met": "CKM stage 2",
        "3_Stage3_VeryHigh": "CKM stage 3",
        "1_NoDM": "No diabetes",
        "2_BaselineDM": "Diabetes",
        "2_1CMD": "One condition",
    }[st]


def oneint(co, ep, key):
    return one("d03b", cohort=co, endpoint=ep, subgroup=key)


def genmat(co):
    return (
        sub("d01c", cohort=co)
        .pivot(index="prior_profile", columns="current_profile", values="n_paired_all")
        .loc[PRO, PRO]
        .values.astype(int)
    )
