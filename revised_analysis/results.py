from pathlib import Path
import os
import numpy as np
import pandas as pd

from study import REV

ROOT = REV
PUB = Path(os.environ["COHORT_EXPORT"])
STATS = Path(os.environ["COHORT_STATS"])
PLOTS = PUB / "Replot"
TABLES = PUB / "Aggregates"
TABLES.mkdir(parents=True, exist_ok=True)
MAP = {
    "b05b": "charls_cif",
    "cR16_01": "endpoints",
    "cR16_02": "glycemia_categories",
    "cR16_03": "glycemia_sensitivity",
    "cR16_04a": "stability_without_hgi",
    "d03a": "subgroups",
    "d03b": "interactions",
    "d03b2": "interaction_terms",
    "d02a": "prediction_concordance",
    "d02b": "prediction_calibration",
    "d02c": "prediction_bins",
    "cSYNC_01": "cmm_holm",
    "cR11_02b": "blood_weights",
}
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
        if k in MAP:
            data = pd.read_csv(STATS / (MAP[k] + ".csv"), low_memory=False)
            if k == "cSYNC_01":
                data = data.rename(
                    columns={
                        "holm_overall": "family_adj_p_or_q",
                        "wald3_p": "wald3_p_raw",
                        **{f"P{i}_holm": f"P{i}_p_holm6_py" for i in range(2, 5)},
                        **{f"P{i}_p": f"P{i}_p_raw" for i in range(2, 5)},
                    }
                )
            if k == "cR11_02b":
                data = data[data.method.isin(["original", "capped"])].copy()
                data["weight_scheme"] = data.cohort.map(
                    {
                        "CHARLS": "4_Official_BloodWeight_CrossSecBenchmark",
                        "ELSA": "4_Official_BloodWeight_w4bldwt_CrossSecBenchmark",
                    }
                )
                data["trimming"] = data.method.map(
                    {"original": "untrimmed", "capped": "trim_1_99"}
                )
            cache[k] = data
            return data
        prefix = {
            "a": "T2A_",
            "b": "T2B_",
            "c": "T2C_",
            "d": "T3_",
            "r": "R2B_",
            "p": "P2B_",
        }[k[0]]
        folder = {
            "a": "phase2a",
            "b": "phase2b",
            "c": "phase2c",
            "d": "phase3",
            "r": "phase2b_reverify",
            "p": "pre2b",
        }[k[0]]
        files = [
            p
            for p in (ROOT / folder).rglob(prefix + k[1:] + "_*.csv")
            if not any(v.startswith("archive") for v in p.parts)
        ]
        assert len(files) == 1, (k, files)
        cache[k] = pd.read_csv(files[0], low_memory=False)
    return cache[k]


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


def base(co, e="cmm", i=3):
    return one(
        "cR16_01",
        cohort=co,
        endpoint=e + "*",
        criterion="CritA*",
        sample_scope="Same_Complete_M3",
        model_spec=mods[i],
    )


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


def pm(co, e, m="M3_plus_Profiles", k="02a", mode=None):
    if mode is None:
        mode = "Internal_Refit" if co == "CHARLS" else "LockedCHARLS_Proj"
    return one(
        "d" + k,
        cohort=co,
        endpoint=e,
        cv_mode=mode,
        window="Full_FU" if co == "CHARLS" or k == "02a" else "W5W6*",
        model=m,
    )


def pred(co, e, m, k="02b"):
    return pm(co, e, m, k)


def cent(mode=0):
    if mode == 0:
        return tab("a05")
    x = tab("a10")
    return x[x.cohort_method.str.startswith("ELSA_M" + str(mode))].reset_index(
        drop=True
    )


def pvals(p, d=3):
    if pd.isna(p):
        return "NE"
    return "<0.001" if p < 0.001 else f"{p:.{d}f}"


def f2(x):
    if pd.isna(x):
        return "NE"
    return f"{x:.2f}"


def hrf(h, l, u, dec=2):
    if not all(np.isfinite([h, l, u])):
        return "NE"
    return f"{h:.{dec}f} ({l:.{dec}f}–{u:.{dec}f})"


def arr(r, i=4):
    return [float(r["P" + str(i) + "_" + k]) for k in ["hr", "lo", "hi"]]


def tr(co, ep, k="Primary_Locked", m="Model3"):
    return sub("d01d", cohort=co, endpoint=ep, spec=k, model_tier=m).sort_values(
        "transition_group"
    )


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


def primary(co):
    return sub("b04a", cohort=co, med_rule_family="1_*").query(
        "starting_state!='Collapsed_Any_1CMD'"
    )


def oneadj(co):
    return one("cSYNC_01", cohort=co, endpoint="cmm", model_spec="Model3_Primary")


def addfile(name):
    if name not in cache:
        if name == "elsa_shortwin_cvd_calibration_brier":
            name = "elsa_cvd_4y_calibration"
        base = ROOT / "phase3_support" if name.startswith("multistate") else STATS
        cache[name] = pd.read_csv(base / (name + ".csv"), low_memory=False)
    return cache[name]


def multi(co, key):
    choices = {
        "1": "T1_0CMD",
        "S": "T1_Sim",
        "2": "T2_",
        "3": "T3_1stCMD_to_CMM_ClockReset",
        "3f": "T3_1stCMD_to_CMM_ClockForward",
        "4": "T4_",
        "5": "T5_",
    }
    a = sub(
        addfile("multistate_reconciled_hrs"),
        cohort=co,
        transition_id=choices[key] + "*",
    )
    assert len(a) == 4
    return a.sort_values("profile")
