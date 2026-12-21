import numpy as np
import pandas as pd
from pathlib import Path

STATES = ("1_0CMD", "2_DM_only", "3_Heart_only", "4_Stroke_only")
ENDPOINTS = ("cmm", "cvd", "heart", "stroke", "diabetes", "mortality")
COHORTS = ("CHARLS", "ELSA")
KEY = {"CHARLS": "ID", "ELSA": "idauniq"}
PRIMARY_PROFILE = {"CHARLS": "profile_p4", "ELSA": "profile_m1_local_proj"}
START = {"CHARLS": "start4_CritA", "ELSA": "start4_CritA_Retain_Prior"}
M3 = {"CHARLS": "m3_cov_rawSkip_2med_ok", "ELSA": "m3_cov_rawgate_2med_ok"}
PREFIX = {"CHARLS": "CritA_LiveOnly_", "ELSA": "CritA_Retain_Prior_"}
MODEL_FILE = {
    "CHARLS": "charls_p2b_modeling_9925.csv",
    "ELSA": "elsa_p2b_modeling_path1_3281.csv",
}
PROFILE_FILE = {
    "CHARLS": "charls_phase2a_clustered.csv",
    "ELSA": "elsa_phase2a_path1_clustered.csv",
}
CLUSTER = {"CHARLS": "communityID", "ELSA": "hh4hhid"}


def normalized(index, cohort):
    v = pd.Index(index).astype(str).str.replace(r"\.0$", "", regex=True)
    if not v.str.fullmatch(r"[0-9]+").all():
        raise ValueError("Invalid cohort identifier")
    v = v.str.zfill(12) if cohort == "CHARLS" else v
    if not v.is_unique:
        raise ValueError("Duplicate IDs in cohort")
    return v


def read_indexed(path, cohort):
    key = KEY[cohort]
    d = pd.read_csv(path, dtype={key: str}, low_memory=False).set_index(key)
    d.index = normalized(d.index, cohort)
    return d


def risk_frame(
    frame, cohort, endpoint, time, status, required=(), state=None, model_mask=None
):
    ok = frame[status].isin([0, 1, 2]) & frame[time].gt(0)
    fu = frame.loc[ok].copy()
    take = fu[model_mask or M3[cohort]].eq(1) & fu["cluster_unit_ok"].eq(1)
    if required:
        take &= fu[list(required)].isin([0, 1]).all(axis=1)
    if state:
        take &= fu[state].isin(STATES)
    sample = fu.loc[take].copy()
    if sample[CLUSTER[cohort]].isna().any():
        raise ValueError("Missing sampling unit")
    if not sample[PRIMARY_PROFILE[cohort]].isin([1, 2, 3, 4]).all():
        raise ValueError("Missing or invalid profile")
    if endpoint.startswith("mortality") and sample[status].eq(2).any():
        raise ValueError("Invalid death status")
    return fu, sample


def save_primary(directory, cohort, endpoint, criterion, df, tc, sc, profile):
    if not criterion.startswith("CritA"):
        return
    ep = endpoint.split("_")[0]
    folder = Path(directory) / "risk_sets"
    folder.mkdir(parents=True, exist_ok=True)
    key = KEY[cohort]
    risk = df[[key, tc, sc, profile]].copy()
    risk.columns = [key, "time", "status", "profile"]
    assert normalized(risk[key], cohort).is_unique
    risk.to_csv(folder / f"{cohort}_{ep}.csv", index=False)


def common_frame(df, cohort, endpoint, tc, sc):
    endpoint = endpoint.lower()
    if endpoint == "cmm":
        return risk_frame(df, cohort, endpoint, tc, sc, state=START[cohort])[1]
    if endpoint == "cvd":
        hist = ["base_heart_contemp", "base_stroke_contemp", "base_dm_A_contemp"]
        eligible = df[hist[0]].eq(0) & df[hist[1]].eq(0) & df[hist[2]].isin([0, 1])
        return risk_frame(
            df.loc[eligible], cohort, endpoint, tc, sc, required=[hist[2]]
        )[1]
    raise ValueError("Only CMM and CVD enter the secondary analyses")
