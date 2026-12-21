from __future__ import annotations
from study import REV, raw, RSCRIPT
import json
import subprocess
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sklearn.linear_model import LogisticRegression

P3_DIR = REV / "phase3"
OUT_DIR = P3_DIR / "p3_1_transitions"
PRIV_DIR = P3_DIR / "individual_records"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PRIV_DIR.mkdir(parents=True, exist_ok=True)
from model_core import fit_cox_and_robust_vcov


def wald_chunk_test(
    params: pd.Series, V: pd.DataFrame, terms: list[str]
) -> tuple[float, int, float]:
    b = params.loc[terms].to_numpy(dtype=float)
    Vm = V.loc[terms, terms].to_numpy(dtype=float)
    stat = float(b.T @ np.linalg.solve(Vm, b))
    df_k = len(terms)
    p_val = float(1.0 - chi2.cdf(max(stat, 0.0), df=df_k))
    return (stat, df_k, p_val)


def run_cox_robust(
    df: pd.DataFrame,
    time_col: str,
    ev_col: str,
    xcols: list[str],
    cluster_col: str,
    weights_col: str | None = None,
    penalizer: float = 0.0,
):
    use_cols = [*xcols, time_col, ev_col, cluster_col]
    kw = {"duration_col": time_col, "event_col": ev_col, "cluster_col": cluster_col}
    if weights_col is not None:
        use_cols.append(weights_col)
        kw["weights_col"] = weights_col
        kw["robust"] = True
    fit_df = df[use_cols].copy()
    try:
        cph, V = fit_cox_and_robust_vcov(fit_df, penalizer=penalizer, **kw)
        return (cph, V, {"converged": True, "err": ""})
    except Exception as exc:
        return (None, None, {"converged": False, "err": str(exc)})


AXES = ["hgi", "rcii", "epwv", "whtr", "hgs_bmi"]
PROFILES = ["P1", "P2", "P3", "P4"]
TRANS_CATS = [
    "1_Remained_P1",
    "2_Shifted_into_P1",
    "3_Shifted_out_of_P1",
    "4_Remained_NonP1",
]


def norm_prof(s: pd.Series) -> pd.Series:
    return s.map(
        {
            1: "P1",
            2: "P2",
            3: "P3",
            4: "P4",
            "1": "P1",
            "2": "P2",
            "3": "P3",
            "4": "P4",
            "P1": "P1",
            "P2": "P2",
            "P3": "P3",
            "P4": "P4",
        }
    )


def norm_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace("\\.0$", "", regex=True).str.strip().str.zfill(12)


def strict_3state(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    return pd.Series(
        np.where(num.isin([0, 1]), num.astype(float), np.nan), index=s.index
    )


def contemp_from_harm(e_col: pd.Series, f_col: pd.Series) -> pd.Series:
    e = strict_3state(e_col)
    f = pd.to_numeric(f_col, errors="coerce")
    out = e.copy()
    out = np.where(f.eq(6), 1.0, np.where(f.eq(5), 0.0, out))
    return pd.Series(out, index=e_col.index, dtype=float)


def poisson_rate_ci(events: int, py: float) -> tuple[float, float, float]:
    if py <= 0 or np.isnan(py):
        return (np.nan, np.nan, np.nan)
    rate = events / py * 1000.0
    lo = 0.0 if events == 0 else 0.5 * chi2.ppf(0.025, 2 * events) / py * 1000.0
    hi = 0.5 * chi2.ppf(0.975, 2 * (events + 1)) / py * 1000.0
    return (float(rate), float(lo), float(hi))


def bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    valid = ~np.isnan(arr)
    q = np.full_like(arr, np.nan)
    m = int(valid.sum())
    if m == 0:
        return q.tolist()
    pv = arr[valid]
    order = np.argsort(pv)
    ranks = np.arange(1, m + 1, dtype=float)
    q_ord = np.minimum.accumulate((pv[order] * m / ranks)[::-1])[::-1]
    q_ord = np.clip(q_ord, 0.0, 1.0)
    q_valid = np.empty(m, dtype=float)
    q_valid[order] = q_ord
    q[valid] = q_valid
    return q.tolist()


def assign_locked_profile(
    df: pd.DataFrame, hgi_eq: dict, sex_z: dict, centroids: dict, clip_sd: float = 4.0
) -> tuple[pd.Series, pd.DataFrame]:
    hgi = df["hba1c"] - (hgi_eq["intercept"] + hgi_eq["slope_per_mgdl"] * df["glu"])
    work = pd.DataFrame(
        {
            "hgi": hgi,
            "rcii": df["rcii"],
            "epwv": df["epwv"],
            "whtr": df["whtr"],
            "hgs_bmi": df["hgs_bmi"],
            "female": df["female"],
        },
        index=df.index,
    )
    ok = work[AXES + ["female"]].notna().all(axis=1)
    zdf = pd.DataFrame(index=df.index, columns=[f"z_{a}" for a in AXES], dtype=float)
    for fv, sk in [(0.0, "male"), (1.0, "female")]:
        m = ok & work["female"].eq(fv)
        if not m.any():
            continue
        for a in AXES:
            mu = sex_z[sk][a]["mean"]
            sd = sex_z[sk][a]["sd"]
            zdf.loc[m, f"z_{a}"] = ((work.loc[m, a] - mu) / sd).clip(-clip_sd, clip_sd)
    cmat = np.vstack([centroids[p] for p in PROFILES])
    prof = pd.Series(index=df.index, dtype=object)
    if ok.any():
        Z = zdf.loc[ok, [f"z_{a}" for a in AXES]].to_numpy(dtype=float)
        dists = np.sqrt(((Z[:, None, :] - cmat[None, :, :]) ** 2).sum(axis=2))
        idx = np.argmin(dists, axis=1)
        prof.loc[ok] = [PROFILES[i] for i in idx]
    work["profile"] = prof
    for a in AXES:
        work[f"z_{a}"] = zdf[f"z_{a}"]
    return (prof, work)


def calc_epwv(age: pd.Series, sbp: pd.Series, dbp: pd.Series) -> pd.Series:
    mbp = dbp + 0.4 * (sbp - dbp)
    return (
        9.587
        - 0.402 * age
        + 0.00456 * age**2
        - 2.621e-05 * age**2 * mbp
        + 0.003176 * age * mbp
        - 0.01832 * mbp
    ).where(age.notna() & mbp.notna())


def make_trans_cat(p_start: pd.Series, p_end: pd.Series) -> pd.Series:
    ok = p_start.isin(PROFILES) & p_end.isin(PROFILES)
    res = pd.Series(index=p_start.index, dtype=object)
    res.loc[ok & p_start.eq("P1") & p_end.eq("P1")] = "1_Remained_P1"
    res.loc[ok & p_start.ne("P1") & p_end.eq("P1")] = "2_Shifted_into_P1"
    res.loc[ok & p_start.eq("P1") & p_end.ne("P1")] = "3_Shifted_out_of_P1"
    res.loc[ok & p_start.ne("P1") & p_end.ne("P1")] = "4_Remained_NonP1"
    return res


def smd_calc(
    x: pd.Series, g: pd.Series, w: pd.Series | None = None, binary: bool = False
) -> float:
    df = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "g": g})
    if w is not None:
        df["w"] = pd.to_numeric(w, errors="coerce")
    else:
        df["w"] = 1.0
    df = df.dropna()
    d1 = df[df["g"] == 1]
    d0 = df[df["g"] == 0]
    if len(d1) < 2 or len(d0) < 2:
        return np.nan
    m1 = np.average(d1["x"], weights=d1["w"])
    m0 = np.average(d0["x"], weights=d0["w"])
    if binary:
        v1 = m1 * (1.0 - m1)
        v0 = m0 * (1.0 - m0)
    else:
        v1 = np.average((d1["x"] - m1) ** 2, weights=d1["w"])
        v0 = np.average((d0["x"] - m0) ** 2, weights=d0["w"])
    denom = np.sqrt(0.5 * (v1 + v0))
    return float((m1 - m0) / denom) if denom > 1e-12 else 0.0


def build_charls_w1_w3(params: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    dta_path = raw("charls.dta")
    cols = [
        "ID",
        "wave",
        "communityID",
        "iwy",
        "iwm",
        "age",
        "gender",
        "edu",
        "rural",
        "marry",
        "smoken",
        "drinkl",
        "diabe",
        "hearte",
        "stroke",
        "cancre",
        "hibpe",
        "dyslipe",
        "systo",
        "diasto",
        "lgrip",
        "rgrip",
        "mheight",
        "mwaist",
        "bmi",
        "bl_fasting",
        "bl_glu",
        "bl_hbalc",
        "bl_cho",
        "bl_hdl",
        "bl_ldl",
        "bl_crp",
        "bl_crea",
    ]
    panel = pd.read_stata(dta_path, columns=cols, convert_categoricals=False)
    panel["ID"] = norm_id(panel["ID"])
    panel["female"] = np.where(
        panel["gender"].eq(0), 1.0, np.where(panel["gender"].eq(1), 0.0, np.nan)
    )
    w1 = panel[panel["wave"].eq(1)].drop_duplicates("ID").set_index("ID")
    panel[panel["wave"].eq(2)].drop_duplicates("ID").set_index("ID")
    w3_panel = panel[panel["wave"].eq(3)].drop_duplicates("ID").set_index("ID")
    h_fp = raw("H_CHARLS_D_Data.dta")
    h_cols = [
        "ID",
        "r1iwstat",
        "r2iwstat",
        "r3iwstat",
        "radyear",
        "radmonth",
        "r1cancre",
        "r1cancrf",
        "r1diabe",
        "r1diabf",
        "r1hearte",
        "r1heartf",
        "r1stroke",
        "r1strokf",
        "r2diabe",
        "r2diabf",
        "r2hearte",
        "r2heartf",
        "r2stroke",
        "r2strokf",
        "r2cancre",
        "r2cancrf",
        "r1rxdiab_c",
        "r1rxdiabi",
        "r1rxdiab",
        "r2rxdiab_c",
        "r2rxdiabi",
        "r2rxdiab",
        "r1shlta",
        "r1adla_c",
        "r1tr20",
        "r1ser7",
        "r1orient",
        "r1draw",
        "r1cesd10",
        "raeducl",
        "r1iwy",
        "r1iwm",
        "r2iwy",
        "r2iwm",
        "r3iwy",
        "r3iwm",
    ]
    h = pd.read_stata(h_fp, columns=h_cols, convert_categoricals=False)
    h["ID"] = norm_id(h["ID"])
    h = h.drop_duplicates("ID").set_index("ID")
    w2_zip = raw("CHARLS2013_Dataset.zip")
    with ZipFile(w2_zip) as z:
        w2_raw_cols = ["ID", "da014s1", "da014s2", "da014s3"]
        for k in [3, 4, 7, 8]:
            w2_raw_cols.extend(
                [f"da007_{k}_", f"da007_w2_1_{k}_", f"da007_w2_2_{k}_", f"zda007_{k}_"]
            )
        w2_raw = pd.read_stata(
            BytesIO(z.read("Health_Status_and_Functioning.dta")),
            columns=w2_raw_cols,
            convert_categoricals=False,
        )
        w2_raw["ID"] = norm_id(w2_raw["ID"])
        w2_raw = w2_raw.drop_duplicates("ID").set_index("ID")
    w2_contemp = pd.DataFrame(index=w2_raw.index)
    for dname, k in [("dm", 3), ("cancer", 4), ("heart", 7), ("stroke", 8)]:
        new = w2_raw[f"da007_{k}_"]
        since = w2_raw[f"da007_w2_2_{k}_"]
        pre = w2_raw[f"zda007_{k}_"].eq(1)
        ver = w2_raw[f"da007_w2_1_{k}_"]
        prior_ok = pre & ver.eq(1) | ~pre & ver.eq(2)
        pos = new.eq(1) | since.eq(1) | prior_ok
        neg = (new.eq(2) | since.eq(2) | pre & ver.eq(2) & since.ne(1)) & ~pos
        w2_contemp[f"w2_raw_{dname}"] = np.where(pos, 1.0, np.where(neg, 0.0, np.nan))
    w2_contemp["w2_raw_dm_med"] = (
        w2_raw[["da014s1", "da014s2", "da014s3"]]
        .isin([1, 2, 3])
        .any(axis=1)
        .astype(float)
    )
    p2a_ch = pd.read_csv(
        REV / "phase2a/individual_records/charls_phase2a_clustered.csv",
        low_memory=False,
    )
    p2a_ch["ID"] = norm_id(p2a_ch["ID"])
    p2a_ch = p2a_ch.set_index("ID")
    p2b_ch = pd.read_csv(
        REV / "pre2b/individual_records/charls_p2b_modeling_9925.csv", low_memory=False
    )
    p2b_ch["ID"] = norm_id(p2b_ch["ID"])
    p2b_ch = p2b_ch.set_index("ID")
    w3_check = pd.DataFrame(
        {
            "hba1c": p2a_ch["hba1c_clean"],
            "glu": p2a_ch["glu_clean"],
            "rcii": p2a_ch["rcii"],
            "epwv": p2a_ch["epwv"],
            "whtr": p2a_ch["whtr"],
            "hgs_bmi": p2a_ch["hgs_bmi"],
            "female": p2a_ch["female"],
        },
        index=p2a_ch.index,
    )
    w3_prof_recheck, _ = assign_locked_profile(
        w3_check,
        params["charls_hgi_eq"],
        params["charls_sex_z_params"],
        params["charls_centroids_P1_to_P4"],
        params["clip_sd"],
    )
    match_w3 = (w3_prof_recheck == norm_prof(p2a_ch["profile_p4"])).mean()
    assert match_w3 == 1.0, f"CHARLS W3 locked profile verification failed: {match_w3}"
    df = w1.join(h, how="left").join(w2_contemp, how="left")
    df["w1_age"] = pd.to_numeric(df["age"], errors="coerce").where(
        pd.to_numeric(df["age"], errors="coerce").between(45, 110)
    )
    df["w1_cancer_contemp"] = contemp_from_harm(df["r1cancre"], df["r1cancrf"])
    df["w1_dm_hist_contemp"] = contemp_from_harm(df["r1diabe"], df["r1diabf"])
    df["w1_heart_contemp"] = contemp_from_harm(df["r1hearte"], df["r1heartf"])
    df["w1_stroke_contemp"] = contemp_from_harm(df["r1stroke"], df["r1strokf"])
    rx_dm_w1 = df["r1rxdiab_c"].eq(1) | df["r1rxdiabi"].eq(1) | df["r1rxdiab"].eq(1)
    rx_dm_w1_known0 = (
        df["r1rxdiab_c"].eq(0) & df["r1rxdiabi"].isin([0, np.nan])
        if False
        else df[["r1rxdiab_c", "r1rxdiabi", "r1rxdiab"]].isin([0, 1]).any(axis=1)
        & ~rx_dm_w1
    )
    df["w1_dm_med"] = np.where(rx_dm_w1, 1.0, np.where(rx_dm_w1_known0, 0.0, np.nan))
    fast = df["bl_fasting"].eq(1)
    glu = pd.to_numeric(df["bl_glu"], errors="coerce").where(
        fast & pd.to_numeric(df["bl_glu"], errors="coerce").between(40, 500)
    )
    hba1c = pd.to_numeric(df["bl_hbalc"], errors="coerce").where(
        pd.to_numeric(df["bl_hbalc"], errors="coerce").between(3.5, 18.5)
    )
    cho = pd.to_numeric(df["bl_cho"], errors="coerce").where(
        pd.to_numeric(df["bl_cho"], errors="coerce").between(35, 650)
    )
    hdl = pd.to_numeric(df["bl_hdl"], errors="coerce").where(
        pd.to_numeric(df["bl_hdl"], errors="coerce").between(5, 200)
    )
    ldl = pd.to_numeric(df["bl_ldl"], errors="coerce").where(
        pd.to_numeric(df["bl_ldl"], errors="coerce").between(5, 500)
    )
    rc = (cho - hdl - ldl).where(cho - hdl - ldl > 0)
    crp = pd.to_numeric(df["bl_crp"], errors="coerce").where(
        pd.to_numeric(df["bl_crp"], errors="coerce") > 0
    )
    sbp = pd.to_numeric(df["systo"], errors="coerce").where(
        pd.to_numeric(df["systo"], errors="coerce").between(60, 260)
    )
    dbp = pd.to_numeric(df["diasto"], errors="coerce").where(
        pd.to_numeric(df["diasto"], errors="coerce").between(40, 180)
    )
    vbp = sbp.notna() & dbp.notna() & (sbp > dbp)
    sbp, dbp = (sbp.where(vbp), dbp.where(vbp))
    waist = pd.to_numeric(df["mwaist"], errors="coerce").where(
        pd.to_numeric(df["mwaist"], errors="coerce").between(45, 180)
    )
    height_m = pd.to_numeric(df["mheight"], errors="coerce").where(
        pd.to_numeric(df["mheight"], errors="coerce").between(1.1, 2.2)
    )
    bmi = pd.to_numeric(df["bmi"], errors="coerce").where(
        pd.to_numeric(df["bmi"], errors="coerce").between(12, 65)
    )
    lg = pd.to_numeric(df["lgrip"], errors="coerce").where(
        pd.to_numeric(df["lgrip"], errors="coerce").gt(0)
        & pd.to_numeric(df["lgrip"], errors="coerce").le(90)
    )
    rg = pd.to_numeric(df["rgrip"], errors="coerce").where(
        pd.to_numeric(df["rgrip"], errors="coerce").gt(0)
        & pd.to_numeric(df["rgrip"], errors="coerce").le(90)
    )
    hgs = pd.concat([lg, rg], axis=1).max(axis=1)
    df["w1_glu"] = glu
    df["w1_hba1c"] = hba1c
    df["w1_rcii"] = np.log(rc * crp / 10.0).where(rc.notna() & crp.notna())
    df["w1_epwv"] = calc_epwv(df["w1_age"], sbp, dbp)
    df["w1_whtr"] = (waist / (100.0 * height_m)).where(waist.notna() & height_m.notna())
    df["w1_hgs_bmi"] = (hgs / bmi).where(hgs.notna() & bmi.notna())
    df["w1_bmi"] = bmi
    df["w1_sbp"] = sbp
    df["w1_dbp"] = dbp
    w1_in = pd.DataFrame(
        {
            "hba1c": df["w1_hba1c"],
            "glu": df["w1_glu"],
            "rcii": df["w1_rcii"],
            "epwv": df["w1_epwv"],
            "whtr": df["w1_whtr"],
            "hgs_bmi": df["w1_hgs_bmi"],
            "female": df["female"],
        },
        index=df.index,
    )
    df["profile_w1"], w1_work = assign_locked_profile(
        w1_in,
        params["charls_hgi_eq"],
        params["charls_sex_z_params"],
        params["charls_centroids_P1_to_P4"],
        params["clip_sd"],
    )
    df["w1_hgi"] = w1_work["hgi"]
    df["w1_has_5axes"] = df["profile_w1"].isin(PROFILES)
    w1_dm_pos = (
        df["w1_dm_hist_contemp"].eq(1) | df["w1_dm_med"].eq(1) | (df["w1_hba1c"] >= 6.5)
    )
    w1_dm_neg = (
        df["w1_dm_hist_contemp"].eq(0) & ~df["w1_dm_med"].eq(1) & (df["w1_hba1c"] < 6.5)
    )
    df["w1_dm_A"] = np.where(w1_dm_pos, 1.0, np.where(w1_dm_neg, 0.0, np.nan))
    w1_cnt_pos = (
        df["w1_dm_A"].eq(1).astype(int)
        + df["w1_heart_contemp"].eq(1).astype(int)
        + df["w1_stroke_contemp"].eq(1).astype(int)
    )
    w1_cnt_unk = (
        df["w1_dm_A"].isna().astype(int)
        + df["w1_heart_contemp"].isna().astype(int)
        + df["w1_stroke_contemp"].isna().astype(int)
    )
    df["w1_cmm_A"] = np.where(
        w1_cnt_pos >= 2, 1.0, np.where(w1_cnt_pos + w1_cnt_unk <= 1, 0.0, np.nan)
    )
    df["w1_cvd"] = np.where(
        df["w1_heart_contemp"].eq(1) | df["w1_stroke_contemp"].eq(1),
        1.0,
        np.where(
            df["w1_heart_contemp"].eq(0) & df["w1_stroke_contemp"].eq(0), 0.0, np.nan
        ),
    )
    w2_dm_h = contemp_from_harm(df["r2diabe"], df["r2diabf"])
    w2_dm_r = df["w2_raw_dm"]
    w2_dm_m = df["r2rxdiab_c"].eq(1) | df["r2rxdiabi"].eq(1) | df["w2_raw_dm_med"].eq(1)
    df["w2_dm"] = np.where(
        w2_dm_r.eq(1) | w2_dm_h.eq(1) | w2_dm_m,
        1.0,
        np.where(w2_dm_r.eq(0) | w2_dm_h.eq(0), 0.0, np.nan),
    )
    w2_ht_h = contemp_from_harm(df["r2hearte"], df["r2heartf"])
    df["w2_heart"] = np.where(
        df["w2_raw_heart"].eq(1) | w2_ht_h.eq(1),
        1.0,
        np.where(df["w2_raw_heart"].eq(0) | w2_ht_h.eq(0), 0.0, np.nan),
    )
    w2_st_h = contemp_from_harm(df["r2stroke"], df["r2strokf"])
    df["w2_stroke"] = np.where(
        df["w2_raw_stroke"].eq(1) | w2_st_h.eq(1),
        1.0,
        np.where(df["w2_raw_stroke"].eq(0) | w2_st_h.eq(0), 0.0, np.nan),
    )
    w1_elig = df[
        df["w1_age"].notna() & df["w1_cancer_contemp"].eq(0) & df["w1_has_5axes"]
    ].copy()
    in_w3_iw = w1_elig.index.isin(w3_panel.index) | w1_elig["r3iwstat"].eq(1)
    died_before_w3 = (
        w1_elig["r2iwstat"].eq(5)
        | w1_elig["r3iwstat"].isin([5, 6])
        | w1_elig["radyear"].notna() & (w1_elig["radyear"] <= 2015) & ~in_w3_iw
    )
    in_w3_p2a = w1_elig.index.isin(p2a_ch.index)
    w3_has_blood = w1_elig.index.isin(
        w3_panel[w3_panel["bl_hbalc"].notna() | w3_panel["bl_glu"].notna()].index
    )
    w3_cancer_pos_or_unk = w1_elig.index.isin(
        w3_panel[w3_panel["cancre"].eq(1) | w3_panel["cancre"].isna()].index
    )
    w1_elig = w1_elig.copy()
    w1_elig["w1_female"] = w1_elig["female"]
    w1_elig = w1_elig.drop(columns=[c for c in p2b_ch.columns if c in w1_elig.columns])
    w1_elig = w1_elig.join(p2b_ch, how="left", validate="one_to_one").copy()
    w1_elig["female"] = w1_elig["female"].fillna(w1_elig["w1_female"])
    w1_elig["profile_w3"] = norm_prof(w1_elig["profile_p4"])
    w1_elig["in_w3_iw"] = in_w3_iw.astype(int)
    w1_elig["died_before_w3"] = died_before_w3.astype(int)
    w1_elig["in_w3_paired"] = in_w3_p2a.astype(int)
    w1_elig["w3_has_blood"] = w3_has_blood.astype(int)
    w1_elig["w3_cancer_pos_or_unk"] = w3_cancer_pos_or_unk.astype(int)
    p2a_w3_all = pd.read_csv(
        REV / "phase2a/individual_records/charls_phase2a_w3_all_ge45.csv",
        low_memory=False,
    )
    p2a_w3_all["ID"] = norm_id(p2a_w3_all["ID"])
    p2a_w3_all = p2a_w3_all.set_index("ID")
    w1_elig["w3_cancer_contemp_all"] = p2a_w3_all["base_cancer_contemp"].reindex(
        w1_elig.index
    )
    w1_elig["w3_has_5axes_all"] = p2a_w3_all["has_5axes"].reindex(w1_elig.index)

    def classify_w1_to_w3(r):
        if r["in_w3_paired"] == 1:
            return "Paired_5Axes_Valid"
        if r["died_before_w3"] == 1:
            return "Died_Before_W3"
        if r["in_w3_iw"] == 0:
            return "Alive_or_UnkVital_No_W3_Interview"
        if r["w3_has_blood"] == 0:
            return "W3_Interviewed_No_Blood"
        if r["w3_has_5axes_all"] == 1 and r["w3_cancer_contemp_all"] != 0:
            return "W3_5Axes_Incident_or_Unk_Cancer"
        return "W3_Blood_Incomplete_5Axes_or_NonFast"

    w1_elig["w1_to_w3_status"] = w1_elig.apply(classify_w1_to_w3, axis=1)
    w1_elig["w1_edu_cat"] = np.where(
        w1_elig["raeducl"].eq(1),
        1.0,
        np.where(
            w1_elig["raeducl"].eq(2),
            2.0,
            np.where(w1_elig["raeducl"].eq(3), 3.0, np.nan),
        ),
    )
    w1_elig["w1_rural"] = strict_3state(w1_elig["rural"])
    w1_elig["w1_marry"] = strict_3state(w1_elig["marry"])
    w1_elig["w1_smoke"] = strict_3state(w1_elig["smoken"])
    w1_elig["w1_drink"] = strict_3state(w1_elig["drinkl"])
    w1_elig["w1_srh"] = pd.to_numeric(w1_elig["r1shlta"], errors="coerce")
    w1_elig["w1_adl"] = pd.to_numeric(w1_elig["r1adla_c"], errors="coerce")
    w1_elig["w1_cog"] = (
        pd.to_numeric(w1_elig["r1tr20"], errors="coerce")
        + pd.to_numeric(w1_elig["r1ser7"], errors="coerce")
        + pd.to_numeric(w1_elig["r1orient"], errors="coerce")
        + pd.to_numeric(w1_elig["r1draw"], errors="coerce")
    )
    w1_elig["w1_cesd"] = pd.to_numeric(w1_elig["r1cesd10"], errors="coerce")
    paired = w1_elig[w1_elig["in_w3_paired"] == 1].copy()
    paired["trans_cat"] = make_trans_cat(paired["profile_w1"], paired["profile_w3"])
    paired["end_dm_A"] = strict_3state(paired["base_dm_A_contemp"])
    paired["end_heart"] = strict_3state(paired["base_heart_contemp"])
    paired["end_stroke"] = strict_3state(paired["base_stroke_contemp"])
    paired["cum_dm_A"] = np.where(
        paired["end_dm_A"].eq(1) | paired["w1_dm_A"].eq(1) | paired["w2_dm"].eq(1),
        1.0,
        np.where(paired["end_dm_A"].eq(0) & paired["w1_dm_A"].eq(0), 0.0, np.nan),
    )
    paired["cum_heart"] = np.where(
        paired["end_heart"].eq(1)
        | paired["w1_heart_contemp"].eq(1)
        | paired["w2_heart"].eq(1),
        1.0,
        np.where(
            paired["end_heart"].eq(0) & paired["w1_heart_contemp"].eq(0), 0.0, np.nan
        ),
    )
    paired["cum_stroke"] = np.where(
        paired["end_stroke"].eq(1)
        | paired["w1_stroke_contemp"].eq(1)
        | paired["w2_stroke"].eq(1),
        1.0,
        np.where(
            paired["end_stroke"].eq(0) & paired["w1_stroke_contemp"].eq(0), 0.0, np.nan
        ),
    )
    cum_pos = (
        paired["cum_dm_A"].eq(1).astype(int)
        + paired["cum_heart"].eq(1).astype(int)
        + paired["cum_stroke"].eq(1).astype(int)
    )
    cum_unk = (
        paired["cum_dm_A"].isna().astype(int)
        + paired["cum_heart"].isna().astype(int)
        + paired["cum_stroke"].isna().astype(int)
    )
    paired["cum_cmm_A"] = np.where(
        cum_pos >= 2, 1.0, np.where(cum_pos + cum_unk <= 1, 0.0, np.nan)
    )
    paired["cum_cvd"] = np.where(
        paired["cum_heart"].eq(1) | paired["cum_stroke"].eq(1),
        1.0,
        np.where(paired["cum_heart"].eq(0) & paired["cum_stroke"].eq(0), 0.0, np.nan),
    )
    audit = {
        "cohort": "CHARLS",
        "w1_elig_n": int(len(w1_elig)),
        "paired_n": int(len(paired)),
        "w1_dm_pos_end_dm_neg": int(
            (paired["w1_dm_A"].eq(1) & paired["end_dm_A"].eq(0)).sum()
        ),
        "w2_dm_pos_end_dm_neg": int(
            (paired["w2_dm"].eq(1) & paired["end_dm_A"].eq(0)).sum()
        ),
        "w1_heart_pos_end_heart_neg": int(
            (paired["w1_heart_contemp"].eq(1) & paired["end_heart"].eq(0)).sum()
        ),
        "w2_heart_pos_end_heart_neg": int(
            (paired["w2_heart"].eq(1) & paired["end_heart"].eq(0)).sum()
        ),
        "w1_stroke_pos_end_stroke_neg": int(
            (paired["w1_stroke_contemp"].eq(1) & paired["end_stroke"].eq(0)).sum()
        ),
        "w2_stroke_pos_end_stroke_neg": int(
            (paired["w2_stroke"].eq(1) & paired["end_stroke"].eq(0)).sum()
        ),
        "w1_cmm_pos": int(paired["w1_cmm_A"].eq(1).sum()),
        "w1_cmm_unk": int(paired["w1_cmm_A"].isna().sum()),
        "w2_iw_present_in_paired": int(paired["r2iwstat"].eq(1).sum()),
        "w2_iw_missing_in_paired": int((~paired["r2iwstat"].eq(1)).sum()),
        "w1_to_w3_new_cmm_by_pre2b": int(
            (
                paired["w1_cmm_A"].eq(0) & paired["start4_CritA"].eq("5_Prevalent_CMM")
            ).sum()
        ),
        "w1_to_w3_new_cmm_cum_extra": int(
            (
                paired["cum_cmm_A"].eq(1)
                & ~paired["start4_CritA"].eq("5_Prevalent_CMM")
            ).sum()
        ),
        "w1_to_w3_new_cvd_cum_extra": int(
            (
                paired["cum_cvd"].eq(1)
                & paired["end_heart"].eq(0)
                & paired["end_stroke"].eq(0)
            ).sum()
        ),
    }
    return (w1_elig, paired, audit)


def build_elsa_w2_w4(params: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    n2 = (
        pd.read_stata(
            raw("wave_2_nurse_data_v2.dta"),
            columns=[
                "idauniq",
                "confage",
                "hhage",
                "sex",
                "fastask",
                "fasteli",
                "fasthrs",
                "chol",
                "hdl",
                "ldl",
                "fglu",
                "hscrp",
                "hba1c",
                "sysval",
                "diaval",
                "wstval",
                "htval",
                "bmival",
                "mmgsd1",
                "mmgsd2",
                "mmgsd3",
                "mmgsn1",
                "mmgsn2",
                "mmgsn3",
            ],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
    )
    w2c = (
        pd.read_stata(
            raw("wave_2_core_data_v4.dta"),
            columns=["idauniq", "HeIns", "HeMdb"],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
    )
    w3c = (
        pd.read_stata(
            raw("wave_3_elsa_data_v4.dta"),
            columns=[
                "idauniq",
                "hediadi",
                "hediaan",
                "hediami",
                "hediahf",
                "hediahm",
                "hediaar",
                "hedia95",
                "hediast",
                "heins",
                "hemdb",
            ],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
    )
    he = (
        pd.read_stata(
            raw("h_elsa_g3.dta"),
            columns=[
                "idauniq",
                "ragender",
                "raeducl",
                "hh2hhid",
                "hh4hhid",
                "r2iwstat",
                "r3iwstat",
                "r4iwstat",
                "radyear",
                "r2agey",
                "r3agey",
                "r4agey",
                "r2iwindy",
                "r2iwindm",
                "r4iwindy",
                "r4iwindm",
                "r2cancre",
                "r2cancrf",
                "r2diabe",
                "r2diabf",
                "r2hearte",
                "r2heartf",
                "r2stroke",
                "r2strokf",
                "r3diabe",
                "r3diabf",
                "r3hearte",
                "r3heartf",
                "r3stroke",
                "r3strokf",
                "r2rxdiab",
                "r2rxdiabi",
                "r2rxdiabo",
                "r3rxdiab",
                "r2smoken",
                "r2drink",
                "r2shlt",
                "r2adla",
                "r2iadla",
                "r2tr20",
                "r2cesd",
                "r2mstat",
            ],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
    )
    p2a_el = pd.read_csv(
        REV / "phase2a/individual_records/elsa_phase2a_path1_clustered.csv",
        low_memory=False,
    ).set_index("idauniq")
    p2b_el = pd.read_csv(
        REV / "pre2b/individual_records/elsa_p2b_modeling_path1_3281.csv",
        low_memory=False,
    ).set_index("idauniq")
    p2a_w4_all = pd.read_csv(
        REV / "phase2a/individual_records/elsa_phase2a_w4_all_ge45.csv",
        low_memory=False,
    ).set_index("idauniq")
    w4_check = pd.DataFrame(
        {
            "hba1c": p2a_el["hba1c_clean"],
            "glu": p2a_el["glu_clean"],
            "rcii": p2a_el["rcii"],
            "epwv": p2a_el["epwv"],
            "whtr": p2a_el["whtr"],
            "hgs_bmi": p2a_el["hgs_bmi"],
            "female": p2a_el["female"],
        },
        index=p2a_el.index,
    )
    m1_chk, _ = assign_locked_profile(
        w4_check,
        params["elsa_local_hgi_eq"],
        params["elsa_local_sex_z_params"],
        params["charls_centroids_P1_to_P4"],
        params["clip_sd"],
    )
    m2_chk, _ = assign_locked_profile(
        w4_check,
        params["charls_hgi_eq"],
        params["charls_sex_z_params"],
        params["charls_centroids_P1_to_P4"],
        params["clip_sd"],
    )
    assert (m1_chk == norm_prof(p2a_el["profile_m1_local_proj"])).mean() == 1.0, (
        "ELSA W4 M1 verification failed!"
    )
    assert (
        m2_chk == norm_prof(p2a_el["profile_m2_locked_charls_proj"])
    ).mean() == 1.0, "ELSA W4 M2 verification failed!"
    df = n2.join(he, how="left").join(w2c, how="left").join(w3c, how="left")
    r2age = pd.to_numeric(df["r2agey"], errors="coerce")
    cage = pd.to_numeric(df["confage"], errors="coerce").astype(float)
    w2_age_core_pref = r2age.where(
        r2age.between(45, 95),
        cage.where(cage.between(45, 98), np.where(cage.eq(99), 90.0, np.nan)),
    )
    df["w2_age"] = w2_age_core_pref.where(w2_age_core_pref.between(45, 110))
    df["w2_confage_99_fixed"] = cage.eq(99).astype(int)
    sex_raw = df["ragender"].where(df["ragender"].isin([1, 2]), df["sex"])
    df["female"] = np.where(sex_raw.eq(2), 1.0, np.where(sex_raw.eq(1), 0.0, np.nan))
    df["w2_cancer_contemp"] = contemp_from_harm(df["r2cancre"], df["r2cancrf"])
    df["w2_dm_hist_contemp"] = contemp_from_harm(df["r2diabe"], df["r2diabf"])
    df["w2_heart_contemp"] = contemp_from_harm(df["r2hearte"], df["r2heartf"])
    df["w2_stroke_contemp"] = contemp_from_harm(df["r2stroke"], df["r2strokf"])
    rx_dm_w2 = (
        df["r2rxdiab"].eq(1)
        | df["r2rxdiabi"].eq(1)
        | df["r2rxdiabo"].eq(1)
        | df["HeIns"].eq(1)
        | df["HeMdb"].eq(1)
    )
    rx_dm_w2_no = (df["r2rxdiab"].eq(0) | df["HeIns"].isin([2, -1])) & ~rx_dm_w2
    df["w2_dm_med"] = np.where(rx_dm_w2, 1.0, np.where(rx_dm_w2_no, 0.0, np.nan))
    fast = df["fasteli"].eq(1)
    fglu_mmol = pd.to_numeric(df["fglu"], errors="coerce")
    glu = (fglu_mmol * 18.0182).where(fast & fglu_mmol.gt(0) & fglu_mmol.lt(90))
    glu = glu.where(glu.between(40, 500))
    hba1c = pd.to_numeric(df["hba1c"], errors="coerce")
    hba1c = hba1c.where(hba1c.between(3.5, 18.5))
    chol = pd.to_numeric(df["chol"], errors="coerce").where(
        pd.to_numeric(df["chol"], errors="coerce").gt(0)
        & pd.to_numeric(df["chol"], errors="coerce").lt(90)
    )
    hdl = pd.to_numeric(df["hdl"], errors="coerce").where(
        pd.to_numeric(df["hdl"], errors="coerce").gt(0)
        & pd.to_numeric(df["hdl"], errors="coerce").lt(90)
    )
    ldl = pd.to_numeric(df["ldl"], errors="coerce").where(
        pd.to_numeric(df["ldl"], errors="coerce").gt(0)
        & pd.to_numeric(df["ldl"], errors="coerce").lt(90)
    )
    rc = ((chol - hdl - ldl) * 38.67).where(chol - hdl - ldl > 0)
    crp = pd.to_numeric(df["hscrp"], errors="coerce")
    crp = crp.where(crp.gt(0) & crp.lt(500))
    sbp = pd.to_numeric(df["sysval"], errors="coerce")
    dbp = pd.to_numeric(df["diaval"], errors="coerce")
    sbp = sbp.where(sbp.between(60, 260))
    dbp = dbp.where(dbp.between(40, 180))
    vbp = sbp.notna() & dbp.notna() & (sbp > dbp)
    sbp, dbp = (sbp.where(vbp), dbp.where(vbp))
    waist = pd.to_numeric(df["wstval"], errors="coerce").where(
        pd.to_numeric(df["wstval"], errors="coerce").between(45, 180)
    )
    ht_cm = pd.to_numeric(df["htval"], errors="coerce").where(
        pd.to_numeric(df["htval"], errors="coerce").between(110, 220)
    )
    bmi = pd.to_numeric(df["bmival"], errors="coerce").where(
        pd.to_numeric(df["bmival"], errors="coerce").between(12, 65)
    )
    grip_cols = ["mmgsd1", "mmgsd2", "mmgsd3", "mmgsn1", "mmgsn2", "mmgsn3"]
    g_clean = pd.DataFrame(
        {
            c: pd.to_numeric(df[c], errors="coerce").where(
                pd.to_numeric(df[c], errors="coerce").gt(0)
                & pd.to_numeric(df[c], errors="coerce").le(90)
            )
            for c in grip_cols
        },
        index=df.index,
    )
    hgs = g_clean.max(axis=1)
    df["w2_glu"] = glu
    df["w2_hba1c"] = hba1c
    df["w2_rcii"] = np.log(rc * crp / 10.0).where(rc.notna() & crp.notna())
    df["w2_epwv"] = calc_epwv(df["w2_age"], sbp, dbp)
    df["w2_whtr"] = (waist / ht_cm).where(waist.notna() & ht_cm.notna())
    df["w2_hgs_bmi"] = (hgs / bmi).where(hgs.notna() & bmi.notna())
    df["w2_bmi"] = bmi
    df["w2_sbp"] = sbp
    df["w2_dbp"] = dbp
    w2_in = pd.DataFrame(
        {
            "hba1c": df["w2_hba1c"],
            "glu": df["w2_glu"],
            "rcii": df["w2_rcii"],
            "epwv": df["w2_epwv"],
            "whtr": df["w2_whtr"],
            "hgs_bmi": df["w2_hgs_bmi"],
            "female": df["female"],
        },
        index=df.index,
    )
    df["profile_w2_m1"], w2_work_m1 = assign_locked_profile(
        w2_in,
        params["elsa_local_hgi_eq"],
        params["elsa_local_sex_z_params"],
        params["charls_centroids_P1_to_P4"],
        params["clip_sd"],
    )
    df["profile_w2_m2"], _ = assign_locked_profile(
        w2_in,
        params["charls_hgi_eq"],
        params["charls_sex_z_params"],
        params["charls_centroids_P1_to_P4"],
        params["clip_sd"],
    )
    df["w2_hgi"] = w2_work_m1["hgi"]
    df["w2_has_5axes"] = df["profile_w2_m1"].isin(PROFILES)
    w2_dm_pos = (
        df["w2_dm_hist_contemp"].eq(1) | df["w2_dm_med"].eq(1) | (df["w2_hba1c"] >= 6.5)
    )
    w2_dm_neg = (
        df["w2_dm_hist_contemp"].eq(0) & ~df["w2_dm_med"].eq(1) & (df["w2_hba1c"] < 6.5)
    )
    df["w2_dm_A"] = np.where(w2_dm_pos, 1.0, np.where(w2_dm_neg, 0.0, np.nan))
    w2_cnt_pos = (
        df["w2_dm_A"].eq(1).astype(int)
        + df["w2_heart_contemp"].eq(1).astype(int)
        + df["w2_stroke_contemp"].eq(1).astype(int)
    )
    w2_cnt_unk = (
        df["w2_dm_A"].isna().astype(int)
        + df["w2_heart_contemp"].isna().astype(int)
        + df["w2_stroke_contemp"].isna().astype(int)
    )
    df["w2_cmm_A"] = np.where(
        w2_cnt_pos >= 2, 1.0, np.where(w2_cnt_pos + w2_cnt_unk <= 1, 0.0, np.nan)
    )
    df["w2_cvd"] = np.where(
        df["w2_heart_contemp"].eq(1) | df["w2_stroke_contemp"].eq(1),
        1.0,
        np.where(
            df["w2_heart_contemp"].eq(0) & df["w2_stroke_contemp"].eq(0), 0.0, np.nan
        ),
    )
    w3_dm_h = contemp_from_harm(df["r3diabe"], df["r3diabf"])
    w3_dm_raw_pos = (
        df["hediadi"].eq(1)
        | df["heins"].eq(1)
        | df["hemdb"].eq(1)
        | df["r3rxdiab"].eq(1)
    )
    df["w3_dm"] = np.where(
        w3_dm_h.eq(1) | w3_dm_raw_pos, 1.0, np.where(w3_dm_h.eq(0), 0.0, np.nan)
    )
    w3_ht_h = contemp_from_harm(df["r3hearte"], df["r3heartf"])
    w3_ht_raw_pos = (
        df[["hediaan", "hediami", "hediahf", "hediahm", "hediaar", "hedia95"]]
        .eq(1)
        .any(axis=1)
    )
    df["w3_heart"] = np.where(
        w3_ht_h.eq(1) | w3_ht_raw_pos, 1.0, np.where(w3_ht_h.eq(0), 0.0, np.nan)
    )
    w3_st_h = contemp_from_harm(df["r3stroke"], df["r3strokf"])
    df["w3_stroke"] = np.where(
        w3_st_h.eq(1) | df["hediast"].eq(1), 1.0, np.where(w3_st_h.eq(0), 0.0, np.nan)
    )
    w2_elig = df[
        df["w2_age"].notna() & df["w2_cancer_contemp"].eq(0) & df["w2_has_5axes"]
    ].copy()
    in_w4_iw = w2_elig["r4iwstat"].eq(1) | w2_elig.index.isin(p2a_w4_all.index)
    died_before_w4 = (
        w2_elig["r3iwstat"].eq(5)
        | w2_elig["r4iwstat"].isin([5, 6])
        | w2_elig["radyear"].notna() & (w2_elig["radyear"] <= 2008) & ~in_w4_iw
    )
    in_w4_p2a = w2_elig.index.isin(p2a_el.index)
    w4_nurse_has_blood = (
        p2a_w4_all["hba1c_clean"].notna() | p2a_w4_all["glu_clean"].notna()
    )
    w2_elig = w2_elig.copy()
    w2_elig["w4_in_nurse"] = w2_elig.index.isin(p2a_w4_all.index).astype(int)
    w2_elig["w4_has_blood"] = w4_nurse_has_blood.reindex(
        w2_elig.index, fill_value=False
    ).astype(int)
    w2_elig["w4_cancer_contemp_all"] = p2a_w4_all["base_cancer_contemp"].reindex(
        w2_elig.index
    )
    w4_5ax_all = (
        p2a_w4_all["glu_clean"].notna()
        & p2a_w4_all["hba1c_clean"].notna()
        & p2a_w4_all["rcii_raw"].notna()
        & p2a_w4_all["epwv_core_age"].notna()
        & p2a_w4_all["whtr_raw"].notna()
        & p2a_w4_all["hgs_bmi_raw"].notna()
    )
    w2_elig["w4_has_5axes_all"] = w4_5ax_all.reindex(
        w2_elig.index, fill_value=False
    ).astype(int)
    w2_elig["in_w4_iw"] = in_w4_iw.astype(int)
    w2_elig["died_before_w4"] = died_before_w4.astype(int)
    w2_elig["in_w4_paired"] = in_w4_p2a.astype(int)
    el_pre2b_base = pd.read_csv(
        REV / "pre2b/individual_records/elsa_pre2b_baseline.csv", low_memory=False
    ).set_index("idauniq")
    w2_elig["w2_female"] = w2_elig["female"]
    w2_elig = w2_elig.drop(columns=[c for c in p2b_el.columns if c in w2_elig.columns])
    w2_elig = w2_elig.join(p2b_el, how="left", validate="one_to_one").copy()
    w2_elig["female"] = w2_elig["female"].fillna(w2_elig["w2_female"])
    for bc in ["base_dm_A_contemp", "base_heart_contemp", "base_stroke_contemp"]:
        if bc not in w2_elig.columns:
            w2_elig[bc] = el_pre2b_base[bc].reindex(w2_elig.index)
    w2_elig["profile_w4_m1"] = norm_prof(w2_elig["profile_m1_local_proj"])
    w2_elig["profile_w4_m2"] = norm_prof(w2_elig["profile_m2_locked_charls_proj"])

    def classify_w2_to_w4(r):
        if r["in_w4_paired"] == 1:
            return "Paired_5Axes_Valid"
        if r["died_before_w4"] == 1:
            return "Died_Before_W4"
        if r["in_w4_iw"] == 0:
            return "Alive_or_UnkVital_No_W4_Interview"
        if r["w4_has_blood"] == 0:
            return "W4_Interviewed_No_Nurse_or_No_Blood"
        if r["w4_has_5axes_all"] == 1 and r["w4_cancer_contemp_all"] != 0:
            return "W4_5Axes_Incident_or_Unk_Cancer"
        return "W4_Blood_Incomplete_5Axes_or_NonFast"

    w2_elig["w2_to_w4_status"] = w2_elig.apply(classify_w2_to_w4, axis=1)
    w2_elig["w2_edu_cat"] = pd.to_numeric(w2_elig["raeducl"], errors="coerce").where(
        pd.to_numeric(w2_elig["raeducl"], errors="coerce").isin([1, 2, 3])
    )
    w2_elig["w2_marry"] = np.where(
        pd.to_numeric(w2_elig["r2mstat"], errors="coerce").isin([1, 3]),
        1.0,
        np.where(
            pd.to_numeric(w2_elig["r2mstat"], errors="coerce").isin([4, 5, 7, 8]),
            0.0,
            np.nan,
        ),
    )
    w2_elig["w2_smoke"] = strict_3state(w2_elig["r2smoken"])
    w2_elig["w2_drink"] = strict_3state(w2_elig["r2drink"])
    w2_elig["w2_srh"] = pd.to_numeric(w2_elig["r2shlt"], errors="coerce").where(
        pd.to_numeric(w2_elig["r2shlt"], errors="coerce").between(1, 5)
    )
    w2_elig["w2_adl"] = pd.to_numeric(w2_elig["r2adla"], errors="coerce").where(
        pd.to_numeric(w2_elig["r2adla"], errors="coerce") >= 0
    )
    w2_elig["w2_iadl"] = pd.to_numeric(w2_elig["r2iadla"], errors="coerce").where(
        pd.to_numeric(w2_elig["r2iadla"], errors="coerce") >= 0
    )
    w2_elig["w2_cog"] = pd.to_numeric(w2_elig["r2tr20"], errors="coerce").where(
        pd.to_numeric(w2_elig["r2tr20"], errors="coerce") >= 0
    )
    w2_elig["w2_cesd"] = pd.to_numeric(w2_elig["r2cesd"], errors="coerce").where(
        pd.to_numeric(w2_elig["r2cesd"], errors="coerce") >= 0
    )
    paired = w2_elig[w2_elig["in_w4_paired"] == 1].copy()
    paired["trans_cat"] = make_trans_cat(
        paired["profile_w2_m1"], paired["profile_w4_m1"]
    )
    paired["trans_cat_m2"] = make_trans_cat(
        paired["profile_w2_m2"], paired["profile_w4_m2"]
    )
    paired["end_dm_A"] = strict_3state(paired["base_dm_A_contemp"])
    paired["end_heart"] = strict_3state(paired["base_heart_contemp"])
    paired["end_stroke"] = strict_3state(paired["base_stroke_contemp"])
    paired["cum_dm_A"] = np.where(
        paired["end_dm_A"].eq(1) | paired["w2_dm_A"].eq(1) | paired["w3_dm"].eq(1),
        1.0,
        np.where(paired["end_dm_A"].eq(0) & paired["w2_dm_A"].eq(0), 0.0, np.nan),
    )
    paired["cum_heart"] = np.where(
        paired["end_heart"].eq(1)
        | paired["w2_heart_contemp"].eq(1)
        | paired["w3_heart"].eq(1),
        1.0,
        np.where(
            paired["end_heart"].eq(0) & paired["w2_heart_contemp"].eq(0), 0.0, np.nan
        ),
    )
    paired["cum_stroke"] = np.where(
        paired["end_stroke"].eq(1)
        | paired["w2_stroke_contemp"].eq(1)
        | paired["w3_stroke"].eq(1),
        1.0,
        np.where(
            paired["end_stroke"].eq(0) & paired["w2_stroke_contemp"].eq(0), 0.0, np.nan
        ),
    )
    cum_pos = (
        paired["cum_dm_A"].eq(1).astype(int)
        + paired["cum_heart"].eq(1).astype(int)
        + paired["cum_stroke"].eq(1).astype(int)
    )
    cum_unk = (
        paired["cum_dm_A"].isna().astype(int)
        + paired["cum_heart"].isna().astype(int)
        + paired["cum_stroke"].isna().astype(int)
    )
    paired["cum_cmm_A"] = np.where(
        cum_pos >= 2, 1.0, np.where(cum_pos + cum_unk <= 1, 0.0, np.nan)
    )
    paired["cum_cvd"] = np.where(
        paired["cum_heart"].eq(1) | paired["cum_stroke"].eq(1),
        1.0,
        np.where(paired["cum_heart"].eq(0) & paired["cum_stroke"].eq(0), 0.0, np.nan),
    )
    audit = {
        "cohort": "ELSA",
        "w2_elig_n": int(len(w2_elig)),
        "w2_confage_99_fixed_in_elig": int(w2_elig["w2_confage_99_fixed"].sum()),
        "paired_n": int(len(paired)),
        "w2_dm_pos_end_dm_neg": int(
            (paired["w2_dm_A"].eq(1) & paired["end_dm_A"].eq(0)).sum()
        ),
        "w3_dm_pos_end_dm_neg": int(
            (paired["w3_dm"].eq(1) & paired["end_dm_A"].eq(0)).sum()
        ),
        "w2_heart_pos_end_heart_neg": int(
            (paired["w2_heart_contemp"].eq(1) & paired["end_heart"].eq(0)).sum()
        ),
        "w3_heart_pos_end_heart_neg": int(
            (paired["w3_heart"].eq(1) & paired["end_heart"].eq(0)).sum()
        ),
        "w2_stroke_pos_end_stroke_neg": int(
            (paired["w2_stroke_contemp"].eq(1) & paired["end_stroke"].eq(0)).sum()
        ),
        "w3_stroke_pos_end_stroke_neg": int(
            (paired["w3_stroke"].eq(1) & paired["end_stroke"].eq(0)).sum()
        ),
        "w2_cmm_pos": int(paired["w2_cmm_A"].eq(1).sum()),
        "w2_cmm_unk": int(paired["w2_cmm_A"].isna().sum()),
        "w3_iw_present_in_paired": int(paired["r3iwstat"].eq(1).sum()),
        "w3_iw_missing_in_paired": int((~paired["r3iwstat"].eq(1)).sum()),
        "w2_to_w4_new_cmm_by_pre2b": int(
            (
                paired["w2_cmm_A"].eq(0)
                & paired["start4_CritA_Retain_Prior"].eq("5_Prevalent_CMM")
            ).sum()
        ),
        "w2_to_w4_new_cmm_cum_extra": int(
            (
                paired["cum_cmm_A"].eq(1)
                & ~paired["start4_CritA_Retain_Prior"].eq("5_Prevalent_CMM")
            ).sum()
        ),
        "w2_to_w4_new_cvd_cum_extra": int(
            (
                paired["cum_cvd"].eq(1)
                & paired["end_heart"].eq(0)
                & paired["end_stroke"].eq(0)
            ).sum()
        ),
    }
    return (w2_elig, paired, audit)


def fit_survivor_ipw(
    elig_df: pd.DataFrame, cohort: str
) -> tuple[pd.Series, list[dict], dict]:
    if cohort == "CHARLS":
        surv = elig_df[elig_df["died_before_w3"] == 0].copy()
        y_col = "in_w3_paired"
        _age_c, prof_c, _dm_c, _ht_c, _st_c = (
            "w1_age",
            "profile_w1",
            "w1_dm_A",
            "w1_heart_contemp",
            "w1_stroke_contemp",
        )
        pred_specs = [
            ("w1_age", False),
            ("female", True),
            ("w1_rural", True),
            ("w1_marry", True),
            ("w1_smoke", True),
            ("w1_drink", True),
            ("w1_edu_cat", False),
            ("w1_srh", False),
            ("w1_adl", False),
            ("w1_cog", False),
            ("w1_cesd", False),
            ("w1_hgi", False),
            ("w1_rcii", False),
            ("w1_epwv", False),
            ("w1_whtr", False),
            ("w1_hgs_bmi", False),
            ("w1_dm_A", True),
            ("w1_heart_contemp", True),
            ("w1_stroke_contemp", True),
        ]
    else:
        surv = elig_df[elig_df["died_before_w4"] == 0].copy()
        y_col = "in_w4_paired"
        _age_c, prof_c, _dm_c, _ht_c, _st_c = (
            "w2_age",
            "profile_w2_m1",
            "w2_dm_A",
            "w2_heart_contemp",
            "w2_stroke_contemp",
        )
        pred_specs = [
            ("w2_age", False),
            ("female", True),
            ("w2_marry", True),
            ("w2_smoke", True),
            ("w2_drink", True),
            ("w2_edu_cat", False),
            ("w2_srh", False),
            ("w2_adl", False),
            ("w2_iadl", False),
            ("w2_cog", False),
            ("w2_cesd", False),
            ("w2_hgi", False),
            ("w2_rcii", False),
            ("w2_epwv", False),
            ("w2_whtr", False),
            ("w2_hgs_bmi", False),
            ("w2_dm_A", True),
            ("w2_heart_contemp", True),
            ("w2_stroke_contemp", True),
        ]
    X_parts = []
    for col, is_bin in pred_specs:
        s = pd.to_numeric(surv[col], errors="coerce")
        med = float(s.median()) if s.notna().any() else 0.0
        miss = s.isna().astype(float)
        filled = s.fillna(med)
        if not is_bin:
            sd = float(filled.std(ddof=0))
            filled = (filled - float(filled.mean())) / (sd if sd > 1e-08 else 1.0)
        X_parts.append(filled.rename(col))
        if miss.sum() >= 10:
            X_parts.append(miss.rename(f"{col}_miss"))
    for p in ["P2", "P3", "P4"]:
        X_parts.append((surv[prof_c] == p).astype(float).rename(f"start_{p}"))
    X = pd.concat(X_parts, axis=1)
    y = surv[y_col].astype(int).to_numpy()
    clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    clf.fit(X, y)
    p_hat = np.clip(clf.predict_proba(X)[:, 1], 0.02, 0.98)
    p_marg = float(y.mean())
    sw_raw = np.where(y == 1, p_marg / p_hat, (1.0 - p_marg) / (1.0 - p_hat))
    sw_rem = sw_raw[y == 1]
    lo, hi = np.percentile(sw_rem, [1.0, 99.0])
    sw_trim = sw_raw.copy()
    sw_trim[y == 1] = np.clip(sw_rem, lo, hi)
    sw_trim[y == 1] = sw_trim[y == 1] / sw_trim[y == 1].mean()
    w_rem = sw_trim[y == 1]
    ess = float(w_rem.sum() ** 2 / (w_rem**2).sum())
    rows = []
    for col, is_bin in pred_specs:
        s = pd.to_numeric(surv[col], errors="coerce")
        m_in = float(s[y == 1].mean())
        m_out = float(s[y == 0].mean())
        m_all = float(s.mean())
        smd_unw = smd_calc(s, surv[y_col], None, binary=is_bin)
        d_rem = pd.DataFrame({"x": s[y == 1], "w": w_rem}).dropna()
        d_all = s.dropna()
        if len(d_rem) > 2 and len(d_all) > 2:
            m_w = float(np.average(d_rem["x"], weights=d_rem["w"]))
            sd_all = (
                np.sqrt(m_all * (1 - m_all)) if is_bin else float(d_all.std(ddof=0))
            )
            smd_w_vs_target = float((m_w - m_all) / sd_all) if sd_all > 1e-12 else 0.0
        else:
            m_w, smd_w_vs_target = (np.nan, np.nan)
        rows.append(
            {
                "cohort": cohort,
                "target_survivors_n": int(len(surv)),
                "remeasured_n": int((y == 1).sum()),
                "not_remeasured_alive_n": int((y == 0).sum()),
                "variable": col,
                "is_binary": int(is_bin),
                "miss_pct_survivors": float(s.isna().mean() * 100.0),
                "mean_remeasured_unw": m_in,
                "mean_not_remeasured_alive": m_out,
                "mean_all_survivors_target": m_all,
                "mean_remeasured_ipw": m_w,
                "smd_remeas_vs_notremeas_unw": smd_unw,
                "smd_remeas_ipw_vs_survivors": smd_w_vs_target,
            }
        )
    diag = {
        "cohort": cohort,
        "survivors_n": int(len(surv)),
        "remeasured_n": int((y == 1).sum()),
        "remeasured_pct": float(y.mean() * 100.0),
        "p_hat_min": float(p_hat.min()),
        "p_hat_max": float(p_hat.max()),
        "sw_raw_min": float(sw_rem.min()),
        "sw_raw_max": float(sw_rem.max()),
        "sw_trim_min": float(w_rem.min()),
        "sw_trim_max": float(w_rem.max()),
        "ess": ess,
        "ess_pct": float(ess / len(w_rem) * 100.0),
        "max_abs_smd_unw": float(
            np.nanmax([abs(r["smd_remeas_vs_notremeas_unw"]) for r in rows])
        ),
        "max_abs_smd_ipw_vs_target": float(
            np.nanmax([abs(r["smd_remeas_ipw_vs_survivors"]) for r in rows])
        ),
    }
    w_ser = pd.Series(np.nan, index=elig_df.index, dtype=float)
    w_ser.loc[surv.index[y == 1]] = w_rem
    return (w_ser, rows, diag)


def build_endpoint_cohort(
    paired: pd.DataFrame, cohort: str, endpoint: str, use_cum_window_excl: bool = False
) -> tuple[pd.DataFrame, dict]:
    if cohort == "CHARLS":
        s4_col = "start4_CritA"
        w1_ep = "w1_cmm_A" if endpoint == "cmm" else "w1_cvd"
        t_col = f"CritA_LiveOnly_{endpoint}_time_mid"
        st_col = f"CritA_LiveOnly_{endpoint}_status_mid"
        ex_col = f"CritA_LiveOnly_{endpoint}_excl_reason"
        m3_core = paired["m3_cov_rawSkip_2med_ok"].eq(1) & paired["cluster_unit_ok"].eq(
            1
        )
        prev_ep_w3 = (
            paired[s4_col].eq("5_Prevalent_CMM")
            if endpoint == "cmm"
            else paired["end_heart"].eq(1) | paired["end_stroke"].eq(1)
        )
        unk_ep_w3 = (
            ~paired[s4_col].isin(
                [
                    "1_0CMD",
                    "2_DM_only",
                    "3_Heart_only",
                    "4_Stroke_only",
                    "5_Prevalent_CMM",
                ]
            )
            if endpoint == "cmm"
            else (paired["end_heart"].isna() | paired["end_stroke"].isna())
            & ~prev_ep_w3
        )
        ep_extra_cov_ok = (
            paired[s4_col].isin(
                ["1_0CMD", "2_DM_only", "3_Heart_only", "4_Stroke_only"]
            )
            if endpoint == "cmm"
            else paired["end_dm_A"].isin([0, 1])
        )
    else:
        s4_col = "start4_CritA_Retain_Prior"
        w1_ep = "w2_cmm_A" if endpoint == "cmm" else "w2_cvd"
        t_col = f"CritA_Retain_Prior_{endpoint}_time_mid"
        st_col = f"CritA_Retain_Prior_{endpoint}_status_mid"
        ex_col = f"CritA_Retain_Prior_{endpoint}_excl_reason"
        m3_core = paired["m3_cov_rawgate_2med_ok"].eq(1) & paired["cluster_unit_ok"].eq(
            1
        )
        prev_ep_w3 = (
            paired[s4_col].eq("5_Prevalent_CMM")
            if endpoint == "cmm"
            else paired["end_heart"].eq(1) | paired["end_stroke"].eq(1)
        )
        unk_ep_w3 = (
            ~paired[s4_col].isin(
                [
                    "1_0CMD",
                    "2_DM_only",
                    "3_Heart_only",
                    "4_Stroke_only",
                    "5_Prevalent_CMM",
                ]
            )
            if endpoint == "cmm"
            else (paired["end_heart"].isna() | paired["end_stroke"].isna())
            & ~prev_ep_w3
        )
        ep_extra_cov_ok = (
            paired[s4_col].isin(
                ["1_0CMD", "2_DM_only", "3_Heart_only", "4_Stroke_only"]
            )
            if endpoint == "cmm"
            else paired["end_dm_A"].isin([0, 1])
        )
    df = paired.copy()
    if use_cum_window_excl:
        cum_col = "cum_cmm_A" if endpoint == "cmm" else "cum_cvd"
        prev_end = prev_ep_w3 | df[cum_col].eq(1)
        unk_end = (unk_ep_w3 | df[cum_col].isna()) & ~prev_end
    else:
        prev_end = prev_ep_w3
        unk_end = unk_ep_w3
    excl_start_prev = df[w1_ep].eq(1) & prev_end
    excl_window_inc = ~excl_start_prev & prev_end & df[w1_ep].eq(0)
    excl_prev_start_unk = (
        ~excl_start_prev & ~excl_window_inc & prev_end & df[w1_ep].isna()
    )
    excl_unk_end = ~prev_end & unk_end
    at_risk = ~prev_end & ~unk_end
    valid_fu = (
        at_risk & df[t_col].notna() & (df[t_col] > 0) & df[st_col].isin([0, 1, 2])
    )
    excl_no_fu = at_risk & ~valid_fu
    excl_fu_no_iw = excl_no_fu & df[ex_col].isin(
        ["no_valid_followup", "no_followup_interview", "no_valid_interview"]
    )
    excl_fu_died = excl_no_fu & df[ex_col].astype(str).str.contains(
        "died|death", case=False, na=False
    )
    excl_fu_other = excl_no_fu & ~excl_fu_no_iw & ~excl_fu_died
    m3_ok = valid_fu & m3_core & ep_extra_cov_ok
    excl_cov = valid_fu & ~m3_ok
    flow = {
        "cohort": cohort,
        "endpoint": endpoint.upper(),
        "window_excl_mode": "Cumulative_Window_Sens"
        if use_cum_window_excl
        else "Primary_Locked_Pre2B",
        "paired_5axes_n": int(len(df)),
        "excl_prevalent_at_start": int(excl_start_prev.sum()),
        "excl_incident_during_4yr_window": int(excl_window_inc.sum()),
        "excl_prevalent_at_end_start_unk": int(excl_prev_start_unk.sum()),
        "excl_insufficient_disease_data_end": int(excl_unk_end.sum()),
        "at_risk_after_2nd_assess": int(at_risk.sum()),
        "excl_no_post2nd_fu_total": int(excl_no_fu.sum()),
        "excl_no_post2nd_fu_no_iw": int(excl_fu_no_iw.sum()),
        "excl_no_post2nd_fu_died_or_inv": int(excl_fu_died.sum()),
        "excl_no_post2nd_fu_other": int(excl_fu_other.sum()),
        "valid_followup_n": int(valid_fu.sum()),
        "excl_m3_covariate_missing": int(excl_cov.sum()),
        "final_m3_n": int(m3_ok.sum()),
        "events": int((df.loc[m3_ok, st_col] == 1).sum()),
        "competing_deaths": int((df.loc[m3_ok, st_col] == 2).sum()),
        "censored": int((df.loc[m3_ok, st_col] == 0).sum()),
        "person_years": float(df.loc[m3_ok, t_col].sum()),
    }
    assert (
        flow["paired_5axes_n"]
        - flow["excl_prevalent_at_start"]
        - flow["excl_incident_during_4yr_window"]
        - flow["excl_prevalent_at_end_start_unk"]
        - flow["excl_insufficient_disease_data_end"]
        == flow["at_risk_after_2nd_assess"]
    )
    assert (
        flow["at_risk_after_2nd_assess"] - flow["excl_no_post2nd_fu_total"]
        == flow["valid_followup_n"]
    )
    assert (
        flow["valid_followup_n"] - flow["excl_m3_covariate_missing"]
        == flow["final_m3_n"]
    )
    assert (
        flow["events"] + flow["competing_deaths"] + flow["censored"]
        == flow["final_m3_n"]
    )
    sub = df.loc[m3_ok].copy()
    sub["time_ep"] = sub[t_col].astype(float)
    sub["ev_ep"] = (sub[st_col] == 1).astype(int)
    sub["status_ep"] = sub[st_col].astype(int)
    sub["start4_ep"] = sub[s4_col]
    return (sub, flow)


def prepare_design_matrix(
    df: pd.DataFrame, cohort: str, endpoint: str, model_tier: str
) -> tuple[pd.DataFrame, list[str]]:
    d = df.copy()
    covs: list[str] = []
    if model_tier == "Crude":
        return (d, covs)
    age_col = "age" if cohort == "CHARLS" else "age_core_pref"
    covs.extend([age_col, "female"])
    if model_tier == "Model1":
        return (d, covs)
    for v in [2, 3]:
        cn = f"edu_{v}"
        d[cn] = (d["edu_cat"] == v).astype(float)
        covs.append(cn)
    if cohort == "CHARLS":
        covs.extend(["rural_status", "marry_status", "smoke_cur", "drink_cur"])
    else:
        covs.extend(["marry_status", "smoke_cur", "drink_cur"])
    if model_tier == "Model2":
        return (d, covs)
    if cohort == "CHARLS":
        covs.extend(
            [
                "sbp_clean",
                "dyslip_harm_v2b",
                "med_htn_raw_strict",
                "med_lipid_raw_strict",
                "egfr_clean",
            ]
        )
    else:
        covs.extend(
            [
                "sbp_clean",
                "dyslip_new_harm",
                "med_htn_rawgate_strict",
                "med_lipid_rawgate_strict",
            ]
        )
    if endpoint == "cmm":
        for lv in ["2_DM_only", "3_Heart_only", "4_Stroke_only"]:
            cn = f"s4_{lv}"
            d[cn] = (d["start4_ep"] == lv).astype(float)
            if d[cn].sum() > 0:
                covs.append(cn)
    else:
        d["base_dm_A_cov"] = strict_3state(d["end_dm_A"])
        covs.append("base_dm_A_cov")
    return (d, covs)


def fit_transition_models(
    sub: pd.DataFrame,
    cohort: str,
    endpoint: str,
    trans_col: str = "trans_cat",
    spec_tag: str = "Primary_Locked",
    weight_col: str | None = None,
) -> tuple[list[dict], list[dict]]:
    cluster_col = "communityID" if cohort == "CHARLS" else "hh4hhid"
    tiers = (
        ["Model3_SurvIPW"] if weight_col else ["Crude", "Model1", "Model2", "Model3"]
    )
    rows = []
    overall_rows = []
    stratum_stats = {}
    for tc in TRANS_CATS:
        m = sub[trans_col] == tc
        n_c = int(m.sum())
        ev_c = int(sub.loc[m, "ev_ep"].sum())
        py_c = float(sub.loc[m, "time_ep"].sum())
        rate, rlo, rhi = poisson_rate_ci(ev_c, py_c)
        stratum_stats[tc] = (n_c, ev_c, py_c, rate, rlo, rhi)
    nonref_cats = [tc for tc in TRANS_CATS if tc != "1_Remained_P1"]
    zero_cats = [tc for tc in TRANS_CATS if stratum_stats[tc][1] == 0]
    estimable_nonref = [tc for tc in nonref_cats if stratum_stats[tc][1] > 0]
    ref_events = stratum_stats["1_Remained_P1"][1]
    for tier in tiers:
        base_tier = "Model3" if tier == "Model3_SurvIPW" else tier
        d, covs = prepare_design_matrix(sub, cohort, endpoint, base_tier)
        if ref_events == 0 or len(estimable_nonref) == 0:
            note = f"UNESTIMABLE: ref_events={ref_events}, zero_cats={zero_cats}"
            for tc in TRANS_CATS:
                n_c, ev_c, py_c, rate, rlo, rhi = stratum_stats[tc]
                rows.append(
                    {
                        "cohort": cohort,
                        "endpoint": endpoint.upper(),
                        "spec": spec_tag,
                        "model_tier": tier,
                        "transition_group": tc,
                        "n_group": n_c,
                        "events_group": ev_c,
                        "py_group": py_c,
                        "rate_1000py": rate,
                        "rate_ci_low": rlo,
                        "rate_ci_high": rhi,
                        "n_model": int(len(d)),
                        "events_model": int(d["ev_ep"].sum()),
                        "hr": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "p_pair": np.nan,
                        "overall_df": np.nan,
                        "overall_wald_chi2": np.nan,
                        "overall_wald_p": np.nan,
                        "estimability_note": note,
                    }
                )
            continue
        if len(zero_cats) > 0:
            fit_df = d[d[trans_col].isin(["1_Remained_P1", *estimable_nonref])].copy()
            note = f"Zero-event stratum {zero_cats} reported as HR=NE with exact Poisson rate CI; Cox fit across {len(estimable_nonref) + 1} non-zero strata ({len(estimable_nonref)}-df Wald)"
        else:
            fit_df = d.copy()
            note = "Full 4-category Cox fit (3-df cluster-robust Wald)"
        exp_cols = []
        for tc in estimable_nonref:
            cn = f"tr_{tc}"
            fit_df[cn] = (fit_df[trans_col] == tc).astype(float)
            exp_cols.append(cn)
        use_covs = [c for c in covs if fit_df[c].nunique(dropna=True) > 1]
        xcols = exp_cols + use_covs
        cph, V_rob, diag = run_cox_robust(
            fit_df,
            "time_ep",
            "ev_ep",
            xcols,
            cluster_col,
            weights_col=weight_col,
            penalizer=0.0,
        )
        if not diag["converged"] or V_rob is None or np.isnan(V_rob.to_numpy()).any():
            cph, V_rob, diag = run_cox_robust(
                fit_df,
                "time_ep",
                "ev_ep",
                xcols,
                cluster_col,
                weights_col=weight_col,
                penalizer=0.0001,
            )
            note += f" [penalizer=1e-4; conv={diag['converged']}]"
        if cph is None or V_rob is None:
            raise RuntimeError(
                f"Cox failed in {cohort} {endpoint} {spec_tag} {tier}: {diag['err']}"
            )
        w_stat, w_df, w_p = wald_chunk_test(cph.params_, V_rob, exp_cols)
        if tier in ("Model3", "Model3_SurvIPW") and spec_tag == "Primary_Locked":
            overall_rows.append(
                {
                    "cohort": cohort,
                    "endpoint": endpoint.upper(),
                    "test_type": f"Transition_4Cat_{tier}",
                    "n_model": int(len(fit_df)),
                    "n_full_cohort": int(len(d)),
                    "events_model": int(fit_df["ev_ep"].sum()),
                    "df": int(w_df),
                    "wald_chi2": float(w_stat),
                    "p_raw": float(w_p),
                    "note": note,
                }
            )
        n_c, ev_c, py_c, rate, rlo, rhi = stratum_stats["1_Remained_P1"]
        rows.append(
            {
                "cohort": cohort,
                "endpoint": endpoint.upper(),
                "spec": spec_tag,
                "model_tier": tier,
                "transition_group": "1_Remained_P1",
                "n_group": n_c,
                "events_group": ev_c,
                "py_group": py_c,
                "rate_1000py": rate,
                "rate_ci_low": rlo,
                "rate_ci_high": rhi,
                "n_model": int(len(fit_df)),
                "events_model": int(fit_df["ev_ep"].sum()),
                "hr": 1.0,
                "ci_low": 1.0,
                "ci_high": 1.0,
                "p_pair": np.nan,
                "overall_df": int(w_df),
                "overall_wald_chi2": float(w_stat),
                "overall_wald_p": float(w_p),
                "estimability_note": note,
            }
        )
        for tc in nonref_cats:
            n_c, ev_c, py_c, rate, rlo, rhi = stratum_stats[tc]
            if tc in zero_cats:
                rows.append(
                    {
                        "cohort": cohort,
                        "endpoint": endpoint.upper(),
                        "spec": spec_tag,
                        "model_tier": tier,
                        "transition_group": tc,
                        "n_group": n_c,
                        "events_group": ev_c,
                        "py_group": py_c,
                        "rate_1000py": rate,
                        "rate_ci_low": rlo,
                        "rate_ci_high": rhi,
                        "n_model": int(len(fit_df)),
                        "events_model": int(fit_df["ev_ep"].sum()),
                        "hr": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "p_pair": np.nan,
                        "overall_df": int(w_df),
                        "overall_wald_chi2": float(w_stat),
                        "overall_wald_p": float(w_p),
                        "estimability_note": "NE (0 events in stratum; exact Poisson 95% rate CI reported)",
                    }
                )
            else:
                cn = f"tr_{tc}"
                b = float(cph.params_[cn])
                se = float(np.sqrt(V_rob.loc[cn, cn]))
                hr = float(np.exp(b))
                lo = float(np.exp(b - 1.96 * se))
                hi = float(np.exp(b + 1.96 * se))
                pv = float(2.0 * (1.0 - norm.cdf(abs(b / se))))
                rows.append(
                    {
                        "cohort": cohort,
                        "endpoint": endpoint.upper(),
                        "spec": spec_tag,
                        "model_tier": tier,
                        "transition_group": tc,
                        "n_group": n_c,
                        "events_group": ev_c,
                        "py_group": py_c,
                        "rate_1000py": rate,
                        "rate_ci_low": rlo,
                        "rate_ci_high": rhi,
                        "n_model": int(len(fit_df)),
                        "events_model": int(fit_df["ev_ep"].sum()),
                        "hr": hr,
                        "ci_low": lo,
                        "ci_high": hi,
                        "p_pair": pv,
                        "overall_df": int(w_df),
                        "overall_wald_chi2": float(w_stat),
                        "overall_wald_p": float(w_p),
                        "estimability_note": note,
                    }
                )
    return (rows, overall_rows)


def fit_added_info_test(
    sub: pd.DataFrame,
    cohort: str,
    endpoint: str,
    prior_col: str,
    curr_col: str,
    spec_tag: str = "Primary_M3",
    weight_col: str | None = None,
) -> tuple[list[dict], dict]:
    cluster_col = "communityID" if cohort == "CHARLS" else "hh4hhid"
    d, covs = prepare_design_matrix(sub, cohort, endpoint, "Model3")
    prior_ev = {p: int(d.loc[d[prior_col] == p, "ev_ep"].sum()) for p in PROFILES}
    curr_ev = {p: int(d.loc[d[curr_col] == p, "ev_ep"].sum()) for p in PROFILES}
    prior_n = {p: int((d[prior_col] == p).sum()) for p in PROFILES}
    curr_n = {p: int((d[curr_col] == p).sum()) for p in PROFILES}
    curr_cols = []
    for p in ["P2", "P3", "P4"]:
        cn = f"curr_{p}"
        d[cn] = (d[curr_col] == p).astype(float)
        curr_cols.append(cn)
    prior_cols = []
    for p in ["P2", "P3", "P4"]:
        cn = f"prior_{p}"
        d[cn] = (d[prior_col] == p).astype(float)
        prior_cols.append(cn)
    use_covs = [c for c in covs if d[c].nunique(dropna=True) > 1]
    cph_a, V_a, diag_a = run_cox_robust(
        d,
        "time_ep",
        "ev_ep",
        curr_cols + use_covs,
        cluster_col,
        weights_col=weight_col,
        penalizer=0.0,
    )
    if not diag_a["converged"] or V_a is None:
        cph_a, V_a, diag_a = run_cox_robust(
            d,
            "time_ep",
            "ev_ep",
            curr_cols + use_covs,
            cluster_col,
            weights_col=weight_col,
            penalizer=0.0001,
        )
    curr_only_w, curr_only_df, curr_only_p = wald_chunk_test(
        cph_a.params_, V_a, curr_cols
    )
    pen = 0.0
    cph_b, V_b, diag_b = run_cox_robust(
        d,
        "time_ep",
        "ev_ep",
        curr_cols + prior_cols + use_covs,
        cluster_col,
        weights_col=weight_col,
        penalizer=0.0,
    )
    if not diag_b["converged"] or V_b is None or np.isnan(V_b.to_numpy()).any():
        pen = 0.0001
        cph_b, V_b, diag_b = run_cox_robust(
            d,
            "time_ep",
            "ev_ep",
            curr_cols + prior_cols + use_covs,
            cluster_col,
            weights_col=weight_col,
            penalizer=pen,
        )
    prior_w, prior_df, prior_p = wald_chunk_test(cph_b.params_, V_b, prior_cols)
    curr_adj_w, curr_adj_df, curr_adj_p = wald_chunk_test(cph_b.params_, V_b, curr_cols)
    lr_stat = (
        float(2.0 * (cph_b.log_likelihood_ - cph_a.log_likelihood_))
        if weight_col is None
        else np.nan
    )
    lr_p = (
        float(1.0 - chi2.cdf(max(lr_stat, 0.0), df=3))
        if not np.isnan(lr_stat)
        else np.nan
    )
    detail_rows = []
    for role, cols_list, n_map, ev_map, w_s, w_d, w_p in [
        (
            "Prior_Profile_Given_Current",
            prior_cols,
            prior_n,
            prior_ev,
            prior_w,
            prior_df,
            prior_p,
        ),
        (
            "Current_Profile_Given_Prior",
            curr_cols,
            curr_n,
            curr_ev,
            curr_adj_w,
            curr_adj_df,
            curr_adj_p,
        ),
    ]:
        detail_rows.append(
            {
                "cohort": cohort,
                "endpoint": endpoint.upper(),
                "spec": spec_tag,
                "term_block": role,
                "level": "P1 (Ref)",
                "n_level": n_map["P1"],
                "events_level": ev_map["P1"],
                "n_model": int(len(d)),
                "events_model": int(d["ev_ep"].sum()),
                "hr": 1.0,
                "ci_low": 1.0,
                "ci_high": 1.0,
                "p_pair": np.nan,
                "block_df": int(w_d),
                "block_wald_chi2": float(w_s),
                "block_wald_p": float(w_p),
                "lr_stat_prior_added": lr_stat,
                "lr_p_prior_added": lr_p,
                "curr_only_wald_p": float(curr_only_p),
                "penalizer": pen,
                "converged": bool(diag_b["converged"]),
            }
        )
        for p, cn in zip(["P2", "P3", "P4"], cols_list):
            b = float(cph_b.params_[cn])
            se = float(np.sqrt(V_b.loc[cn, cn]))
            detail_rows.append(
                {
                    "cohort": cohort,
                    "endpoint": endpoint.upper(),
                    "spec": spec_tag,
                    "term_block": role,
                    "level": f"{p} vs P1",
                    "n_level": n_map[p],
                    "events_level": ev_map[p],
                    "n_model": int(len(d)),
                    "events_model": int(d["ev_ep"].sum()),
                    "hr": float(np.exp(b)),
                    "ci_low": float(np.exp(b - 1.96 * se)),
                    "ci_high": float(np.exp(b + 1.96 * se)),
                    "p_pair": float(2.0 * (1.0 - norm.cdf(abs(b / se)))),
                    "block_df": int(w_d),
                    "block_wald_chi2": float(w_s),
                    "block_wald_p": float(w_p),
                    "lr_stat_prior_added": lr_stat,
                    "lr_p_prior_added": lr_p,
                    "curr_only_wald_p": float(curr_only_p),
                    "penalizer": pen,
                    "converged": bool(diag_b["converged"]),
                }
            )
    summary = {
        "cohort": cohort,
        "endpoint": endpoint.upper(),
        "spec": spec_tag,
        "test_type": f"AddedInfo_Prior_Given_Current_{spec_tag}",
        "n_model": int(len(d)),
        "events_model": int(d["ev_ep"].sum()),
        "prior_events_by_P": json.dumps(prior_ev),
        "curr_events_by_P": json.dumps(curr_ev),
        "curr_only_wald_chi2": float(curr_only_w),
        "curr_only_wald_p": float(curr_only_p),
        "prior_added_df": int(prior_df),
        "prior_added_wald_chi2": float(prior_w),
        "prior_added_wald_p": float(prior_p),
        "curr_in_joint_wald_chi2": float(curr_adj_w),
        "curr_in_joint_wald_p": float(curr_adj_p),
        "lr_stat_prior_added": lr_stat,
        "lr_p_prior_added": lr_p,
        "converged": bool(diag_b["converged"]),
    }
    return (detail_rows, summary)


def cross_verify_in_r(r_inputs: dict[str, Path]) -> pd.DataFrame:
    r_script = PRIV_DIR / "_tmp_verify_p3_01.R"
    r_out = PRIV_DIR / "_tmp_verify_p3_01_out.csv"
    lines = [
        "library(survival)",
        "out <- list()",
        "wald_chunk <- function(fit, terms) {",
        "  b <- coef(fit)[terms]",
        "  V <- vcov(fit)[terms, terms, drop=FALSE]",
        "  stat <- as.numeric(t(b) %*% solve(V) %*% b)",
        "  p <- pchisq(stat, df=length(terms), lower.tail=FALSE)",
        "  c(stat=stat, df=length(terms), p=p)",
        "}",
    ]
    idx = 0
    for key, csv_path in r_inputs.items():
        cohort, ep = key.split("__")
        fp_r = csv_path.name
        idx += 1
        lines.append(f"d <- read.csv('{fp_r}')")
        lines.append(
            "covs <- setdiff(names(d), c('time_ep','ev_ep','cluster_id','trans_cat','curr_prof','prior_prof','surv_ipw'))"
        )
        lines.append(
            "d$curr_prof <- factor(d$curr_prof, levels=c('P1','P2','P3','P4'))"
        )
        lines.append(
            "d$prior_prof <- factor(d$prior_prof, levels=c('P1','P2','P3','P4'))"
        )
        lines.append(
            "rhs_ai <- paste(c('curr_prof', 'prior_prof', covs), collapse=' + ')"
        )
        lines.append("f_ai <- as.formula(paste('Surv(time_ep, ev_ep) ~', rhs_ai))")
        lines.append(
            "fit_ai <- coxph(f_ai, data=d, ties='efron', cluster=cluster_id, control=coxph.control(timefix=FALSE))"
        )
        lines.append(
            "w_prior <- wald_chunk(fit_ai, c('prior_profP2','prior_profP3','prior_profP4'))"
        )
        lines.append(
            "w_curr <- wald_chunk(fit_ai, c('curr_profP2','curr_profP3','curr_profP4'))"
        )
        lines.append(
            f"out[[length(out)+1]] <- data.frame(cohort='{cohort}', endpoint='{ep}', test='AddedInfo_Prior_3df', n=nrow(d), events=sum(d$ev_ep), df=w_prior['df'], wald_chi2=w_prior['stat'], wald_p=w_prior['p'])"
        )
        lines.append(
            f"out[[length(out)+1]] <- data.frame(cohort='{cohort}', endpoint='{ep}', test='AddedInfo_Curr_in_Joint_3df', n=nrow(d), events=sum(d$ev_ep), df=w_curr['df'], wald_chi2=w_curr['stat'], wald_p=w_curr['p'])"
        )
        lines.append("ev_tab <- tapply(d$ev_ep, d$trans_cat, sum)")
        lines.append("keep_lv <- names(ev_tab)[ev_tab > 0]")
        lines.append("d_tr <- d[d$trans_cat %in% keep_lv, ]")
        lines.append(
            "lv_ord <- intersect(c('1_Remained_P1','2_Shifted_into_P1','3_Shifted_out_of_P1','4_Remained_NonP1'), keep_lv)"
        )
        lines.append("d_tr$trans_cat <- factor(d_tr$trans_cat, levels=lv_ord)")
        lines.append(
            "covs_tr <- covs[sapply(covs, function(cc) length(unique(d_tr[[cc]])) > 1)]"
        )
        lines.append("rhs_tr <- paste(c('trans_cat', covs_tr), collapse=' + ')")
        lines.append(
            "fit_tr <- coxph(as.formula(paste('Surv(time_ep, ev_ep) ~', rhs_tr)), data=d_tr, ties='efron', cluster=cluster_id, control=coxph.control(timefix=FALSE))"
        )
        lines.append("tr_terms <- paste0('trans_cat', lv_ord[-1])")
        lines.append("w_tr <- wald_chunk(fit_tr, tr_terms)")
        lines.append(
            f"out[[length(out)+1]] <- data.frame(cohort='{cohort}', endpoint='{ep}', test='Transition_M3_Overall', n=nrow(d_tr), events=sum(d_tr$ev_ep), df=w_tr['df'], wald_chi2=w_tr['stat'], wald_p=w_tr['p'])"
        )
    out_r = r_out.name
    lines.append(f"write.csv(do.call(rbind, out), '{out_r}', row.names=FALSE)")
    r_script.write_text("\n".join(lines), encoding="utf-8")
    res = subprocess.run(
        [str(RSCRIPT), "--vanilla", r_script.name],
        cwd=r_script.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        raise RuntimeError("R verification failed")
    df_r = pd.read_csv(r_out)
    r_script.unlink(missing_ok=True)
    r_out.unlink(missing_ok=True)
    return df_r


def main() -> None:
    params = json.loads(
        (REV / "phase2a/phase2a_locked_parameters.json").read_text(encoding="utf-8")
    )
    ch_elig, ch_paired, ch_audit = build_charls_w1_w3(params)
    el_elig, el_paired, el_audit = build_elsa_w2_w4(params)
    ch_ipw, ch_bal_rows, ch_ipw_diag = fit_survivor_ipw(ch_elig, "CHARLS")
    el_ipw, el_bal_rows, el_ipw_diag = fit_survivor_ipw(el_elig, "ELSA")
    ch_paired["surv_ipw"] = ch_ipw.reindex(ch_paired.index)
    el_paired["surv_ipw"] = el_ipw.reindex(el_paired.index)
    waterfall_rows = []
    for cname, elig_df, status_col, audit_d in [
        ("CHARLS", ch_elig, "w1_to_w3_status", ch_audit),
        ("ELSA", el_elig, "w2_to_w4_status", el_audit),
    ]:
        vc = elig_df[status_col].value_counts()
        tot = len(elig_df)
        for st, cnt in vc.items():
            waterfall_rows.append(
                {
                    "cohort": cname,
                    "stage": "Window_Start_to_End_Attrition",
                    "category": st,
                    "n": int(cnt),
                    "pct_of_start_5axes": float(cnt / tot * 100.0),
                }
            )
    ep_flows = []
    paired_cohorts: dict[tuple[str, str], pd.DataFrame] = {}
    paired_cohorts_cum: dict[tuple[str, str], pd.DataFrame] = {}
    for cname, pdf in [("CHARLS", ch_paired), ("ELSA", el_paired)]:
        for ep in ["cmm", "cvd"]:
            sub, fl = build_endpoint_cohort(pdf, cname, ep, use_cum_window_excl=False)
            paired_cohorts[cname, ep] = sub
            ep_flows.append(fl)
            sub_cum, fl_cum = build_endpoint_cohort(
                pdf, cname, ep, use_cum_window_excl=True
            )
            paired_cohorts_cum[cname, ep] = sub_cum
            ep_flows.append(fl_cum)
    pd.DataFrame(waterfall_rows).to_csv(
        OUT_DIR / "T3_01a_window_attrition_waterfall.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(ep_flows).to_csv(
        OUT_DIR / "T3_01a2_endpoint_riskset_flow.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([ch_audit, el_audit]).to_csv(
        OUT_DIR / "T3_01a3_cross_window_disease_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(ch_bal_rows + el_bal_rows).to_csv(
        OUT_DIR / "T3_01b_survivor_selection_balance.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame([ch_ipw_diag, el_ipw_diag]).to_csv(
        OUT_DIR / "T3_01b2_survivor_ipw_diagnostics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    mat_rows = []
    for cname, pdf, p_start_c, p_end_c in [
        ("CHARLS", ch_paired, "profile_w1", "profile_w3"),
        ("ELSA", el_paired, "profile_w2_m1", "profile_w4_m1"),
    ]:
        cmm_sub = paired_cohorts[cname, "cmm"]
        cvd_sub = paired_cohorts[cname, "cvd"]
        tot_p = len(pdf)
        for ps in PROFILES:
            row_tot = int((pdf[p_start_c] == ps).sum())
            for pe in PROFILES:
                n_all = int(((pdf[p_start_c] == ps) & (pdf[p_end_c] == pe)).sum())
                m_cmm = (cmm_sub[p_start_c] == ps) & (cmm_sub[p_end_c] == pe)
                n_cmm = int(m_cmm.sum())
                ev_cmm = int(cmm_sub.loc[m_cmm, "ev_ep"].sum())
                py_cmm = float(cmm_sub.loc[m_cmm, "time_ep"].sum())
                r_cmm, rlo_cmm, rhi_cmm = poisson_rate_ci(ev_cmm, py_cmm)
                m_cvd = (cvd_sub[p_start_c] == ps) & (cvd_sub[p_end_c] == pe)
                n_cvd = int(m_cvd.sum())
                ev_cvd = int(cvd_sub.loc[m_cvd, "ev_ep"].sum())
                py_cvd = float(cvd_sub.loc[m_cvd, "time_ep"].sum())
                r_cvd, rlo_cvd, rhi_cvd = poisson_rate_ci(ev_cvd, py_cvd)
                mat_rows.append(
                    {
                        "cohort": cname,
                        "prior_profile": ps,
                        "current_profile": pe,
                        "p1_transition_group": make_trans_cat(
                            pd.Series([ps]), pd.Series([pe])
                        ).iloc[0],
                        "n_paired_all": n_all,
                        "row_pct_of_prior": float(n_all / row_tot * 100.0)
                        if row_tot > 0
                        else np.nan,
                        "pct_of_all_paired": float(n_all / tot_p * 100.0),
                        "cmm_m3_n": n_cmm,
                        "cmm_m3_events": ev_cmm,
                        "cmm_m3_py": py_cmm,
                        "cmm_rate_1000py": r_cmm,
                        "cmm_rate_ci_low": rlo_cmm,
                        "cmm_rate_ci_high": rhi_cmm,
                        "cvd_m3_n": n_cvd,
                        "cvd_m3_events": ev_cvd,
                        "cvd_m3_py": py_cvd,
                        "cvd_rate_1000py": r_cvd,
                        "cvd_rate_ci_low": rlo_cvd,
                        "cvd_rate_ci_high": rhi_cvd,
                    }
                )
    pd.DataFrame(mat_rows).to_csv(
        OUT_DIR / "T3_01c_transition_4x4_matrix.csv", index=False, encoding="utf-8-sig"
    )
    t4_rows = []
    p3a_overall_tests = []
    for cname in ["CHARLS", "ELSA"]:
        for ep in ["cmm", "cvd"]:
            sub = paired_cohorts[cname, ep]
            r_prim, ov_prim = fit_transition_models(
                sub, cname, ep, "trans_cat", "Primary_Locked", None
            )
            t4_rows.extend(r_prim)
            p3a_overall_tests.extend(
                [x for x in ov_prim if x["test_type"] == "Transition_4Cat_Model3"]
            )
            r_ipw, _ = fit_transition_models(
                sub, cname, ep, "trans_cat", "Primary_Locked", "surv_ipw"
            )
            t4_rows.extend(r_ipw)
            sub_cum = paired_cohorts_cum[cname, ep]
            if len(sub_cum) != len(sub):
                r_cum, _ = fit_transition_models(
                    sub_cum, cname, ep, "trans_cat", "Sens_CumWindowExcl", None
                )
                t4_rows.extend([x for x in r_cum if x["model_tier"] == "Model3"])
            if cname == "ELSA":
                r_m2, _ = fit_transition_models(
                    sub, cname, ep, "trans_cat_m2", "Sens_FullyLockedCHARLS_M2", None
                )
                t4_rows.extend([x for x in r_m2 if x["model_tier"] == "Model3"])
    ai_detail_rows = []
    ai_summary_rows = []
    r_inputs: dict[str, Path] = {}
    for cname, p_prior, p_curr in [
        ("CHARLS", "profile_w1", "profile_w3"),
        ("ELSA", "profile_w2_m1", "profile_w4_m1"),
    ]:
        cluster_col = "communityID" if cname == "CHARLS" else "hh4hhid"
        for ep in ["cmm", "cvd"]:
            sub = paired_cohorts[cname, ep]
            det_p, sum_p = fit_added_info_test(
                sub, cname, ep, p_prior, p_curr, "Primary_M3", None
            )
            ai_detail_rows.extend(det_p)
            ai_summary_rows.append(sum_p)
            p3a_overall_tests.append(
                {
                    "cohort": cname,
                    "endpoint": ep.upper(),
                    "test_type": "AddedInfo_Prior_Given_Current_M3",
                    "n_model": sum_p["n_model"],
                    "n_full_cohort": sum_p["n_model"],
                    "events_model": sum_p["events_model"],
                    "df": sum_p["prior_added_df"],
                    "wald_chi2": sum_p["prior_added_wald_chi2"],
                    "p_raw": sum_p["prior_added_wald_p"],
                    "note": f"Prior 4-level profile added to Current 4-level profile + M3 covs (prior events={sum_p['prior_events_by_P']})",
                }
            )
            det_ipw, sum_ipw = fit_added_info_test(
                sub, cname, ep, p_prior, p_curr, "SurvIPW_M3", "surv_ipw"
            )
            ai_detail_rows.extend(det_ipw)
            ai_summary_rows.append(sum_ipw)
            if cname == "ELSA":
                det_m2, sum_m2 = fit_added_info_test(
                    sub,
                    cname,
                    ep,
                    "profile_w2_m2",
                    "profile_w4_m2",
                    "Sens_FullyLockedCHARLS_M2",
                    None,
                )
                ai_detail_rows.extend(det_m2)
                ai_summary_rows.append(sum_m2)
            d_r, covs_r = prepare_design_matrix(sub, cname, ep, "Model3")
            use_covs_r = [c for c in covs_r if d_r[c].nunique(dropna=True) > 1]
            r_df = pd.DataFrame(
                {
                    "time_ep": d_r["time_ep"],
                    "ev_ep": d_r["ev_ep"],
                    "cluster_id": d_r[cluster_col],
                    "trans_cat": d_r["trans_cat"],
                    "curr_prof": d_r[p_curr],
                    "prior_prof": d_r[p_prior],
                    "surv_ipw": d_r["surv_ipw"],
                }
            )
            for cc in use_covs_r:
                r_df[cc] = d_r[cc].astype(float)
            priv_fp = PRIV_DIR / f"p3_01_paired_{cname.lower()}_{ep}_m3.csv"
            r_df.to_csv(priv_fp, index=True, encoding="utf-8-sig")
            r_inputs[f"{cname}__{ep.upper()}"] = priv_fp
    r_ver = cross_verify_in_r(r_inputs)
    r_ver.to_csv(
        OUT_DIR / "T3_01f_r_coxph_cross_verification.csv",
        index=False,
        encoding="utf-8-sig",
    )
    p3a_df = pd.DataFrame(p3a_overall_tests)
    p3a_df["family_id"] = "P3_A_FourYear_Transitions"
    p3a_df["q_bh_p3a"] = bh_fdr(p3a_df["p_raw"].tolist())
    p3a_df["pass_bh_005"] = p3a_df["q_bh_p3a"] < 0.05
    q_map = {
        (r["cohort"], r["endpoint"], r["test_type"]): r["q_bh_p3a"]
        for _, r in p3a_df.iterrows()
    }
    ai_sum_df = pd.DataFrame(ai_summary_rows)
    ai_sum_df["q_bh_p3a"] = [
        q_map.get(
            (r["cohort"], r["endpoint"], "AddedInfo_Prior_Given_Current_M3"), np.nan
        )
        if r["spec"] == "Primary_M3"
        else np.nan
        for _, r in ai_sum_df.iterrows()
    ]
    t4_df = pd.DataFrame(t4_rows)
    t4_df["q_bh_p3a"] = [
        q_map.get((r["cohort"], r["endpoint"], "Transition_4Cat_Model3"), np.nan)
        if r["spec"] == "Primary_Locked" and r["model_tier"] == "Model3"
        else np.nan
        for _, r in t4_df.iterrows()
    ]
    t4_df.to_csv(
        OUT_DIR / "T3_01d_table4_transitions_cmm_cvd.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(ai_detail_rows).to_csv(
        OUT_DIR / "T3_01e_prior_profile_added_info_detail.csv",
        index=False,
        encoding="utf-8-sig",
    )
    ai_sum_df.to_csv(
        OUT_DIR / "T3_01e2_prior_profile_added_info_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    p3a_df.to_csv(
        OUT_DIR / "T3_01g_family_P3A_bh_fdr.csv", index=False, encoding="utf-8-sig"
    )
    ch_paired.to_csv(
        PRIV_DIR / "p3_01_charls_w1_w3_paired_full.csv", encoding="utf-8-sig"
    )
    el_paired.to_csv(
        PRIV_DIR / "p3_01_elsa_w2_w4_paired_full.csv", encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
