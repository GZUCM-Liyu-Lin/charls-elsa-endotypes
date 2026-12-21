from paths import locations
from model_core import fit_cox_and_robust_vcov
import numpy as np
from cohort_rules import common_frame
import pandas as pd
from scipy.stats import chi2, norm

PROFILES = ["P1", "P2", "P3", "P4"]


def norm_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace("\\.0$", "", regex=True).str.strip().str.zfill(12)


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


def strict_3state(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    return pd.Series(
        np.where(num.isin([0, 1]), num.astype(float), np.nan), index=s.index
    )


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
    qv = np.empty(m, dtype=float)
    qv[order] = q_ord
    q[valid] = qv
    return q.tolist()


def wald_chunk(
    params: pd.Series, V: pd.DataFrame, terms: list[str]
) -> tuple[float, int, float]:
    b = params.loc[terms].to_numpy(dtype=float)
    Vm = V.loc[terms, terms].to_numpy(dtype=float)
    stat = float(b.T @ np.linalg.solve(Vm, b))
    p = float(1.0 - chi2.cdf(max(stat, 0.0), df=len(terms)))
    return (stat, len(terms), p)


def run_cox_safe(
    df: pd.DataFrame,
    time_col: str,
    ev_col: str,
    xcols: list[str],
    cluster_col: str,
    entry_col: str | None = None,
    penalizer: float = 0.0,
):
    use_cols = list(
        dict.fromkeys(
            [*xcols, time_col, ev_col, cluster_col, *([entry_col] if entry_col else [])]
        )
    )
    fit_df = df[use_cols].dropna().copy()
    kw = {"duration_col": time_col, "event_col": ev_col, "cluster_col": cluster_col}
    if entry_col is not None:
        kw["entry_col"] = entry_col
    try:
        cph, V = fit_cox_and_robust_vcov(fit_df, penalizer=penalizer, **kw)
        return (cph, V, True, "")
    except Exception as exc:
        return (None, None, False, str(exc))


def load_full_cohorts() -> tuple[pd.DataFrame, pd.DataFrame]:
    ch = pd.read_csv(
        REV / "pre2b/individual_records/charls_p2b_modeling_9925.csv", low_memory=False
    )
    ch["ID"] = norm_id(ch["ID"])
    ch = ch.set_index("ID").copy()
    ch["prof"] = norm_prof(ch["profile_p4"])
    ch["age_use"] = ch["age"].astype(float)
    ch["cluster_id"] = ch["communityID"].astype(str)
    ch["base_dm_A"] = strict_3state(ch["base_dm_A_contemp"])
    ch["base_heart"] = strict_3state(ch["base_heart_contemp"])
    ch["base_stroke"] = strict_3state(ch["base_stroke_contemp"])
    htn_ch = (
        (ch["sbp_clean"] >= 140)
        | (ch["dbp_clean"] >= 90)
        | ch["med_htn_raw_strict"].eq(1)
    )
    high_met_ch = (
        htn_ch
        | ch["base_dm_A"].eq(1)
        | ch["dyslip_harm_v2b"].eq(1)
        | (ch["egfr_clean"] < 60)
    )
    vhigh_ch = (ch["egfr_clean"] < 30) | (ch["age_use"] >= 65) & htn_ch & ch[
        "base_dm_A"
    ].eq(1)
    ch["ckm_proxy"] = np.where(
        vhigh_ch,
        "3_Stage3_VeryHigh",
        np.where(high_met_ch, "2_Stage2_MetRenal", "1_Stage0_1_Low"),
    )
    ch["age_grp"] = np.where(ch["age_use"] < 60, "1_Age_lt60", "2_Age_ge60")
    ch["sex_grp"] = np.where(ch["female"].eq(0), "1_Male", "2_Female")
    ch["rural_grp"] = np.where(ch["rural_status"].eq(1), "1_Rural", "2_Urban")
    ch["edu_grp"] = np.where(ch["edu_cat"].eq(1), "1_Low_Edu", "2_MidHigh_Edu")
    ch["smoke_grp"] = np.where(ch["smoke_cur"].eq(0), "1_NonSmoker", "2_CurrentSmoker")
    ch["cmd01_grp"] = ch["start4_CritA"].map(
        {
            "1_0CMD": "1_0CMD",
            "2_DM_only": "2_1CMD",
            "3_Heart_only": "2_1CMD",
            "4_Stroke_only": "2_1CMD",
        }
    )
    ch["dm_grp"] = ch["base_dm_A"].map({0.0: "1_NoDM", 1.0: "2_BaselineDM"})
    el = (
        pd.read_csv(
            REV / "pre2b/individual_records/elsa_p2b_modeling_path1_3281.csv",
            low_memory=False,
        )
        .set_index("idauniq")
        .copy()
    )
    el_b = pd.read_csv(
        REV / "pre2b/individual_records/elsa_pre2b_baseline.csv", low_memory=False
    ).set_index("idauniq")
    for bc in ["base_dm_A_contemp", "base_heart_contemp", "base_stroke_contemp"]:
        if bc not in el.columns:
            el[bc] = el_b[bc].reindex(el.index)
    el["prof"] = norm_prof(el["profile_m1_local_proj"])
    el["age_use"] = el["age_core_pref"].astype(float)
    el["cluster_id"] = el["hh4hhid"].astype(str)
    el["base_dm_A"] = strict_3state(el["base_dm_A_contemp"])
    el["base_heart"] = strict_3state(el["base_heart_contemp"])
    el["base_stroke"] = strict_3state(el["base_stroke_contemp"])
    htn_el = (
        (el["sbp_clean"] >= 140)
        | (el["dbp_clean"] >= 90)
        | el["med_htn_rawgate_strict"].eq(1)
    )
    high_met_el = htn_el | el["base_dm_A"].eq(1) | el["dyslip_new_harm"].eq(1)
    vhigh_el = (el["age_use"] >= 65) & htn_el & el["base_dm_A"].eq(1)
    el["ckm_proxy"] = np.where(
        vhigh_el,
        "3_Stage3_VeryHigh",
        np.where(high_met_el, "2_Stage2_Met", "1_Stage0_1_Low"),
    )
    el["age_grp"] = np.where(el["age_use"] < 60, "1_Age_lt60", "2_Age_ge60")
    el["sex_grp"] = np.where(el["female"].eq(0), "1_Male", "2_Female")
    el["edu_grp"] = np.where(el["edu_cat"].eq(1), "1_Low_Edu", "2_MidHigh_Edu")
    el["smoke_grp"] = np.where(el["smoke_cur"].eq(0), "1_NonSmoker", "2_CurrentSmoker")
    el["cmd01_grp"] = el["start4_CritA_Retain_Prior"].map(
        {
            "1_0CMD": "1_0CMD",
            "2_DM_only": "2_1CMD",
            "3_Heart_only": "2_1CMD",
            "4_Stroke_only": "2_1CMD",
        }
    )
    el["dm_grp"] = el["base_dm_A"].map({0.0: "1_NoDM", 1.0: "2_BaselineDM"})
    return (ch, el)


def get_m3_frame(df: pd.DataFrame, cohort: str, endpoint: str) -> pd.DataFrame:
    if cohort == "CHARLS":
        t_col = f"CritA_LiveOnly_{endpoint}_time_mid"
        st_col = f"CritA_LiveOnly_{endpoint}_status_mid"

        s4_col = "start4_CritA"
    else:
        t_col = f"CritA_Retain_Prior_{endpoint}_time_mid"
        st_col = f"CritA_Retain_Prior_{endpoint}_status_mid"

        s4_col = "start4_CritA_Retain_Prior"
    sub = common_frame(df, cohort, endpoint, t_col, st_col)
    sub["time_ep"] = sub[t_col].astype(float)
    sub["status_ep"] = sub[st_col].astype(int)
    sub["ev_ep"] = (sub["status_ep"] == 1).astype(int)
    sub["start4_use"] = sub[s4_col]
    for p in ["P2", "P3", "P4"]:
        sub[f"prof_{p}"] = (sub["prof"] == p).astype(float)
    for v in [2, 3]:
        sub[f"edu_{v}"] = (sub["edu_cat"] == v).astype(float)
    for lv in ["2_DM_only", "3_Heart_only", "4_Stroke_only"]:
        sub[f"s4_{lv}"] = (sub["start4_use"] == lv).astype(float)
    return sub


def base_m3_covs(cohort: str, endpoint: str) -> list[str]:
    if cohort == "CHARLS":
        covs = [
            "age_use",
            "female",
            "edu_2",
            "edu_3",
            "rural_status",
            "marry_status",
            "smoke_cur",
            "drink_cur",
            "sbp_clean",
            "dyslip_harm_v2b",
            "egfr_clean",
            "med_htn_raw_strict",
            "med_lipid_raw_strict",
        ]
    else:
        covs = [
            "age_use",
            "female",
            "edu_2",
            "edu_3",
            "marry_status",
            "smoke_cur",
            "drink_cur",
            "sbp_clean",
            "dyslip_new_harm",
            "med_htn_rawgate_strict",
            "med_lipid_rawgate_strict",
        ]
    if endpoint == "cmm":
        covs.extend(["s4_2_DM_only", "s4_3_Heart_only", "s4_4_Stroke_only"])
    else:
        covs.append("base_dm_A")
    return covs


def run_subgroup_analysis(
    ch: pd.DataFrame, el: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    strata_rows = []
    int_overall_rows = []
    int_detail_rows = []
    for cohort, df_full in [("CHARLS", ch), ("ELSA", el)]:
        for ep in ["cmm", "cvd"]:
            sub = get_m3_frame(df_full, cohort, ep)
            covs_base = base_m3_covs(cohort, ep)
            print(
                f"[SUBGROUPS {cohort} {ep.upper()}] N={len(sub)}, events={int(sub['ev_ep'].sum())}"
            )
            if ep == "cmm":
                sg_defs = [
                    (
                        "Age_Group",
                        "age_grp",
                        ["1_Age_lt60", "2_Age_ge60"],
                        True,
                        "Retains continuous age in strata & full model",
                    ),
                    (
                        "Sex",
                        "sex_grp",
                        ["1_Male", "2_Female"],
                        True,
                        "Drops female in strata",
                    ),
                    *(
                        [
                            (
                                "Residence",
                                "rural_grp",
                                ["1_Rural", "2_Urban"],
                                True,
                                "CHARLS only",
                            )
                        ]
                        if cohort == "CHARLS"
                        else []
                    ),
                    (
                        "Education",
                        "edu_grp",
                        ["1_Low_Edu", "2_MidHigh_Edu"],
                        True,
                        "Retains edu_3 inside Mid/High stratum",
                    ),
                    (
                        "Current_Smoking",
                        "smoke_grp",
                        ["1_NonSmoker", "2_CurrentSmoker"],
                        True,
                        "Drops smoke_cur in strata",
                    ),
                    (
                        "Baseline_Start4",
                        "start4_use",
                        ["1_0CMD", "2_DM_only", "3_Heart_only", "4_Stroke_only"],
                        True,
                        "9-df start4 interaction merged ONCE from 2B into P3_C (no double-counting)",
                    ),
                    (
                        "CKM_Proxy",
                        "ckm_proxy",
                        [
                            "1_Stage0_1_Low",
                            "2_Stage2_MetRenal"
                            if cohort == "CHARLS"
                            else "2_Stage2_Met",
                            "3_Stage3_VeryHigh",
                        ],
                        True,
                        "6-df metabolic/renal CKM proxy",
                    ),
                    (
                        "Baseline_CMD_0vs1_Nested",
                        "cmd01_grp",
                        ["1_0CMD", "2_1CMD"],
                        False,
                        "Nested 3-df binary collapse of start4 (excluded from primary P3_C BH-FDR denominator to avoid double-counting start4; sensitivity BH-FDR also shown)",
                    ),
                ]
            else:
                sg_defs = [
                    (
                        "Age_Group",
                        "age_grp",
                        ["1_Age_lt60", "2_Age_ge60"],
                        True,
                        "Retains continuous age in strata & full model",
                    ),
                    (
                        "Sex",
                        "sex_grp",
                        ["1_Male", "2_Female"],
                        True,
                        "Drops female in strata",
                    ),
                    *(
                        [
                            (
                                "Residence",
                                "rural_grp",
                                ["1_Rural", "2_Urban"],
                                True,
                                "CHARLS only",
                            )
                        ]
                        if cohort == "CHARLS"
                        else []
                    ),
                    (
                        "Education",
                        "edu_grp",
                        ["1_Low_Edu", "2_MidHigh_Edu"],
                        True,
                        "Retains edu_3 inside Mid/High stratum",
                    ),
                    (
                        "Current_Smoking",
                        "smoke_grp",
                        ["1_NonSmoker", "2_CurrentSmoker"],
                        True,
                        "Drops smoke_cur in strata",
                    ),
                    (
                        "Baseline_Diabetes_A",
                        "dm_grp",
                        ["1_NoDM", "2_BaselineDM"],
                        True,
                        "3-df interaction with baseline Crit A diabetes",
                    ),
                    (
                        "CKM_Proxy",
                        "ckm_proxy",
                        [
                            "1_Stage0_1_Low",
                            "2_Stage2_MetRenal"
                            if cohort == "CHARLS"
                            else "2_Stage2_Met",
                            "3_Stage3_VeryHigh",
                        ],
                        True,
                        "6-df metabolic/renal CKM proxy",
                    ),
                ]
            for sg_name, sg_col, levels, in_primary_fdr, sg_note in sg_defs:
                for lv in levels:
                    ds = sub[sub[sg_col] == lv].copy()
                    n_s = int(len(ds))
                    ev_s = int(ds["ev_ep"].sum())
                    py_s = float(ds["time_ep"].sum())
                    ev_by_p = {
                        p: int(ds.loc[ds["prof"] == p, "ev_ep"].sum()) for p in PROFILES
                    }
                    n_by_p = {p: int((ds["prof"] == p).sum()) for p in PROFILES}
                    py_by_p = {
                        p: float(ds.loc[ds["prof"] == p, "time_ep"].sum())
                        for p in PROFILES
                    }
                    zero_ps = [p for p in PROFILES if ev_by_p[p] == 0]
                    est_nonref = [p for p in ["P2", "P3", "P4"] if ev_by_p[p] > 0]
                    use_covs = [c for c in covs_base if ds[c].nunique(dropna=True) > 1]
                    if sg_name == "Baseline_CMD_0vs1_Nested" and lv == "2_1CMD":
                        use_covs = [c for c in use_covs if c != "s4_2_DM_only"]
                    if sg_name == "Education" and lv == "2_MidHigh_Edu":
                        use_covs = [c for c in use_covs if c != "edu_2"]
                    cph_s, V_s, ok_s, pen_s, note_s = (None, None, False, 0.0, "")
                    w_stat, w_df, w_p = (np.nan, np.nan, np.nan)
                    if (
                        n_by_p["P1"] < 5
                        or ev_by_p["P1"] == 0
                        or len(est_nonref) == 0
                        or (ev_s < 5)
                    ):
                        note_s = f"UNESTIMABLE/SPARSE stratum (P1={ev_by_p['P1']}/{n_by_p['P1']}, total_ev={ev_s}, zero_profiles={zero_ps})"
                    else:
                        fit_ds = ds[ds["prof"].isin(["P1", *est_nonref])].copy()
                        exp_c = [f"prof_{p}" for p in est_nonref]
                        use_covs_f = [
                            c for c in use_covs if fit_ds[c].nunique(dropna=True) > 1
                        ]
                        cph_s, V_s, ok_s, err_s = run_cox_safe(
                            fit_ds,
                            "time_ep",
                            "ev_ep",
                            exp_c + use_covs_f,
                            "cluster_id",
                            penalizer=0.0,
                        )
                        if not ok_s:
                            clean_covs = [
                                c
                                for c in use_covs_f
                                if not (
                                    set(fit_ds[c].dropna().unique()).issubset(
                                        {0.0, 1.0}
                                    )
                                    and int(fit_ds.loc[fit_ds[c] == 1.0, "ev_ep"].sum())
                                    == 0
                                )
                            ]
                            cph_s, V_s, ok_s, err_s = run_cox_safe(
                                fit_ds,
                                "time_ep",
                                "ev_ep",
                                exp_c + clean_covs,
                                "cluster_id",
                                penalizer=0.0,
                            )
                            if ok_s:
                                note_s = f"OK unpenalized (dropped 0-event binary nuisance covs: {set(use_covs_f) - set(clean_covs)})"
                        if not ok_s:
                            note_s = f"UNESTIMABLE_UNPENALIZED ({err_s})"
                        elif V_s is not None:
                            w_stat, w_df, w_p = wald_chunk(cph_s.params_, V_s, exp_c)
                            if not note_s:
                                note_s = (
                                    f"OK ({w_df}-df Wald)"
                                    if len(zero_ps) == 0
                                    else f"Partial ({w_df}-df Wald; zero-event profiles={zero_ps} set NE)"
                                )
                    for p in PROFILES:
                        rt, rlo, rhi = poisson_rate_ci(ev_by_p[p], py_by_p[p])
                        if p == "P1":
                            hr, lo, hi, pp = (
                                (1.0, 1.0, 1.0, np.nan)
                                if ok_s
                                else (np.nan, np.nan, np.nan, np.nan)
                            )
                        elif ok_s and p in est_nonref:
                            cn = f"prof_{p}"
                            b = float(cph_s.params_[cn])
                            se = float(np.sqrt(V_s.loc[cn, cn]))
                            hr, lo, hi = (
                                float(np.exp(b)),
                                float(np.exp(b - 1.96 * se)),
                                float(np.exp(b + 1.96 * se)),
                            )
                            pp = float(2.0 * (1.0 - norm.cdf(abs(b / se))))
                        else:
                            hr, lo, hi, pp = (np.nan, np.nan, np.nan, np.nan)
                        strata_rows.append(
                            {
                                "cohort": cohort,
                                "endpoint": ep.upper(),
                                "subgroup": sg_name,
                                "stratum": lv,
                                "n_stratum": n_s,
                                "events_stratum": ev_s,
                                "py_stratum": py_s,
                                "profile": p,
                                "n_profile": n_by_p[p],
                                "events_profile": ev_by_p[p],
                                "py_profile": py_by_p[p],
                                "rate_1000py": rt,
                                "rate_ci_low": rlo,
                                "rate_ci_high": rhi,
                                "hr_vs_P1": hr,
                                "ci_low": lo,
                                "ci_high": hi,
                                "p_pair": pp,
                                "stratum_overall_df": w_df,
                                "stratum_overall_wald_p": w_p,
                                "penalizer": pen_s,
                                "note": note_s,
                            }
                        )
                di = sub.copy()
                covs_i = list(covs_base)
                mod_dummies = []
                if sg_name == "Age_Group":
                    di["mod_ge60"] = (di[sg_col] == "2_Age_ge60").astype(float)
                    mod_dummies = [("Age_ge60_vs_lt60", "mod_ge60")]
                    covs_i.append("mod_ge60")
                elif sg_name == "Sex":
                    mod_dummies = [("Female_vs_Male", "female")]
                elif sg_name == "Residence":
                    di["mod_urban"] = (di["rural_status"] == 0).astype(float)
                    covs_i = [c if c != "rural_status" else "mod_urban" for c in covs_i]
                    mod_dummies = [("Urban_vs_Rural", "mod_urban")]
                elif sg_name == "Education":
                    di["mod_midhigh"] = di["edu_cat"].isin([2, 3]).astype(float)
                    covs_i = [c for c in covs_i if c != "edu_2"] + ["mod_midhigh"]
                    mod_dummies = [("MidHigh_vs_LowEdu", "mod_midhigh")]
                elif sg_name == "Current_Smoking":
                    mod_dummies = [("CurrentSmoker_vs_Non", "smoke_cur")]
                elif sg_name == "Baseline_Start4":
                    mod_dummies = [
                        ("DM_only_vs_0CMD", "s4_2_DM_only"),
                        ("Heart_only_vs_0CMD", "s4_3_Heart_only"),
                        ("Stroke_only_vs_0CMD", "s4_4_Stroke_only"),
                    ]
                elif sg_name == "Baseline_CMD_0vs1_Nested":
                    di["mod_1cmd"] = (di[sg_col] == "2_1CMD").astype(float)
                    mod_dummies = [("1CMD_vs_0CMD", "mod_1cmd")]
                elif sg_name == "Baseline_Diabetes_A":
                    mod_dummies = [("BaselineDM_vs_NoDM", "base_dm_A")]
                elif sg_name == "CKM_Proxy":
                    s2_lv = levels[1]
                    s3_lv = levels[2]
                    di["mod_ckm2"] = (di[sg_col] == s2_lv).astype(float)
                    di["mod_ckm3"] = (di[sg_col] == s3_lv).astype(float)
                    covs_i.extend(["mod_ckm2", "mod_ckm3"])
                    mod_dummies = [
                        ("Stage2_vs_Stage0_1", "mod_ckm2"),
                        ("Stage3_vs_Stage0_1", "mod_ckm3"),
                    ]
                all_zero_cells = []
                for lv in levels:
                    for p in PROFILES:
                        m_cell = (di[sg_col] == lv) & (di["prof"] == p)
                        c_n = int(m_cell.sum())
                        c_ev = int(di.loc[m_cell, "ev_ep"].sum())
                        if c_ev == 0:
                            all_zero_cells.append(f"{p}x{lv}({c_ev}/{c_n})")
                int_terms = []
                for m_lbl, m_col in mod_dummies:
                    for p in ["P2", "P3", "P4"]:
                        tn = f"int_{p}_x_{m_col}"
                        di[tn] = di[f"prof_{p}"] * di[m_col]
                        cell_ev = int(di.loc[di[tn] == 1.0, "ev_ep"].sum())
                        cell_n = int((di[tn] == 1.0).sum())
                        int_terms.append((p, m_lbl, tn, cell_n, cell_ev))
                exp_main = ["prof_P2", "prof_P3", "prof_P4"]
                int_col_names = [t[2] for t in int_terms]
                use_covs_i = [
                    c
                    for c in list(dict.fromkeys(covs_i))
                    if di[c].nunique(dropna=True) > 1
                ]
                xcols_i = exp_main + use_covs_i + int_col_names
                cph_i, V_i, ok_i, err_i = (None, None, False, "")
                if len(all_zero_cells) > 0:
                    est_status = f"NE_ZERO_EVENT_CELLS_IN_4xL: {all_zero_cells}; full {len(int_col_names)}-df unpenalized interaction NE (sparse cells)"
                else:
                    cph_i, V_i, ok_i, err_i = run_cox_safe(
                        di, "time_ep", "ev_ep", xcols_i, "cluster_id", penalizer=0.0
                    )
                    est_status = (
                        "ESTIMABLE_UNPENALIZED"
                        if ok_i
                        else f"UNESTIMABLE_UNPENALIZED: {err_i}"
                    )
                if ok_i and V_i is not None:
                    w_i, df_i, p_i = wald_chunk(cph_i.params_, V_i, int_col_names)
                    for p, m_lbl, tn, cn_i, cev_i in int_terms:
                        b = float(cph_i.params_[tn])
                        se = float(np.sqrt(V_i.loc[tn, tn]))
                        int_detail_rows.append(
                            {
                                "cohort": cohort,
                                "endpoint": ep.upper(),
                                "subgroup": sg_name,
                                "profile_contrast": f"{p} vs P1",
                                "modifier_contrast": m_lbl,
                                "cell_n": cn_i,
                                "cell_events": cev_i,
                                "interaction_hr_ratio": float(np.exp(b)),
                                "ci_low": float(np.exp(b - 1.96 * se)),
                                "ci_high": float(np.exp(b + 1.96 * se)),
                                "p_term": float(2.0 * (1.0 - norm.cdf(abs(b / se)))),
                                "overall_df": int(df_i),
                                "overall_wald_p": float(p_i),
                                "status": est_status,
                            }
                        )
                else:
                    w_i, df_i, p_i = (np.nan, len(int_col_names), np.nan)
                    for p, m_lbl, tn, cn_i, cev_i in int_terms:
                        int_detail_rows.append(
                            {
                                "cohort": cohort,
                                "endpoint": ep.upper(),
                                "subgroup": sg_name,
                                "profile_contrast": f"{p} vs P1",
                                "modifier_contrast": m_lbl,
                                "cell_n": cn_i,
                                "cell_events": cev_i,
                                "interaction_hr_ratio": np.nan,
                                "ci_low": np.nan,
                                "ci_high": np.nan,
                                "p_term": np.nan,
                                "overall_df": int(df_i),
                                "overall_wald_p": np.nan,
                                "status": est_status,
                            }
                        )
                int_overall_rows.append(
                    {
                        "cohort": cohort,
                        "endpoint": ep.upper(),
                        "subgroup": sg_name,
                        "in_primary_P3C_fdr": bool(in_primary_fdr),
                        "n_model": int(len(di)),
                        "events_model": int(di["ev_ep"].sum()),
                        "expected_df": len(int_col_names),
                        "wald_df": int(df_i) if ok_i else np.nan,
                        "wald_chi2": float(w_i) if ok_i else np.nan,
                        "p_int_raw": float(p_i) if ok_i else np.nan,
                        "sparse_zero_cells": "; ".join(all_zero_cells)
                        if all_zero_cells
                        else "None",
                        "estimability_status": est_status,
                        "note": sg_note,
                    }
                )
                if len(all_zero_cells) > 0:
                    if sg_name == "CKM_Proxy":
                        d_sub = di[di[sg_col].isin(levels[:2])].copy()
                        d_sub["mod_s2"] = (d_sub[sg_col] == levels[1]).astype(float)
                        c_sub = [
                            c
                            for c in use_covs_i
                            if c not in ("mod_ckm2", "mod_ckm3")
                            and d_sub[c].nunique(dropna=True) > 1
                        ] + ["mod_s2"]
                        t_sub = []
                        for p in ["P2", "P3", "P4"]:
                            tn = f"int_{p}_x_s2"
                            d_sub[tn] = d_sub[f"prof_{p}"] * d_sub["mod_s2"]
                            t_sub.append(tn)
                        cph_r, V_r, ok_r, err_r = run_cox_safe(
                            d_sub,
                            "time_ep",
                            "ev_ep",
                            exp_main + c_sub + t_sub,
                            "cluster_id",
                            penalizer=0.0,
                        )
                        if ok_r and V_r is not None:
                            wr, dfr, pr = wald_chunk(cph_r.params_, V_r, t_sub)
                            int_overall_rows.append(
                                {
                                    "cohort": cohort,
                                    "endpoint": ep.upper(),
                                    "subgroup": "CKM_Proxy_Stage01_vs_Stage2_Restricted",
                                    "in_primary_P3C_fdr": False,
                                    "n_model": int(len(d_sub)),
                                    "events_model": int(d_sub["ev_ep"].sum()),
                                    "expected_df": 3,
                                    "wald_df": int(dfr),
                                    "wald_chi2": float(wr),
                                    "p_int_raw": float(pr),
                                    "sparse_zero_cells": "Stage 3 excluded (zero-event cell)",
                                    "estimability_status": "RESTRICTED_COMPANION_UNPENALIZED",
                                    "note": "Unpenalized 3-df companion restricted to populated CKM Stage 0-1 vs Stage 2 (excludes sparse Stage 3 without ad-hoc merging)",
                                }
                            )
                    elif sg_name == "Age_Group" and cohort == "ELSA" and (ep == "cmm"):
                        d_sub = di[di["prof"].isin(["P1", "P2", "P4"])].copy()
                        c_sub = [
                            c for c in use_covs_i if d_sub[c].nunique(dropna=True) > 1
                        ]
                        t_sub = ["int_P2_x_mod_ge60", "int_P4_x_mod_ge60"]
                        cph_r, V_r, ok_r, err_r = run_cox_safe(
                            d_sub,
                            "time_ep",
                            "ev_ep",
                            ["prof_P2", "prof_P4"] + c_sub + t_sub,
                            "cluster_id",
                            penalizer=0.0,
                        )
                        if ok_r and V_r is not None:
                            wr, dfr, pr = wald_chunk(cph_r.params_, V_r, t_sub)
                            int_overall_rows.append(
                                {
                                    "cohort": cohort,
                                    "endpoint": ep.upper(),
                                    "subgroup": "Age_Group_ExclP3_Restricted",
                                    "in_primary_P3C_fdr": False,
                                    "n_model": int(len(d_sub)),
                                    "events_model": int(d_sub["ev_ep"].sum()),
                                    "expected_df": 2,
                                    "wald_df": int(dfr),
                                    "wald_chi2": float(wr),
                                    "p_int_raw": float(pr),
                                    "sparse_zero_cells": "P3 excluded (0/20 events in Age<60)",
                                    "estimability_status": "RESTRICTED_COMPANION_UNPENALIZED",
                                    "note": "Unpenalized 2-df companion testing P2 & P4 x Age>=60 after excluding P3 (only 20 subjects, 0 events <60)",
                                }
                            )
    int_ov_df = pd.DataFrame(int_overall_rows)
    int_ov_df["q_bh_p3c_primary"] = np.nan
    int_ov_df["q_bh_p3c_incl_nested"] = np.nan
    for ep_u in ["CMM", "CVD"]:
        m_prim = (int_ov_df["endpoint"] == ep_u) & int_ov_df["in_primary_P3C_fdr"]
        int_ov_df.loc[m_prim, "q_bh_p3c_primary"] = bh_fdr(
            int_ov_df.loc[m_prim, "p_int_raw"].tolist()
        )
        m_all = int_ov_df["endpoint"] == ep_u
        int_ov_df.loc[m_all, "q_bh_p3c_incl_nested"] = bh_fdr(
            int_ov_df.loc[m_all, "p_int_raw"].tolist()
        )
    return (pd.DataFrame(strata_rows), int_ov_df, pd.DataFrame(int_detail_rows))


if __name__ == "__main__":
    REV, OUT_DIR = locations()
    rows, tests, detail = run_subgroup_analysis(*load_full_cohorts())
    rows.to_csv(OUT_DIR / "subgroups.csv", index=False)
    tests.to_csv(OUT_DIR / "interactions.csv", index=False)
    detail.to_csv(OUT_DIR / "interaction_terms.csv", index=False)
