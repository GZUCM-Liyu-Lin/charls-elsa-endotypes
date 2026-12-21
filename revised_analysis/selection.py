from study import raw, folder, P2A_IND, P2A_JSON, PRE2B_IND
from baseline_states import charls_history

OUT_DIR = folder("phase2c/selection")
HCH_D = raw("H_CHARLS_D_Data.dta")
from io import BytesIO
import json
import zipfile
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2, norm
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from cmm import fit_cox_and_robust_vcov, expand_design, norm_id_charls


def smd_cont(x1, x0, w1=None, w0=None):
    m1_ok = np.isfinite(x1)
    m0_ok = np.isfinite(x0)
    a1 = np.asarray(x1)[m1_ok]
    a0 = np.asarray(x0)[m0_ok]
    if len(a1) < 2 or len(a0) < 2:
        return np.nan
    if w1 is None:
        mu1, v1 = (a1.mean(), a1.var(ddof=1))
    else:
        ww1 = np.asarray(w1)[m1_ok]
        ww1 = ww1 / ww1.sum()
        mu1 = float(np.sum(ww1 * a1))
        v1 = float(np.sum(ww1 * (a1 - mu1) ** 2))
    if w0 is None:
        mu0, v0 = (a0.mean(), a0.var(ddof=1))
    else:
        ww0 = np.asarray(w0)[m0_ok]
        ww0 = ww0 / ww0.sum()
        mu0 = float(np.sum(ww0 * a0))
        v0 = float(np.sum(ww0 * (a0 - mu0) ** 2))
    sd = np.sqrt(0.5 * (v1 + v0))
    return float((mu1 - mu0) / sd) if sd > 1e-12 else 0.0


def smd_bin(x1, x0, w1=None, w0=None):
    m1_ok = np.isfinite(x1)
    m0_ok = np.isfinite(x0)
    a1 = np.asarray(x1)[m1_ok]
    a0 = np.asarray(x0)[m0_ok]
    if len(a1) < 2 or len(a0) < 2:
        return np.nan
    p1 = (
        float(a1.mean())
        if w1 is None
        else float(np.average(a1, weights=np.asarray(w1)[m1_ok]))
    )
    p0 = (
        float(a0.mean())
        if w0 is None
        else float(np.average(a0, weights=np.asarray(w0)[m0_ok]))
    )
    sd = np.sqrt(0.5 * (p1 * (1 - p1) + p0 * (1 - p0)))
    return float((p1 - p0) / sd) if sd > 1e-12 else 0.0


def fit_weighted_cox(
    df,
    prof_col,
    cov_cols,
    time_col,
    status_col,
    cluster_col,
    start4_col,
    weight_col=None,
):
    extra = [weight_col] if weight_col else []
    sub, exp_terms, kept_covs = expand_design(
        df,
        prof_col,
        1,
        cov_cols,
        time_col,
        status_col,
        cluster_col=cluster_col,
        start4_col=start4_col,
        extra_cols=extra,
    )
    sub["ev"] = (sub[status_col] == 1).astype(int)
    exp_names = [t for _, t in exp_terms]
    fit_cols = [*exp_names, *kept_covs, time_col, "ev", cluster_col]
    if weight_col:
        fit_cols.append(weight_col)
    fit_kw = {
        "duration_col": time_col,
        "event_col": "ev",
        "robust": True,
        "cluster_col": cluster_col,
    }
    if weight_col:
        fit_kw["weights_col"] = weight_col
    cph, v_rob = fit_cox_and_robust_vcov(sub[fit_cols].copy(), penalizer=0.0, **fit_kw)
    bp = cph.params_.loc[exp_names].to_numpy()
    Vp = v_rob.loc[exp_names, exp_names].to_numpy()
    se = np.sqrt(np.diag(Vp))
    w3 = float(bp @ np.linalg.solve(Vp, bp))
    p3 = float(chi2.sf(w3, len(exp_names)))
    out = {
        "n": len(sub),
        "events": int(sub["ev"].sum()),
        "py": float(sub[time_col].sum()),
        "wald3_chi2": w3,
        "wald3_p": p3,
    }
    for i, lv in enumerate([2, 3, 4]):
        b = float(bp[i])
        s = float(se[i])
        out[f"P{lv}_beta"] = b
        out[f"P{lv}_se"] = s
        out[f"P{lv}_hr"] = float(np.exp(b))
        out[f"P{lv}_lo"] = float(np.exp(b - 1.959964 * s))
        out[f"P{lv}_hi"] = float(np.exp(b + 1.959964 * s))
        out[f"P{lv}_p"] = float(2 * norm.sf(abs(b / s)))
    return (out, cph, v_rob)


def stage_compare_rows(
    cohort,
    stage_label,
    df_in,
    df_out,
    var_specs,
    cmm_stat_col=None,
    cmm_time_col=None,
    clock_source_note="Baseline_Variable",
):
    rows = []
    for col, label, vtype in var_specs:
        x1 = pd.to_numeric(df_in[col], errors="coerce")
        x0 = pd.to_numeric(df_out[col], errors="coerce")
        n1_av = int(x1.notna().sum())
        m1_pct = 100.0 * x1.isna().mean()
        n0_av = int(x0.notna().sum())
        m0_pct = 100.0 * x0.isna().mean()
        if vtype == "cont":
            v1_str = f"{x1.mean():.2f} ({x1.std():.2f})" if n1_av > 1 else "NA"
            v0_str = f"{x0.mean():.2f} ({x0.std():.2f})" if n0_av > 1 else "NA"
            smd = smd_cont(x1.to_numpy(), x0.to_numpy())
        else:
            v1_str = f"{100.0 * x1.mean():.1f}%" if n1_av > 0 else "NA"
            v0_str = f"{100.0 * x0.mean():.1f}%" if n0_av > 0 else "NA"
            smd = smd_bin(x1.to_numpy(), x0.to_numpy())
        rows.append(
            {
                "cohort": cohort,
                "stage_comparison": stage_label,
                "n_included_grp": len(df_in),
                "n_excluded_grp": len(df_out),
                "variable": label,
                "var_type": vtype,
                "inc_avail_n": n1_av,
                "inc_miss_pct": m1_pct,
                "inc_summary": v1_str,
                "exc_avail_n": n0_av,
                "exc_miss_pct": m0_pct,
                "exc_summary": v0_str,
                "smd_inc_vs_exc": smd if np.isfinite(smd) else np.nan,
                "rate_ratio_inc_vs_exc": np.nan,
                "outcome_clock_source": "Baseline_Variable",
            }
        )
    return rows


def load_enriched_sources(ch_m, el_m, el_exp):
    ch_src = pd.read_csv(P2A_IND / "charls_phase2a_w3_all_ge45.csv", low_memory=False)
    ch_src["ID"] = norm_id_charls(ch_src["ID"])
    z15 = zipfile.ZipFile(raw("CHARLS2015r.zip"))
    hs = pd.read_stata(
        BytesIO(z15.read("Health_Status_and_Functioning.dta")),
        columns=["ID", "proxy"],
        convert_categoricals=False,
    )
    z15.close()
    hs["ID"] = norm_id_charls(hs["ID"])
    hs = hs.drop_duplicates("ID")
    hs["proxy_bin"] = np.where(
        hs["proxy"] == 1, 1.0, np.where(hs["proxy"] == 0, 0.0, np.nan)
    )
    ch_src = ch_src.merge(hs[["ID", "proxy_bin"]], on="ID", how="left")
    hd = pd.read_stata(
        HCH_D,
        columns=[
            "ID",
            "h3atotb",
            "r3wtrespbiob",
            "r3wtresp",
            "r3shlt",
            "r3tr20",
            "r3orient",
        ],
        convert_categoricals=False,
    )
    hd["ID"] = norm_id_charls(hd["ID"])
    hd = hd.drop_duplicates("ID")
    ch_src = ch_src.merge(hd, on="ID", how="left")
    ch_src, _ = charls_history(ch_src.set_index("ID"))
    ch_src = ch_src.reset_index()
    for col in ["base_heart_contemp", "base_stroke_contemp"]:
        source = ch_src.set_index("ID")[col].reindex(ch_m["ID"])
        reference = pd.read_csv(
            PRE2B_IND / "charls_pre2b_baseline.csv", dtype={"ID": str}
        ).set_index("ID")[col]
        assert np.allclose(source, reference.reindex(source.index), equal_nan=True)
    ch_src["edu_high"] = np.where(
        ch_src["edu_cat"].notna(), (ch_src["edu_cat"] == 3).astype(float), np.nan
    )
    ch_src["srh_use"] = ch_src["r3shlt"].where(ch_src["r3shlt"].isin([1, 2, 3, 4, 5]))
    ch_src["srh_poor"] = np.where(
        ch_src["srh_use"].notna(), (ch_src["srh_use"] >= 4).astype(float), np.nan
    )
    ch_src["adl_any"] = np.where(
        ch_src["adlab_c"].notna(), (ch_src["adlab_c"] >= 1).astype(float), np.nan
    )
    ch_src["iadl_any"] = np.where(
        ch_src["iadl"].notna(), (ch_src["iadl"] >= 1).astype(float), np.nan
    )
    ch_src["cog_use"] = ch_src["r3tr20"].where(ch_src["r3tr20"].between(0, 20))
    ch_src["wealth_asinh"] = np.where(
        ch_src["h3atotb"].notna(), np.arcsinh(ch_src["h3atotb"] / 10000.0), np.nan
    )
    ch_src["base_dm_any"] = np.where(
        ch_src["base_dm_A"].isin([0, 1]), ch_src["base_dm_A"].astype(float), np.nan
    )
    ch_src["base_heart_any"] = np.where(
        ch_src["base_heart_contemp"].isin([0, 1]),
        ch_src["base_heart_contemp"].astype(float),
        np.nan,
    )
    ch_src["base_stroke_any"] = np.where(
        ch_src["base_stroke_contemp"].isin([0, 1]),
        ch_src["base_stroke_contemp"].astype(float),
        np.nan,
    )
    ch_src["base_cancer_any"] = np.where(
        ch_src["base_cancer_contemp"].isin([0, 1]),
        ch_src["base_cancer_contemp"].astype(float),
        np.nan,
    )
    ch_src["bloodwt_use"] = ch_src["bloodweight"].combine_first(ch_src["r3wtrespbiob"])
    el_g3 = pd.read_stata(
        raw("h_elsa_g3.dta"),
        columns=[
            "idauniq",
            "inw4",
            "r4agey",
            "ragender",
            "raeducl",
            "r4mstat",
            "r4shlt",
            "r4adla",
            "r4iadla",
            "r4tr20",
            "r4orient",
            "h4atotb",
            "h4itot",
            "r4proxy",
            "r4cwtresp",
            "r4nwtresp",
            "r4diabe",
            "r4hearte",
            "r4stroke",
            "r4cancre",
        ],
        convert_categoricals=False,
    )
    el_g3["idauniq"] = pd.to_numeric(el_g3["idauniq"], errors="coerce").astype("Int64")
    for col, lo, hi in [
        ("r4shlt", 1, 5),
        ("r4tr20", 0, 20),
        ("r4orient", 0, 4),
        ("r4adla", 0, 5),
        ("r4iadla", 0, 3),
        ("r4proxy", 0, 1),
    ]:
        el_g3[col] = el_g3[col].where(el_g3[col].between(lo, hi))
    el_core = el_g3[(el_g3["inw4"] == 1) & (el_g3["r4agey"] >= 45)].copy()
    el_core["female_g3"] = (el_core["ragender"] == 2).astype(float)
    el_core["edu_high_g3"] = np.where(
        el_core["raeducl"].notna(), (el_core["raeducl"] == 3).astype(float), np.nan
    )
    el_core["married_g3"] = np.where(
        el_core["r4mstat"].notna(),
        el_core["r4mstat"].isin([1, 2, 3]).astype(float),
        np.nan,
    )
    el_core["srh_poor"] = np.where(
        el_core["r4shlt"].notna(), (el_core["r4shlt"] >= 4).astype(float), np.nan
    )
    el_core["adl_any"] = np.where(
        el_core["r4adla"].notna(), (el_core["r4adla"] >= 1).astype(float), np.nan
    )
    el_core["iadl_any"] = np.where(
        el_core["r4iadla"].notna(), (el_core["r4iadla"] >= 1).astype(float), np.nan
    )
    el_core["wealth_asinh"] = np.where(
        el_core["h4atotb"].notna(), np.arcsinh(el_core["h4atotb"] / 10000.0), np.nan
    )
    el_core["proxy_bin"] = np.where(
        el_core["r4proxy"].notna(), (el_core["r4proxy"] == 1).astype(float), np.nan
    )
    el_src = pd.read_csv(P2A_IND / "elsa_phase2a_w4_all_ge45.csv", low_memory=False)
    el_src["idauniq"] = pd.to_numeric(el_src["idauniq"], errors="coerce").astype(
        "Int64"
    )
    el_pre = pd.read_csv(
        PRE2B_IND / "elsa_pre2b_baseline.csv",
        usecols=[
            "idauniq",
            "base_dm_A_contemp",
            "base_heart_contemp",
            "base_stroke_contemp",
            "start4_CritA",
        ],
        low_memory=False,
    )
    el_pre["idauniq"] = pd.to_numeric(el_pre["idauniq"], errors="coerce").astype(
        "Int64"
    )
    el_src = el_src.merge(el_pre, on="idauniq", how="left")
    g3_add = el_g3[
        [
            "idauniq",
            "r4agey",
            "r4shlt",
            "r4adla",
            "r4iadla",
            "r4tr20",
            "r4orient",
            "h4atotb",
            "r4proxy",
            "r4cwtresp",
            "r4nwtresp",
        ]
    ].drop_duplicates("idauniq")
    el_src = el_src.merge(g3_add, on="idauniq", how="left")
    el_src["edu_high"] = np.where(
        el_src["edu_cat"].notna(), (el_src["edu_cat"] == 3).astype(float), np.nan
    )
    el_src["srh_poor"] = np.where(
        el_src["r4shlt"].notna(), (el_src["r4shlt"] >= 4).astype(float), np.nan
    )
    el_src["adl_any"] = np.where(
        el_src["r4adla"].notna(), (el_src["r4adla"] >= 1).astype(float), np.nan
    )
    el_src["iadl_any"] = np.where(
        el_src["r4iadla"].notna(), (el_src["r4iadla"] >= 1).astype(float), np.nan
    )
    el_src["wealth_asinh"] = np.where(
        el_src["h4atotb"].notna(), np.arcsinh(el_src["h4atotb"] / 10000.0), np.nan
    )
    el_src["proxy_bin"] = np.where(
        el_src["r4proxy"].notna(), (el_src["r4proxy"] == 1).astype(float), np.nan
    )
    el_src["base_dm_any"] = np.where(
        el_src["base_dm_A_contemp"].isin([0, 1]),
        el_src["base_dm_A_contemp"].astype(float),
        np.nan,
    )
    el_src["base_heart_any"] = np.where(
        el_src["base_heart_contemp"].isin([0, 1]),
        el_src["base_heart_contemp"].astype(float),
        np.nan,
    )
    el_src["base_stroke_any"] = np.where(
        el_src["base_stroke_contemp"].isin([0, 1]),
        el_src["base_stroke_contemp"].astype(float),
        np.nan,
    )
    el_src["base_cancer_any"] = np.where(
        el_src["base_cancer_contemp"].isin([0, 1]),
        el_src["base_cancer_contemp"].astype(float),
        np.nan,
    )
    return (ch_src, el_core, el_src)


def align_clusters_by_centroids(new_centroids, ref_centroids):
    K = ref_centroids.shape[0]
    cost = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            cost[i, j] = np.linalg.norm(new_centroids[i] - ref_centroids[j])
    row_ind, col_ind = linear_sum_assignment(cost)
    return ({int(r): int(c) + 1 for r, c in zip(row_ind, col_ind)}, cost)


def fit_5axis_sex_z_kmeans(df_in, axes_5, ddof=0, clip=4.0, seed=42, n_init=100):
    z_params = {}
    Z = np.zeros((len(df_in), 5), dtype=float)
    for sv in [0, 1]:
        m = (df_in["female"] == sv).to_numpy()
        z_params[sv] = {}
        for j, ac in enumerate(axes_5):
            arr = df_in.loc[m, ac].to_numpy(dtype=float)
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=ddof))
            z_params[sv][ac] = (mu, sd)
            Z[m, j] = np.clip((arr - mu) / sd, -clip, clip)
    km = KMeans(n_clusters=4, random_state=seed, n_init=n_init, max_iter=500).fit(Z)
    return (Z, z_params, km)


def main():
    json.loads(P2A_JSON.read_text(encoding="utf-8"))
    ch_cl = pd.read_csv(P2A_IND / "charls_phase2a_clustered.csv", low_memory=False)
    ch_cl["ID"] = norm_id_charls(ch_cl["ID"])
    ch_m = pd.read_csv(PRE2B_IND / "charls_p2b_modeling_9925.csv", low_memory=False)
    ch_m["ID"] = norm_id_charls(ch_m["ID"])
    el_cl = pd.read_csv(P2A_IND / "elsa_phase2a_path1_clustered.csv", low_memory=False)
    el_cl["idauniq"] = pd.to_numeric(el_cl["idauniq"], errors="coerce").astype("Int64")
    el_m = pd.read_csv(PRE2B_IND / "elsa_p2b_modeling_path1_3281.csv", low_memory=False)
    el_m["idauniq"] = pd.to_numeric(el_m["idauniq"], errors="coerce").astype("Int64")
    el_exp = pd.read_csv(
        PRE2B_IND / "elsa_p2b_modeling_expanded_5074.csv", low_memory=False
    )
    el_exp["idauniq"] = pd.to_numeric(el_exp["idauniq"], errors="coerce").astype(
        "Int64"
    )
    ch_src, el_core, el_src = load_enriched_sources(ch_m, el_m, el_exp)
    el_m3_covs = [
        "age_core_pref",
        "female",
        "edu_cat",
        "marry_status",
        "smoke_cur",
        "drink_cur",
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_rawgate_strict",
        "med_lipid_rawgate_strict",
    ]
    el_m3_item_covs = [
        "age_core_pref",
        "female",
        "edu_cat",
        "marry_status",
        "smoke_cur",
        "drink_cur",
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_itemfix_strict",
        "med_lipid_itemfix_strict",
    ]
    ch_vars = [
        ("age", "Age (years)", "cont"),
        ("female", "Female (%)", "bin"),
        ("edu_high", "Tertiary education (%)", "bin"),
        ("rural_status", "Rural residence (%)", "bin"),
        ("marry_status", "Married/partnered (%)", "bin"),
        ("wealth_asinh", "Household wealth (asinh 10k CNY)", "cont"),
        ("srh_poor", "Fair or poor self-rated health (%)", "bin"),
        ("adl_any", "ADL limitation >=1 (%)", "bin"),
        ("iadl_any", "IADL limitation >=1 (%)", "bin"),
        ("cog_use", "Word recall (0–20)", "cont"),
        ("proxy_bin", "Proxy interview (%)", "bin"),
        ("base_heart_any", "Baseline heart disease (%)", "bin"),
        ("base_stroke_any", "Baseline stroke (%)", "bin"),
    ]
    el_core_vars = [
        ("r4agey", "Age (years)", "cont"),
        ("female_g3", "Female (%)", "bin"),
        ("edu_high_g3", "Tertiary education (%)", "bin"),
        ("married_g3", "Married/partnered (%)", "bin"),
        ("wealth_asinh", "Household wealth (asinh 10k GBP)", "cont"),
        ("srh_poor", "Fair or poor self-rated health (%)", "bin"),
        ("adl_any", "ADL limitation >=1 (%)", "bin"),
        ("iadl_any", "IADL limitation >=1 (%)", "bin"),
        ("r4tr20", "Word recall (0–20)", "cont"),
        ("r4orient", "Orientation (0-4)", "cont"),
        ("proxy_bin", "Proxy interview (%)", "bin"),
        ("r4diabe", "Ever diabetes G3 (%)", "bin"),
        ("r4hearte", "Ever heart G3 (%)", "bin"),
        ("r4stroke", "Ever stroke G3 (%)", "bin"),
        ("r4cancre", "Ever cancer G3 (%)", "bin"),
    ]
    el_vars = [
        ("age_core_pref", "Age (years)", "cont"),
        ("female", "Female (%)", "bin"),
        ("edu_high", "Tertiary education (%)", "bin"),
        ("marry_status", "Married/partnered (%)", "bin"),
        ("wealth_asinh", "Household wealth (asinh 10k GBP)", "cont"),
        ("srh_poor", "Fair or poor self-rated health (%)", "bin"),
        ("adl_any", "ADL limitation >=1 (%)", "bin"),
        ("iadl_any", "IADL limitation >=1 (%)", "bin"),
        ("r4tr20", "Word recall (0–20)", "cont"),
        ("r4orient", "Orientation (0-4)", "cont"),
        ("proxy_bin", "Proxy interview (%)", "bin"),
        ("base_heart_any", "Baseline heart disease (%)", "bin"),
        ("base_stroke_any", "Baseline stroke (%)", "bin"),
    ]
    stage_rows = []
    ch_cf = ch_src[ch_src["base_cancer_contemp"] == 0].copy()
    stage_rows += stage_compare_rows(
        "CHARLS",
        "1_CancerFree_Train9925_vs_ExclMissing5Axes",
        ch_cf[ch_cf["train_phase2a"] == 1],
        ch_cf[ch_cf["train_phase2a"] == 0],
        ch_vars,
    )
    has_nurse_core = el_core["idauniq"].isin(el_src["idauniq"])
    discrep_nurse_only = el_src[~el_src["idauniq"].isin(el_core["idauniq"])]
    assert (
        len(el_core) == 10956
        and int(has_nurse_core.sum()) == 8627
        and (len(el_src) == 8628)
        and (len(discrep_nurse_only) == 1)
    )
    assert (
        int(discrep_nurse_only["train_phase2a_path1"].iloc[0]) == 0
        and int(discrep_nurse_only["train_phase2a_expanded"].iloc[0]) == 0
    )
    stage_rows += stage_compare_rows(
        "ELSA",
        "0_W4Core10956_NurseCoreAgeGe45_8627_vs_NoNurse2329",
        el_core[has_nurse_core],
        el_core[~has_nurse_core],
        el_core_vars,
    )
    el_cf = el_src[el_src["base_cancer_contemp"] == 0].copy()
    stage_rows += stage_compare_rows(
        "ELSA",
        "1a_NurseCancerFree_Path1_3281_vs_Excl",
        el_cf[el_cf["train_phase2a_path1"] == 1],
        el_cf[el_cf["train_phase2a_path1"] == 0],
        el_vars,
    )
    stage_df = pd.DataFrame(stage_rows)
    stage_df.to_csv(OUT_DIR / "T2C_R11_01_source_to_m3_stage_balance.csv", index=False)
    brk_rows = []
    n_ch0 = len(ch_src)
    m_ch_cf = ch_src["base_cancer_contemp"] == 0
    m_ch_bld = m_ch_cf & (
        ch_src["hba1c_clean"].notna()
        | ch_src["glu_clean"].notna()
        | ch_src["rc_clean"].notna()
        | ch_src["crp_clean"].notna()
    )
    m_ch_fast = m_ch_bld & (ch_src["bl_fasting"] == 1)
    m_ch_lab4 = m_ch_fast & ch_src[
        ["glu_clean", "hba1c_clean", "rc_clean", "crp_clean"]
    ].notna().all(axis=1)
    m_ch_5ax = ch_src["train_phase2a"] == 1
    for step, lbl, cnt, note in [
        ("1_Cascade", "W3_Source_Age_ge45", n_ch0, "All W3 participants >=45y"),
        (
            "1_Cascade",
            "Excl_Cancer_or_CancerUnknown",
            int((~m_ch_cf).sum()),
            f"Cancer={int((ch_src['base_cancer_contemp'] == 1).sum())}, Unknown={int(ch_src['base_cancer_contemp'].isna().sum())}",
        ),
        (
            "1_Cascade",
            "CancerFree_Remaining",
            int(m_ch_cf.sum()),
            "Cancer-free eligible",
        ),
        (
            "1_Cascade",
            "Excl_No_Blood_Biomarkers",
            int((m_ch_cf & ~m_ch_bld).sum()),
            "No valid blood lab drawn/assayed",
        ),
        (
            "1_Cascade",
            "Excl_NonFasting_Blood",
            int((m_ch_bld & ~m_ch_fast).sum()),
            "Blood drawn but bl_fasting != 1",
        ),
        (
            "1_Cascade",
            "Excl_Missing_Glu_HbA1c_RC_or_CRP_among_Fasting",
            int((m_ch_fast & ~m_ch_lab4).sum()),
            "Fasting blood but missing/invalid HGI or RCII component",
        ),
        (
            "1_Cascade",
            "Excl_Missing_Physical_BP_WHtR_HGSBMI",
            int((m_ch_lab4 & ~m_ch_5ax).sum()),
            "Fasting labs complete but missing BP/WHtR/HGS/BMI",
        ),
        (
            "1_Cascade",
            "Final_Phase2A_Training",
            int(m_ch_5ax.sum()),
            "Locked CHARLS Phase 2A training",
        ),
        (
            "2_Overlap_in_CancerFree",
            "Missing_Glu",
            int((m_ch_cf & ch_src["glu_clean"].isna()).sum()),
            "Overlapping missingness",
        ),
        (
            "2_Overlap_in_CancerFree",
            "Missing_HbA1c",
            int((m_ch_cf & ch_src["hba1c_clean"].isna()).sum()),
            "Overlapping missingness",
        ),
        (
            "2_Overlap_in_CancerFree",
            "Missing_RC_or_CRP_invalid",
            int(
                (
                    m_ch_cf & (ch_src["rc_clean"].isna() | ch_src["crp_clean"].isna())
                ).sum()
            ),
            "Overlapping missingness",
        ),
        (
            "2_Overlap_in_CancerFree",
            "Missing_BP",
            int(
                (
                    m_ch_cf & (ch_src["sbp_clean"].isna() | ch_src["dbp_clean"].isna())
                ).sum()
            ),
            "Overlapping missingness",
        ),
        (
            "2_Overlap_in_CancerFree",
            "Missing_WHtR",
            int(
                (
                    m_ch_cf
                    & (ch_src["waist_clean"].isna() | ch_src["height_m_clean"].isna())
                ).sum()
            ),
            "Overlapping missingness",
        ),
        (
            "2_Overlap_in_CancerFree",
            "Missing_HGS_or_BMI",
            int(
                (
                    m_ch_cf & (ch_src["hgs_clean"].isna() | ch_src["bmi_clean"].isna())
                ).sum()
            ),
            "Overlapping missingness",
        ),
    ]:
        brk_rows.append(
            {
                "cohort": "CHARLS",
                "breakdown_type": step,
                "category": lbl,
                "n": cnt,
                "pct_of_source": 100.0 * cnt / n_ch0,
                "detail": note,
            }
        )
    n_el0 = len(el_src)
    m_el_fast = el_src["fastelig"] == 1
    m_el_bs_ok = m_el_fast & el_src["bsoutc"].isin([1, 2])
    m_el_lab4 = m_el_fast & el_src[
        ["glu_clean", "hba1c_clean", "rc_clean", "crp_clean"]
    ].notna().all(axis=1)
    m_el_5ax_all = m_el_lab4 & el_src["phys3_ok"].eq(1)
    m_el_p1 = el_src["train_phase2a_path1"] == 1
    m_el_exp_lab = el_src[["hba1c_clean", "rc_clean", "crp_clean"]].notna().all(axis=1)
    m_el_exp = el_src["train_phase2a_expanded"] == 1
    for step, lbl, cnt, note in [
        (
            "0_Core_to_Nurse",
            "W4_Core_Age_ge45",
            len(el_core),
            "Harmonized G3 inw4==1 & r4agey>=45",
        ),
        (
            "0_Core_to_Nurse",
            "Excl_No_Nurse_Visit",
            int((~has_nurse_core).sum()),
            "Core respondents >=45y without W4 nurse visit",
        ),
        (
            "0_Core_to_Nurse",
            "Matched_Nurse_CoreAgeGe45",
            int(has_nurse_core.sum()),
            "Core-age denominator = 8,627 (inw4==1 & r4agey>=45 with nurse visit)",
        ),
        (
            "0_Core_to_Nurse",
            "Discrepant_CoreAge44_NurseAge45",
            len(discrep_nurse_only),
            "1 participant had core r4agey=44 but nurse confage=45; train_phase2a_path1=0 & train_phase2a_expanded=0 (enters NEITHER 3,281 nor 5,074 training set)",
        ),
        (
            "1_Path1_Cascade",
            "W4_Nurse_Age_ge45_Total",
            n_el0,
            "Nurse-age denominator = 8,628 (= 8,627 + 1 core-44/nurse-45 participant)",
        ),
        (
            "1_Path1_Cascade",
            "Excl_Not_Fasting_Eligible_fastelig_ne1",
            int((~m_el_fast).sum()),
            f"fastelig==2 non-fasting={int((el_src['fastelig'] == 2).sum())}, fastelig==-1 NA={int((el_src['fastelig'] == -1).sum())}; includes 846/847 age>=80 & 544/654 treated DM",
        ),
        (
            "1_Path1_Cascade",
            "Fasting_Eligible_fastelig_eq1",
            int(m_el_fast.sum()),
            "Protocol-eligible fasting pool",
        ),
        (
            "1_Path1_Cascade",
            "Excl_Fasting_No_Valid_BloodSample_bsoutc_345",
            int((m_el_fast & ~m_el_bs_ok).sum()),
            "Refused/unsuccessful/no blood taken (excl DNA-only)",
        ),
        (
            "1_Path1_Cascade",
            "Excl_Fasting_Missing_Glu_HbA1c_RC_or_CRP",
            int((m_el_bs_ok & ~m_el_lab4).sum()),
            "Blood drawn but missing/invalid FPG, HbA1c, RC<=0, or CRP",
        ),
        (
            "1_Path1_Cascade",
            "Fasting_HGI_and_RCII_Complete",
            int(m_el_lab4.sum()),
            f"Nurse excl before HGI+RCII = {n_el0 - int(m_el_lab4.sum())} (explains old Fig 1B 4,837 = 8,627 - 3,790 HGI+RCII hurdle)",
        ),
        (
            "1_Path1_Cascade",
            "Excl_Missing_Physical_BP_WHtR_HGSBMI",
            int((m_el_lab4 & ~m_el_5ax_all).sum()),
            "Missing BP, waist/height, grip, or BMI",
        ),
        (
            "1_Path1_Cascade",
            "Excl_Cancer_or_CancerUnknown",
            int((m_el_5ax_all & ~m_el_p1).sum()),
            f"Cancer={int((m_el_5ax_all & (el_src['base_cancer_contemp'] == 1)).sum())}, Unknown={int((m_el_5ax_all & el_src['base_cancer_contemp'].isna()).sum())}",
        ),
        (
            "1_Path1_Cascade",
            "Final_Path1_Training",
            int(m_el_p1.sum()),
            "Locked ELSA Path 1 training (all 3,281 inside 8,627 core-age>=45 intersection)",
        ),
        (
            "2_Expanded_HbA1c_Cascade",
            "All_Nurse_HbA1c_RC_CRP_Complete",
            int(m_el_exp_lab.sum()),
            "Removes fasting FPG hurdle (includes fasting & non-fasting blood)",
        ),
        (
            "2_Expanded_HbA1c_Cascade",
            "Final_Expanded_HbA1c_Training",
            int(m_el_exp.sum()),
            f"Net +{int(m_el_exp.sum()) - int(m_el_p1.sum())} vs Path 1 (all 5,074 inside 8,627 core-age>=45 intersection; recovers 349 age>=80 & 297 treated DM)",
        ),
        (
            "3_Overlap_in_Nurse8628",
            "bsoutc_NoBlood_345",
            int((~el_src["bsoutc"].isin([1, 2])).sum()),
            "True no-blood-sample (excl DNA-only): bsoutc in {3,4,5}",
        ),
        (
            "3_Overlap_in_Nurse8628",
            "Missing_FPG",
            int(el_src["glu_clean"].isna().sum()),
            "Overlapping missingness",
        ),
        (
            "3_Overlap_in_Nurse8628",
            "Missing_HbA1c",
            int(el_src["hba1c_clean"].isna().sum()),
            "Overlapping missingness",
        ),
        (
            "3_Overlap_in_Nurse8628",
            "Missing_RC_or_CRP",
            int((el_src["rc_clean"].isna() | el_src["crp_clean"].isna()).sum()),
            "Overlapping missingness",
        ),
        (
            "3_Overlap_in_Nurse8628",
            "Missing_Physical_3Axes",
            int((el_src["phys3_ok"] != 1).sum()),
            "Overlapping missingness",
        ),
    ]:
        denom_b = len(el_core) if step == "0_Core_to_Nurse" else n_el0
        brk_rows.append(
            {
                "cohort": "ELSA",
                "breakdown_type": step,
                "category": lbl,
                "n": cnt,
                "pct_of_source": 100.0 * cnt / denom_b,
                "detail": note,
            }
        )
    pd.DataFrame(brk_rows).to_csv(
        OUT_DIR / "T2C_R11_01b_blood_and_axis_missing_breakdown.csv", index=False
    )
    el_m3_df = el_m[
        el_m["CritA_Retain_Prior_cmm_status_mid"].notna()
        & el_m["m3_cov_rawgate_2med_ok"].eq(1)
    ].copy()
    el_exp_raw = pd.read_csv(
        P2A_IND / "elsa_phase2a_expanded_hba1c_training.csv", low_memory=False
    )
    el_exp_raw["idauniq"] = pd.to_numeric(
        el_exp_raw["idauniq"], errors="coerce"
    ).astype("Int64")

    def prep_axes_common(df_in, age_c="age_core_pref"):
        d = df_in.copy()
        age_v = d[age_c].to_numpy(dtype=float)
        map_v = d["dbp_clean"].to_numpy(dtype=float) + 0.4 * (
            d["sbp_clean"].to_numpy(dtype=float) - d["dbp_clean"].to_numpy(dtype=float)
        )
        d["epwv_calc"] = (
            9.587
            - 0.402 * age_v
            + 0.00456 * age_v**2
            - 2.621e-05 * age_v**2 * map_v
            + 0.003176 * age_v * map_v
            - 0.01832 * map_v
        )
        d["rcii_calc"] = np.log(
            np.clip(
                d["rc_clean"].to_numpy(dtype=float)
                * d["crp_clean"].to_numpy(dtype=float)
                / 10.0,
                1e-06,
                None,
            )
        )
        d["whtr_calc"] = d["waist_clean"].to_numpy(dtype=float) / d[
            "ht_cm_clean"
        ].to_numpy(dtype=float)
        d["hgs_bmi_calc"] = d["hgs_clean"].to_numpy(dtype=float) / d[
            "bmi_clean"
        ].to_numpy(dtype=float)
        return d

    ax_hgi = ["hgi", "rcii_calc", "epwv_calc", "whtr_calc", "hgs_bmi_calc"]
    ax_hb = ["hba1c_clean", "rcii_calc", "epwv_calc", "whtr_calc", "hgs_bmi_calc"]
    el_p1_ax = prep_axes_common(el_cl, "age_core_pref")
    el_exp_hb = prep_axes_common(el_exp_raw, "age_core_pref")
    step0_lbl = el_p1_ax["profile_m1_local_proj"].astype(int).to_numpy()
    cent_s0_5 = np.vstack(
        [
            el_p1_ax.loc[
                step0_lbl == p,
                [
                    "z_local_hgi",
                    "z_local_rcii",
                    "z_local_epwv",
                    "z_local_whtr",
                    "z_local_hgs_bmi",
                ],
            ]
            .mean(axis=0)
            .to_numpy()
            for p in [1, 2, 3, 4]
        ]
    )
    Z_s1, z1_params, km_s1 = fit_5axis_sex_z_kmeans(
        el_p1_ax, ax_hgi, ddof=0, clip=4.0, seed=42, n_init=100
    )
    map_s1, _ = align_clusters_by_centroids(km_s1.cluster_centers_, cent_s0_5)
    el_p1_ax["prof_step1_hgi_denovo"] = [map_s1[int(k)] for k in km_s1.labels_]
    cent_s1_al = np.vstack(
        [
            km_s1.cluster_centers_[rk]
            for rk in [k for k, v in sorted(map_s1.items(), key=lambda kv: kv[1])]
        ]
    )
    ari_s1_vs_p2a_m3 = float(
        adjusted_rand_score(
            el_p1_ax["profile_m3_denovo"], el_p1_ax["prof_step1_hgi_denovo"]
        )
    )
    assert ari_s1_vs_p2a_m3 > 0.999, (
        f"Step 1 HGI De-Novo diverged from Phase 2A M3 De-Novo: ARI={ari_s1_vs_p2a_m3}"
    )
    ari_s0_s1 = float(adjusted_rand_score(step0_lbl, el_p1_ax["prof_step1_hgi_denovo"]))
    mig_s0_s1 = float(
        100.0 * np.mean(step0_lbl != el_p1_ax["prof_step1_hgi_denovo"].to_numpy())
    )
    Z_s2, z2_params, km_s2 = fit_5axis_sex_z_kmeans(
        el_p1_ax, ax_hb, ddof=0, clip=4.0, seed=42, n_init=100
    )
    map_s2_vs_s1, _ = align_clusters_by_centroids(
        km_s2.cluster_centers_[:, 1:], cent_s1_al[:, 1:]
    )
    map_s2_vs_s0, _ = align_clusters_by_centroids(
        km_s2.cluster_centers_[:, 1:], cent_s0_5[:, 1:]
    )
    assert map_s2_vs_s1 == map_s2_vs_s0, (
        f"4-axis alignment differed between Step1 and Step0: {map_s2_vs_s1} vs {map_s2_vs_s0}"
    )
    el_p1_ax["prof_step2_hba1c_denovo"] = [map_s2_vs_s1[int(k)] for k in km_s2.labels_]
    cent_s2_al = np.vstack(
        [
            km_s2.cluster_centers_[rk]
            for rk in [k for k, v in sorted(map_s2_vs_s1.items(), key=lambda kv: kv[1])]
        ]
    )
    ari_s1_s2 = float(
        adjusted_rand_score(
            el_p1_ax["prof_step1_hgi_denovo"], el_p1_ax["prof_step2_hba1c_denovo"]
        )
    )
    mig_s1_s2 = float(
        100.0
        * np.mean(
            el_p1_ax["prof_step1_hgi_denovo"].to_numpy()
            != el_p1_ax["prof_step2_hba1c_denovo"].to_numpy()
        )
    )
    ari_s0_s2 = float(
        adjusted_rand_score(step0_lbl, el_p1_ax["prof_step2_hba1c_denovo"])
    )
    mig_s0_s2 = float(
        100.0 * np.mean(step0_lbl != el_p1_ax["prof_step2_hba1c_denovo"].to_numpy())
    )
    Zc1 = np.zeros((len(el_exp_hb), 5), dtype=float)
    for sv in [0, 1]:
        m = (el_exp_hb["female"] == sv).to_numpy()
        for j, ac in enumerate(ax_hb):
            mu, sd = z2_params[sv][ac]
            Zc1[m, j] = np.clip(
                (el_exp_hb.loc[m, ac].to_numpy(dtype=float) - mu) / sd, -4.0, 4.0
            )
    el_exp_hb["prof_step3_exp_proj"] = (
        np.argmin(
            np.linalg.norm(Zc1[:, None, :] - cent_s2_al[None, :, :], axis=2), axis=1
        )
        + 1
    )
    Zc2, _, km_c2 = fit_5axis_sex_z_kmeans(
        el_exp_hb, ax_hb, ddof=0, clip=4.0, seed=42, n_init=100
    )
    map_c2, _ = align_clusters_by_centroids(km_c2.cluster_centers_, cent_s2_al)
    el_exp_hb["prof_step4_exp_refit"] = [map_c2[int(k)] for k in km_c2.labels_]
    ov_ids = el_p1_ax["idauniq"]
    s3_on_p1 = (
        el_exp_hb.set_index("idauniq").loc[ov_ids, "prof_step3_exp_proj"].to_numpy()
    )
    s4_on_p1 = (
        el_exp_hb.set_index("idauniq").loc[ov_ids, "prof_step4_exp_refit"].to_numpy()
    )
    ari_s2_s3 = float(
        adjusted_rand_score(el_p1_ax["prof_step2_hba1c_denovo"], s3_on_p1)
    )
    mig_s2_s3 = float(
        100.0 * np.mean(el_p1_ax["prof_step2_hba1c_denovo"].to_numpy() != s3_on_p1)
    )
    ari_s2_s4 = float(
        adjusted_rand_score(el_p1_ax["prof_step2_hba1c_denovo"], s4_on_p1)
    )
    mig_s2_s4 = float(
        100.0 * np.mean(el_p1_ax["prof_step2_hba1c_denovo"].to_numpy() != s4_on_p1)
    )
    ari_s3_s4_full = float(
        adjusted_rand_score(
            el_exp_hb["prof_step3_exp_proj"], el_exp_hb["prof_step4_exp_refit"]
        )
    )
    mig_s3_s4_full = float(
        100.0
        * np.mean(
            el_exp_hb["prof_step3_exp_proj"].to_numpy()
            != el_exp_hb["prof_step4_exp_refit"].to_numpy()
        )
    )
    el_m3_steps = el_m3_df.copy()
    el_m3_steps["prof_step1_hgi_denovo"] = el_m3_steps["idauniq"].map(
        el_p1_ax.set_index("idauniq")["prof_step1_hgi_denovo"]
    )
    el_m3_steps["prof_step2_hba1c_denovo"] = el_m3_steps["idauniq"].map(
        el_p1_ax.set_index("idauniq")["prof_step2_hba1c_denovo"]
    )
    el_exp_m3 = el_exp[
        el_exp["CritA_Retain_Prior_cmm_status_mid"].notna()
        & el_exp["m3_cov_rawgate_2med_ok"].eq(1)
    ].copy()
    el_exp_m3 = el_exp_m3.merge(
        el_exp_hb[
            [
                "idauniq",
                "prof_step3_exp_proj",
                "prof_step4_exp_refit",
                "age_topcoded_90plus",
                "confage",
                "fastelig",
            ]
        ],
        on="idauniq",
        how="left",
    )
    el_exp_m3_item = el_exp[
        el_exp["CritA_Retain_Prior_cmm_status_mid"].notna()
        & el_exp["m3_cov_itemfix_2med_ok"].eq(1)
    ].copy()
    el_exp_m3_item = el_exp_m3_item.merge(
        el_exp_hb[["idauniq", "prof_step3_exp_proj", "prof_step4_exp_refit"]],
        on="idauniq",
        how="left",
    )
    arm_rows = []
    for (
        arm_id,
        isolated_change,
        matching_axes,
        desc,
        df_u,
        pcol,
        cov_u,
        ari_prev,
        mig_prev,
        ari_s0,
        mig_s0,
    ) in [
        (
            "Step0_Path1_HGI_OrigCHARLSProj_M1",
            "Reference_Locked2A_M1",
            "5_HGI_axes (CHARLS centroids)",
            "Path 1 (3,281) Original HGI 5-axis via CHARLS centroid local projection (M1 primary benchmark)",
            el_m3_steps,
            "profile_m1_local_proj",
            el_m3_covs,
            1.0,
            0.0,
            1.0,
            0.0,
        ),
        (
            "Step1_Path1_HGI_DeNovo_SameRule",
            "Projection_to_LocalDeNovoRefit_SameHGI",
            "5_HGI_axes (aligned to Step0)",
            "EXACT SAME Path 1 (3,281) HGI 5-axis with ELSA De-Novo K-means (isolates projection vs local refit BEFORE metric swap)",
            el_m3_steps,
            "prof_step1_hgi_denovo",
            el_m3_covs,
            ari_s0_s1,
            mig_s0_s1,
            ari_s0_s1,
            mig_s0_s1,
        ),
        (
            "Step2_Path1_HbA1c_DeNovo_SameRule",
            "PureMetricSwap_HGI_to_HbA1c_Same3281_SameRule",
            "4_shared_baseline_axes (rcii,epwv,whtr,hgs_bmi)",
            "EXACT SAME Path 1 (3,281) & IDENTICAL fitting/z-rule as Step 1, swapping ONLY HGI -> HbA1c (pure apples-to-apples metric swap)",
            el_m3_steps,
            "prof_step2_hba1c_denovo",
            el_m3_covs,
            ari_s1_s2,
            mig_s1_s2,
            ari_s0_s2,
            mig_s0_s2,
        ),
        (
            "Step3_Expanded5074_HbA1c_LockedProj",
            "PureSampleExpansion_3281_to_5074_LockedParams",
            "5_HbA1c_axes (locked Step2 params)",
            "Expanded (5,074) projected onto locked Step 2 z-params & centroids (pure sample expansion; 0% migration on 3,281 overlap)",
            el_exp_m3,
            "prof_step3_exp_proj",
            el_m3_covs,
            ari_s2_s3,
            mig_s2_s3,
            np.nan,
            np.nan,
        ),
        (
            "Step4_Expanded5074_HbA1c_Refit",
            "RefitBoundaries_on_Expanded5074",
            "5_HbA1c_axes (aligned to Step2)",
            "Expanded (5,074) independently standardized & refitted K-means (identical rule; ARI/mig vs Step 2 on 3,281 overlap; full 5,074 ARI vs Step 3="
            + f"{ari_s3_s4_full:.4f}, mig={mig_s3_s4_full:.2f}%)",
            el_exp_m3,
            "prof_step4_exp_refit",
            el_m3_covs,
            ari_s2_s4,
            mig_s2_s4,
            np.nan,
            np.nan,
        ),
        (
            "Step3b_Expanded5074_HbA1c_LockedProj_ExclAge90plus",
            "Sensitivity_ExclTopCodeAge99",
            "5_HbA1c_axes (locked Step2)",
            "Step 3 Expanded excluding confage==99 (>=90 top-code sensitivity)",
            el_exp_m3[el_exp_m3["confage"] != 99],
            "prof_step3_exp_proj",
            el_m3_covs,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        ),
        (
            "Step4b_Expanded5074_HbA1c_Refit_ExclAge90plus",
            "Sensitivity_ExclTopCodeAge99",
            "5_HbA1c_axes (aligned Step2)",
            "Step 4 Expanded Refit excluding confage==99 (>=90 top-code sensitivity)",
            el_exp_m3[el_exp_m3["confage"] != 99],
            "prof_step4_exp_refit",
            el_m3_covs,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        ),
        (
            "Step3c_Expanded5074_HbA1c_LockedProj_ItemFix",
            "Sensitivity_ItemFix2Med",
            "5_HbA1c_axes (locked Step2)",
            "Step 3 Expanded companion ItemFix 2-Med denominator",
            el_exp_m3_item,
            "prof_step3_exp_proj",
            el_m3_item_covs,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        ),
        (
            "Step4c_Expanded5074_HbA1c_Refit_ItemFix",
            "Sensitivity_ItemFix2Med",
            "5_HbA1c_axes (aligned Step2)",
            "Step 4 Expanded Refit companion ItemFix 2-Med denominator",
            el_exp_m3_item,
            "prof_step4_exp_refit",
            el_m3_item_covs,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        ),
    ]:
        rr, _, _ = fit_weighted_cox(
            df_u,
            pcol,
            cov_u,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
        )
        shares = [100.0 * np.mean(df_u[pcol] == p) for p in [1, 2, 3, 4]]
        arm_rows.append(
            {
                "arm": arm_id,
                "step_isolated_change": isolated_change,
                "matching_axes_used": matching_axes,
                "description": desc,
                "ari_vs_prev_arm": ari_prev if np.isfinite(ari_prev) else np.nan,
                "migration_pct_vs_prev": mig_prev if np.isfinite(mig_prev) else np.nan,
                "ari_vs_step0_orig_proj": ari_s0 if np.isfinite(ari_s0) else np.nan,
                "migration_pct_vs_step0": mig_s0 if np.isfinite(mig_s0) else np.nan,
                "m3_shares_P1_P4": "/".join(map(str, shares)),
                **rr,
            }
        )
    pd.DataFrame(arm_rows).to_csv(
        OUT_DIR / "T2C_R11_04a_elsa_hba1c_3arm_comparison.csv", index=False
    )


if __name__ == "__main__":
    main()
