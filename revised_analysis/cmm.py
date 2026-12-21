from study import folder, PRE2B_IND

OUT_DIR = folder("phase2b")
from model_core import fit_cox_and_robust_vcov
import warnings
import numpy as np
import pandas as pd
from scipy.stats import chi2
from lifelines import KaplanMeierFitter
from lifelines.exceptions import StatisticalWarning

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=StatisticalWarning)
from model_core import norm_id_charls, holm_adjust, expand_design, grambsch_therneau_ph


def fit_cox_profile_model(
    df,
    prof_col,
    ref_val,
    cov_cols,
    time_col,
    status_col,
    event_val=1,
    cluster_col=None,
    strata_col=None,
    start4_col=None,
    penalizer=0.0,
    run_ph=True,
    min_stratum_events=20,
):
    sub, exp_terms, kept_covs = expand_design(
        df,
        prof_col,
        ref_val,
        cov_cols,
        time_col,
        status_col,
        cluster_col=cluster_col,
        strata_col=strata_col,
        start4_col=start4_col,
    )
    sub["ev"] = (sub[status_col] == event_val).astype(int)
    sub["cd"] = (sub[status_col] == 2).astype(int)
    n_tot = len(sub)
    ev_tot = int(sub["ev"].sum())
    n_clust = int(sub[cluster_col].nunique()) if cluster_col else n_tot
    exp_names = [t for _, t in exp_terms]
    all_levels = [int(ref_val)] + [lv for lv, _ in exp_terms]
    ev_by_lvl = {lv: int(sub.loc[sub[prof_col] == lv, "ev"].sum()) for lv in all_levels}
    zero_ev_lvls = [lv for lv, cnt in ev_by_lvl.items() if cnt == 0]
    sparse_reason = ""
    if ev_tot < min_stratum_events:
        sparse_reason = (
            f"NE: sparse stratum ({ev_tot} total events < {min_stratum_events})"
        )
    elif zero_ev_lvls:
        sparse_reason = f"NE: zero events in profile(s) {[f'P{x}' for x in zero_ev_lvls]} (separation)"
    cph = None
    v_rob = None
    wald_chi2, wald_df, p_overall = (np.nan, len(exp_names), np.nan)
    ph_res = {
        "ph_global_3df_chi2": np.nan,
        "ph_global_3df_p": np.nan,
        "ph_fullmodel_chi2": np.nan,
        "ph_fullmodel_df": np.nan,
        "ph_fullmodel_p": np.nan,
        "ph_per_term": {t: (np.nan, np.nan) for t in exp_names},
    }
    if not sparse_reason:
        use_cols = exp_names + kept_covs
        fit_cols = [*use_cols, time_col, "ev"]
        if strata_col:
            fit_cols.append(strata_col)
        if cluster_col:
            fit_cols.append(cluster_col)
        fit_df = sub[fit_cols].copy()
        try:
            fit_kw = {"duration_col": time_col, "event_col": "ev", "robust": True}
            if strata_col:
                fit_kw["strata"] = [strata_col]
            if cluster_col:
                fit_kw["cluster_col"] = cluster_col
            cph, v_rob = fit_cox_and_robust_vcov(fit_df, penalizer=penalizer, **fit_kw)
            ses = cph.standard_errors_.loc[exp_names].to_numpy()
            if not np.all(np.isfinite(ses)) or np.any(ses > 2.5):
                sparse_reason = f"NE: unstable SE(log HR) > 2.5 (max SE={float(np.nanmax(ses)):.2f})"
                cph = None
                v_rob = None
            else:
                beta_p = cph.params_.loc[exp_names].to_numpy()
                V_p = v_rob.loc[exp_names, exp_names].to_numpy()
                wald_chi2 = float(beta_p @ np.linalg.solve(V_p, beta_p))
                wald_df = len(exp_names)
                p_overall = float(chi2.sf(wald_chi2, wald_df))
                if run_ph:
                    noclust_cols = [c for c in fit_cols if c != cluster_col]
                    ph_res = grambsch_therneau_ph(
                        fit_df[noclust_cols],
                        time_col,
                        "ev",
                        exp_names,
                        strata_col=strata_col,
                        penalizer=penalizer,
                    )
        except Exception as exc:
            sparse_reason = f"NE: Cox fit failed ({type(exc).__name__})"
            cph = None
            v_rob = None
    rows = []
    for lv in all_levels:
        g = sub[sub[prof_col] == lv]
        ng = len(g)
        evg = int(g["ev"].sum())
        cdg = int(g["cd"].sum())
        pyg = float(g[time_col].sum())
        irg = 1000.0 * evg / pyg if pyg > 0 else np.nan
        if lv == int(ref_val):
            rows.append(
                {
                    "profile": f"P{lv}",
                    "n": ng,
                    "events": evg,
                    "comp_deaths": cdg,
                    "py": pyg,
                    "rate_1000py": irg if np.isfinite(irg) else np.nan,
                    "hr": 1.0 if not sparse_reason else np.nan,
                    "ci_lo": 1.0 if not sparse_reason else np.nan,
                    "ci_hi": 1.0 if not sparse_reason else np.nan,
                    "beta": 0.0 if not sparse_reason else np.nan,
                    "se_beta": 0.0 if not sparse_reason else np.nan,
                    "p_raw": np.nan,
                    "wald_chi2_3df": wald_chi2 if np.isfinite(wald_chi2) else np.nan,
                    "wald_df": wald_df,
                    "p_overall_3df": p_overall,
                    "ph_global_3df_p": ph_res["ph_global_3df_p"],
                    "ph_term_p": np.nan,
                    "n_total_model": n_tot,
                    "events_total_model": ev_tot,
                    "n_clusters": n_clust,
                    "estimable_note": "Reference"
                    if not sparse_reason
                    else sparse_reason,
                }
            )
        else:
            tname = f"P{lv}"
            if cph is not None:
                b = float(cph.params_[tname])
                se = float(cph.standard_errors_[tname])
                hr = float(np.exp(b))
                lo = float(
                    np.exp(cph.confidence_intervals_.loc[tname, "95% lower-bound"])
                )
                hi = float(
                    np.exp(cph.confidence_intervals_.loc[tname, "95% upper-bound"])
                )
                pv = float(cph.summary.loc[tname, "p"])
                note = "OK"
            else:
                b = se = hr = lo = hi = pv = np.nan
                note = sparse_reason
            rows.append(
                {
                    "profile": f"P{lv}",
                    "n": ng,
                    "events": evg,
                    "comp_deaths": cdg,
                    "py": pyg,
                    "rate_1000py": irg if np.isfinite(irg) else np.nan,
                    "hr": hr,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "beta": b,
                    "se_beta": se,
                    "p_raw": pv,
                    "wald_chi2_3df": wald_chi2 if np.isfinite(wald_chi2) else np.nan,
                    "wald_df": wald_df,
                    "p_overall_3df": p_overall,
                    "ph_global_3df_p": ph_res["ph_global_3df_p"],
                    "ph_term_p": ph_res["ph_per_term"].get(tname, (np.nan, np.nan))[1],
                    "n_total_model": n_tot,
                    "events_total_model": ev_tot,
                    "n_clusters": n_clust,
                    "estimable_note": note,
                }
            )
    return (pd.DataFrame(rows), cph, v_rob, ph_res, sub)


def compute_p2_linear_contrasts(
    cph_p1,
    v_rob_p1,
    df_p1_rows,
    sub_check,
    prof_col,
    cov_cols,
    time_col,
    status_col,
    cluster_col,
    start4_col,
):
    exp_names = ["P2", "P3", "P4"]
    beta = cph_p1.params_.loc[exp_names].to_numpy()
    V = v_rob_p1.loc[exp_names, exp_names].to_numpy()
    c_defs = [
        ("P1 vs P2", np.array([-1.0, 0.0, 0.0])),
        ("P3 vs P2", np.array([-1.0, 1.0, 0.0])),
        ("P4 vs P2", np.array([-1.0, 0.0, 1.0])),
    ]
    out = []
    for lbl, cvec in c_defs:
        est = float(cvec @ beta)
        se = float(np.sqrt(cvec @ V @ cvec))
        z = est / se
        pv = float(chi2.sf(z**2, 1))
        out.append(
            {
                "contrast": lbl,
                "hr": float(np.exp(est)),
                "ci_lo": float(np.exp(est - 1.959963984540054 * se)),
                "ci_hi": float(np.exp(est + 1.959963984540054 * se)),
                "beta": est,
                "se_beta": se,
                "p_raw": pv,
            }
        )
    chk_df, cph_p2, _, _, _ = fit_cox_profile_model(
        sub_check,
        prof_col,
        2,
        cov_cols,
        time_col,
        status_col,
        cluster_col=cluster_col,
        start4_col=start4_col,
        penalizer=0.0,
        run_ph=False,
    )
    assert cph_p2 is not None
    for row, lv in zip(out, [1, 3, 4]):
        r_refit = chk_df[chk_df["profile"] == f"P{lv}"].iloc[0]
        assert abs(row["hr"] - r_refit["hr"]) < 1e-05, (
            f"P2 contrast mismatch on P{lv}: {row['hr']} vs {r_refit['hr']}"
        )
        assert abs(row["se_beta"] - r_refit["se_beta"]) < 1e-05, (
            f"P2 SE mismatch on P{lv}: {row['se_beta']} vs {r_refit['se_beta']}"
        )
    return out


def fit_piecewise_and_logt(
    df, prof_col, cov_cols, time_col, status_col, cluster_col, start4_col, cut_yr
):
    sub, exp_terms, kept_covs = expand_design(
        df,
        prof_col,
        1,
        cov_cols,
        time_col,
        status_col,
        cluster_col=cluster_col,
        start4_col=start4_col,
    )
    sub["ev"] = (sub[status_col] == 1).astype(int)
    exp_names = [t for _, t in exp_terms]
    exp_names + kept_covs
    p1 = sub.copy()
    p1["t_p1"] = np.minimum(p1[time_col], cut_yr)
    p1["ev_p1"] = ((p1["ev"] == 1) & (p1[time_col] <= cut_yr)).astype(int)
    p2 = sub[sub[time_col] > cut_yr].copy()
    p2["t_p2"] = p2[time_col] - cut_yr
    p2["ev_p2"] = p2["ev"]
    pw_rows = []
    for plbl, pdf, tc, ec in [
        (f"Early (0-{cut_yr:.0f}y)", p1, "t_p1", "ev_p1"),
        (f"Late (>{cut_yr:.0f}y)", p2, "t_p2", "ev_p2"),
    ]:
        c_ok = [c for c in kept_covs if pdf[c].nunique() > 1]
        fit_d = pdf[[*exp_names, *c_ok, tc, ec, cluster_col]].copy()
        ev_tot = int(fit_d[ec].sum())
        cph, v_pw = fit_cox_and_robust_vcov(
            fit_d,
            penalizer=0.0,
            duration_col=tc,
            event_col=ec,
            cluster_col=cluster_col,
            robust=True,
        )
        bp = cph.params_.loc[exp_names].to_numpy()
        Vp = v_pw.loc[exp_names, exp_names].to_numpy()
        w3 = float(bp @ np.linalg.solve(Vp, bp))
        p3 = float(chi2.sf(w3, 3))
        for lv, tname in exp_terms:
            pw_rows.append(
                {
                    "period": plbl,
                    "n_at_risk": len(fit_d),
                    "events_total": ev_tot,
                    "profile": tname,
                    "events_group": int(pdf.loc[pdf[prof_col] == lv, ec].sum()),
                    "hr": float(np.exp(cph.params_[tname])),
                    "ci_lo": float(
                        np.exp(cph.confidence_intervals_.loc[tname, "95% lower-bound"])
                    ),
                    "ci_hi": float(
                        np.exp(cph.confidence_intervals_.loc[tname, "95% upper-bound"])
                    ),
                    "p_raw": float(cph.summary.loc[tname, "p"]),
                    "wald_3df_p": p3,
                }
            )
    cp1 = p1[[*exp_names, *kept_covs, cluster_col]].copy()
    cp1["start"] = 0.0
    cp1["stop"] = p1["t_p1"].to_numpy()
    cp1["ev_cp"] = p1["ev_p1"].to_numpy()
    cp1["late"] = 0.0
    cp2 = p2[[*exp_names, *kept_covs, cluster_col]].copy()
    cp2["start"] = cut_yr
    cp2["stop"] = p2[time_col].to_numpy()
    cp2["ev_cp"] = p2["ev_p2"].to_numpy()
    cp2["late"] = 1.0
    cp = pd.concat([cp1, cp2], ignore_index=True)
    cp = cp[cp["stop"] > cp["start"] + 1e-06].copy()
    int_names = []
    for tname in exp_names:
        inm = f"{tname}_x_late"
        cp[inm] = cp[tname] * cp["late"]
        int_names.append(inm)
    c_ok_cp = [c for c in kept_covs if cp[c].nunique() > 1]
    cph_int, v_int = fit_cox_and_robust_vcov(
        cp[[*exp_names, *int_names, *c_ok_cp, "start", "stop", "ev_cp", cluster_col]],
        penalizer=0.0,
        duration_col="stop",
        entry_col="start",
        event_col="ev_cp",
        cluster_col=cluster_col,
        robust=True,
    )
    bi = cph_int.params_.loc[int_names].to_numpy()
    Vi = v_int.loc[int_names, int_names].to_numpy()
    w_int = float(bi @ np.linalg.solve(Vi, bi))
    p_int = float(chi2.sf(w_int, 3))
    return (pw_rows, w_int, p_int)


def fit_fine_gray_clustered(
    df, prof_col, ref_val, cov_cols, time_col, status_col, cluster_col, start4_col=None
):
    sub, exp_terms, kept_covs = expand_design(
        df,
        prof_col,
        ref_val,
        cov_cols,
        time_col,
        status_col,
        cluster_col=cluster_col,
        start4_col=start4_col,
    )
    exp_names = [t for _, t in exp_terms]
    use_cols = exp_names + kept_covs
    km_c = KaplanMeierFitter()
    km_c.fit(sub[time_col], event_observed=(sub[status_col] == 0).astype(int))
    max_t = float(sub[time_col].max())
    non_comp = sub.loc[sub[status_col] != 2, [*use_cols, cluster_col]].copy()
    non_comp["start"] = 0.0
    non_comp["stop"] = sub.loc[sub[status_col] != 2, time_col].to_numpy()
    non_comp["ev"] = (
        (sub.loc[sub[status_col] != 2, status_col] == 1).astype(int).to_numpy()
    )
    non_comp["w"] = 1.0
    comp_mask = sub[status_col] == 2
    comp_parts = []
    if comp_mask.any():
        comp_sub = sub.loc[comp_mask, [*use_cols, cluster_col]].copy()
        comp_t = sub.loc[comp_mask, time_col].to_numpy()
        c0 = comp_sub.copy()
        c0["start"] = 0.0
        c0["stop"] = comp_t
        c0["ev"] = 0
        c0["w"] = 1.0
        comp_parts.append(c0)
        grid = np.arange(0.5, max_t + 0.5, 0.5)
        g_comp = np.maximum(
            km_c.predict(np.maximum(comp_t - 1e-06, 0.0)).to_numpy(), 0.05
        )
        later_mask = grid[None, :] > comp_t[:, None]
        r_idx, g_idx = np.where(later_mask)
        if len(r_idx) > 0:
            starts = np.where(
                g_idx == 0, comp_t[r_idx], np.maximum(comp_t[r_idx], grid[g_idx - 1])
            )
            stops = np.minimum(grid[g_idx], max_t + 0.01)
            g_starts = np.maximum(
                km_c.predict(np.maximum(starts - 1e-06, 0.0)).to_numpy(), 0.05
            )
            ws = np.clip(g_starts / g_comp[r_idx], 0.05, 5.0)
            exp_df = comp_sub.iloc[r_idx].copy()
            exp_df["start"] = starts
            exp_df["stop"] = stops
            exp_df["ev"] = 0
            exp_df["w"] = ws
            comp_parts.append(exp_df)
    long_df = pd.concat([non_comp, *comp_parts], ignore_index=True)
    long_df = long_df[long_df["stop"] > long_df["start"] + 1e-06].copy()
    cph, v_fg = fit_cox_and_robust_vcov(
        long_df[[*use_cols, "start", "stop", "ev", "w", cluster_col]],
        penalizer=0.0,
        duration_col="stop",
        entry_col="start",
        event_col="ev",
        weights_col="w",
        cluster_col=cluster_col,
        robust=True,
    )
    bp = cph.params_.loc[exp_names].to_numpy()
    Vp = v_fg.loc[exp_names, exp_names].to_numpy()
    wald3 = float(bp @ np.linalg.solve(Vp, bp))
    p3 = float(chi2.sf(wald3, 3))
    out_rows = []
    for lv in [int(ref_val)] + [lv for lv, _ in exp_terms]:
        g = sub[sub[prof_col] == lv]
        if lv == int(ref_val):
            out_rows.append(
                {
                    "profile": f"P{lv}",
                    "n": len(g),
                    "events": int((g[status_col] == 1).sum()),
                    "comp_deaths": int((g[status_col] == 2).sum()),
                    "py": float(g[time_col].sum()),
                    "shr": 1.0,
                    "ci_lo": 1.0,
                    "ci_hi": 1.0,
                    "p_raw": np.nan,
                    "wald_chi2_3df": wald3,
                    "p_overall_3df": p3,
                }
            )
        else:
            tn = f"P{lv}"
            out_rows.append(
                {
                    "profile": f"P{lv}",
                    "n": len(g),
                    "events": int((g[status_col] == 1).sum()),
                    "comp_deaths": int((g[status_col] == 2).sum()),
                    "py": float(g[time_col].sum()),
                    "shr": float(np.exp(cph.params_[tn])),
                    "ci_lo": float(
                        np.exp(cph.confidence_intervals_.loc[tn, "95% lower-bound"])
                    ),
                    "ci_hi": float(
                        np.exp(cph.confidence_intervals_.loc[tn, "95% upper-bound"])
                    ),
                    "p_raw": float(cph.summary.loc[tn, "p"]),
                    "wald_chi2_3df": wald3,
                    "p_overall_3df": p3,
                }
            )
    return pd.DataFrame(out_rows)


def classify_second_disease(
    sub_df, start4_col, cmm_fw_col, dm_fw_col, h_fw_col, s_fw_col
):
    ev_df = sub_df[sub_df["ev"] == 1]
    n_ev = len(ev_df)
    if n_ev == 0:
        return {"n_2nd_DM": 0, "n_2nd_Heart": 0, "n_2nd_Stroke": 0, "n_Simul_Dual": 0}
    c_dm = c_h = c_s = c_sim = 0
    for _, r in ev_df.iterrows():
        st4 = r[start4_col]
        fw = r[cmm_fw_col]
        hit_dm = (
            st4 != "2_DM_only" and np.isfinite(r[dm_fw_col]) and (r[dm_fw_col] == fw)
        )
        hit_h = (
            st4 != "3_Heart_only" and np.isfinite(r[h_fw_col]) and (r[h_fw_col] == fw)
        )
        hit_s = (
            st4 != "4_Stroke_only" and np.isfinite(r[s_fw_col]) and (r[s_fw_col] == fw)
        )
        nhit = int(hit_dm) + int(hit_h) + int(hit_s)
        if nhit >= 2:
            c_sim += 1
        elif hit_dm:
            c_dm += 1
        elif hit_h:
            c_h += 1
        elif hit_s:
            c_s += 1
        else:
            raise ValueError("No qualifying new disease at the first CMM visit")
    assert c_dm + c_h + c_s + c_sim == n_ev
    return {
        "n_2nd_DM": c_dm,
        "n_2nd_Heart": c_h,
        "n_2nd_Stroke": c_s,
        "n_Simul_Dual": c_sim,
    }


def main():
    ch = pd.read_csv(PRE2B_IND / "charls_p2b_modeling_9925.csv", low_memory=False)
    ch["ID"] = norm_id_charls(ch["ID"])
    el = pd.read_csv(PRE2B_IND / "elsa_p2b_modeling_path1_3281.csv", low_memory=False)
    el["idauniq"] = pd.to_numeric(el["idauniq"], errors="coerce").astype("Int64")
    ch_m1 = ["age", "female"]
    ch_m2 = [
        "age",
        "female",
        "edu_cat",
        "rural_status",
        "marry_status",
        "smoke_cur",
        "drink_cur",
    ]
    ch_m3_raw = [
        *ch_m2,
        "sbp_clean",
        "dyslip_harm_v2b",
        "egfr_clean",
        "med_htn_raw_strict",
        "med_lipid_raw_strict",
    ]
    ch_m3_hch = [
        *ch_m2,
        "sbp_clean",
        "dyslip_new_harm",
        "egfr_clean",
        "med_htn_strict",
        "med_lipid_strict",
    ]
    ch_m3_unk_raw = [
        *ch_m2,
        "sbp_clean",
        "dyslip_harm_v2b",
        "egfr_clean",
        "med_htn_3lvl_raw",
        "med_lipid_3lvl_raw",
    ]
    ch_m3_unk_hch = [
        *ch_m2,
        "sbp_clean",
        "dyslip_new_harm",
        "egfr_clean",
        "med_htn_3lvl_hch",
        "med_lipid_3lvl_hch",
    ]
    ch_m3_shared = [
        "age",
        "female",
        "edu_cat",
        "marry_status",
        "smoke_cur",
        "drink_cur",
        "sbp_clean",
        "dyslip_harm_v2b",
        "med_htn_raw_strict",
        "med_lipid_raw_strict",
    ]
    ch_m3_oldhtn = [
        *ch_m2,
        "htn_old",
        "dyslip_old",
        "egfr_clean",
        "med_htn_raw_strict",
        "med_lipid_raw_strict",
    ]
    el_m1 = ["age_core_pref", "female"]
    el_m2 = [
        "age_core_pref",
        "female",
        "edu_cat",
        "marry_status",
        "smoke_cur",
        "drink_cur",
    ]
    el_m2_nd = ["age_core_pref", "female", "edu_cat", "marry_status", "smoke_cur"]
    el_m3_raw = [
        *el_m2,
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_rawgate_strict",
        "med_lipid_rawgate_strict",
    ]
    el_m3_item = [
        *el_m2,
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_itemfix_strict",
        "med_lipid_itemfix_strict",
    ]
    el_m3_unk_raw = [
        *el_m2,
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_3lvl_rawgate",
        "med_lipid_3lvl_rawgate",
    ]
    el_m3_unk_item = [
        *el_m2,
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_3lvl_itemfix",
        "med_lipid_3lvl_itemfix",
    ]
    el_m3_nd_raw = [
        *el_m2_nd,
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_rawgate_strict",
        "med_lipid_rawgate_strict",
    ]
    el_m3_nd_item = [
        *el_m2_nd,
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_itemfix_strict",
        "med_lipid_itemfix_strict",
    ]
    el_m3_oldhtn = [
        *el_m2,
        "htn_old",
        "dyslip_old",
        "med_htn_rawgate_strict",
        "med_lipid_rawgate_strict",
    ]
    ch_fu = ch[ch["CritA_LiveOnly_cmm_status_mid"].notna()].copy()
    ch_m3_raw_df = ch_fu[ch_fu["m3_cov_rawSkip_2med_ok"].eq(1)].copy()
    ch_m3_hch_df = ch_fu[ch_fu["m3_cov_hch_2med_ok"].eq(1)].copy()
    ch_m3_unk_df = ch_fu[ch_fu["m3_cov_unkCat_ok"].eq(1)].copy()
    ch_m3_3md_df = ch_fu[ch_fu["m3_cov_hch_3med_ok"].eq(1)].copy()
    el_fu = el[el["CritA_Retain_Prior_cmm_status_mid"].notna()].copy()
    el_m3_raw_df = el_fu[el_fu["m3_cov_rawgate_2med_ok"].eq(1)].copy()
    el_m3_item_df = el_fu[el_fu["m3_cov_itemfix_2med_ok"].eq(1)].copy()
    el_m3_unk_df = el_fu[el_fu["m3_cov_unkCat_ok"].eq(1)].copy()
    t1_blocks = []
    cph_cache = {}
    ph_rows_t3 = []

    def run_and_store_t1(
        cohort,
        family_tag,
        sample_scope,
        spec_name,
        df_use,
        prof_col,
        cov_cols,
        time_col,
        status_col,
        cluster_col,
        start4_col=None,
        strata_col=None,
        cache_key=None,
    ):
        res, cph, v_rob, ph_res, sub_fit = fit_cox_profile_model(
            df_use,
            prof_col,
            1,
            cov_cols,
            time_col,
            status_col,
            cluster_col=cluster_col,
            strata_col=strata_col,
            start4_col=start4_col,
            penalizer=0.0,
            run_ph=True,
        )
        res.insert(0, "cohort", cohort)
        res.insert(1, "med_rule_family", family_tag)
        res.insert(2, "sample_scope", sample_scope)
        res.insert(3, "model_spec", spec_name)
        t1_blocks.append(res)
        if cache_key:
            cph_cache[cache_key] = (res, cph, v_rob, ph_res, sub_fit)
        if sample_scope in ("Same_Complete_M3", "MaxAvail") and spec_name in (
            "Crude",
            "Model1",
            "Model2",
            "Model3_Primary",
            "Model3_Stratified_Start4",
        ):
            ph_rows_t3.append(
                {
                    "cohort": cohort,
                    "med_rule_family": family_tag,
                    "sample_scope": sample_scope,
                    "model_spec": spec_name,
                    "n_model": int(res["n_total_model"].iloc[0]),
                    "events_model": int(res["events_total_model"].iloc[0]),
                    "ph_profile_3df_chi2": ph_res["ph_global_3df_chi2"]
                    if np.isfinite(ph_res["ph_global_3df_chi2"])
                    else np.nan,
                    "ph_profile_3df_p": ph_res["ph_global_3df_p"],
                    "ph_P2_p": ph_res["ph_per_term"]["P2"][1],
                    "ph_P3_p": ph_res["ph_per_term"]["P3"][1],
                    "ph_P4_p": ph_res["ph_per_term"]["P4"][1],
                    "ph_fullmodel_df": ph_res["ph_fullmodel_df"],
                    "ph_fullmodel_chi2": ph_res["ph_fullmodel_chi2"]
                    if np.isfinite(ph_res["ph_fullmodel_chi2"])
                    else np.nan,
                    "ph_fullmodel_p": ph_res["ph_fullmodel_p"],
                    "ph_flag_lt_0_05": int(
                        np.isfinite(ph_res["ph_global_3df_p"])
                        and ph_res["ph_global_3df_p"] < 0.05
                        or any(
                            (
                                np.isfinite(v[1]) and v[1] < 0.05
                                for v in ph_res["ph_per_term"].values()
                            )
                        )
                    ),
                }
            )
        return res

    for sn, cv, s4, st, ck in [
        ("Crude", [], None, None, None),
        ("Model1", ch_m1, None, None, None),
        ("Model2", ch_m2, None, None, None),
        ("Model3_Primary", ch_m3_raw, "start4_CritA", None, "CH_PRIMARY"),
        ("Model3_Stratified_Start4", ch_m3_raw, None, "start4_CritA", "CH_STRATA"),
        ("Model3_SharedCovs", ch_m3_shared, "start4_CritA", None, None),
    ]:
        run_and_store_t1(
            "CHARLS",
            "1_Primary_RawSkip_2Med",
            "Same_Complete_M3",
            sn,
            ch_m3_raw_df,
            "profile_p4",
            cv,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            start4_col=s4,
            strata_col=st,
            cache_key=ck,
        )
    for sn, cv in [("Crude", []), ("Model1", ch_m1), ("Model2", ch_m2)]:
        run_and_store_t1(
            "CHARLS",
            "1_Primary_RawSkip_2Med",
            "MaxAvail",
            sn,
            ch_fu,
            "profile_p4",
            cv,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
        )
    for sn, cv, s4, st, ck in [
        ("Crude", [], None, None, None),
        ("Model1", ch_m1, None, None, None),
        ("Model2", ch_m2, None, None, None),
        ("Model3_Primary", ch_m3_hch, "start4_CritA", None, "CH_HCH"),
        ("Model3_Stratified_Start4", ch_m3_hch, None, "start4_CritA", None),
    ]:
        run_and_store_t1(
            "CHARLS",
            "2_Companion_HCHARLS_2Med",
            "Same_Complete_M3",
            sn,
            ch_m3_hch_df,
            "profile_p4",
            cv,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            start4_col=s4,
            strata_col=st,
            cache_key=ck,
        )
    run_and_store_t1(
        "CHARLS",
        "3_Companion_UnkCat_2Med",
        "Same_Complete_M3",
        "Model3_Primary",
        ch_m3_unk_df,
        "profile_p4",
        ch_m3_unk_raw,
        "CritA_LiveOnly_cmm_time_mid",
        "CritA_LiveOnly_cmm_status_mid",
        "communityID",
        start4_col="start4_CritA",
        cache_key="CH_UNK",
    )
    run_and_store_t1(
        "CHARLS",
        "4_Companion_HCHARLS_3Med_InclDiab",
        "Same_Complete_M3",
        "Model3_Primary",
        ch_m3_3md_df,
        "profile_p4",
        ch_m3_hch,
        "CritA_LiveOnly_cmm_time_mid",
        "CritA_LiveOnly_cmm_status_mid",
        "communityID",
        start4_col="start4_CritA",
    )
    for sn, cv, s4, st, ck in [
        ("Crude", [], None, None, None),
        ("Model1", el_m1, None, None, None),
        ("Model2", el_m2, None, None, None),
        ("Model3_Primary", el_m3_raw, "start4_CritA_Retain_Prior", None, "EL_PRIMARY"),
        (
            "Model3_Stratified_Start4",
            el_m3_raw,
            None,
            "start4_CritA_Retain_Prior",
            "EL_STRATA",
        ),
    ]:
        run_and_store_t1(
            "ELSA",
            "1_Primary_RawSkip_2Med",
            "Same_Complete_M3",
            sn,
            el_m3_raw_df,
            "profile_m1_local_proj",
            cv,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            start4_col=s4,
            strata_col=st,
            cache_key=ck,
        )
    for sn, cv in [("Crude", []), ("Model1", el_m1), ("Model2", el_m2)]:
        run_and_store_t1(
            "ELSA",
            "1_Primary_RawSkip_2Med",
            "MaxAvail",
            sn,
            el_fu,
            "profile_m1_local_proj",
            cv,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
        )
    for sn, cv, s4, st, ck in [
        ("Crude", [], None, None, None),
        ("Model1", el_m1, None, None, None),
        ("Model2", el_m2, None, None, None),
        ("Model3_Primary", el_m3_item, "start4_CritA_Retain_Prior", None, "EL_ITEM"),
        (
            "Model3_Stratified_Start4",
            el_m3_item,
            None,
            "start4_CritA_Retain_Prior",
            None,
        ),
    ]:
        run_and_store_t1(
            "ELSA",
            "2_Companion_ItemFix_2Med",
            "Same_Complete_M3",
            sn,
            el_m3_item_df,
            "profile_m1_local_proj",
            cv,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            start4_col=s4,
            strata_col=st,
            cache_key=ck,
        )
    run_and_store_t1(
        "ELSA",
        "3_Companion_UnkCat_2Med",
        "Same_Complete_M3",
        "Model3_Primary",
        el_m3_unk_df,
        "profile_m1_local_proj",
        el_m3_unk_raw,
        "CritA_Retain_Prior_cmm_time_mid",
        "CritA_Retain_Prior_cmm_status_mid",
        "hh4hhid",
        start4_col="start4_CritA_Retain_Prior",
        cache_key="EL_UNK",
    )
    t1_df = pd.concat(t1_blocks, ignore_index=True)
    t1_df["p_holm_6"] = np.nan
    t1_df["p_overall_holm_2"] = np.nan
    holm_rows = []
    pair_specs = [
        (
            "1_Primary_RawSkip_2Med",
            "1_Primary_RawSkip_2Med",
            "Model3_Primary",
            "Primary_CompleteSkip_2Med_M3",
        ),
        (
            "1_Primary_RawSkip_2Med",
            "1_Primary_RawSkip_2Med",
            "Model3_Stratified_Start4",
            "Primary_CompleteSkip_2Med_M3_StratStart4",
        ),
        (
            "2_Companion_HCHARLS_2Med",
            "2_Companion_ItemFix_2Med",
            "Model3_Primary",
            "Companion_HCHARLS8735_ItemFix2599_M3",
        ),
        (
            "3_Companion_UnkCat_2Med",
            "3_Companion_UnkCat_2Med",
            "Model3_Primary",
            "Companion_UnkCat_9092_2600_M3",
        ),
    ]
    for f_ch, f_el, mspec, fam_lbl in pair_specs:
        m_ch = (
            (t1_df["cohort"] == "CHARLS")
            & (t1_df["med_rule_family"] == f_ch)
            & (t1_df["sample_scope"] == "Same_Complete_M3")
            & (t1_df["model_spec"] == mspec)
        )
        m_el = (
            (t1_df["cohort"] == "ELSA")
            & (t1_df["med_rule_family"] == f_el)
            & (t1_df["sample_scope"] == "Same_Complete_M3")
            & (t1_df["model_spec"] == mspec)
        )
        p2_ch = float(t1_df.loc[m_ch, "p_overall_3df"].iloc[0])
        p2_el = float(t1_df.loc[m_el, "p_overall_3df"].iloc[0])
        adj2 = holm_adjust([p2_ch, p2_el])
        t1_df.loc[m_ch, "p_overall_holm_2"] = adj2[0]
        t1_df.loc[m_el, "p_overall_holm_2"] = adj2[1]
        idx_ch = t1_df.index[m_ch & t1_df["profile"].isin(["P2", "P3", "P4"])].tolist()
        idx_el = t1_df.index[m_el & t1_df["profile"].isin(["P2", "P3", "P4"])].tolist()
        idx6 = idx_ch + idx_el
        adj6 = holm_adjust(t1_df.loc[idx6, "p_raw"].to_numpy())
        t1_df.loc[idx6, "p_holm_6"] = adj6
        for coh, mk, po, pah in [
            ("CHARLS", m_ch, p2_ch, adj2[0]),
            ("ELSA", m_el, p2_el, adj2[1]),
        ]:
            w3 = float(t1_df.loc[mk, "wald_chi2_3df"].iloc[0])
            holm_rows.append(
                {
                    "family": fam_lbl,
                    "test_group": "Primary_2Test_Overall_3df_Wald",
                    "cohort": coh,
                    "contrast": "Overall 3-df (P1-P4)",
                    "hr": np.nan,
                    "ci_lo": np.nan,
                    "ci_hi": np.nan,
                    "stat_chi2": w3,
                    "p_raw": po,
                    "p_holm": pah,
                    "note": "Prespecified V2.1 primary overall test (Holm across 2 cohorts)",
                }
            )
        for ix, pah6 in zip(idx6, adj6):
            r = t1_df.loc[ix]
            holm_rows.append(
                {
                    "family": fam_lbl,
                    "test_group": "Secondary_6Test_Pairwise_vs_P1",
                    "cohort": r["cohort"],
                    "contrast": f"{r['profile']} vs P1",
                    "hr": r["hr"],
                    "ci_lo": r["ci_lo"],
                    "ci_hi": r["ci_hi"],
                    "stat_chi2": np.nan,
                    "p_raw": r["p_raw"],
                    "p_holm": pah6,
                    "note": "Holm across 6 pairwise vs-P1 contrasts (3 per cohort)",
                }
            )
    for fam_lbl, coh, ck, df_chk, pcol, covs, tc, sc, clc, s4c in [
        (
            "Primary_CompleteSkip_2Med_M3",
            "CHARLS",
            "CH_PRIMARY",
            ch_m3_raw_df,
            "profile_p4",
            ch_m3_raw,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
        ),
        (
            "Primary_CompleteSkip_2Med_M3",
            "ELSA",
            "EL_PRIMARY",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m3_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
        ),
        (
            "Companion_HCHARLS8735_ItemFix2599_M3",
            "CHARLS",
            "CH_HCH",
            ch_m3_hch_df,
            "profile_p4",
            ch_m3_hch,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
        ),
        (
            "Companion_HCHARLS8735_ItemFix2599_M3",
            "ELSA",
            "EL_ITEM",
            el_m3_item_df,
            "profile_m1_local_proj",
            el_m3_item,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
        ),
    ]:
        res_p1, cph_p1, v_rob_p1, _, _ = cph_cache[ck]
        p2_cons = compute_p2_linear_contrasts(
            cph_p1, v_rob_p1, res_p1, df_chk, pcol, covs, tc, sc, clc, s4c
        )
        for c_item in p2_cons:
            holm_rows.append(
                {
                    "family": fam_lbl,
                    "test_group": "Supplement_P2_LargestGroup_LinearContrast",
                    "cohort": coh,
                    "contrast": c_item["contrast"],
                    "hr": c_item["hr"],
                    "ci_lo": c_item["ci_lo"],
                    "ci_hi": c_item["ci_hi"],
                    "stat_chi2": np.nan,
                    "p_raw": c_item["p_raw"],
                    "p_holm": np.nan,
                    "note": "Exact linear contrast from SAME primary M3 covariance matrix (display re-expression only, NOT independent robustness)",
                }
            )
    t1_df.to_csv(
        OUT_DIR / "T2B_01_cmm_primary_crude_m1_m2_m3.csv",
        index=False,
        encoding="utf-8-sig",
    )
    t2_df = pd.DataFrame(holm_rows)
    t2_df.to_csv(
        OUT_DIR / "T2B_02_cmm_p2_ref_contrast_and_holm_family.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pw_all = []
    for coh, fam, df_u, pcol, covs, tc, sc, clc, s4c, cut in [
        (
            "CHARLS",
            "1_Primary_RawSkip_2Med",
            ch_m3_raw_df,
            "profile_p4",
            ch_m3_raw,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            3.0,
        ),
        (
            "CHARLS",
            "2_Companion_HCHARLS_2Med",
            ch_m3_hch_df,
            "profile_p4",
            ch_m3_hch,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            3.0,
        ),
        (
            "ELSA",
            "1_Primary_RawSkip_2Med",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m3_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            5.0,
        ),
        (
            "ELSA",
            "2_Companion_ItemFix_2Med",
            el_m3_item_df,
            "profile_m1_local_proj",
            el_m3_item,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            5.0,
        ),
    ]:
        pwr, w_i, p_i = fit_piecewise_and_logt(df_u, pcol, covs, tc, sc, clc, s4c, cut)
        for r in pwr:
            pw_all.append(
                {
                    "cohort": coh,
                    "med_rule_family": fam,
                    "period_interaction_3df_chi2": w_i,
                    "period_interaction_3df_p": p_i,
                    **r,
                }
            )
    t3_ph = pd.DataFrame(ph_rows_t3)
    t3_pw = pd.DataFrame(pw_all)
    t3_ph.to_csv(
        OUT_DIR / "T2B_03a_cmm_ph_schoenfeld_diagnostics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    t3_pw.to_csv(
        OUT_DIR / "T2B_03b_cmm_piecewise_time_varying.csv",
        index=False,
        encoding="utf-8-sig",
    )
    t4_rows = []
    t4_int_rows = []
    for (
        coh,
        fam,
        df_u,
        pcol,
        m1_c,
        m3_c,
        tc,
        sc,
        clc,
        s4c,
        fw_cmm,
        fw_dm,
        fw_h,
        fw_s,
    ) in [
        (
            "CHARLS",
            "1_Primary_RawSkip_2Med",
            ch_m3_raw_df,
            "profile_p4",
            ch_m1,
            ch_m3_raw,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            "CritA_LiveOnly_cmm_first_w",
            "first_w_dm_A",
            "first_w_heart",
            "first_w_stroke",
        ),
        (
            "CHARLS",
            "2_Companion_HCHARLS_2Med",
            ch_m3_hch_df,
            "profile_p4",
            ch_m1,
            ch_m3_hch,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            "CritA_LiveOnly_cmm_first_w",
            "first_w_dm_A",
            "first_w_heart",
            "first_w_stroke",
        ),
        (
            "ELSA",
            "1_Primary_RawSkip_2Med",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m1,
            el_m3_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            "CritA_Retain_Prior_cmm_first_w",
            "first_w_CritA_RP_diabetes",
            "first_w_CritA_RP_heart",
            "first_w_CritA_RP_stroke",
        ),
        (
            "ELSA",
            "2_Companion_ItemFix_2Med",
            el_m3_item_df,
            "profile_m1_local_proj",
            el_m1,
            el_m3_item,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            "CritA_Retain_Prior_cmm_first_w",
            "first_w_CritA_RP_diabetes",
            "first_w_CritA_RP_heart",
            "first_w_CritA_RP_stroke",
        ),
    ]:
        strata_defs = [
            ("1_0CMD", df_u[df_u[s4c] == "1_0CMD"]),
            ("2_DM_only", df_u[df_u[s4c] == "2_DM_only"]),
            ("3_Heart_only", df_u[df_u[s4c] == "3_Heart_only"]),
            ("4_Stroke_only", df_u[df_u[s4c] == "4_Stroke_only"]),
            (
                "Collapsed_Any_1CMD",
                df_u[df_u[s4c].isin(["2_DM_only", "3_Heart_only", "4_Stroke_only"])],
            ),
        ]
        for st_lbl, sdf in strata_defs:
            s4_in = s4c if st_lbl == "Collapsed_Any_1CMD" else None
            r_m1, _, _, _, _ = fit_cox_profile_model(
                sdf,
                pcol,
                1,
                m1_c,
                tc,
                sc,
                cluster_col=clc,
                start4_col=s4_in,
                penalizer=0.0,
                run_ph=False,
                min_stratum_events=20,
            )
            r_m3, _, _, _, _ = fit_cox_profile_model(
                sdf,
                pcol,
                1,
                m3_c,
                tc,
                sc,
                cluster_col=clc,
                start4_col=s4_in,
                penalizer=0.0,
                run_ph=False,
                min_stratum_events=20,
            )
            sdf2 = sdf.copy()
            sdf2["ev"] = (sdf2[sc] == 1).astype(int)
            for lv in [1, 2, 3, 4]:
                g = sdf2[sdf2[pcol] == lv]
                d2 = classify_second_disease(g, s4c, fw_cmm, fw_dm, fw_h, fw_s)
                rm1 = r_m1[r_m1["profile"] == f"P{lv}"].iloc[0]
                rm3 = r_m3[r_m3["profile"] == f"P{lv}"].iloc[0]
                t4_rows.append(
                    {
                        "cohort": coh,
                        "med_rule_family": fam,
                        "starting_state": st_lbl,
                        "profile": f"P{lv}",
                        "n": int(rm3["n"]),
                        "events_cmm": int(rm3["events"]),
                        "comp_deaths": int(rm3["comp_deaths"]),
                        "py": rm3["py"],
                        "rate_1000py": rm3["rate_1000py"],
                        **d2,
                        "m1_hr": rm1["hr"],
                        "m1_ci_lo": rm1["ci_lo"],
                        "m1_ci_hi": rm1["ci_hi"],
                        "m1_p_raw": rm1["p_raw"],
                        "m1_wald_3df_p": rm1["p_overall_3df"],
                        "m3_hr": rm3["hr"],
                        "m3_ci_lo": rm3["ci_lo"],
                        "m3_ci_hi": rm3["ci_hi"],
                        "m3_p_raw": rm3["p_raw"],
                        "m3_wald_3df_p": rm3["p_overall_3df"],
                        "estimable_note": rm3["estimable_note"],
                    }
                )
        sub_i, exp_i, cov_i = expand_design(
            df_u, pcol, 1, m3_c, tc, sc, cluster_col=clc, start4_col=s4c
        )
        sub_i["ev"] = (sub_i[sc] == 1).astype(int)
        sub_i["is_1cmd"] = (sub_i[s4c] != "1_0CMD").astype(float)
        en = [t for _, t in exp_i]
        in3 = []
        for t in en:
            nm = f"{t}_x_1cmd"
            sub_i[nm] = sub_i[t] * sub_i["is_1cmd"]
            in3.append(nm)
        cph_i3, v_i3 = fit_cox_and_robust_vcov(
            sub_i[[*en, *in3, *cov_i, tc, "ev", clc]],
            penalizer=0.0,
            duration_col=tc,
            event_col="ev",
            cluster_col=clc,
            robust=True,
        )
        b3 = cph_i3.params_.loc[in3].to_numpy()
        V3 = v_i3.loc[in3, in3].to_numpy()
        w_i3 = float(b3 @ np.linalg.solve(V3, b3))
        t4_int_rows.append(
            {
                "cohort": coh,
                "med_rule_family": fam,
                "interaction_test": "Profile x Any_1CMD (0 CMD vs 1 CMD)",
                "df": 3,
                "wald_chi2": w_i3,
                "p_interaction": float(chi2.sf(w_i3, 3)),
                "note": "Cluster-robust M3 interaction Wald test (still adjusting for 4-cat start4 main effects)",
            }
        )
        st_ev_ok = all(
            (
                int(
                    (
                        (df_u[s4c] == "4_Stroke_only")
                        & (df_u[pcol] == lv)
                        & (df_u[sc] == 1)
                    ).sum()
                )
                > 0
                for lv in [1, 2, 3, 4]
            )
        )
        if st_ev_ok:
            in9 = []
            for t in en:
                for suf in ("st4_dm", "st4_heart", "st4_stroke"):
                    nm = f"{t}_x_{suf}"
                    sub_i[nm] = sub_i[t] * sub_i[suf]
                    in9.append(nm)
            try:
                cph_i9, v_i9 = fit_cox_and_robust_vcov(
                    sub_i[[*en, *in9, *cov_i, tc, "ev", clc]],
                    penalizer=0.0,
                    duration_col=tc,
                    event_col="ev",
                    cluster_col=clc,
                    robust=True,
                )
                b9 = cph_i9.params_.loc[in9].to_numpy()
                V9 = v_i9.loc[in9, in9].to_numpy()
                w_i9 = float(b9 @ np.linalg.solve(V9, b9))
                t4_int_rows.append(
                    {
                        "cohort": coh,
                        "med_rule_family": fam,
                        "interaction_test": "Profile x Start4 (Full 4-level)",
                        "df": 9,
                        "wald_chi2": w_i9,
                        "p_interaction": float(chi2.sf(w_i9, 9)),
                        "note": "Full 9-df cluster-robust M3 interaction Wald test",
                    }
                )
            except Exception:
                t4_int_rows.append(
                    {
                        "cohort": coh,
                        "med_rule_family": fam,
                        "interaction_test": "Profile x Start4 (Full 4-level)",
                        "df": 9,
                        "wald_chi2": np.nan,
                        "p_interaction": np.nan,
                        "note": "NE: non-convergent sparse interaction",
                    }
                )
        else:
            t4_int_rows.append(
                {
                    "cohort": coh,
                    "med_rule_family": fam,
                    "interaction_test": "Profile x Start4 (Full 4-level)",
                    "df": 9,
                    "wald_chi2": np.nan,
                    "p_interaction": np.nan,
                    "note": "NE: zero CMM events in >=1 Stroke_only x Profile cell; see 3-df Profile x Any_1CMD & 6-df (0CMD/DM/Heart) test",
                }
            )
        sub_3g = df_u[df_u[s4c].isin(["1_0CMD", "2_DM_only", "3_Heart_only"])].copy()
        sub_6, exp_6, cov_6 = expand_design(
            sub_3g, pcol, 1, m3_c, tc, sc, cluster_col=clc, start4_col=s4c
        )
        sub_6["ev"] = (sub_6[sc] == 1).astype(int)
        in6 = []
        for t in [x for _, x in exp_6]:
            for suf in ("st4_dm", "st4_heart"):
                nm = f"{t}_x_{suf}"
                sub_6[nm] = sub_6[t] * sub_6[suf]
                in6.append(nm)
        cph_i6, v_i6 = fit_cox_and_robust_vcov(
            sub_6[[*[x for _, x in exp_6], *in6, *cov_6, tc, "ev", clc]],
            penalizer=0.0,
            duration_col=tc,
            event_col="ev",
            cluster_col=clc,
            robust=True,
        )
        b6 = cph_i6.params_.loc[in6].to_numpy()
        V6 = v_i6.loc[in6, in6].to_numpy()
        w_i6 = float(b6 @ np.linalg.solve(V6, b6))
        t4_int_rows.append(
            {
                "cohort": coh,
                "med_rule_family": fam,
                "interaction_test": "Profile x Start3 (0CMD / DM_only / Heart_only)",
                "df": 6,
                "wald_chi2": w_i6,
                "p_interaction": float(chi2.sf(w_i6, 6)),
                "note": "6-df cluster-robust M3 interaction excluding sparse Stroke_only",
            }
        )
    t4_df = pd.DataFrame(t4_rows)
    t4_int_df = pd.DataFrame(t4_int_rows)
    t4_df.to_csv(
        OUT_DIR / "T2B_04a_cmm_start4_stratified_and_2nd_disease.csv",
        index=False,
        encoding="utf-8-sig",
    )
    t4_int_df.to_csv(
        OUT_DIR / "T2B_04b_cmm_start4_interaction_tests.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fg_rows = []
    for fam, df_u, cov_m3 in [
        ("1_Primary_RawSkip_2Med", ch_m3_raw_df, ch_m3_raw),
        ("2_Companion_HCHARLS_2Med", ch_m3_hch_df, ch_m3_hch),
        ("3_Companion_UnkCat_2Med", ch_m3_unk_df, ch_m3_unk_raw),
    ]:
        for sn, cv, s4 in [
            ("Crude", [], None),
            ("Model1", ch_m1, None),
            ("Model2", ch_m2, None),
            ("Model3_Primary", cov_m3, "start4_CritA"),
        ]:
            if fam != "1_Primary_RawSkip_2Med" and sn != "Model3_Primary":
                continue
            fg = fit_fine_gray_clustered(
                df_u,
                "profile_p4",
                1,
                cv,
                "CritA_LiveOnly_cmm_time_mid",
                "CritA_LiveOnly_cmm_status_mid",
                "communityID",
                start4_col=s4,
            )
            fg.insert(0, "cohort", "CHARLS")
            fg.insert(1, "med_rule_family", fam)
            fg.insert(2, "model_spec", f"FineGray_{sn}")
            fg_rows.append(fg)
    el_w56 = el[
        el["CritA_WinW5W6_CompDeath_cmm_status_mid"].notna()
        & el["m3_cov_rawgate_2med_ok"].eq(1)
    ].copy()
    el_w56_cs, _, _, _, _ = fit_cox_profile_model(
        el_w56,
        "profile_m1_local_proj",
        1,
        el_m3_raw,
        "CritA_WinW5W6_CompDeath_cmm_time_mid",
        "CritA_WinW5W6_CompDeath_cmm_status_mid",
        cluster_col="hh4hhid",
        start4_col="start4_CritA_Retain_Prior",
        penalizer=0.0,
        run_ph=False,
        min_stratum_events=20,
    )
    el_w56_fg = (
        fit_fine_gray_clustered(
            el_w56,
            "profile_m1_local_proj",
            1,
            el_m3_raw,
            "CritA_WinW5W6_CompDeath_cmm_time_mid",
            "CritA_WinW5W6_CompDeath_cmm_status_mid",
            "hh4hhid",
            start4_col="start4_CritA_Retain_Prior",
        )
        if int((el_w56["CritA_WinW5W6_CompDeath_cmm_status_mid"] == 1).sum()) >= 20
        else pd.DataFrame()
    )
    if len(el_w56_fg):
        el_w56_fg.insert(0, "cohort", "ELSA_W5W6_MortVerified_SubWindow")
        el_w56_fg.insert(1, "med_rule_family", "1_Primary_RawSkip_2Med")
        el_w56_fg.insert(2, "model_spec", "FineGray_Model3_W5W6")
        fg_rows.append(el_w56_fg)
    el_w56_cs_fmt = el_w56_cs[
        [
            "profile",
            "n",
            "events",
            "comp_deaths",
            "py",
            "hr",
            "ci_lo",
            "ci_hi",
            "p_raw",
            "wald_chi2_3df",
            "p_overall_3df",
        ]
    ].rename(columns={"hr": "shr"})
    el_w56_cs_fmt.insert(0, "cohort", "ELSA_W5W6_MortVerified_SubWindow")
    el_w56_cs_fmt.insert(1, "med_rule_family", "1_Primary_RawSkip_2Med")
    el_w56_cs_fmt.insert(2, "model_spec", "CauseSpecific_Model3_W5W6")
    fg_rows.append(el_w56_cs_fmt)
    t5_fg = pd.concat(fg_rows, ignore_index=True)
    t5_fg.to_csv(
        OUT_DIR / "T2B_05a_competing_risk_finegray_shr.csv",
        index=False,
        encoding="utf-8-sig",
    )
    sens_blocks = []

    def add_sens(
        cohort, sid, slbl, df_u, pcol, covs, tc, sc, clc, s4c=None, stc=None, note=""
    ):
        r, _, _, _, _ = fit_cox_profile_model(
            df_u,
            pcol,
            1,
            covs,
            tc,
            sc,
            cluster_col=clc,
            start4_col=s4c,
            strata_col=stc,
            penalizer=0.0,
            run_ph=False,
        )
        r.insert(0, "cohort", cohort)
        r.insert(1, "sensitivity_id", sid)
        r.insert(2, "sensitivity_label", slbl)
        r["design_note"] = note
        sens_blocks.append(r)

    ch_s_specs = [
        (
            "S01",
            "Primary: RawW3Skip 2-Med + CritA + LiveOnly_DeathMidpoint",
            ch_m3_raw_df,
            "profile_p4",
            ch_m3_raw,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            "Phase 2B CHARLS primary anchor",
        ),
        (
            "S02",
            "Med Control: H_CHARLS 2-Med Strict (drop med_diab only)",
            ch_m3_hch_df,
            "profile_p4",
            ch_m3_hch,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            "Matches single-step med_diab removal denominator",
        ),
        (
            "S03",
            "Med Control: Unknown as 3rd Category (RawW3 coding, N=9,092)",
            ch_m3_unk_df,
            "profile_p4",
            ch_m3_unk_raw,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            "Retains all M2+lab complete; zero med exclusions",
        ),
        (
            "S04",
            "Med Control: Unknown as 3rd Category (H_CHARLS coding, N=9,092)",
            ch_m3_unk_df,
            "profile_p4",
            ch_m3_unk_hch,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            "H_CHARLS 3-level meds on same 9,092",
        ),
        (
            "S05",
            "Med Control: Require med_diab Complete (H_CHARLS 3-Med denom)",
            ch_m3_3md_df,
            "profile_p4",
            ch_m3_hch,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            "User-requested 8,611 CHARLS control",
        ),
        (
            "S06",
            "Stratified Baseline Hazard by 4-Cat Start4 (strata=start4)",
            ch_m3_raw_df,
            "profile_p4",
            ch_m3_raw,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            None,
            "start4_CritA",
            "R2.4 non-proportional baseline hazard by starting state",
        ),
        (
            "S07",
            "Cross-Cohort Shared Covariates (drop rural & eGFR)",
            ch_m3_raw_df,
            "profile_p4",
            ch_m3_shared,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            "V2.1 identical M3 covariate set to ELSA",
        ),
        (
            "S08",
            "Legacy Binary HTN & Dyslip Status (htn_old + dyslip_old)",
            ch_m3_raw_df,
            "profile_p4",
            ch_m3_oldhtn,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            "R2.5 bridge vs continuous SBP + harmonized dyslip",
        ),
        (
            "S09",
            "Glycemic Crit C (Self-Reported Diag / Med Only, no HbA1c)",
            ch[
                ch["CritC_LiveOnly_cmm_status_mid"].notna()
                & ch["m3_cov_rawSkip_2med_ok"].eq(1)
            ],
            "profile_p4",
            ch_m3_raw,
            "CritC_LiveOnly_cmm_time_mid",
            "CritC_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritC",
            None,
            "Crit C baseline definition",
        ),
        (
            "S10",
            "Glycemic Crit B (Diag / Med / HbA1c>=6.5% / FPG>=126)",
            ch[
                ch["CritB_LiveOnly_cmm_status_mid"].notna()
                & ch["m3_cov_rawSkip_2med_ok"].eq(1)
            ],
            "profile_p4",
            ch_m3_raw,
            "CritB_LiveOnly_cmm_time_mid",
            "CritB_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritB",
            None,
            "Crit B dual-lab baseline definition",
        ),
        (
            "S11",
            "Visit-Date Clock (Right-Endpoint Interview Date)",
            ch_m3_raw_df,
            "profile_p4",
            ch_m3_raw,
            "CritA_LiveOnly_cmm_time_vis",
            "CritA_LiveOnly_cmm_status_vis",
            "communityID",
            "start4_CritA",
            None,
            "Visit-date instead of interval midpoint",
        ),
        (
            "S12",
            "Death Interval Start (LiveStart)",
            ch[
                ch["CritA_LiveStart_cmm_status_mid"].notna()
                & ch["m3_cov_rawSkip_2med_ok"].eq(1)
            ],
            "profile_p4",
            ch_m3_raw,
            "CritA_LiveStart_cmm_time_mid",
            "CritA_LiveStart_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            "Lower bound of interval-censored death timing",
        ),
        (
            "S13",
            "Death Interval End (LiveEnd)",
            ch[
                ch["CritA_LiveEnd_cmm_status_mid"].notna()
                & ch["m3_cov_rawSkip_2med_ok"].eq(1)
            ],
            "profile_p4",
            ch_m3_raw,
            "CritA_LiveEnd_cmm_time_mid",
            "CritA_LiveEnd_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            "Upper bound of interval-censored death timing",
        ),
        (
            "S14",
            "Add Strict Pre-Death Exit (Post-LastNeg, Midpoint, 2nd-Dis Date)",
            ch[
                ch["CritA_StrictExit_cmm_status_mid"].notna()
                & ch["m3_cov_rawSkip_2med_ok"].eq(1)
            ],
            "profile_p4",
            ch_m3_raw,
            "CritA_StrictExit_cmm_time_mid",
            "CritA_StrictExit_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            "Verified post-last_neg_dt pre-death Exit cases only",
        ),
        (
            "S15",
            "Add Upper-Bound Exit (Post-LastNeg, DeathEnd, 2nd-Dis Date)",
            ch[
                ch["CritA_UpperExit_cmm_status_mid"].notna()
                & ch["m3_cov_rawSkip_2med_ok"].eq(1)
            ],
            "profile_p4",
            ch_m3_raw,
            "CritA_UpperExit_cmm_time_mid",
            "CritA_UpperExit_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            "Includes interval-upper-bound Exit cases under DeathEnd",
        ),
        (
            "S16",
            "Unclustered Robust SE Check (no communityID clustering)",
            ch_m3_raw_df,
            "profile_p4",
            ch_m3_raw,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            None,
            "start4_CritA",
            None,
            "Quantifies communityID clustering SE impact",
        ),
    ]
    for sid, slbl, du, pc, cv, tc, sc, clc, s4c, stc, nt in ch_s_specs:
        add_sens("CHARLS", sid, slbl, du, pc, cv, tc, sc, clc, s4c, stc, nt)
    el_s_specs = [
        (
            "E01",
            "Primary: RawGate 2-Med + CritA + Retain_Prior",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m3_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            "Phase 2B ELSA primary anchor",
        ),
        (
            "E02",
            "Med Control: ItemFix 2-Med Strict (hechmd/hechme fix only)",
            el_m3_item_df,
            "profile_m1_local_proj",
            el_m3_item,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            "Matches item-level hechmd=-1 vs hechme=-8 fix (2,599/189)",
        ),
        (
            "E03",
            "Med Control: Unknown as 3rd Category (RawGate coding, N=2,600)",
            el_m3_unk_df,
            "profile_m1_local_proj",
            el_m3_unk_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            "Retains all 48 upstream-DK + 1 hechme-DK as explicit level",
        ),
        (
            "E04",
            "Med Control: Unknown as 3rd Category (ItemFix coding, N=2,600)",
            el_m3_unk_df,
            "profile_m1_local_proj",
            el_m3_unk_item,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            "Retains 1 hechme-DK as explicit level",
        ),
        (
            "E05",
            "Drop Alcohol Covariate (NoDrink + RawGate 2-Med)",
            el[
                el["CritA_Retain_Prior_cmm_status_mid"].notna()
                & el["m3_cov_nodrink_rawgate_2med_ok"].eq(1)
            ],
            "profile_m1_local_proj",
            el_m3_nd_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            "Recovers ~181 participants missing drink_cur",
        ),
        (
            "E06",
            "Drop Alcohol Covariate (NoDrink + ItemFix 2-Med)",
            el[
                el["CritA_Retain_Prior_cmm_status_mid"].notna()
                & el["m3_cov_nodrink_itemfix_2med_ok"].eq(1)
            ],
            "profile_m1_local_proj",
            el_m3_nd_item,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            "Recovers ~185 participants missing drink_cur",
        ),
        (
            "E07",
            "Stratified Baseline Hazard by 4-Cat Start4 (strata=start4)",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m3_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            None,
            "start4_CritA_Retain_Prior",
            "R2.4 non-proportional baseline hazard by starting state",
        ),
        (
            "E08",
            "Legacy Binary HTN & Dyslip Status (htn_old + dyslip_old)",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m3_oldhtn,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            "R2.5 bridge vs continuous SBP + harmonized dyslip",
        ),
        (
            "E09",
            "Glycemic Crit C (Self-Reported Diag / Med Only)",
            el[
                el["CritC_Retain_Prior_cmm_status_mid"].notna()
                & el["m3_cov_rawgate_2med_ok"].eq(1)
            ],
            "profile_m1_local_proj",
            el_m3_raw,
            "CritC_Retain_Prior_cmm_time_mid",
            "CritC_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritC_Retain_Prior",
            None,
            "Crit C baseline definition",
        ),
        (
            "E10",
            "Glycemic Crit B (Diag / Med / HbA1c>=6.5% / FPG>=126)",
            el[
                el["CritB_Retain_Prior_cmm_status_mid"].notna()
                & el["m3_cov_rawgate_2med_ok"].eq(1)
            ],
            "profile_m1_local_proj",
            el_m3_raw,
            "CritB_Retain_Prior_cmm_time_mid",
            "CritB_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritB_Retain_Prior",
            None,
            "Crit B dual-lab baseline definition",
        ),
        (
            "E11",
            "Visit-Date Clock (Right-Endpoint Interview Date)",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m3_raw,
            "CritA_Retain_Prior_cmm_time_vis",
            "CritA_Retain_Prior_cmm_status_vis",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            "Visit-date instead of interval midpoint",
        ),
        (
            "E12",
            "W10 Targeted_Revoke (RawGate 2-Med, OWN per-branch start4!)",
            el[
                el["CritA_Targeted_Revoke_cmm_status_mid"].notna()
                & el["m3_cov_rawgate_2med_ok"].eq(1)
            ],
            "profile_m1_local_proj",
            el_m3_raw,
            "CritA_Targeted_Revoke_cmm_time_mid",
            "CritA_Targeted_Revoke_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Targeted_Revoke",
            None,
            "Uses start4_CritA_Targeted_Revoke (re-entrants properly typed!)",
        ),
        (
            "E13",
            "W10 Targeted_Revoke (ItemFix 2-Med, OWN per-branch start4!)",
            el[
                el["CritA_Targeted_Revoke_cmm_status_mid"].notna()
                & el["m3_cov_itemfix_2med_ok"].eq(1)
            ],
            "profile_m1_local_proj",
            el_m3_item,
            "CritA_Targeted_Revoke_cmm_time_mid",
            "CritA_Targeted_Revoke_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Targeted_Revoke",
            None,
            "Uses start4_CritA_Targeted_Revoke on ItemFix denom",
        ),
        (
            "E14",
            "W10 Dispute_Unknown (RawGate 2-Med, OWN per-branch start4!)",
            el[
                el["CritA_Dispute_Unknown_cmm_status_mid"].notna()
                & el["m3_cov_rawgate_2med_ok"].eq(1)
            ],
            "profile_m1_local_proj",
            el_m3_raw,
            "CritA_Dispute_Unknown_cmm_time_mid",
            "CritA_Dispute_Unknown_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Dispute_Unknown",
            None,
            "Uses start4_CritA_Dispute_Unknown",
        ),
        (
            "E15",
            "Truncated W5-W9 Only (Excludes W10 Completely)",
            el[
                el["CritA_TruncW9_cmm_status_mid"].notna()
                & el["m3_cov_rawgate_2med_ok"].eq(1)
            ],
            "profile_m1_local_proj",
            el_m3_raw,
            "CritA_TruncW9_cmm_time_mid",
            "CritA_TruncW9_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            "Pre-COVID W5-W9 follow-up only",
        ),
        (
            "E16",
            "ELSA Projection M2: Fully Locked CHARLS Parameters",
            el_m3_raw_df,
            "profile_m2_locked_charls_proj",
            el_m3_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            "Zero local re-standardization (CHARLS HGI + sex-Z + centroids)",
        ),
        (
            "E17",
            "ELSA Projection M3: Independent De Novo K=4 Clusters",
            el_m3_raw_df,
            "profile_m3_denovo",
            el_m3_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            "ELSA independently clustered (Hungarian-aligned to P1-P4)",
        ),
        (
            "E18",
            "Unclustered Robust SE Check (no hh4hhid clustering)",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m3_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            None,
            "start4_CritA_Retain_Prior",
            None,
            "Quantifies hh4hhid clustering SE impact vs legacy unclustered",
        ),
    ]
    for sid, slbl, du, pc, cv, tc, sc, clc, s4c, stc, nt in el_s_specs:
        add_sens("ELSA", sid, slbl, du, pc, cv, tc, sc, clc, s4c, stc, nt)
    t6_df = pd.concat(sens_blocks, ignore_index=True)
    t6_df.to_csv(
        OUT_DIR / "T2B_06_cmm_phase2b_sensitivities.csv",
        index=False,
        encoding="utf-8-sig",
    )


if __name__ == "__main__":
    main()
