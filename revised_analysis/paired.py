from paths import locations
from model_core import fit_cox_and_robust_vcov
import pandas as pd
import numpy as np
import json
from scipy.stats import chi2, norm

PROFILES = ["P1", "P2", "P3", "P4"]
TRANS_CATS = [
    "1_Remained_P1",
    "2_Shifted_into_P1",
    "3_Shifted_out_of_P1",
    "4_Remained_NonP1",
]


def prepare_design_matrix(df, cohort, endpoint, model_tier):
    d = df.copy()
    covs = ["age" if cohort == "CHARLS" else "age_core_pref", "female"]
    if model_tier == "Crude":
        return (d, [])
    if model_tier == "Model1":
        return (d, covs)
    covs += (
        ["edu_2", "edu_3"]
        + (["rural_status"] if cohort == "CHARLS" else [])
        + ["marry_status", "smoke_cur", "drink_cur"]
    )
    if model_tier == "Model2":
        return (d, covs)
    covs += (
        [
            "sbp_clean",
            "dyslip_harm_v2b",
            "med_htn_raw_strict",
            "med_lipid_raw_strict",
            "egfr_clean",
        ]
        if cohort == "CHARLS"
        else [
            "sbp_clean",
            "dyslip_new_harm",
            "med_htn_rawgate_strict",
            "med_lipid_rawgate_strict",
        ]
    )
    covs += (
        [k for k in ("s4_2_DM_only", "s4_3_Heart_only", "s4_4_Stroke_only") if k in d]
        if endpoint == "cmm"
        else ["base_dm_A_cov"]
    )
    return (d, covs)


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
        print(f"    [WARN run_cox_robust pen={penalizer}] {exc} | cols={xcols}")
        return (None, None, {"converged": False, "err": str(exc)})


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


def run(root, out):
    transitions = []
    terms = []
    summaries = []
    tests = []
    for cohort in ("CHARLS", "ELSA"):
        for endpoint in ("cmm", "cvd"):
            d = pd.read_csv(
                root
                / "phase3/individual_records"
                / f"p3_01_paired_{cohort.lower()}_{endpoint}_m3.csv",
                usecols=lambda c: c not in ("ID", "idauniq"),
            )
            d = d.rename(
                columns={
                    "cluster_id": "communityID" if cohort == "CHARLS" else "hh4hhid"
                }
            )
            for weight in [None, "surv_ipw"]:
                rows, overall = fit_transition_models(
                    d, cohort, endpoint, "trans_cat", "Primary_Locked", weight
                )
                transitions.extend(rows)
                detail, summ = fit_added_info_test(
                    d,
                    cohort,
                    endpoint,
                    "prior_prof",
                    "curr_prof",
                    "Primary_M3" if weight is None else "SurvIPW_M3",
                    weight,
                )
                terms.extend(detail)
                summaries.append(summ)
                if weight is None:
                    for record in overall:
                        if record["test_type"] == "Transition_4Cat_Model3":
                            tests.append(
                                [cohort, endpoint, "transition", record["p_raw"]]
                            )
                    tests.append(
                        [
                            cohort,
                            endpoint,
                            "earlier_given_current",
                            summ["prior_added_wald_p"],
                        ]
                    )
    tests = pd.DataFrame(tests, columns=["cohort", "endpoint", "test", "p"])
    if len(tests) != 8:
        raise RuntimeError("Check all eight joint tests")
    tests["q"] = bh_fdr(tests["p"].to_list())
    tests.to_csv(out / "paired_joint_tests.csv", index=False)
    for key, items in [
        ("categories", transitions),
        ("profiles", terms),
        ("earlier", summaries),
    ]:
        pd.DataFrame(items).to_csv(out / ("paired_" + key + ".csv"), index=False)


if __name__ == "__main__":
    run(*locations())
