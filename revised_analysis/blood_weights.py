from paths import locations
from model_core import expand_design, fit_cox_and_robust_vcov, norm_id_charls
import pandas as pd
import numpy as np
from scipy.stats import chi2, norm


def kish_ess(w):
    w = np.asarray(w, dtype=float)
    w = w[np.isfinite(w) & (w > 0)]
    if len(w) == 0:
        return 0.0
    return float(w.sum() ** 2 / np.sum(w**2))


def trim_weights(w, lo_q=None, hi_q=None):
    w = np.asarray(w, dtype=float).copy()
    if lo_q is not None and hi_q is not None:
        lo = np.quantile(w, lo_q)
        hi = np.quantile(w, hi_q)
        w = np.clip(w, lo, hi)
    w = w / np.mean(w)
    return w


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


def run(root, out):
    records = []
    for cohort in ["CHARLS", "ELSA"]:
        if cohort == "CHARLS":
            source = "charls_p2b_modeling_9925.csv"
            axes = "charls_phase2a_clustered.csv"
            index = "ID"
            weight = "bloodweight"
            outcome = "CritA_LiveOnly_cmm"
            mask = "m3_cov_rawSkip_2med_ok"
            start = "start4_CritA"
            profile = "profile_p4"
            unit = "communityID"
            covs = [
                "age",
                "female",
                "edu_cat",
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
            source = "elsa_p2b_modeling_path1_3281.csv"
            axes = "elsa_phase2a_path1_clustered.csv"
            index = "idauniq"
            weight = "w4bldwt"
            outcome = "CritA_Retain_Prior_cmm"
            mask = "m3_cov_rawgate_2med_ok"
            start = "start4_CritA_Retain_Prior"
            profile = "profile_m1_local_proj"
            unit = "hh4hhid"
            covs = [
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
        time = outcome + "_time_mid"
        status = outcome + "_status_mid"
        d = pd.read_csv(
            root / "pre2b/individual_records" / source,
            usecols=[index, mask, time, status, start, profile, unit, *covs],
        )
        wt = pd.read_csv(
            root / "phase2a/individual_records" / axes, usecols=[index, weight]
        )
        if cohort == "CHARLS":
            for df in [d, wt]:
                df[index] = norm_id_charls(df[index])
        d = d.loc[d[status].isin([0, 1, 2]) & d[mask].eq(1) & d[time].gt(0)].merge(
            wt, on=index, how="left", validate="one_to_one"
        )
        for label, cutoffs in [
            ("unweighted", None),
            ("original", (None, None)),
            ("capped", (0.01, 0.99)),
        ]:
            frame = d if cutoffs is None else d.loc[d[weight].gt(0)].copy()
            w = None
            if cutoffs is None:
                ess = len(frame)
            else:
                w = "survey_weight"
                frame[w] = trim_weights(frame[weight], *cutoffs)
                ess = kish_ess(frame[w])
            r, _, _ = fit_weighted_cox(
                frame, profile, covs, time, status, unit, start, w
            )
            records.append(dict(cohort=cohort, method=label, ess=ess, **r))
    pd.DataFrame(records).to_csv(out / "blood_weights.csv", index=False)


if __name__ == "__main__":
    run(*locations())
