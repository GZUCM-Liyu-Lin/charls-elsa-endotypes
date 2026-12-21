from paths import locations
import json
import warnings
import numpy as np
from cohort_rules import common_frame
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
AXES = ["hgi", "rcii", "epwv", "whtr", "hgs_bmi"]
NON_GLYC_AXES = ["rcii", "epwv", "whtr", "hgs_bmi"]
PROFILES = ["P1", "P2", "P3", "P4"]
SEED = 42
N_BOOT = 500
T_EVAL = 4.0


def strict_3state(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    return pd.Series(
        np.where(num.isin([0, 1]), num.astype(float), np.nan), index=s.index
    )


def fit_fold_axes_and_profiles(
    tr: pd.DataFrame, va: pd.DataFrame, mode: str, locked_params: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr_o = tr.copy()
    va_o = va.copy()
    if mode == "FullyLockedCHARLS_M2":
        a = locked_params["charls_hgi_eq"]["intercept"]
        b = locked_params["charls_hgi_eq"]["slope_per_mgdl"]
    else:
        x = tr_o["glu_clean"].to_numpy(dtype=float)
        y = tr_o["hba1c_clean"].to_numpy(dtype=float)
        b, a = np.polyfit(x, y, 1)
    tr_o["hgi_fold"] = tr_o["hba1c_clean"] - (a + b * tr_o["glu_clean"])
    va_o["hgi_fold"] = va_o["hba1c_clean"] - (a + b * va_o["glu_clean"])
    raw_map = {
        "hgi": "hgi_fold",
        "rcii": "rcii",
        "epwv": "epwv",
        "whtr": "whtr",
        "hgs_bmi": "hgs_bmi",
    }
    for ax, rcol in raw_map.items():
        tr_o[f"z_{ax}"] = np.nan
        va_o[f"z_{ax}"] = np.nan
        for fv, sk in [(0.0, "male"), (1.0, "female")]:
            mt = tr_o["female"].eq(fv)
            mv = va_o["female"].eq(fv)
            if mode == "FullyLockedCHARLS_M2":
                mu = locked_params["charls_sex_z_params"][sk][ax]["mean"]
                sd = locked_params["charls_sex_z_params"][sk][ax]["sd"]
            else:
                mu = float(tr_o.loc[mt, rcol].mean())
                sd = float(tr_o.loc[mt, rcol].std(ddof=0))
            tr_o.loc[mt, f"z_{ax}"] = ((tr_o.loc[mt, rcol] - mu) / sd).clip(-4.0, 4.0)
            va_o.loc[mv, f"z_{ax}"] = ((va_o.loc[mv, rcol] - mu) / sd).clip(-4.0, 4.0)
    for cm in ["hba1c_clean", "glu_clean", "bmi_clean"]:
        mu = float(tr_o[cm].mean())
        sd = float(tr_o[cm].std(ddof=0))
        tr_o[f"z_{cm}"] = (tr_o[cm] - mu) / (sd if sd > 1e-12 else 1.0)
        va_o[f"z_{cm}"] = (va_o[cm] - mu) / (sd if sd > 1e-12 else 1.0)
    zcols = [f"z_{ax}" for ax in AXES]
    Z_tr = tr_o[zcols].to_numpy(dtype=float)
    Z_va = va_o[zcols].to_numpy(dtype=float)
    if mode in ("LockedCHARLS_Proj", "FullyLockedCHARLS_M2"):
        cmat = np.vstack(
            [locked_params["charls_centroids_P1_to_P4"][p] for p in PROFILES]
        )
        d_tr = np.sqrt(((Z_tr[:, None, :] - cmat[None, :, :]) ** 2).sum(axis=2))
        d_va = np.sqrt(((Z_va[:, None, :] - cmat[None, :, :]) ** 2).sum(axis=2))
        tr_prof = np.array([PROFILES[i] for i in np.argmin(d_tr, axis=1)])
        va_prof = np.array([PROFILES[i] for i in np.argmin(d_va, axis=1)])
    else:
        km = KMeans(n_clusters=4, n_init=50, max_iter=500, random_state=SEED)
        raw_tr = km.fit_predict(Z_tr)
        raw_va = km.predict(Z_va)
        centers = km.cluster_centers_
        burdens = (
            centers[:, 0]
            + centers[:, 1]
            + centers[:, 2]
            + centers[:, 3]
            - centers[:, 4]
        ) / 5.0
        p1_raw = int(np.argmin(burdens))
        counts = {c: int((raw_tr == c).sum()) for c in range(4)}
        others = sorted(
            [c for c in range(4) if c != p1_raw], key=lambda c: (-counts[c], burdens[c])
        )
        omap = {p1_raw: "P1", others[0]: "P2", others[1]: "P3", others[2]: "P4"}
        tr_prof = np.array([omap[c] for c in raw_tr])
        va_prof = np.array([omap[c] for c in raw_va])
    for p in ["P2", "P3", "P4"]:
        tr_o[f"prof_{p}"] = (tr_prof == p).astype(float)
        va_o[f"prof_{p}"] = (va_prof == p).astype(float)
    return (tr_o, va_o)


def predict_competing_risk_cif(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    xcols: list[str],
    time_col: str,
    status_col: str,
    t_eval: float,
    penalizer: float = 0.0001,
) -> tuple[np.ndarray, np.ndarray]:
    use_x = [c for c in xcols if tr[c].nunique(dropna=True) > 1]
    tr1 = tr[[*use_x, time_col]].copy()
    tr1["ev1"] = (tr[status_col] == 1).astype(int)
    cph1 = CoxPHFitter(penalizer=penalizer)
    cph1.fit(
        tr1, duration_col=time_col, event_col="ev1", fit_options={"step_size": 0.5}
    )
    lp1_va = cph1.predict_log_partial_hazard(va[use_x]).to_numpy(dtype=float).ravel()
    ev2_cnt = int((tr[status_col] == 2).sum())
    h1_cum = cph1.baseline_cumulative_hazard_["baseline cumulative hazard"]
    t_grid = h1_cum.index.to_numpy(dtype=float)
    h1_vals = h1_cum.to_numpy(dtype=float)
    if ev2_cnt >= 5:
        tr2 = tr[[*use_x, time_col]].copy()
        tr2["ev2"] = (tr[status_col] == 2).astype(int)
        cph2 = CoxPHFitter(penalizer=penalizer)
        cph2.fit(
            tr2, duration_col=time_col, event_col="ev2", fit_options={"step_size": 0.5}
        )
        lp2_va = (
            cph2.predict_log_partial_hazard(va[use_x]).to_numpy(dtype=float).ravel()
        )
        h2_cum = cph2.baseline_cumulative_hazard_["baseline cumulative hazard"]
        all_t = np.union1d(t_grid, h2_cum.index.to_numpy(dtype=float))
        all_t = all_t[all_t <= t_eval]
        if len(all_t) == 0:
            return (lp1_va, np.zeros(len(va), dtype=float))
        idx1 = np.searchsorted(t_grid, all_t, side="right") - 1
        H1 = np.where(idx1 >= 0, h1_vals[np.clip(idx1, 0, len(h1_vals) - 1)], 0.0)
        t2_grid = h2_cum.index.to_numpy(dtype=float)
        h2_vals = h2_cum.to_numpy(dtype=float)
        idx2 = np.searchsorted(t2_grid, all_t, side="right") - 1
        H2 = np.where(idx2 >= 0, h2_vals[np.clip(idx2, 0, len(h2_vals) - 1)], 0.0)
        dH1 = np.diff(np.concatenate([[0.0], H1]))
        H1_prev = np.concatenate([[0.0], H1[:-1]])
        H2_prev = np.concatenate([[0.0], H2[:-1]])
        eh1 = np.exp(np.clip(lp1_va, -15, 15))[:, None]
        eh2 = np.exp(np.clip(lp2_va, -15, 15))[:, None]
        S_prev = np.exp(-(H1_prev[None, :] * eh1 + H2_prev[None, :] * eh2))
        cif1 = np.clip(
            np.sum(S_prev * (dH1[None, :] * eh1), axis=1), 1e-07, 1.0 - 1e-07
        )
        return (lp1_va, cif1)
    else:
        sf = cph1.predict_survival_function(va[use_x], times=[t_eval])
        cif1 = np.clip(1.0 - sf.iloc[0].to_numpy(dtype=float), 1e-07, 1.0 - 1e-07)
        return (lp1_va, cif1)


def ipcw_eval_at_t(
    time_arr: np.ndarray, status_arr: np.ndarray, t_eval: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    km = KaplanMeierFitter()
    km.fit(time_arr, event_observed=(status_arr == 0).astype(int))
    ev1 = (status_arr == 1) & (time_arr <= t_eval)
    ev2 = (status_arr == 2) & (time_arr <= t_eval)
    surv_gt = time_arr > t_eval
    valid = ev1 | ev2 | surv_gt
    sf_idx = km.survival_function_.index.to_numpy(dtype=float)
    sf_val = km.survival_function_["KM_estimate"].to_numpy(dtype=float)

    def g_lookup(ts: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(sf_idx, ts, side="right") - 1
        vals = np.where(pos >= 0, sf_val[np.clip(pos, 0, len(sf_val) - 1)], 1.0)
        return np.clip(vals, 0.05, 1.0)

    w = np.zeros(len(time_arr), dtype=float)
    y = np.zeros(len(time_arr), dtype=float)
    ev_any = ev1 | ev2
    if ev_any.any():
        w[ev_any] = 1.0 / g_lookup(np.maximum(time_arr[ev_any] - 1e-06, 0.0))
        y[ev1] = 1.0
    if surv_gt.any():
        g_t = float(g_lookup(np.array([t_eval]))[0])
        w[surv_gt] = 1.0 / g_t
        y[surv_gt] = 0.0
    return (valid, y, w)


def calibration_metrics(yv: np.ndarray, wv: np.ndarray, pv: np.ndarray) -> dict:
    p_clip = np.clip(pv, 1e-06, 1.0 - 1e-06)
    obs_risk = float(np.average(yv, weights=wv))
    pred_risk = float(np.average(p_clip, weights=wv))
    oe_ratio = float(obs_risk / pred_risk) if pred_risk > 1e-12 else np.nan
    brier = float(np.average((yv - p_clip) ** 2, weights=wv))
    brier_null = float(np.average((yv - obs_risk) ** 2, weights=wv))
    ipa = float(1.0 - brier / brier_null) if brier_null > 1e-12 else np.nan
    auc = (
        float(roc_auc_score(yv, p_clip, sample_weight=wv))
        if len(np.unique(yv)) == 2
        else np.nan
    )
    logit_p = np.log(p_clip / (1.0 - p_clip))
    try:
        glm_slope = sm.GLM(
            yv, sm.add_constant(logit_p), family=sm.families.Binomial(), freq_weights=wv
        ).fit()
        cal_int_free = float(glm_slope.params[0])
        cal_slope = float(glm_slope.params[1])
        glm_citl = sm.GLM(
            yv,
            np.ones((len(yv), 1)),
            family=sm.families.Binomial(),
            offset=logit_p,
            freq_weights=wv,
        ).fit()
        citl = float(glm_citl.params[0])
    except Exception:
        cal_int_free, cal_slope, citl = (np.nan, np.nan, np.nan)
    return {
        "obs_ipcw_risk": obs_risk,
        "mean_pred_cif": pred_risk,
        "oe_ratio": oe_ratio,
        "citl": citl,
        "cal_intercept": cal_int_free,
        "cal_slope": cal_slope,
        "ipcw_auc": auc,
        "ipcw_brier": brier,
        "scaled_brier_ipa": ipa,
    }


def load_and_reconcile_elsa_w5w6_cvd() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv(
        REV / "pre2b/individual_records/elsa_p2b_modeling_path1_3281.csv",
        low_memory=False,
    ).set_index("idauniq")
    b = pd.read_csv(
        REV / "pre2b/individual_records/elsa_pre2b_baseline.csv", low_memory=False
    ).set_index("idauniq")
    p2a = pd.read_csv(
        REV / "phase2a/individual_records/elsa_phase2a_path1_clustered.csv",
        low_memory=False,
    ).set_index("idauniq")
    w_ok = pd.read_csv(
        PRIV / "elsa_approved_pre2b_retain_prior_waves_3281.csv", low_memory=False
    ).set_index("idauniq")
    add_cols = [
        c
        for c in ["rcii", "epwv", "whtr", "hgs_bmi", "bmi_clean"]
        if c not in m.columns
    ]
    df = m.join(p2a[add_cols], how="left")
    for bc in ["base_dm_A_contemp", "base_heart_contemp", "base_stroke_contemp"]:
        if bc not in df.columns:
            df[bc] = b[bc].reindex(df.index)
    m3_ok = df["m3_cov_rawgate_2med_ok"].eq(1) & df["cluster_unit_ok"].eq(1)
    ep_ok = (
        strict_3state(df["base_heart_contemp"]).eq(0)
        & strict_3state(df["base_stroke_contemp"]).eq(0)
        & strict_3state(df["base_dm_A_contemp"]).isin([0, 1])
    )
    elig = df[m3_ok & ep_ok].copy()
    for c in [
        "WinW5W6_CompDeath_cvd_status_mid",
        "WinW5W6_CompDeath_cvd_time_mid",
        "WinW5W6_CompDeath_cvd_first_w",
        "WinW5W6_CompDeath_cvd_excl_reason",
        "cvd_w5",
        "cvd_w6",
    ]:
        elig[c] = w_ok[c].reindex(elig.index)
    in_new = elig["WinW5W6_CompDeath_cvd_status_mid"].isin([0, 1, 2]) & (
        elig["WinW5W6_CompDeath_cvd_time_mid"] > 0
    )
    in_full = elig["CritA_Retain_Prior_cvd_status_mid"].isin([0, 1, 2]) & (
        elig["CritA_Retain_Prior_cvd_time_mid"] > 0
    )
    full_w56_ev = in_full & elig["CritA_Retain_Prior_cvd_first_w"].isin([5, 6])
    new_ev_w5 = int(
        (
            in_new
            & (elig["WinW5W6_CompDeath_cvd_status_mid"] == 1)
            & (elig["WinW5W6_CompDeath_cvd_first_w"] == 5)
        ).sum()
    )
    new_ev_w6 = int(
        (
            in_new
            & (elig["WinW5W6_CompDeath_cvd_status_mid"] == 1)
            & (elig["WinW5W6_CompDeath_cvd_first_w"] == 6)
        ).sum()
    )
    new_ev_tot = int((in_new & (elig["WinW5W6_CompDeath_cvd_status_mid"] == 1)).sum())
    full_w5_ev = int((in_full & (elig["CritA_Retain_Prior_cvd_first_w"] == 5)).sum())
    full_w6_ev = int((in_full & (elig["CritA_Retain_Prior_cvd_first_w"] == 6)).sum())
    assert new_ev_w5 == full_w5_ev and new_ev_w6 == full_w6_ev, (
        f"W5/W6 CVD mismatch: new=({new_ev_w5},{new_ev_w6}) vs full=({full_w5_ev},{full_w6_ev})"
    )
    rec_rows = [
        {
            "definition": "Approved_Pre2B_Retain_Prior_W5W6_CompDeath",
            "eligible_m3_cvdfree_before_fu": int(len(elig)),
            "analytic_n": int(in_new.sum()),
            "cvd_events_total": new_ev_tot,
            "cvd_events_w5": new_ev_w5,
            "cvd_events_w6": new_ev_w6,
            "cvd_events_by_t4y": int(
                (
                    in_new
                    & (elig["WinW5W6_CompDeath_cvd_status_mid"] == 1)
                    & (elig["WinW5W6_CompDeath_cvd_time_mid"] <= T_EVAL)
                ).sum()
            ),
            "competing_deaths_total": int(
                (in_new & (elig["WinW5W6_CompDeath_cvd_status_mid"] == 2)).sum()
            ),
            "competing_deaths_by_t4y": int(
                (
                    in_new
                    & (elig["WinW5W6_CompDeath_cvd_status_mid"] == 2)
                    & (elig["WinW5W6_CompDeath_cvd_time_mid"] <= T_EVAL)
                ).sum()
            ),
            "censored_alive": int(
                (in_new & (elig["WinW5W6_CompDeath_cvd_status_mid"] == 0)).sum()
            ),
            "excluded_no_w5w6_fu_or_inv": int((~in_new).sum()),
            "py_total": float(elig.loc[in_new, "WinW5W6_CompDeath_cvd_time_mid"].sum()),
            "note": f"Matches approved Pre2B Retain_Prior full-period W5 ({full_w5_ev}) + W6 ({full_w6_ev}) = {int(full_w56_ev.sum())} CVD events exactly (0 discrepancy); full-period W5-W10 N={int(in_full.sum())} / events={int((in_full & (elig['CritA_Retain_Prior_cvd_status_mid'] == 1)).sum())} untouched",
        },
    ]
    sub = common_frame(
        elig,
        "ELSA",
        "cvd",
        "WinW5W6_CompDeath_cvd_time_mid",
        "WinW5W6_CompDeath_cvd_status_mid",
    )
    assert sub.index.equals(elig.index[in_new])
    sub["time_ep"] = sub["WinW5W6_CompDeath_cvd_time_mid"].astype(float)
    sub["status_ep"] = sub["WinW5W6_CompDeath_cvd_status_mid"].astype(int)
    sub["ev_ep"] = (sub["status_ep"] == 1).astype(int)
    sub["cluster_id"] = sub["hh4hhid"].astype(str)
    sub["age_use"] = sub["age_core_pref"].astype(float)
    sub["base_dm_use"] = strict_3state(sub["base_dm_A_contemp"])
    for v in [2, 3]:
        sub[f"edu_{v}"] = (sub["edu_cat"] == v).astype(float)
    return (sub, pd.DataFrame(rec_rows))


def run_elsa_shortwin_cvd(
    sub: pd.DataFrame, cv_mode: str, locked_params: dict
) -> tuple[list[dict], list[dict], list[dict]]:
    m2_cols = [
        "age_use",
        "female",
        "edu_2",
        "edu_3",
        "marry_status",
        "smoke_cur",
        "drink_cur",
    ]
    clin_cols = [
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_rawgate_strict",
        "med_lipid_rawgate_strict",
    ]
    m3_cols = [*m2_cols, *clin_cols, "base_dm_use"]
    d = sub.reset_index(drop=False)
    n_obs = len(d)
    ev_arr = d["ev_ep"].to_numpy(dtype=int)
    t_arr = d["time_ep"].to_numpy(dtype=float)
    st_arr = d["status_ep"].to_numpy(dtype=int)
    grp_arr = d["cluster_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(d, ev_arr, groups=grp_arr))
    fold_ids = np.full(n_obs, -1, dtype=int)
    for fi, (tr_idx, va_idx) in enumerate(folds):
        assert len(set(grp_arr[tr_idx]) & set(grp_arr[va_idx])) == 0, (
            f"Household leakage in fold {fi}!"
        )
        fold_ids[va_idx] = fi
    assert (fold_ids >= 0).all()
    prof_cols = ["prof_P2", "prof_P3", "prof_P4"]
    axes5_cols = [f"z_{a}" for a in AXES]
    nonglyc4_cols = [f"z_{a}" for a in NON_GLYC_AXES]
    conv_cols = ["z_hba1c_clean", "z_glu_clean", "z_bmi_clean"]
    model_specs = {
        "M2_Historical_Ref": m2_cols,
        "M3_Clinical_Base": m3_cols,
        "M3_plus_Profiles": [*m3_cols, *prof_cols],
        "M3_plus_5Axes_Cont": [*m3_cols, *axes5_cols],
        "M3_plus_Conv_HbA1c_FPG_BMI": [*m3_cols, *conv_cols],
        "M3_Conv_plus_Profiles": [*m3_cols, *conv_cols, *prof_cols],
        "M3_Conv_plus_NonGlyc4Axes": [*m3_cols, *conv_cols, *nonglyc4_cols],
    }
    oof_lp = {m: np.zeros(n_obs, dtype=float) for m in model_specs}
    oof_cif = {m: np.full(n_obs, np.nan, dtype=float) for m in model_specs}
    for tr_idx, va_idx in folds:
        tr_df, va_df = fit_fold_axes_and_profiles(
            d.iloc[tr_idx], d.iloc[va_idx], cv_mode, locked_params
        )
        for mname, xcols in model_specs.items():
            lp_va, cif_va = predict_competing_risk_cif(
                tr_df, va_df, xcols, "time_ep", "status_ep", T_EVAL, penalizer=0.0001
            )
            oof_lp[mname][va_idx] = lp_va
            oof_cif[mname][va_idx] = cif_va
    c_point = {
        m: float(concordance_index(t_arr, -oof_lp[m], ev_arr)) for m in model_specs
    }
    valid_t, y_t, w_t = ipcw_eval_at_t(t_arr, st_arr, T_EVAL)
    cal_point = {}
    bin_rows = []
    for m in model_specs:
        cal_point[m] = calibration_metrics(
            y_t[valid_t], w_t[valid_t], oof_cif[m][valid_t]
        )
        if m in (
            "M3_Clinical_Base",
            "M3_plus_Profiles",
            "M3_plus_5Axes_Cont",
            "M3_plus_Conv_HbA1c_FPG_BMI",
        ):
            n_bins = 10 if int((st_arr == 1).sum()) >= 120 else 5
            qs = pd.qcut(oof_cif[m], q=n_bins, labels=False, duplicates="drop")
            for b_id in sorted(np.unique(qs)):
                mb = qs == b_id
                vb, yb, wb = ipcw_eval_at_t(t_arr[mb], st_arr[mb], T_EVAL)
                obs_r = (
                    float(np.average(yb[vb], weights=wb[vb]))
                    if vb.any() and wb[vb].sum() > 0
                    else np.nan
                )
                bin_rows.append(
                    {
                        "cohort": "ELSA",
                        "endpoint": "CVD",
                        "window": "W5W6_DeathVerified_4y_Reconciled",
                        "cv_mode": cv_mode,
                        "t_eval": T_EVAL,
                        "model": m,
                        "risk_bin": int(b_id) + 1,
                        "n_bin": int(mb.sum()),
                        "events_by_t_raw": int(
                            ((st_arr[mb] == 1) & (t_arr[mb] <= T_EVAL)).sum()
                        ),
                        "mean_pred_cif": float(oof_cif[m][mb].mean()),
                        "obs_ipcw_cif": obs_r,
                    }
                )
    rng = np.random.default_rng(SEED)
    uniq_g = np.unique(grp_arr)
    g_map = {g: np.where(grp_arr == g)[0] for g in uniq_g}
    boot_c = {m: [] for m in model_specs}
    boot_auc = {m: [] for m in model_specs}
    boot_brier = {m: [] for m in model_specs}
    n_succ_c, n_succ_t = (0, 0)
    for _ in range(N_BOOT):
        sg = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        bidx = np.concatenate([g_map[g] for g in sg])
        tb, eb = (t_arr[bidx], ev_arr[bidx])
        if eb.sum() < 5:
            continue
        try:
            cs = {
                m: float(concordance_index(tb, -oof_lp[m][bidx], eb))
                for m in model_specs
            }
            for m in model_specs:
                boot_c[m].append(cs[m])
            n_succ_c += 1
        except Exception:
            pass
        try:
            vb_m = valid_t[bidx]
            if vb_m.sum() >= 30:
                y_sub, w_sub = (y_t[bidx][vb_m], w_t[bidx][vb_m])
                if len(np.unique(y_sub)) == 2:
                    aucs, brs = ({}, {})
                    for m in model_specs:
                        p_sub = np.clip(oof_cif[m][bidx][vb_m], 1e-06, 1.0 - 1e-06)
                        aucs[m] = float(
                            roc_auc_score(y_sub, p_sub, sample_weight=w_sub)
                        )
                        brs[m] = float(np.average((y_sub - p_sub) ** 2, weights=w_sub))
                    for m in model_specs:
                        boot_auc[m].append(aucs[m])
                        boot_brier[m].append(brs[m])
                    n_succ_t += 1
        except Exception:
            pass
    b_c_arr = {m: np.asarray(boot_c[m], dtype=float) for m in model_specs}
    b_auc_arr = {m: np.asarray(boot_auc[m], dtype=float) for m in model_specs}
    b_br_arr = {m: np.asarray(boot_brier[m], dtype=float) for m in model_specs}
    c_rows, cal_rows = ([], [])
    for m in model_specs:
        ci_c_lo, ci_c_hi = np.percentile(b_c_arr[m], [2.5, 97.5])
        dc = c_point[m] - c_point["M3_Clinical_Base"]
        dc_lo, dc_hi = (
            (0.0, 0.0)
            if m == "M3_Clinical_Base"
            else np.percentile(b_c_arr[m] - b_c_arr["M3_Clinical_Base"], [2.5, 97.5])
        )
        dc_conv = c_point[m] - c_point["M3_plus_Conv_HbA1c_FPG_BMI"]
        dc_clo, dc_chi = (
            (0.0, 0.0)
            if m == "M3_plus_Conv_HbA1c_FPG_BMI"
            else np.percentile(
                b_c_arr[m] - b_c_arr["M3_plus_Conv_HbA1c_FPG_BMI"], [2.5, 97.5]
            )
        )
        c_rows.append(
            {
                "cohort": "ELSA",
                "endpoint": "CVD",
                "window": "W5W6_DeathVerified_4y_Reconciled",
                "cv_mode": cv_mode,
                "model": m,
                "n": n_obs,
                "events": int(ev_arr.sum()),
                "competing_deaths": int((st_arr == 2).sum()),
                "n_clusters": int(len(uniq_g)),
                "c_index": c_point[m],
                "c_ci_low": float(ci_c_lo),
                "c_ci_high": float(ci_c_hi),
                "delta_c_vs_M3": float(dc),
                "delta_c_vs_M3_ci_low": float(dc_lo),
                "delta_c_vs_M3_ci_high": float(dc_hi),
                "delta_c_vs_M3Conv": float(dc_conv),
                "delta_c_vs_M3Conv_ci_low": float(dc_clo),
                "delta_c_vs_M3Conv_ci_high": float(dc_chi),
                "boot_target": N_BOOT,
                "boot_success": n_succ_c,
            }
        )
        cm = cal_point[m]
        dauc = cm["ipcw_auc"] - cal_point["M3_Clinical_Base"]["ipcw_auc"]
        dbr = cm["ipcw_brier"] - cal_point["M3_Clinical_Base"]["ipcw_brier"]
        if m == "M3_Clinical_Base":
            dauc_lo, dauc_hi, dbr_lo, dbr_hi = (0.0, 0.0, 0.0, 0.0)
        else:
            dauc_lo, dauc_hi = np.percentile(
                b_auc_arr[m] - b_auc_arr["M3_Clinical_Base"], [2.5, 97.5]
            )
            dbr_lo, dbr_hi = np.percentile(
                b_br_arr[m] - b_br_arr["M3_Clinical_Base"], [2.5, 97.5]
            )
        cal_rows.append(
            {
                "cohort": "ELSA",
                "endpoint": "CVD",
                "window": "W5W6_DeathVerified_4y_Reconciled",
                "cv_mode": cv_mode,
                "t_eval_years": T_EVAL,
                "model": m,
                "n": n_obs,
                "events_total_w5w6": int(ev_arr.sum()),
                "events_by_t4y": int(((st_arr == 1) & (t_arr <= T_EVAL)).sum()),
                "deaths_total_w5w6": int((st_arr == 2).sum()),
                "deaths_by_t4y": int(((st_arr == 2) & (t_arr <= T_EVAL)).sum()),
                **cm,
                "delta_auc_vs_M3": float(dauc),
                "delta_auc_ci_low": float(dauc_lo),
                "delta_auc_ci_high": float(dauc_hi),
                "delta_brier_vs_M3": float(dbr),
                "delta_brier_ci_low": float(dbr_lo),
                "delta_brier_ci_high": float(dbr_hi),
                "boot_success_t": n_succ_t,
                "risk_estimator": "Cause-specific Cox competing-risk CIF (NOT 1-S(t)); approved Pre2B Retain_Prior W5-W6 CVD + linked W5-W6 death",
            }
        )
    diff_5_p = b_c_arr["M3_plus_5Axes_Cont"] - b_c_arr["M3_plus_Profiles"]
    c_rows.append(
        {
            "cohort": "ELSA",
            "endpoint": "CVD",
            "window": "W5W6_DeathVerified_4y_Reconciled",
            "cv_mode": cv_mode,
            "model": "CONTRAST_5Axes_minus_Profiles",
            "n": n_obs,
            "events": int(ev_arr.sum()),
            "competing_deaths": int((st_arr == 2).sum()),
            "n_clusters": int(len(uniq_g)),
            "c_index": np.nan,
            "c_ci_low": np.nan,
            "c_ci_high": np.nan,
            "delta_c_vs_M3": float(
                c_point["M3_plus_5Axes_Cont"] - c_point["M3_plus_Profiles"]
            ),
            "delta_c_vs_M3_ci_low": float(np.percentile(diff_5_p, 2.5)),
            "delta_c_vs_M3_ci_high": float(np.percentile(diff_5_p, 97.5)),
            "delta_c_vs_M3Conv": np.nan,
            "delta_c_vs_M3Conv_ci_low": np.nan,
            "delta_c_vs_M3Conv_ci_high": np.nan,
            "boot_target": N_BOOT,
            "boot_success": n_succ_c,
        }
    )
    return (c_rows, cal_rows, bin_rows)


if __name__ == "__main__":
    REV, OUT_DIR = locations()
    PRIV = REV / "phase3_support/individual_records"
    locked = json.loads(
        (REV / "phase2a/phase2a_locked_parameters.json").read_text(encoding="utf8")
    )
    sub, _ = load_and_reconcile_elsa_w5w6_cvd()
    cs = []
    cal = []
    bins = []
    for mode in ("LockedCHARLS_Proj", "Internal_Refit", "FullyLockedCHARLS_M2"):
        cc, results, bb = run_elsa_shortwin_cvd(sub, mode, locked)
        cs.extend(cc)
        cal.extend(results)
        bins.extend(bb)
    for name, data in [("concordance", cs), ("calibration", cal), ("bins", bins)]:
        pd.DataFrame(data).to_csv(
            OUT_DIR / ("elsa_cvd_4y_" + name + ".csv"), index=False
        )
