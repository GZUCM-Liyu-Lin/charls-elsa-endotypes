from paths import locations
import json
import warnings
import numpy as np
from cohort_rules import risk_frame, save_primary
import pandas as pd
from patsy import dmatrix
from scipy.stats import chi2, norm
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from lifelines import KaplanMeierFitter
from model_core import (
    fit_cox_and_robust_vcov,
    expand_design,
    grambsch_therneau_ph,
    norm_id_charls,
    compute_vif_and_rank,
    align_4d,
    holm_adjust,
)


def bh_fdr(pvals):
    arr = np.asarray(pvals, dtype=float)
    q = np.full(len(arr), np.nan, dtype=float)
    ok = np.isfinite(arr)
    idx = np.where(ok)[0]
    m = len(idx)
    if m == 0:
        return q
    order = np.argsort(arr[idx], kind="mergesort")
    ranked = arr[idx][order]
    raw_q = np.minimum(1.0, ranked * m / np.arange(1, m + 1))
    for i in range(m - 2, -1, -1):
        raw_q[i] = min(raw_q[i], raw_q[i + 1])
    q[idx[order]] = raw_q
    return q


def reverse_km_median_iqr(times, ev_flags):
    t = np.asarray(times, dtype=float)
    c = (np.asarray(ev_flags, dtype=int) == 0).astype(int)
    if len(t) < 5 or c.sum() == 0:
        return (np.nan, "NA")
    kmf = KaplanMeierFitter()
    kmf.fit(t, event_observed=c)
    med = float(kmf.median_survival_time_)
    sf = kmf.survival_function_.iloc[:, 0]
    q25_idx = sf[sf <= 0.75].index
    q75_idx = sf[sf <= 0.25].index
    q25 = float(q25_idx[0]) if len(q25_idx) > 0 else float(np.quantile(t, 0.25))
    q75 = float(q75_idx[0]) if len(q75_idx) > 0 else float(np.max(t))
    if not np.isfinite(med):
        med = float(np.max(t))
    return (med, f"{q25:.2f}-{q75:.2f}")


def strict_3state_bin(s):
    num = pd.to_numeric(s, errors="coerce")
    return pd.Series(
        np.where(num.isin([0, 1]), num.astype(float), np.nan), index=s.index
    )


def compute_cov_stratum_events(sub, use_x, ev_col="ev"):
    flags = []
    for c in use_x:
        vals = sub[c].dropna().unique()
        if len(vals) == 2 and set(vals).issubset({0.0, 1.0}):
            n1 = int((sub[c] == 1).sum())
            e1 = int(((sub[c] == 1) & (sub[ev_col] == 1)).sum())
            n0 = int((sub[c] == 0).sum())
            e0 = int(((sub[c] == 0) & (sub[ev_col] == 1)).sum())
            if e1 == 0 or e0 == 0:
                flags.append(f"{c}=1:{e1}/{n1},0:{e0}/{n0}")
    return "; ".join(flags) if flags else "none"


def fit_endpoint_cox(
    df,
    prof_col,
    cov_cols,
    time_col,
    status_col,
    cluster_col,
    start4_col=None,
    strata_col=None,
    extra_df=None,
    check_covs=(),
    min_events=20,
    run_ph=True,
):
    extra_c = [strata_col] if strata_col else []
    sub, exp_terms, kept_covs = expand_design(
        df,
        prof_col,
        1,
        cov_cols,
        time_col,
        status_col,
        cluster_col=cluster_col,
        strata_col=strata_col,
        start4_col=start4_col,
        extra_cols=extra_c,
    )
    sub["ev"] = (sub[status_col] == 1).astype(int)
    sub["cd"] = (sub[status_col] == 2).astype(int)
    n_tot = len(sub)
    ev_tot = int(sub["ev"].sum())
    cd_tot = int(sub["cd"].sum())
    cens_tot = int(n_tot - ev_tot - cd_tot)
    py_tot = float(sub[time_col].sum())
    ir_tot = 1000.0 * ev_tot / py_tot if py_tot > 0 else np.nan
    med_obs = float(sub[time_col].median()) if n_tot > 0 else np.nan
    iqr_obs = (
        f"{sub[time_col].quantile(0.25):.2f}-{sub[time_col].quantile(0.75):.2f}"
        if n_tot > 0
        else "NA"
    )
    rkm_med, rkm_iqr = reverse_km_median_iqr(
        sub[time_col].to_numpy(), (sub[status_col] != 0).astype(int).to_numpy()
    )
    ev_by_p = {p: int(sub.loc[sub[prof_col] == p, "ev"].sum()) for p in [1, 2, 3, 4]}
    n_by_p = {p: int((sub[prof_col] == p).sum()) for p in [1, 2, 3, 4]}
    zero_ps = [f"P{p}" for p in [1, 2, 3, 4] if ev_by_p[p] == 0]
    exp_names = [t for _, t in exp_terms]
    ext_cols = []
    if extra_df is not None and extra_df.shape[1] > 0:
        ext = extra_df.loc[sub.index]
        for c in ext.columns:
            sub[c] = ext[c].to_numpy()
            ext_cols.append(c)
    use_x = exp_names + kept_covs + ext_cols
    n_params_actual = len(use_x)
    zero_cov_diag = (
        compute_cov_stratum_events(sub, use_x, "ev") if n_tot > 0 else "none"
    )
    reason = "OK"
    if ev_tot < min_events:
        reason = f"NE: sparse total events ({ev_tot} < {min_events}; n_params={n_params_actual})"
    elif zero_ps:
        reason = f"NE: zero events in {','.join(zero_ps)} (complete separation; n_params={n_params_actual})"
    out = {
        "n": n_tot,
        "events": ev_tot,
        "comp_deaths": cd_tot,
        "censored": cens_tot,
        "py": py_tot,
        "ir_1000py": ir_tot if np.isfinite(ir_tot) else np.nan,
        "median_obs_fu": med_obs if np.isfinite(med_obs) else np.nan,
        "iqr_obs_fu": iqr_obs,
        "rkm_pot_fu_med": rkm_med,
        "rkm_pot_fu_iqr": rkm_iqr,
        "n_by_P1_P4": "/".join((str(n_by_p[p]) for p in [1, 2, 3, 4])),
        "ev_by_P1_P4": "/".join((str(ev_by_p[p]) for p in [1, 2, 3, 4])),
        "n_params": n_params_actual,
        "zero_event_cov_strata": zero_cov_diag,
        "solver_warning_or_error": "none",
        "estimable_status": reason,
        "wald3_chi2": np.nan,
        "wald3_p": np.nan,
        "ph_prof_3df_p": np.nan,
        "ph_worst_cov": "NA",
        "ph_worst_cov_p": np.nan,
        "ph_global_p": np.nan,
        "max_vif_profile": np.nan,
        "full_rank_ok": True,
    }
    for lv in [2, 3, 4]:
        out[f"P{lv}_hr"] = np.nan
        out[f"P{lv}_lo"] = np.nan
        out[f"P{lv}_hi"] = np.nan
        out[f"P{lv}_ci"] = "NE"
        out[f"P{lv}_p"] = np.nan
        out[f"P{lv}_se"] = np.nan
    if reason != "OK":
        return out
    diag = compute_vif_and_rank(sub[use_x], exp_names, list(check_covs) + ext_cols)
    out["max_vif_profile"] = diag["max_vif_profile"]
    out["full_rank_ok"] = diag["full_rank_ok"]
    fit_cols = [*use_x, time_col, "ev", cluster_col] + (
        [strata_col] if strata_col else []
    )
    fit_kw = {
        "duration_col": time_col,
        "event_col": "ev",
        "robust": True,
        "cluster_col": cluster_col,
    }
    if strata_col:
        fit_kw["strata"] = [strata_col]
    try:
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            cph, v_rob = fit_cox_and_robust_vcov(
                sub[fit_cols].copy(), penalizer=0.0, **fit_kw
            )
        warn_msgs = sorted(
            {
                f"{w.category.__name__}: {str(w.message).splitlines()[0][:100]}"
                for w in wrec
                if w.category is not FutureWarning
            }
        )
        if warn_msgs:
            out["solver_warning_or_error"] = " | ".join(warn_msgs)
        ses = cph.standard_errors_.loc[exp_names].to_numpy()
        if not np.all(np.isfinite(ses)) or np.any(ses > 2.5):
            raw_msg = f"unstable profile SE > 2.5 (max SE={float(np.nanmax(ses)):.2f})"
            out["solver_warning_or_error"] = (
                raw_msg
                if out["solver_warning_or_error"] == "none"
                else f"{out['solver_warning_or_error']} | {raw_msg}"
            )
            out["estimable_status"] = (
                f"NE: {raw_msg}; n_params={n_params_actual}; zero_cov={zero_cov_diag}"
            )
            return out
        bp = cph.params_.loc[exp_names].to_numpy()
        Vp = v_rob.loc[exp_names, exp_names].to_numpy()
        se = np.sqrt(np.diag(Vp))
        w3 = float(bp @ np.linalg.solve(Vp, bp))
        p3 = float(chi2.sf(w3, len(exp_names)))
        out["wald3_chi2"] = w3
        out["wald3_p"] = p3
        for i, lv in enumerate([2, 3, 4]):
            b = float(bp[i])
            s = float(se[i])
            hr = float(np.exp(b))
            lo = float(np.exp(b - 1.959964 * s))
            hi = float(np.exp(b + 1.959964 * s))
            out[f"P{lv}_hr"] = hr
            out[f"P{lv}_lo"] = lo
            out[f"P{lv}_hi"] = hi
            out[f"P{lv}_ci"] = f"{lo:.2f}-{hi:.2f}"
            out[f"P{lv}_se"] = s
            out[f"P{lv}_p"] = float(2 * norm.sf(abs(b / s)))
        if run_ph:
            nc_cols = [c for c in fit_cols if c != cluster_col]
            ph = grambsch_therneau_ph(
                sub[nc_cols],
                time_col,
                "ev",
                exp_names,
                strata_col=strata_col,
                penalizer=0.0,
            )
            out["ph_prof_3df_p"] = (
                ph["ph_global_3df_p"] if np.isfinite(ph["ph_global_3df_p"]) else np.nan
            )
            out["ph_global_p"] = (
                ph["ph_fullmodel_p"] if np.isfinite(ph["ph_fullmodel_p"]) else np.nan
            )
            cov_p = {
                k: v
                for k, v in ph.get("per_var_p", {}).items()
                if k not in exp_names and np.isfinite(v)
            }
            if cov_p:
                wc = min(cov_p, key=cov_p.get)
                out["ph_worst_cov"] = wc
                out["ph_worst_cov_p"] = float(cov_p[wc])
    except Exception as exc:
        orig_err = f"{type(exc).__name__}: {str(exc).splitlines()[0][:140]}"
        out["solver_warning_or_error"] = orig_err
        out["estimable_status"] = (
            f"NE: solver error ({orig_err}); n_params={n_params_actual}; ev={ev_tot}; zero_cov={zero_cov_diag}"
        )
    return out


def make_rcs(df_in, col, df_k, pref):
    M = dmatrix(
        f"cr({col}, df={df_k}, constraints='center') - 1",
        df_in,
        return_type="dataframe",
    )
    M.columns = [f"{pref}_rcs{i + 1}" for i in range(M.shape[1])]
    return M


def bootstrap_no_hgi(Z4, ref_labels, ref_centroids_4d, n_rounds=200, seed=42):
    rng = np.random.default_rng(seed)
    n = Z4.shape[0]
    signs4 = np.array([1.0, 1.0, 1.0, -1.0])
    aris = []
    jaccs = {1: [], 2: [], 3: [], 4: []}
    p1_hits = 0
    for b in range(n_rounds):
        idx = rng.integers(0, n, size=n)
        km = KMeans(n_clusters=4, random_state=seed + b + 1, n_init=20).fit(Z4[idx])
        raw_all = np.argmin(
            np.linalg.norm(Z4[:, None, :] - km.cluster_centers_[None, :, :], axis=2),
            axis=1,
        )
        mp, _ = align_4d(km.cluster_centers_, ref_centroids_4d)
        al = np.array([mp[int(k)] for k in raw_all], dtype=int)
        aris.append(adjusted_rand_score(ref_labels, al))
        for p in [1, 2, 3, 4]:
            inter = np.sum((ref_labels == p) & (al == p))
            union = np.sum((ref_labels == p) | (al == p))
            jaccs[p].append(inter / union if union > 0 else np.nan)
        c_al = np.vstack(
            [
                km.cluster_centers_[rk]
                for rk in [k for k, v in sorted(mp.items(), key=lambda kv: kv[1])]
            ]
        )
        if (
            int(np.argmin([float(np.mean(c_al[p - 1] * signs4)) for p in [1, 2, 3, 4]]))
            == 0
        ):
            p1_hits += 1
    return {
        "boot_rounds": n_rounds,
        "boot_ari_median": float(np.median(aris)),
        "boot_ari_iqr": f"{np.quantile(aris, 0.25):.4f}-{np.quantile(aris, 0.75):.4f}",
        "boot_ari_min": float(np.min(aris)),
        "boot_p1_lowest_burden_pct": 100.0 * p1_hits / n_rounds,
        "boot_jacc_P1_med": float(np.median(jaccs[1])),
        "boot_jacc_P2_med": float(np.median(jaccs[2])),
        "boot_jacc_P3_med": float(np.median(jaccs[3])),
        "boot_jacc_P4_med": float(np.median(jaccs[4])),
    }


def classify_glycemic_mutually_exclusive(df, base_dm_c_col, hba1c_col, glu_col):
    hist = df[base_dm_c_col] == 1
    a1c = df[hba1c_col]
    glu = df[glu_col]
    cat = pd.Series("9_Unknown", index=df.index, dtype="object")
    cat[hist] = "1_Prior_Hist_or_Rx"
    rem = ~hist
    m_a1c65 = rem & (a1c >= 6.5)
    cat[m_a1c65] = "2_Lab_HbA1c_ge6.5_CritA_Added"
    rem = rem & ~m_a1c65
    m_fpg126 = rem & (glu >= 126.0)
    cat[m_fpg126] = "3_Lab_FPG_ge126_Only_CritB_Added"
    rem = rem & ~m_fpg126
    both_ok = rem & a1c.notna() & glu.notna()
    m_near = both_ok & ((a1c >= 6.3) & (a1c < 6.5) | (glu >= 120.0) & (glu < 126.0))
    cat[m_near] = "4_NearThreshold_A1c6.3_or_FPG120"
    rem2 = both_ok & ~m_near
    m_dual = rem2 & (a1c < 5.7) & (glu < 100.0)
    cat[m_dual] = "6_DualNormal_A1c_lt5.7_and_FPG_lt100"
    cat[rem2 & ~m_dual] = "5_Intermediate_Prediabetes"
    return cat


def build_mortality_clocks(ch_m, el_m):
    ch_w = pd.read_csv(
        PRE2B_IND / "charls_visits.csv",
        usecols=[
            "ID",
            "date_w3",
            "date_w4",
            "date_w5",
            "date_w6",
            "died_any",
            "death_date_mid",
        ],
    )
    ch_w["ID"] = norm_id_charls(ch_w["ID"])
    cm = ch_m[["ID", "t0_w3", "died_any", "death_date_mid"]].merge(
        ch_w[["ID", "date_w4", "date_w5", "date_w6"]], on="ID", how="left"
    )
    last_alive = cm[["date_w4", "date_w5", "date_w6"]].max(axis=1)
    m_stat = np.full(len(cm), np.nan)
    m_time = np.full(len(cm), np.nan)
    m_reason = np.empty(len(cm), dtype=object)
    for i in range(len(cm)):
        t0 = cm["t0_w3"].iloc[i]
        if not np.isfinite(t0):
            m_reason[i] = "EXCL_DATE_NONPOS"
            continue
        died_known = cm["died_any"].iloc[i] == 1 and np.isfinite(
            cm["death_date_mid"].iloc[i]
        )
        if died_known:
            dt = cm["death_date_mid"].iloc[i] - t0
            if dt > 0:
                m_stat[i] = 1.0
                m_time[i] = dt
                m_reason[i] = "INCLUDED_EVENT"
            else:
                m_reason[i] = "EXCL_DATE_NONPOS"
        elif np.isfinite(last_alive.iloc[i]):
            dt = last_alive.iloc[i] - t0
            if dt > 0:
                m_stat[i] = 0.0
                m_time[i] = dt
                m_reason[i] = "INCLUDED_CENSORED"
            else:
                m_reason[i] = "EXCL_DATE_NONPOS"
        elif cm["died_any"].iloc[i] == 1:
            m_reason[i] = "EXCL_DEATH_DATE_UNKNOWN_OR_INV"
        else:
            m_reason[i] = "EXCL_NO_DISEASE_FU_ALIVE_OR_LTFU"
    ch_m["mort_status_w4w6"] = m_stat
    ch_m["mort_time_w4w6"] = m_time
    ch_m["mort_excl_reason_w4w6"] = m_reason
    ch_m["date_w4_clean"] = cm["date_w4"].to_numpy()
    ch_m["base_cmm_CritA_bin"] = (ch_m["start4_CritA"] == "5_Prevalent_CMM").astype(
        float
    )
    ch_m["mort_start5"] = ch_m["start4_CritA"].fillna("Unknown")
    el_w = pd.read_csv(
        PRE2B_IND / "elsa_visits.csv",
        usecols=[
            "idauniq",
            "date_w4_later",
            "date_w5",
            "date_w6",
            "date_w7",
            "date_w8",
            "date_w9",
            "in_w10",
            "died_w5_w6",
            "death_date_w5w6",
        ],
    )
    el_w["idauniq"] = pd.to_numeric(el_w["idauniq"], errors="coerce").astype("Int64")
    em = el_m[["idauniq"]].merge(el_w, on="idauniq", how="left")
    m_st_e = np.full(len(em), np.nan)
    m_tm_e = np.full(len(em), np.nan)
    m_rs_e = np.empty(len(em), dtype=object)
    for i in range(len(em)):
        t0 = em["date_w4_later"].iloc[i]
        if not np.isfinite(t0):
            m_rs_e[i] = "EXCL_DATE_NONPOS"
            continue
        died_known = em["died_w5_w6"].iloc[i] == 1 and np.isfinite(
            em["death_date_w5w6"].iloc[i]
        )
        if died_known:
            dt = em["death_date_w5w6"].iloc[i] - t0
            if dt > 0:
                m_st_e[i] = 1.0
                m_tm_e[i] = dt
                m_rs_e[i] = "INCLUDED_EVENT"
            else:
                m_rs_e[i] = "EXCL_DATE_NONPOS"
        else:
            d6 = em["date_w6"].iloc[i]
            d5 = em["date_w5"].iloc[i]
            later_alive = (
                any(
                    (
                        np.isfinite(em[c].iloc[i])
                        for c in ["date_w7", "date_w8", "date_w9"]
                    )
                )
                or em["in_w10"].iloc[i] == 1
            )
            if np.isfinite(d6) and d6 > t0:
                m_st_e[i] = 0.0
                m_tm_e[i] = d6 - t0
                m_rs_e[i] = "INCLUDED_CENSORED"
            elif later_alive:
                m_st_e[i] = 0.0
                m_tm_e[i] = 4.0
                m_rs_e[i] = "INCLUDED_CENSORED"
            elif np.isfinite(d5) and d5 > t0:
                m_st_e[i] = 0.0
                m_tm_e[i] = d5 - t0
                m_rs_e[i] = "INCLUDED_CENSORED"
            elif np.isfinite(d6) and d6 <= t0 or (np.isfinite(d5) and d5 <= t0):
                m_rs_e[i] = "EXCL_DATE_NONPOS"
            elif em["died_w5_w6"].iloc[i] == 1:
                m_rs_e[i] = "EXCL_DEATH_DATE_UNKNOWN_OR_INV"
            else:
                m_rs_e[i] = "EXCL_NO_DISEASE_FU_ALIVE_OR_LTFU"
    el_m["mort_status_w5w6"] = m_st_e
    el_m["mort_time_w5w6"] = m_tm_e
    el_m["mort_excl_reason_w5w6"] = m_rs_e
    el_m["date_w4_later_clean"] = em["date_w4_later"].to_numpy()
    el_m["date_w5_clean"] = em["date_w5"].to_numpy()
    return (ch_m, el_m)


def summarize_flow_counts(df_all, sc, tc, reason_col):
    avail_mask = df_all[sc].isin([0, 1, 2]) & df_all[tc].gt(0)
    r = df_all[reason_col].astype(str)
    excl_base_prev = int((~avail_mask & r.eq("EXCL_BASE_PREVALENT")).sum())
    excl_base_unk = int((~avail_mask & r.eq("EXCL_BASE_UNKNOWN")).sum())
    excl_no_fu_ltfu = int(
        (~avail_mask & r.eq("EXCL_NO_DISEASE_FU_ALIVE_OR_LTFU")).sum()
    )
    excl_no_fu_dead = int((~avail_mask & r.eq("EXCL_NO_DISEASE_FU_KNOWN_DEAD")).sum())
    excl_death_inv = int((~avail_mask & r.eq("EXCL_DEATH_DATE_UNKNOWN_OR_INV")).sum())
    excl_date_nonpos = int(
        (~avail_mask & (r.eq("EXCL_DATE_NONPOS") | r.str.startswith("INCLUDED"))).sum()
    )
    fu_avail = int(avail_mask.sum())
    total_excl = (
        excl_base_prev
        + excl_base_unk
        + excl_no_fu_ltfu
        + excl_no_fu_dead
        + excl_death_inv
        + excl_date_nonpos
    )
    if len(df_all) - total_excl != fu_avail:
        unmatched = (
            df_all.loc[~avail_mask, reason_col].value_counts(dropna=False).to_dict()
        )
        raise AssertionError(
            f"Flow closure error on {reason_col}: N={len(df_all)}, excl={total_excl}, avail={fu_avail}, reasons={unmatched}"
        )
    return {
        "train_N": len(df_all),
        "excl_base_prevalent": excl_base_prev,
        "excl_base_unknown": excl_base_unk,
        "excl_no_fu_ltfu": excl_no_fu_ltfu,
        "excl_no_fu_dead": excl_no_fu_dead,
        "excl_death_date_inv": excl_death_inv,
        "excl_date_nonpos": excl_date_nonpos,
        "fu_avail_N": fu_avail,
    }


def main(save_only=False):
    locked = json.loads(P2A_JSON.read_text(encoding="utf-8"))
    ch_cl = pd.read_csv(P2A_IND / "charls_phase2a_clustered.csv", low_memory=False)
    ch_cl["ID"] = norm_id_charls(ch_cl["ID"])
    ch_m = pd.read_csv(PRE2B_IND / "charls_p2b_modeling_9925.csv", low_memory=False)
    ch_m["ID"] = norm_id_charls(ch_m["ID"])
    el_cl = pd.read_csv(P2A_IND / "elsa_phase2a_path1_clustered.csv", low_memory=False)
    el_cl["idauniq"] = pd.to_numeric(el_cl["idauniq"], errors="coerce").astype("Int64")
    el_m = pd.read_csv(PRE2B_IND / "elsa_p2b_modeling_path1_3281.csv", low_memory=False)
    el_m["idauniq"] = pd.to_numeric(el_m["idauniq"], errors="coerce").astype("Int64")
    el_pre = pd.read_csv(
        PRE2B_IND / "elsa_pre2b_baseline.csv",
        usecols=[
            "idauniq",
            "base_dm_C_contemp",
            "base_dm_A_contemp",
            "base_dm_B_contemp",
            "base_heart_contemp",
            "base_stroke_contemp",
        ],
        low_memory=False,
    )
    el_pre["idauniq"] = pd.to_numeric(el_pre["idauniq"], errors="coerce").astype(
        "Int64"
    )
    el_m = el_m.merge(el_pre, on="idauniq", how="left").copy()
    ch_m = ch_m.copy()
    ch_m, el_m = build_mortality_clocks(ch_m, el_m)
    ch_m["b_dm_A"] = strict_3state_bin(ch_m["base_dm_A_contemp"])
    ch_m["b_dm_C"] = strict_3state_bin(ch_m["base_dm_C_contemp"])
    ch_m["b_dm_B"] = strict_3state_bin(ch_m["base_dm_B_contemp"])
    ch_m["b_heart"] = strict_3state_bin(ch_m["base_heart_contemp"])
    ch_m["b_stroke"] = strict_3state_bin(ch_m["base_stroke_contemp"])
    el_m["b_dm_A"] = strict_3state_bin(el_m["base_dm_A_contemp"])
    el_m["b_dm_C"] = strict_3state_bin(el_m["base_dm_C_contemp"])
    el_m["b_dm_B"] = strict_3state_bin(el_m["base_dm_B_contemp"])
    el_m["b_heart"] = strict_3state_bin(el_m["base_heart_contemp"])
    el_m["b_stroke"] = strict_3state_bin(el_m["base_stroke_contemp"])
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
    ch_m3_core = [
        *ch_m2,
        "sbp_clean",
        "dyslip_harm_v2b",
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
    el_m3_core = [
        *el_m2,
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_rawgate_strict",
        "med_lipid_rawgate_strict",
    ]
    ep_rows = []
    ep_specs = [
        (
            "CHARLS",
            "cmm",
            "CritA_Primary",
            "CritA_LiveOnly_cmm_status_mid",
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_excl_reason",
            [],
            "start4_CritA",
            "Primary_CMM_Holm2",
            "m3_cov_rawSkip_2med_ok",
            "profile_p4",
            "communityID",
            ch_m1,
            ch_m2,
            ch_m3_core,
            ch_m,
        ),
        (
            "CHARLS",
            "diabetes",
            "CritA_Primary",
            "CritA_LiveOnly_diabetes_status_mid",
            "CritA_LiveOnly_diabetes_time_mid",
            "CritA_LiveOnly_diabetes_excl_reason",
            ["b_heart", "b_stroke"],
            None,
            "Secondary_Endpoints_BH_FDR",
            "m3_cov_rawSkip_2med_ok",
            "profile_p4",
            "communityID",
            ch_m1,
            ch_m2,
            ch_m3_core,
            ch_m,
        ),
        (
            "CHARLS",
            "diabetes",
            "CritC_HistMedOnly",
            "CritC_LiveOnly_diabetes_status_mid",
            "CritC_LiveOnly_diabetes_time_mid",
            "CritC_LiveOnly_diabetes_excl_reason",
            ["b_heart", "b_stroke"],
            None,
            "Sensitivity_GlycemicDef",
            "m3_cov_rawSkip_2med_ok",
            "profile_p4",
            "communityID",
            ch_m1,
            ch_m2,
            ch_m3_core,
            ch_m,
        ),
        (
            "CHARLS",
            "diabetes",
            "CritB_PlusFPG126",
            "CritB_LiveOnly_diabetes_status_mid",
            "CritB_LiveOnly_diabetes_time_mid",
            "CritB_LiveOnly_diabetes_excl_reason",
            ["b_heart", "b_stroke"],
            None,
            "Sensitivity_GlycemicDef",
            "m3_cov_rawSkip_2med_ok",
            "profile_p4",
            "communityID",
            ch_m1,
            ch_m2,
            ch_m3_core,
            ch_m,
        ),
        (
            "CHARLS",
            "cvd",
            "CritA_Primary",
            "CritA_LiveOnly_cvd_status_mid",
            "CritA_LiveOnly_cvd_time_mid",
            "CritA_LiveOnly_cvd_excl_reason",
            ["b_dm_A"],
            None,
            "Secondary_Endpoints_BH_FDR",
            "m3_cov_rawSkip_2med_ok",
            "profile_p4",
            "communityID",
            ch_m1,
            ch_m2,
            ch_m3_core,
            ch_m,
        ),
        (
            "CHARLS",
            "heart",
            "CritA_Primary",
            "CritA_LiveOnly_heart_status_mid",
            "CritA_LiveOnly_heart_time_mid",
            "CritA_LiveOnly_heart_excl_reason",
            ["b_dm_A", "b_stroke"],
            None,
            "Secondary_Endpoints_BH_FDR",
            "m3_cov_rawSkip_2med_ok",
            "profile_p4",
            "communityID",
            ch_m1,
            ch_m2,
            ch_m3_core,
            ch_m,
        ),
        (
            "CHARLS",
            "stroke",
            "CritA_Primary",
            "CritA_LiveOnly_stroke_status_mid",
            "CritA_LiveOnly_stroke_time_mid",
            "CritA_LiveOnly_stroke_excl_reason",
            ["b_dm_A", "b_heart"],
            None,
            "Secondary_Endpoints_BH_FDR",
            "m3_cov_rawSkip_2med_ok",
            "profile_p4",
            "communityID",
            ch_m1,
            ch_m2,
            ch_m3_core,
            ch_m,
        ),
        (
            "CHARLS",
            "mortality_w4w6",
            "CritA_AllAlive",
            "mort_status_w4w6",
            "mort_time_w4w6",
            "mort_excl_reason_w4w6",
            ["b_dm_A", "b_heart", "b_stroke"],
            None,
            "Secondary_Endpoints_BH_FDR",
            "m3_cov_rawSkip_2med_ok",
            "profile_p4",
            "communityID",
            ch_m1,
            ch_m2,
            ch_m3_core,
            ch_m,
        ),
        (
            "ELSA",
            "cmm",
            "CritA_Primary",
            "CritA_Retain_Prior_cmm_status_mid",
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_excl_reason",
            [],
            "start4_CritA_Retain_Prior",
            "Primary_CMM_Holm2",
            "m3_cov_rawgate_2med_ok",
            "profile_m1_local_proj",
            "hh4hhid",
            el_m1,
            el_m2,
            el_m3_core,
            el_m,
        ),
        (
            "ELSA",
            "diabetes",
            "CritA_Primary",
            "CritA_Retain_Prior_diabetes_status_mid",
            "CritA_Retain_Prior_diabetes_time_mid",
            "CritA_Retain_Prior_diabetes_excl_reason",
            ["b_heart", "b_stroke"],
            None,
            "Secondary_Endpoints_BH_FDR",
            "m3_cov_rawgate_2med_ok",
            "profile_m1_local_proj",
            "hh4hhid",
            el_m1,
            el_m2,
            el_m3_core,
            el_m,
        ),
        (
            "ELSA",
            "diabetes",
            "CritC_HistMedOnly",
            "CritC_Retain_Prior_diabetes_status_mid",
            "CritC_Retain_Prior_diabetes_time_mid",
            "CritC_Retain_Prior_diabetes_excl_reason",
            ["b_heart", "b_stroke"],
            None,
            "Sensitivity_GlycemicDef",
            "m3_cov_rawgate_2med_ok",
            "profile_m1_local_proj",
            "hh4hhid",
            el_m1,
            el_m2,
            el_m3_core,
            el_m,
        ),
        (
            "ELSA",
            "diabetes",
            "CritB_PlusFPG126",
            "CritB_Retain_Prior_diabetes_status_mid",
            "CritB_Retain_Prior_diabetes_time_mid",
            "CritB_Retain_Prior_diabetes_excl_reason",
            ["b_heart", "b_stroke"],
            None,
            "Sensitivity_GlycemicDef",
            "m3_cov_rawgate_2med_ok",
            "profile_m1_local_proj",
            "hh4hhid",
            el_m1,
            el_m2,
            el_m3_core,
            el_m,
        ),
        (
            "ELSA",
            "cvd",
            "CritA_Primary",
            "CritA_Retain_Prior_cvd_status_mid",
            "CritA_Retain_Prior_cvd_time_mid",
            "CritA_Retain_Prior_cvd_excl_reason",
            ["b_dm_A"],
            None,
            "Secondary_Endpoints_BH_FDR",
            "m3_cov_rawgate_2med_ok",
            "profile_m1_local_proj",
            "hh4hhid",
            el_m1,
            el_m2,
            el_m3_core,
            el_m,
        ),
        (
            "ELSA",
            "heart",
            "CritA_Primary",
            "CritA_Retain_Prior_heart_status_mid",
            "CritA_Retain_Prior_heart_time_mid",
            "CritA_Retain_Prior_heart_excl_reason",
            ["b_dm_A", "b_stroke"],
            None,
            "Secondary_Endpoints_BH_FDR",
            "m3_cov_rawgate_2med_ok",
            "profile_m1_local_proj",
            "hh4hhid",
            el_m1,
            el_m2,
            el_m3_core,
            el_m,
        ),
        (
            "ELSA",
            "stroke",
            "CritA_Primary",
            "CritA_Retain_Prior_stroke_status_mid",
            "CritA_Retain_Prior_stroke_time_mid",
            "CritA_Retain_Prior_stroke_excl_reason",
            ["b_dm_A", "b_heart"],
            None,
            "Secondary_Endpoints_BH_FDR",
            "m3_cov_rawgate_2med_ok",
            "profile_m1_local_proj",
            "hh4hhid",
            el_m1,
            el_m2,
            el_m3_core,
            el_m,
        ),
        (
            "ELSA",
            "mortality_w5w6_subwin",
            "CritA_W5W6_Verified",
            "mort_status_w5w6",
            "mort_time_w5w6",
            "mort_excl_reason_w5w6",
            ["b_dm_A", "b_heart", "b_stroke"],
            None,
            "Exploratory_ELSA_ShortMortWindow",
            "m3_cov_rawgate_2med_ok",
            "profile_m1_local_proj",
            "hh4hhid",
            el_m1,
            el_m2,
            el_m3_core,
            el_m,
        ),
    ]
    for (
        coh,
        ep,
        crit,
        sc,
        tc,
        rcol,
        m3_ex,
        s4c,
        tfam,
        m3_mask,
        pcol,
        clc,
        m1c,
        m2c,
        m3c,
        df_all,
    ) in ep_specs:
        flow_cnts = summarize_flow_counts(df_all, sc, tc, rcol)
        fu_df, m3_df = risk_frame(df_all, coh, ep, tc, sc, m3_ex, s4c, m3_mask)
        save_primary(PRE2B_IND, coh, ep, crit, m3_df, tc, sc, pcol)
        if save_only:
            continue
        for scope, df_s, specs_l in [
            (
                "Same_Complete_M3",
                m3_df,
                [
                    ("Crude", [], None),
                    ("Model1", m1c, None),
                    ("Model2", m2c, None),
                    ("Model3_Primary", m3c + m3_ex, s4c),
                ],
            ),
            (
                "MaxAvail",
                fu_df,
                [("Crude", [], None), ("Model1", m1c, None), ("Model2", m2c, None)],
            ),
        ]:
            if crit != "CritA_Primary" and scope == "MaxAvail":
                continue
            for mlbl, cov_u, s4_u in specs_l:
                rr = fit_endpoint_cox(
                    df_s,
                    pcol,
                    cov_u,
                    tc,
                    sc,
                    clc,
                    start4_col=s4_u,
                    run_ph=mlbl == "Model3_Primary",
                )
                if scope == "Same_Complete_M3" and rr["n"] != len(m3_df):
                    raise AssertionError(
                        f"Same-denominator mismatch in {coh}/{ep}/{crit}/{mlbl}: fit N={rr['n']} != m3_df N={len(m3_df)}"
                    )
                excl_cov_actual = int(flow_cnts["fu_avail_N"] - rr["n"])
                ep_rows.append(
                    {
                        "cohort": coh,
                        "endpoint": ep,
                        "criterion": crit,
                        "test_family": tfam,
                        "sample_scope": scope,
                        "model_spec": mlbl,
                        **flow_cnts,
                        "excl_cov_missing": excl_cov_actual,
                        **rr,
                    }
                )
    if save_only:
        return
    ep_df = pd.DataFrame(ep_rows)
    ep_df["q_bh_secondary_family"] = np.nan
    sec_mask = (
        (ep_df["test_family"] == "Secondary_Endpoints_BH_FDR")
        & (ep_df["sample_scope"] == "Same_Complete_M3")
        & (ep_df["model_spec"] == "Model3_Primary")
    )
    ep_df.loc[sec_mask, "q_bh_secondary_family"] = bh_fdr(
        ep_df.loc[sec_mask, "wald3_p"].to_numpy()
    )
    ep_df.to_csv(OUT_DIR / "endpoints.csv", index=False)
    glyc_rows = []
    for coh, df_all, pcol, m3_mask, cmm_sc, cmm_tc, dm_sc, dm_tc in [
        (
            "CHARLS",
            ch_m,
            "profile_p4",
            "m3_cov_rawSkip_2med_ok",
            "CritA_LiveOnly_cmm_status_mid",
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_diabetes_status_mid",
            "CritA_LiveOnly_diabetes_time_mid",
        ),
        (
            "ELSA",
            el_m,
            "profile_m1_local_proj",
            "m3_cov_rawgate_2med_ok",
            "CritA_Retain_Prior_cmm_status_mid",
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_diabetes_status_mid",
            "CritA_Retain_Prior_diabetes_time_mid",
        ),
    ]:
        d = df_all.copy()
        d["glyc_tier"] = classify_glycemic_mutually_exclusive(
            d, "base_dm_C_contemp", "hba1c_clean", "glu_clean"
        )
        dm_c_sc = (
            "CritC_LiveOnly_diabetes_status_mid"
            if coh == "CHARLS"
            else "CritC_Retain_Prior_diabetes_status_mid"
        )
        dm_c_tc = (
            "CritC_LiveOnly_diabetes_time_mid"
            if coh == "CHARLS"
            else "CritC_Retain_Prior_diabetes_time_mid"
        )
        dm_hist_ok = d["b_heart"].isin([0, 1]) & d["b_stroke"].isin([0, 1])
        for denom_lbl, sub_d, ev_c, tm_c in [
            (
                "1_CMM_CritA_M3",
                d[d[cmm_sc].isin([0, 1, 2]) & (d[cmm_tc] > 0) & d[m3_mask].eq(1)],
                cmm_sc,
                cmm_tc,
            ),
            (
                "2_Diabetes_CritC_M3_BeforeLabExcl",
                d[
                    d[dm_c_sc].isin([0, 1, 2])
                    & (d[dm_c_tc] > 0)
                    & d[m3_mask].eq(1)
                    & dm_hist_ok
                ],
                dm_c_sc,
                dm_c_tc,
            ),
            (
                "3_Diabetes_CritA_M3_AfterHbA1cExcl",
                d[
                    d[dm_sc].isin([0, 1, 2])
                    & (d[dm_tc] > 0)
                    & d[m3_mask].eq(1)
                    & dm_hist_ok
                ],
                dm_sc,
                dm_tc,
            ),
        ]:
            for p in [1, 2, 3, 4]:
                gp = sub_d[sub_d[pcol] == p]
                for tier, gt in gp.groupby("glyc_tier"):
                    ev_n = int((gt[ev_c] == 1).sum())
                    py_n = float(gt[tm_c].sum())
                    glyc_rows.append(
                        {
                            "cohort": coh,
                            "denominator": denom_lbl,
                            "profile": f"P{p}",
                            "profile_n": len(gp),
                            "glycemic_tier": tier,
                            "n": len(gt),
                            "pct_of_profile": 100.0 * len(gt) / max(len(gp), 1),
                            "hba1c_median_iqr": f"{gt['hba1c_clean'].median():.2f} ({gt['hba1c_clean'].quantile(0.25):.2f}-{gt['hba1c_clean'].quantile(0.75):.2f})",
                            "fpg_median_iqr": f"{gt['glu_clean'].median():.1f} ({gt['glu_clean'].quantile(0.25):.1f}-{gt['glu_clean'].quantile(0.75):.1f})",
                            "events": ev_n,
                            "py": py_n,
                            "ir_1000py": 1000.0 * ev_n / py_n if py_n > 0 else np.nan,
                        }
                    )
    pd.DataFrame(glyc_rows).to_csv(OUT_DIR / "glycemia_categories.csv", index=False)
    z4_ch_nh = ["z_rcii", "z_epwv", "z_whtr", "z_hgs_bmi"]
    z4_el_loc_nh = ["z_local_rcii", "z_local_epwv", "z_local_whtr", "z_local_hgs_bmi"]
    z4_el_lck_nh = [
        "z_locked_rcii",
        "z_locked_epwv",
        "z_locked_whtr",
        "z_locked_hgs_bmi",
    ]
    ref_ch_nh = np.array(
        [
            [locked["charls_centroids_P1_to_P4"][f"P{p}"][j] for j in [1, 2, 3, 4]]
            for p in [1, 2, 3, 4]
        ]
    )
    Z4_ch_nh = ch_cl[z4_ch_nh].to_numpy()
    km_ch_nh = KMeans(n_clusters=4, random_state=42, n_init=100).fit(Z4_ch_nh)
    mp_ch_nh, _ = align_4d(km_ch_nh.cluster_centers_, ref_ch_nh)
    ch_cl["prof_no_hgi"] = [mp_ch_nh[int(k)] for k in km_ch_nh.labels_]
    cent_ch_nh_al = np.vstack(
        [
            km_ch_nh.cluster_centers_[rk]
            for rk in [k for k, v in sorted(mp_ch_nh.items(), key=lambda kv: kv[1])]
        ]
    )
    ch_nh_boot = bootstrap_no_hgi(
        Z4_ch_nh, ch_cl["prof_no_hgi"].to_numpy(), cent_ch_nh_al, n_rounds=200, seed=42
    )
    Z4_el_loc_nh = el_cl[z4_el_loc_nh].to_numpy()
    Z4_el_lck_nh = el_cl[z4_el_lck_nh].to_numpy()
    el_cl["prof_no_hgi_m1_local"] = (
        np.argmin(
            np.linalg.norm(
                Z4_el_loc_nh[:, None, :] - cent_ch_nh_al[None, :, :], axis=2
            ),
            axis=1,
        )
        + 1
    )
    el_cl["prof_no_hgi_m2_locked"] = (
        np.argmin(
            np.linalg.norm(
                Z4_el_lck_nh[:, None, :] - cent_ch_nh_al[None, :, :], axis=2
            ),
            axis=1,
        )
        + 1
    )
    km_el_nh = KMeans(n_clusters=4, random_state=42, n_init=100).fit(Z4_el_loc_nh)
    mp_el_nh, _ = align_4d(km_el_nh.cluster_centers_, cent_ch_nh_al)
    el_cl["prof_no_hgi_m3_denovo"] = [mp_el_nh[int(k)] for k in km_el_nh.labels_]
    cent_el_nh_al = np.vstack(
        [
            km_el_nh.cluster_centers_[rk]
            for rk in [k for k, v in sorted(mp_el_nh.items(), key=lambda kv: kv[1])]
        ]
    )
    el_nh_boot = bootstrap_no_hgi(
        Z4_el_loc_nh,
        el_cl["prof_no_hgi_m3_denovo"].to_numpy(),
        cent_el_nh_al,
        n_rounds=200,
        seed=42,
    )
    ch_m["prof_no_hgi"] = ch_m["ID"].map(ch_cl.set_index("ID")["prof_no_hgi"])
    el_m = el_m.merge(
        el_cl[
            [
                "idauniq",
                "prof_no_hgi_m1_local",
                "prof_no_hgi_m2_locked",
                "prof_no_hgi_m3_denovo",
            ]
        ],
        on="idauniq",
        how="left",
    )
    nh_stab, nh_mig, nh_cent = ([], [], [])
    signs4 = np.array([1.0, 1.0, 1.0, -1.0])
    for coh, df_t, oc, nc, bd, mlbl, z4c in [
        (
            "CHARLS",
            ch_cl,
            "profile_p4",
            "prof_no_hgi",
            ch_nh_boot,
            "CHARLS_4Axis_No_HGI",
            z4_ch_nh,
        ),
        (
            "ELSA",
            el_cl,
            "profile_m1_local_proj",
            "prof_no_hgi_m1_local",
            {},
            "ELSA_M1_LocalProj_No_HGI",
            z4_el_loc_nh,
        ),
        (
            "ELSA",
            el_cl,
            "profile_m2_locked_charls_proj",
            "prof_no_hgi_m2_locked",
            {},
            "ELSA_M2_LockedProj_No_HGI",
            z4_el_lck_nh,
        ),
        (
            "ELSA",
            el_cl,
            "profile_m3_denovo",
            "prof_no_hgi_m3_denovo",
            el_nh_boot,
            "ELSA_M3_DeNovo_No_HGI",
            z4_el_loc_nh,
        ),
    ]:
        ol = df_t[oc].astype(int).to_numpy()
        nl = df_t[nc].astype(int).to_numpy()
        ari = float(adjusted_rand_score(ol, nl))
        mig = float(100.0 * np.mean(ol != nl))
        j = {
            p: float(
                np.sum((ol == p) & (nl == p)) / max(np.sum((ol == p) | (nl == p)), 1)
            )
            for p in [1, 2, 3, 4]
        }
        p4_dest = [100.0 * np.mean(nl[ol == 4] == q) for q in [1, 2, 3, 4]]
        nh_stab.append(
            {
                "cohort": coh,
                "mode": mlbl,
                "train_n": len(df_t),
                "ari_vs_5axis": ari,
                "overall_migration_pct": mig,
                "jacc_5v4_P1": j[1],
                "jacc_5v4_P2": j[2],
                "jacc_5v4_P3": j[3],
                "jacc_5v4_P4": j[4],
                "orig_P4_dest_pct_to_C1_C2_C3_C4": "/".join(map(str, p4_dest)),
                "orig_P4_fragmented_flag": bool(max(p4_dest) < 60.0),
                "new_shares_C1_C4": "/".join(
                    (f"{100.0 * np.mean(nl == p):.1f}" for p in [1, 2, 3, 4])
                ),
                **bd,
            }
        )
        for op in [1, 2, 3, 4]:
            tot = int(np.sum(ol == op))
            rd = {
                "cohort": coh,
                "mode": mlbl,
                "orig_5axis_profile": f"P{op}",
                "orig_n": tot,
            }
            for np_ in [1, 2, 3, 4]:
                cnt = int(np.sum((ol == op) & (nl == np_)))
                rd[f"to_noHGI_C{np_}_n"] = cnt
                rd[f"to_noHGI_C{np_}_pct"] = 100.0 * cnt / max(tot, 1)
            nh_mig.append(rd)
        if mlbl in (
            "CHARLS_4Axis_No_HGI",
            "ELSA_M1_LocalProj_No_HGI",
            "ELSA_M3_DeNovo_No_HGI",
        ):
            for p in [1, 2, 3, 4]:
                g = df_t[df_t[nc] == p]
                zm = [float(g[zc].mean()) for zc in z4c]
                nh_cent.append(
                    {
                        "cohort": mlbl,
                        "no_hgi_cluster": f"C{p}_aligned_to_P{p}",
                        "n": len(g),
                        "pct": 100.0 * len(g) / len(df_t),
                        "z_rcii": zm[0],
                        "z_epwv": zm[1],
                        "z_whtr": zm[2],
                        "z_hgs_bmi": zm[3],
                        "burden_4axis": float(np.mean(np.array(zm) * signs4)),
                        "mean_hba1c": float(g["hba1c_clean"].mean()),
                        "mean_fpg": float(g["glu_clean"].mean()),
                        "mean_hgi": float(g["hgi"].mean()),
                    }
                )
    pd.DataFrame(nh_stab).to_csv(OUT_DIR / "stability_without_hgi.csv", index=False)
    pd.DataFrame(nh_mig).to_csv(OUT_DIR / "migration_without_hgi.csv", index=False)
    pd.DataFrame(nh_cent).to_csv(OUT_DIR / "centroids_without_hgi.csv", index=False)
    ch_w = pd.read_csv(
        PRE2B_IND / "charls_visits.csv",
        usecols=["ID", "diabetes_w4", "diabetes_w5", "diabetes_w6"],
    )
    ch_w["ID"] = norm_id_charls(ch_w["ID"])
    ch_m = ch_m.merge(ch_w, on="ID", how="left")
    ch_m["dm_n_pos_waves"] = (
        (ch_m["diabetes_w4"] == 1).astype(int)
        + (ch_m["diabetes_w5"] == 1).astype(int)
        + (ch_m["diabetes_w6"] == 1).astype(int)
    )
    ch_m["dm_repconf_status"] = np.where(
        ch_m["CritA_LiveOnly_diabetes_status_mid"].isna(),
        np.nan,
        np.where(
            (ch_m["CritA_LiveOnly_diabetes_status_mid"] == 1)
            & (ch_m["dm_n_pos_waves"] >= 2),
            1.0,
            np.where(ch_m["CritA_LiveOnly_diabetes_status_mid"] == 2, 2.0, 0.0),
        ),
    )
    el_w = pd.read_csv(
        PRE2B_IND / "elsa_visits.csv",
        usecols=[
            "idauniq",
            "diabetes_w5",
            "diabetes_w6",
            "diabetes_w7",
            "diabetes_w8",
            "diabetes_w9",
            "diabetes_w10",
        ],
    )
    el_w["idauniq"] = pd.to_numeric(el_w["idauniq"], errors="coerce").astype("Int64")
    el_m = el_m.merge(el_w, on="idauniq", how="left")
    el_m["dm_n_pos_waves"] = sum(
        (
            (el_m[c] == 1).astype(int)
            for c in [
                "diabetes_w5",
                "diabetes_w6",
                "diabetes_w7",
                "diabetes_w8",
                "diabetes_w9",
                "diabetes_w10",
            ]
        )
    )
    el_m["dm_repconf_status"] = np.where(
        el_m["CritA_Retain_Prior_diabetes_status_mid"].isna(),
        np.nan,
        np.where(
            (el_m["CritA_Retain_Prior_diabetes_status_mid"] == 1)
            & (el_m["dm_n_pos_waves"] >= 2),
            1.0,
            0.0,
        ),
    )
    suite_rows = []

    def add_suite_row(
        coh,
        ep,
        sid,
        change_dim,
        desc,
        df_fit,
        pcol,
        covs,
        tc,
        sc,
        clc,
        s4c=None,
        extra_df=None,
        check_covs=(),
        landmark_note="none",
    ):
        rr = fit_endpoint_cox(
            df_fit,
            pcol,
            covs,
            tc,
            sc,
            clc,
            start4_col=s4c,
            extra_df=extra_df,
            check_covs=check_covs,
            min_events=20,
            run_ph=False,
        )
        suite_rows.append(
            {
                "cohort": coh,
                "endpoint": ep,
                "sensitivity_id": sid,
                "what_changed": change_dim,
                "description": desc,
                "landmark_exclusion_detail": landmark_note,
                **rr,
            }
        )

    for (
        coh,
        df_all,
        pcol_5,
        pcol_nh,
        m3_mask,
        clc,
        m3_core,
        pref,
        s4_c,
        s4_a,
        s4_b,
        wave1_dt_col,
        t0_col,
        wave1_num,
    ) in [
        (
            "CHARLS",
            ch_m,
            "profile_p4",
            "prof_no_hgi",
            "m3_cov_rawSkip_2med_ok",
            "communityID",
            ch_m3_core,
            "LiveOnly",
            "start4_CritC",
            "start4_CritA",
            "start4_CritB",
            "date_w4_clean",
            "t0_w3",
            4,
        ),
        (
            "ELSA",
            el_m,
            "profile_m1_local_proj",
            "prof_no_hgi_m1_local",
            "m3_cov_rawgate_2med_ok",
            "hh4hhid",
            el_m3_core,
            "Retain_Prior",
            "start4_CritC_Retain_Prior",
            "start4_CritA_Retain_Prior",
            "start4_CritB_Retain_Prior",
            "date_w5_clean",
            "date_w4_later_clean",
            5,
        ),
    ]:
        base_m3_all = df_all[df_all[m3_mask].eq(1)].copy()
        for ep in ["cmm", "diabetes"]:
            sc_c = f"CritC_{pref}_{ep}_status_mid"
            tc_c = f"CritC_{pref}_{ep}_time_mid"
            sc_a = f"CritA_{pref}_{ep}_status_mid"
            tc_a = f"CritA_{pref}_{ep}_time_mid"
            fw_a = f"CritA_{pref}_{ep}_first_w"
            sc_b = f"CritB_{pref}_{ep}_status_mid"
            tc_b = f"CritB_{pref}_{ep}_time_mid"
            cov_ep = m3_core if ep == "cmm" else m3_core + ["b_heart", "b_stroke"]
            s4_use_c = s4_c if ep == "cmm" else None
            s4_use_a = s4_a if ep == "cmm" else None
            s4_use_b = s4_b if ep == "cmm" else None
            extra_hist_ok = (
                base_m3_all["b_heart"].isin([0, 1])
                & base_m3_all["b_stroke"].isin([0, 1])
                if ep == "diabetes"
                else pd.Series(True, index=base_m3_all.index)
            )
            df_c = base_m3_all[
                base_m3_all[sc_c].isin([0, 1, 2])
                & (base_m3_all[tc_c] > 0)
                & extra_hist_ok
            ].copy()
            df_a = base_m3_all[
                base_m3_all[sc_a].isin([0, 1, 2])
                & (base_m3_all[tc_a] > 0)
                & extra_hist_ok
            ].copy()
            df_b = base_m3_all[
                base_m3_all[sc_b].isin([0, 1, 2])
                & (base_m3_all[tc_b] > 0)
                & extra_hist_ok
            ].copy()
            add_suite_row(
                coh,
                ep,
                "G01_CritC_HistMedOnly",
                "Sample/Def",
                "Questionnaire/Rx only (no baseline lab exclusion)",
                df_c,
                pcol_5,
                cov_ep,
                tc_c,
                sc_c,
                clc,
                s4_use_c,
            )
            add_suite_row(
                coh,
                ep,
                "G02_CritA_Primary",
                "Reference",
                "Primary Crit A (Questionnaire/Rx + HbA1c>=6.5%)",
                df_a,
                pcol_5,
                cov_ep,
                tc_a,
                sc_a,
                clc,
                s4_use_a,
            )
            add_suite_row(
                coh,
                ep,
                "G03_CritB_PlusFPG126",
                "Sample/Def",
                "Crit B (+ FPG>=126 mg/dL)",
                df_b,
                pcol_5,
                cov_ep,
                tc_b,
                sc_b,
                clc,
                s4_use_b,
            )
            add_suite_row(
                coh,
                ep,
                "G04_CritA_Plus_Linear_HbA1c_FPG",
                "Covariates",
                "Fixed 2A profiles + linear HbA1c & FPG (no HGI)",
                df_a,
                pcol_5,
                cov_ep + ["hba1c_clean", "glu_clean"],
                tc_a,
                sc_a,
                clc,
                s4_use_a,
                check_covs=("hba1c_clean", "glu_clean"),
            )
            ext_rcs = pd.concat(
                [
                    make_rcs(df_a, "hba1c_clean", 4, "a1c"),
                    make_rcs(df_a, "glu_clean", 4, "fpg"),
                ],
                axis=1,
            )
            add_suite_row(
                coh,
                ep,
                "G05_CritA_Plus_RCS4_HbA1c_FPG",
                "Covariates",
                "Fixed 2A profiles + RCS(HbA1c,4) & RCS(FPG,4) (no HGI)",
                df_a,
                pcol_5,
                cov_ep,
                tc_a,
                sc_a,
                clc,
                s4_use_a,
                extra_df=ext_rcs,
            )
            if ep == "cmm":
                df_nodm = df_a[df_a[s4_a] != "2_DM_only"].copy()
                add_suite_row(
                    coh,
                    ep,
                    "G06a_CMM_BaseDMFree_CritA",
                    "Sample",
                    "Exclude baseline diabetes (keep 0-CMD, Heart-only, Stroke-only)",
                    df_nodm,
                    pcol_5,
                    cov_ep,
                    tc_a,
                    sc_a,
                    clc,
                    s4_a,
                )
                df_0cmd = df_a[df_a[s4_a] == "1_0CMD"].copy()
                add_suite_row(
                    coh,
                    ep,
                    "G06b_CMM_Base0CMD_Only",
                    "Sample",
                    "Restrict strictly to 0 baseline CMD",
                    df_0cmd,
                    pcol_5,
                    cov_ep,
                    tc_a,
                    sc_a,
                    clc,
                    None,
                )
            m_dn = (
                (df_a["base_dm_C_contemp"] == 0)
                & (df_a["hba1c_clean"] < 5.7)
                & (df_a["glu_clean"] < 100.0)
            )
            df_dn = df_a[m_dn].copy()
            s4_dn = s4_a if ep == "cmm" and df_dn[s4_a].nunique() > 1 else None
            add_suite_row(
                coh,
                ep,
                "G07_DualNormal_A1c_lt5.7_FPG_lt100",
                "Sample",
                "Strict dual-normal (no DM hist/Rx, HbA1c<5.7% & FPG<100 mg/dL) — Full M3",
                df_dn,
                pcol_5,
                cov_ep,
                tc_a,
                sc_a,
                clc,
                s4_dn,
            )
            if (
                suite_rows[-1]["estimable_status"].startswith("NE:")
                and ep == "diabetes"
            ):
                add_suite_row(
                    coh,
                    ep,
                    "G07b_DualNormal_M1_Exploratory_NotM3",
                    "Sample+ExploratoryM1_NotReplacingM3",
                    f"{coh} Dual-normal diabetes exploratory M1 (age+sex only; DOES NOT replace NE full M3)",
                    df_dn,
                    pcol_5,
                    ["age" if coh == "CHARLS" else "age_core_pref", "female"],
                    tc_a,
                    sc_a,
                    clc,
                    None,
                )
            m_a1cn = (df_a["base_dm_C_contemp"] == 0) & (df_a["hba1c_clean"] < 5.7)
            df_a1cn = df_a[m_a1cn].copy()
            s4_a1cn = s4_a if ep == "cmm" and df_a1cn[s4_a].nunique() > 1 else None
            add_suite_row(
                coh,
                ep,
                "G08_HbA1c_Normal_lt5.7_Only",
                "Sample",
                "HbA1c<5.7% only (fasting-free comparability check) — Full M3",
                df_a1cn,
                pcol_5,
                cov_ep,
                tc_a,
                sc_a,
                clc,
                s4_a1cn,
            )
            if (
                suite_rows[-1]["estimable_status"].startswith("NE:")
                and ep == "diabetes"
            ):
                add_suite_row(
                    coh,
                    ep,
                    "G08b_HbA1c_lt5.7_M1_Exploratory_NotM3",
                    "Sample+ExploratoryM1_NotReplacingM3",
                    f"{coh} HbA1c<5.7% diabetes exploratory M1 (age+sex only; DOES NOT replace NE full M3)",
                    df_a1cn,
                    pcol_5,
                    ["age" if coh == "CHARLS" else "age_core_pref", "female"],
                    tc_a,
                    sc_a,
                    clc,
                    None,
                )
            ex_ev = int(((df_a[tc_a] <= 2.0) & (df_a[sc_a] == 1)).sum())
            ex_cd = int(((df_a[tc_a] <= 2.0) & (df_a[sc_a] == 2)).sum())
            ex_ce = int(((df_a[tc_a] <= 2.0) & (df_a[sc_a] == 0)).sum())
            df_lm2 = df_a[df_a[tc_a] > 2.0].copy()
            df_lm2["_t_lm2"] = df_lm2[tc_a] - 2.0
            lm2_note = f"Excl t<=2.0y: early_ev={ex_ev}, early_death={ex_cd}, early_cens={ex_ce}; total_excl={ex_ev + ex_cd + ex_ce}"
            add_suite_row(
                coh,
                ep,
                "G09a_Strict_2yr_Landmark",
                "Sample/Landmark",
                "Strict 2-year landmark (alive, observed, event-free through 2.0y; clock t-2.0)",
                df_lm2,
                pcol_5,
                cov_ep,
                "_t_lm2",
                sc_a,
                clc,
                s4_use_a,
                landmark_note=lm2_note,
            )
            w1_dur = df_a[wave1_dt_col] - df_a[t0_col]
            is_w1_ev = (df_a[sc_a] == 1) & (df_a[fw_a] <= wave1_num)
            has_post_w1 = (
                np.isfinite(w1_dur) & (w1_dur > 0) & (df_a[tc_a] > w1_dur) & ~is_w1_ev
            )
            df_lmw = df_a[has_post_w1].copy()
            df_lmw["_t_lmw"] = df_lmw[tc_a] - (df_lmw[wave1_dt_col] - df_lmw[t0_col])
            ex_w_ev = int(is_w1_ev.sum())
            ex_w_oth = int((~is_w1_ev & ~has_post_w1).sum())
            lmw_note = f"Wave {wave1_num} landmark: excl W{wave1_num}_ev={ex_w_ev}, excl_death_or_noPostW{wave1_num}_FU={ex_w_oth}"
            add_suite_row(
                coh,
                ep,
                f"G09b_Wave{wave1_num}_Anchored_Landmark",
                "Sample/Landmark",
                f"Wave {wave1_num}-anchored landmark (event-free at W{wave1_num}, follow-up post-W{wave1_num})",
                df_lmw,
                pcol_5,
                cov_ep,
                "_t_lmw",
                sc_a,
                clc,
                s4_use_a,
                landmark_note=lmw_note,
            )
            add_suite_row(
                coh,
                ep,
                "G10_No_HGI_4Axis_Reclustering",
                "Cluster",
                "Same Crit A sample; 4-axis No-HGI profiles aligned on 4 shared axes (zero outcomes)",
                df_a,
                pcol_nh,
                cov_ep,
                tc_a,
                sc_a,
                clc,
                s4_use_a,
            )
            add_suite_row(
                coh,
                ep,
                "G11_No_HGI_4Axis_Plus_RCS4_HbA1c_FPG",
                "Cluster+Covariates",
                "4-axis No-HGI profiles + RCS(HbA1c,4) & RCS(FPG,4)",
                df_a,
                pcol_nh,
                cov_ep,
                tc_a,
                sc_a,
                clc,
                s4_use_a,
                extra_df=ext_rcs,
            )
            if ep == "diabetes":
                add_suite_row(
                    coh,
                    ep,
                    "G12_Diabetes_RepeatedConfirm_ge2Waves",
                    "OutcomeDef",
                    "Incident diabetes requiring >=2 positive follow-up waves (specificity check)",
                    df_a,
                    pcol_5,
                    cov_ep,
                    tc_a,
                    "dm_repconf_status",
                    clc,
                    None,
                )
        sc_cvd = f"CritA_{pref}_cvd_status_mid"
        tc_cvd = f"CritA_{pref}_cvd_time_mid"
        df_cvd = base_m3_all[
            base_m3_all[sc_cvd].isin([0, 1, 2])
            & (base_m3_all[tc_cvd] > 0)
            & base_m3_all["b_dm_A"].isin([0, 1])
        ].copy()
        add_suite_row(
            coh,
            "cvd_nonglycemic",
            "G10_CVD_Orig_5Axis_Ref",
            "Reference",
            "Non-glycemic CVD: locked 5-axis profiles (M3 + explicit base DM)",
            df_cvd,
            pcol_5,
            m3_core + ["b_dm_A"],
            tc_cvd,
            sc_cvd,
            clc,
            None,
        )
        add_suite_row(
            coh,
            "cvd_nonglycemic",
            "G10_CVD_No_HGI_4Axis",
            "Cluster",
            "Non-glycemic CVD: 4-axis No-HGI profiles (M3 + explicit base DM)",
            df_cvd,
            pcol_nh,
            m3_core + ["b_dm_A"],
            tc_cvd,
            sc_cvd,
            clc,
            None,
        )
    suite_df = pd.DataFrame(suite_rows)
    suite_df.to_csv(OUT_DIR / "glycemia_sensitivity.csv", index=False)
    main_results = ep_df.loc[
        ep_df.endpoint.eq("cmm")
        & ep_df.sample_scope.eq("Same_Complete_M3")
        & ep_df.model_spec.eq("Model3_Primary")
    ].copy()
    if len(main_results) != 2:
        raise ValueError("Expected both primary CMM models")
    main_results["holm_overall"] = holm_adjust(main_results.wald3_p.to_numpy())
    cols = ["P2_p", "P3_p", "P4_p"]
    main_results[["P2_holm", "P3_holm", "P4_holm"]] = holm_adjust(
        main_results[cols].to_numpy().ravel()
    ).reshape(2, 3)
    main_results.to_csv(OUT_DIR / "cmm_holm.csv", index=False)


if __name__ == "__main__":
    root, OUT_DIR = locations()
    PRE2B_IND = root / "pre2b" / "individual_records"
    P2A_IND = root / "phase2a" / "individual_records"
    P2A_JSON = root / "phase2a" / "phase2a_locked_parameters.json"
    main()
