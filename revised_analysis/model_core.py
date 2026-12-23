import warnings
import pandas as pd
import numpy as np
from lifelines import CoxPHFitter
from lifelines.fitters.coxph_fitter import SemiParametricPHFitter
from lifelines.exceptions import ConvergenceWarning
from scipy.stats import chi2
from scipy.optimize import linear_sum_assignment


def fit_cox_and_robust_vcov(fit_df, penalizer=0.0, **fit_kw):
    last_err = None
    for ss in (0.5, 0.2, 0.1):
        captured = {}
        orig_fn = SemiParametricPHFitter._compute_sandwich_estimator

        def hooked(self, X, T, E, weights):
            mat = orig_fn(self, X, T, E, weights)
            captured["mat"] = mat.copy()
            return mat

        SemiParametricPHFitter._compute_sandwich_estimator = hooked
        try:
            with warnings.catch_warnings(record=True) as wrec:
                warnings.simplefilter("always", ConvergenceWarning)
                cph = CoxPHFitter(penalizer=penalizer)
                kw = dict(fit_kw)
                fo = dict(kw.get("fit_options", {}))
                fo["step_size"] = ss
                kw["fit_options"] = fo
                cph.fit(fit_df, **kw)
            conv_warns = [w for w in wrec if issubclass(w.category, ConvergenceWarning)]
            if conv_warns:
                last_err = RuntimeError(
                    f"ConvergenceWarning at step_size={ss}: {conv_warns[0].message}"
                )
                continue
        except Exception as exc:
            last_err = exc
            continue
        finally:
            SemiParametricPHFitter._compute_sandwich_estimator = orig_fn
        if "mat" in captured:
            V = pd.DataFrame(
                captured["mat"], index=cph.params_.index, columns=cph.params_.index
            )
        else:
            V = cph.variance_matrix_.loc[cph.params_.index, cph.params_.index].copy()
        assert np.allclose(
            np.sqrt(np.diag(V.to_numpy())), cph.standard_errors_.to_numpy(), atol=1e-10
        ), "V_rob diagonal mismatch!"
        return (cph, V)
    raise RuntimeError(
        f"CoxPHFitter failed to converge across step_sizes (0.5, 0.2, 0.1): {last_err}"
    )


def norm_id_charls(s):
    return s.astype(str).str.replace("\\.0$", "", regex=True).str.strip().str.zfill(12)


def holm_adjust(pvals):
    arr = np.asarray(pvals, dtype=float)
    adj = np.full(len(arr), np.nan, dtype=float)
    ok = np.isfinite(arr)
    idx = np.where(ok)[0]
    m = len(idx)
    if m == 0:
        return adj
    order = np.argsort(arr[idx], kind="mergesort")
    running_max = 0.0
    for rank, pos in enumerate(order):
        val = min(1.0, (m - rank) * arr[idx[pos]])
        running_max = max(running_max, val)
        adj[idx[pos]] = running_max
    return adj


def bh_adjust(pvals):
    arr = np.asarray(pvals, dtype=float)
    adj = np.full(len(arr), np.nan, dtype=float)
    ok = np.isfinite(arr)
    idx = np.where(ok)[0]
    m = len(idx)
    if m == 0:
        return adj
    order = np.argsort(arr[idx], kind="mergesort")
    ranked = arr[idx[order]]
    q_ord = np.empty(m, dtype=float)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        val = min(1.0, ranked[rank] * m / (rank + 1))
        running_min = min(running_min, val)
        q_ord[rank] = running_min
    adj[idx[order]] = q_ord
    return adj


def expand_design(
    df,
    prof_col,
    ref_val,
    cov_cols,
    time_col,
    status_col,
    cluster_col=None,
    strata_col=None,
    start4_col=None,
    extra_cols=(),
):
    raw_cols = [prof_col, *cov_cols, time_col, status_col]
    if cluster_col:
        raw_cols.append(cluster_col)
    if strata_col:
        raw_cols.append(strata_col)
    if start4_col:
        raw_cols.append(start4_col)
    raw_cols.extend(extra_cols)
    raw_cols = list(dict.fromkeys(raw_cols))
    sub = df[raw_cols].dropna().copy()
    sub = sub[sub[time_col] > 0].copy()
    levels = [
        int(lv) for lv in sorted(sub[prof_col].unique()) if int(lv) != int(ref_val)
    ]
    exp_terms = []
    for lv in levels:
        tname = f"P{lv}"
        sub[tname] = (sub[prof_col] == lv).astype(float)
        exp_terms.append((lv, tname))
    model_covs = []
    for c in cov_cols:
        if c == "edu_cat":
            cats = sorted(sub[c].unique())
            for cv in cats[1:]:
                cname = f"edu_{int(cv)}"
                sub[cname] = (sub[c] == cv).astype(float)
                model_covs.append(cname)
        elif (
            c.endswith("_3lvl_raw")
            or c.endswith("_3lvl_hch")
            or c.endswith("_3lvl_itemfix")
            or c.endswith("_3lvl_rawgate")
        ):
            for cv, suf in [(1, "yes"), (2, "unk")]:
                cname = f"{c}_{suf}"
                sub[cname] = (sub[c] == cv).astype(float)
                if sub[cname].sum() > 0:
                    model_covs.append(cname)
        else:
            model_covs.append(c)
    if start4_col is not None:
        order_s4 = [
            ("1_0CMD", "0cmd"),
            ("2_DM_only", "dm"),
            ("3_Heart_only", "heart"),
            ("4_Stroke_only", "stroke"),
        ]
        present_s4 = [
            (sc, suf) for sc, suf in order_s4 if (sub[start4_col] == sc).any()
        ]
        for sc, suf in present_s4[1:]:
            cname = f"st4_{suf}"
            sub[cname] = (sub[start4_col] == sc).astype(float)
            model_covs.append(cname)
    kept_covs = [c for c in model_covs if sub[c].nunique() > 1]
    return (sub, exp_terms, kept_covs)


def grambsch_therneau_ph(
    fit_df_noclust, time_col, ev_col, exp_names, strata_col=None, penalizer=0.0
):
    try:
        fit_kw = {"duration_col": time_col, "event_col": ev_col, "robust": False}
        if strata_col:
            fit_kw["strata"] = [strata_col]
        cph, _ = fit_cox_and_robust_vcov(fit_df_noclust, penalizer=penalizer, **fit_kw)
        r_raw = cph.compute_residuals(fit_df_noclust, kind="schoenfeld")
        if len(r_raw) < 5:
            return {
                "ph_global_3df_chi2": np.nan,
                "ph_global_3df_p": np.nan,
                "ph_fullmodel_chi2": np.nan,
                "ph_fullmodel_df": np.nan,
                "ph_fullmodel_p": np.nan,
                "ph_per_term": {t: (np.nan, np.nan) for t in exp_names},
            }
        ev_times = fit_df_noclust.loc[r_raw.index, time_col].to_numpy()
        g = pd.Series(ev_times).rank(method="average").to_numpy()
        g_c = g - g.mean()
        ssg = float(np.sum(g_c**2))
        d = len(r_raw)
        cols = list(r_raw.columns)
        V = cph.variance_matrix_.loc[cols, cols].to_numpy()
        R_sc = d * (r_raw.to_numpy() @ V)
        per_term = {}
        for t in exp_names:
            if t in cols:
                j = cols.index(t)
                num = float(g_c @ R_sc[:, j])
                stat = (
                    num**2 / (d * ssg * V[j, j]) if ssg > 0 and V[j, j] > 0 else np.nan
                )
                per_term[t] = (
                    stat,
                    float(chi2.sf(stat, 1)) if np.isfinite(stat) else np.nan,
                )
            else:
                per_term[t] = (np.nan, np.nan)
        idx_p = [cols.index(t) for t in exp_names if t in cols]
        if len(idx_p) > 0 and ssg > 0:
            u_p = g_c @ R_sc[:, idx_p]
            V_p = d * ssg * V[np.ix_(idx_p, idx_p)]
            stat_p = float(u_p @ np.linalg.pinv(V_p) @ u_p)
            p_p = float(chi2.sf(stat_p, len(idx_p)))
        else:
            stat_p, p_p = (np.nan, np.nan)
        if len(cols) > 0 and ssg > 0:
            u_all = g_c @ R_sc
            V_all = d * ssg * V
            stat_all = float(u_all @ np.linalg.pinv(V_all) @ u_all)
            p_all = float(chi2.sf(stat_all, len(cols)))
        else:
            stat_all, p_all = (np.nan, np.nan)
        return {
            "ph_global_3df_chi2": stat_p,
            "ph_global_3df_p": p_p,
            "ph_fullmodel_chi2": stat_all,
            "ph_fullmodel_df": len(cols),
            "ph_fullmodel_p": p_all,
            "ph_per_term": per_term,
        }
    except Exception:
        return {
            "ph_global_3df_chi2": np.nan,
            "ph_global_3df_p": np.nan,
            "ph_fullmodel_chi2": np.nan,
            "ph_fullmodel_df": np.nan,
            "ph_fullmodel_p": np.nan,
            "ph_per_term": {t: (np.nan, np.nan) for t in exp_names},
        }


def compute_vif_and_rank(X_df, exp_names, bp_age_names):
    X = X_df.to_numpy(dtype=float)
    n_cols = X.shape[1]
    Xm = X - X.mean(axis=0, keepdims=True)
    sd = Xm.std(axis=0, keepdims=True)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    Xs = Xm / sd_safe
    rank = int(np.linalg.matrix_rank(Xs, tol=1e-10))
    svals = np.linalg.svd(Xs, compute_uv=False)
    cond = (
        float(svals[0] / svals[-1]) if len(svals) > 0 and svals[-1] > 1e-14 else np.inf
    )
    vifs = {}
    if rank == n_cols:
        corr = np.corrcoef(Xs, rowvar=False)
        inv_c = np.linalg.inv(corr)
        for j, c in enumerate(X_df.columns):
            vifs[c] = float(inv_c[j, j])
    else:
        for c in X_df.columns:
            vifs[c] = np.inf
    max_vif_exp = max((vifs[c] for c in exp_names))
    max_vif_agebp = max((vifs[c] for c in bp_age_names if c in vifs), default=np.nan)
    return {
        "n_cols": n_cols,
        "matrix_rank": rank,
        "full_rank_ok": bool(rank == n_cols),
        "condition_number": round(cond, 2) if np.isfinite(cond) else np.inf,
        "max_vif_profile": round(max_vif_exp, 3)
        if np.isfinite(max_vif_exp)
        else np.inf,
        "max_vif_age_bp": round(max_vif_agebp, 3)
        if np.isfinite(max_vif_agebp)
        else np.inf,
    }


def align_4d(new_c, ref_c):
    cost = np.linalg.norm(new_c[:, None, :] - ref_c[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(cost)
    return ({int(r): int(c) + 1 for r, c in zip(ri, ci)}, cost)
