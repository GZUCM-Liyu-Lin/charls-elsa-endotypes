from paths import locations
from model_core import fit_cox_and_robust_vcov
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from statsmodels.stats.outliers_influence import variance_inflation_factor

AXES = ["hgi", "rcii", "epwv", "whtr", "hgs_bmi"]


def norm_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace("\\.0$", "", regex=True).str.strip().str.zfill(12)


def strict_3state(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    return pd.Series(
        np.where(num.isin([0, 1]), num.astype(float), np.nan), index=s.index
    )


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


def harrell_rcs4_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    t1, t2, t3, t4 = [float(k) for k in knots]
    scale = (t4 - t1) ** 2
    assert t1 < t2 < t3 < t4 and scale > 0, f"Invalid non-distinct knots: {knots}"

    def pos3(v: np.ndarray) -> np.ndarray:
        return np.maximum(v, 0.0) ** 3

    b1 = x.copy()
    b2 = (
        pos3(x - t1)
        - (t4 - t1) / (t4 - t3) * pos3(x - t3)
        + (t3 - t1) / (t4 - t3) * pos3(x - t4)
    ) / scale
    b3 = (
        pos3(x - t2)
        - (t4 - t2) / (t4 - t3) * pos3(x - t3)
        + (t3 - t2) / (t4 - t3) * pos3(x - t4)
    ) / scale
    return np.column_stack([b1, b2, b3])


def wald_chunk(
    params: pd.Series, V: pd.DataFrame, terms: list[str]
) -> tuple[float, int, float]:
    b = params.loc[terms].to_numpy(dtype=float)
    Vm = V.loc[terms, terms].to_numpy(dtype=float)
    stat = float(b.T @ np.linalg.solve(Vm, b))
    p = float(1.0 - chi2.cdf(max(stat, 0.0), df=len(terms)))
    return (stat, len(terms), p)


def calc_vif_for_cols(
    df: pd.DataFrame, cols: list[str]
) -> tuple[dict[str, float], float]:
    X = df[cols].to_numpy(dtype=float)
    sd = X.std(axis=0, ddof=0)
    Z = (X - X.mean(axis=0)) / np.where(sd > 1e-12, sd, 1.0)
    cond = float(np.linalg.cond(Z))
    Zc = np.column_stack([np.ones(len(Z)), Z])
    vifs = {}
    for j, c in enumerate(cols):
        try:
            vifs[c] = float(variance_inflation_factor(Zc, j + 1))
        except Exception:
            vifs[c] = np.nan
    return (vifs, cond)


def load_m3_dataset(cohort: str, endpoint: str) -> tuple[pd.DataFrame, list[str]]:
    if cohort == "CHARLS":
        m = pd.read_csv(
            REV / "pre2b/individual_records/charls_p2b_modeling_9925.csv",
            low_memory=False,
        )
        m["ID"] = norm_id(m["ID"])
        m = m.set_index("ID").copy()
        p2a = pd.read_csv(
            REV / "phase2a/individual_records/charls_phase2a_clustered.csv",
            low_memory=False,
        )
        p2a["ID"] = norm_id(p2a["ID"])
        p2a = p2a.set_index("ID")
        z_map = {ax: f"z_{ax}" for ax in AXES}
        for ax, col in z_map.items():
            m[f"ax_{ax}"] = pd.to_numeric(p2a[col].reindex(m.index), errors="coerce")
        t_col = f"CritA_LiveOnly_{endpoint.lower()}_time_mid"
        st_col = f"CritA_LiveOnly_{endpoint.lower()}_status_mid"
        m3_ok = m["m3_cov_rawSkip_2med_ok"].eq(1) & m["cluster_unit_ok"].eq(1)
        if endpoint == "CMM":
            ep_ok = m["start4_CritA"].isin(
                ["1_0CMD", "2_DM_only", "3_Heart_only", "4_Stroke_only"]
            )
        else:
            ep_ok = (
                strict_3state(m["base_heart_contemp"]).eq(0)
                & strict_3state(m["base_stroke_contemp"]).eq(0)
                & strict_3state(m["base_dm_A_contemp"]).isin([0, 1])
            )
        sub = m[
            m3_ok
            & ep_ok
            & m[t_col].notna()
            & (m[t_col] > 0)
            & m[st_col].isin([0, 1, 2])
        ].copy()
        sub["time_ep"] = sub[t_col].astype(float)
        sub["ev_ep"] = (sub[st_col] == 1).astype(int)
        sub["cluster_id"] = sub["communityID"].astype(str)
        sub["age_use"] = sub["age"].astype(float)
        for v in [2, 3]:
            sub[f"edu_{v}"] = (sub["edu_cat"] == v).astype(float)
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
        if endpoint == "CMM":
            for lv in ["2_DM_only", "3_Heart_only", "4_Stroke_only"]:
                sub[f"s4_{lv}"] = (sub["start4_CritA"] == lv).astype(float)
                covs.append(f"s4_{lv}")
        else:
            sub["base_dm_use"] = strict_3state(sub["base_dm_A_contemp"])
            covs.append("base_dm_use")
        return (sub, covs)
    else:
        m = (
            pd.read_csv(
                REV / "pre2b/individual_records/elsa_p2b_modeling_path1_3281.csv",
                low_memory=False,
            )
            .set_index("idauniq")
            .copy()
        )
        b = pd.read_csv(
            REV / "pre2b/individual_records/elsa_pre2b_baseline.csv", low_memory=False
        ).set_index("idauniq")
        p2a = pd.read_csv(
            REV / "phase2a/individual_records/elsa_phase2a_path1_clustered.csv",
            low_memory=False,
        ).set_index("idauniq")
        for bc in ["base_dm_A_contemp", "base_heart_contemp", "base_stroke_contemp"]:
            if bc not in m.columns:
                m[bc] = b[bc].reindex(m.index)
        for ax in AXES:
            m[f"ax_{ax}"] = pd.to_numeric(
                p2a[f"z_local_{ax}"].reindex(m.index), errors="coerce"
            )
        t_col = f"CritA_Retain_Prior_{endpoint.lower()}_time_mid"
        st_col = f"CritA_Retain_Prior_{endpoint.lower()}_status_mid"
        m3_ok = m["m3_cov_rawgate_2med_ok"].eq(1) & m["cluster_unit_ok"].eq(1)
        if endpoint == "CMM":
            ep_ok = m["start4_CritA_Retain_Prior"].isin(
                ["1_0CMD", "2_DM_only", "3_Heart_only", "4_Stroke_only"]
            )
        else:
            ep_ok = (
                strict_3state(m["base_heart_contemp"]).eq(0)
                & strict_3state(m["base_stroke_contemp"]).eq(0)
                & strict_3state(m["base_dm_A_contemp"]).isin([0, 1])
            )
        sub = m[
            m3_ok
            & ep_ok
            & m[t_col].notna()
            & (m[t_col] > 0)
            & m[st_col].isin([0, 1, 2])
        ].copy()
        sub["time_ep"] = sub[t_col].astype(float)
        sub["ev_ep"] = (sub[st_col] == 1).astype(int)
        sub["cluster_id"] = sub["hh4hhid"].astype(str)
        sub["age_use"] = sub["age_core_pref"].astype(float)
        for v in [2, 3]:
            sub[f"edu_{v}"] = (sub["edu_cat"] == v).astype(float)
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
        if endpoint == "CMM":
            for lv in ["2_DM_only", "3_Heart_only", "4_Stroke_only"]:
                sub[f"s4_{lv}"] = (sub["start4_CritA_Retain_Prior"] == lv).astype(float)
                covs.append(f"s4_{lv}")
        else:
            sub["base_dm_use"] = strict_3state(sub["base_dm_A_contemp"])
            covs.append("base_dm_use")
        return (sub, covs)


def main() -> None:
    grid_rows = []
    summary_rows = []
    persd_rows = []
    for cohort in ["CHARLS", "ELSA"]:
        for endpoint in ["CMM", "CVD"]:
            sub, covs = load_m3_dataset(cohort, endpoint)
            n_obs = int(len(sub))
            ev_tot = int(sub["ev_ep"].sum())
            py_tot = float(sub["time_ep"].sum())
            n_clust = int(sub["cluster_id"].nunique())
            print(
                f"[{cohort} {endpoint}] N={n_obs}, events={ev_tot}, PY={py_tot:.1f}, clusters={n_clust}"
            )
            req_all = (
                [f"ax_{a}" for a in AXES] + covs + ["time_ep", "ev_ep", "cluster_id"]
            )
            assert sub[req_all].isna().sum().sum() == 0, (
                f"Unexpected NaNs in {cohort} {endpoint}!"
            )
            for ax in AXES:
                z_vals = sub[f"ax_{ax}"].to_numpy(dtype=float)
                q01, q99 = [float(v) for v in np.quantile(z_vals, [0.01, 0.99])]
                knots = np.quantile(z_vals, [0.05, 0.35, 0.65, 0.95])
                B_obs = harrell_rcs4_basis(z_vals, knots)
                b_cols = [f"rcs_{ax}_1", f"rcs_{ax}_2", f"rcs_{ax}_3"]
                fit_df = sub[["time_ep", "ev_ep", "cluster_id", *covs]].copy()
                for j, bc in enumerate(b_cols):
                    fit_df[bc] = B_obs[:, j]
                lin_df_vif = sub[[f"ax_{ax}", *covs]].copy()
                vifs_lin, _ = calc_vif_for_cols(lin_df_vif, [f"ax_{ax}", *covs])
                vif_z = vifs_lin[f"ax_{ax}"]
                _, cond_rcs = calc_vif_for_cols(fit_df, b_cols + covs)
                warn_msgs = []
                if vif_z >= 10.0:
                    warn_msgs.append(
                        f"High collinearity with M3 age/SBP (linear VIF={vif_z:.1f}; retained per spec)"
                    )
                cph_rcs, V_rcs = fit_cox_and_robust_vcov(
                    fit_df[[*b_cols, *covs, "time_ep", "ev_ep", "cluster_id"]],
                    penalizer=0.0,
                    duration_col="time_ep",
                    event_col="ev_ep",
                    cluster_col="cluster_id",
                )
                ov_chi2, ov_df, ov_p = wald_chunk(cph_rcs.params_, V_rcs, b_cols)
                nl_chi2, nl_df, nl_p = wald_chunk(cph_rcs.params_, V_rcs, b_cols[1:])
                z_grid = np.linspace(q01, q99, 201)
                if q01 <= 0.0 <= q99 and (
                    not np.any(np.isclose(z_grid, 0.0, atol=1e-12))
                ):
                    z_grid = np.sort(np.append(z_grid, 0.0))
                else:
                    z_grid[np.isclose(z_grid, 0.0, atol=1e-12)] = 0.0
                    z_grid = np.unique(z_grid)
                assert np.any(z_grid == 0.0), (
                    f"z=0.0 outside [q01, q99] for {cohort} {endpoint} {ax}!"
                )
                B_grid = harrell_rcs4_basis(z_grid, knots)
                B_ref0 = harrell_rcs4_basis(np.array([0.0]), knots)[0]
                dB = B_grid - B_ref0[None, :]
                beta_rcs = cph_rcs.params_.loc[b_cols].to_numpy(dtype=float)
                V_sub = V_rcs.loc[b_cols, b_cols].to_numpy(dtype=float)
                log_hr = dB @ beta_rcs
                se_log_hr = np.sqrt(
                    np.maximum(np.einsum("ij,jk,ik->i", dB, V_sub, dB), 0.0)
                )
                hr_g = np.exp(log_hr)
                lo_g = np.exp(log_hr - 1.96 * se_log_hr)
                hi_g = np.exp(log_hr + 1.96 * se_log_hr)
                idx0 = int(np.where(z_grid == 0.0)[0][0])
                assert (
                    np.isclose(hr_g[idx0], 1.0, atol=1e-12)
                    and np.isclose(lo_g[idx0], 1.0, atol=1e-12)
                    and np.isclose(hi_g[idx0], 1.0, atol=1e-12)
                )
                for zg, hrv, lov, hiv in zip(z_grid, hr_g, lo_g, hi_g):
                    grid_rows.append(
                        {
                            "cohort": cohort,
                            "endpoint": endpoint,
                            "axis": ax,
                            "z": float(zg),
                            "hr": float(hrv),
                            "lo": float(lov),
                            "hi": float(hiv),
                        }
                    )
                summary_rows.append(
                    {
                        "cohort": cohort,
                        "endpoint": endpoint,
                        "axis": ax,
                        "n": n_obs,
                        "events": ev_tot,
                        "py": py_tot,
                        "n_clusters": n_clust,
                        "z_q01": q01,
                        "z_q99": q99,
                        "n_grid": len(z_grid),
                        "knot1_p05": float(knots[0]),
                        "knot2_p35": float(knots[1]),
                        "knot3_p65": float(knots[2]),
                        "knot4_p95": float(knots[3]),
                        "overall_df": ov_df,
                        "overall_wald_chi2": ov_chi2,
                        "overall_p": ov_p,
                        "nonlin_df": nl_df,
                        "nonlin_wald_chi2": nl_chi2,
                        "nonlin_p": nl_p,
                        "vif_linear_z": vif_z,
                        "cond_num_rcs": cond_rcs,
                        "converged": True,
                        "warnings": "; ".join(warn_msgs) if warn_msgs else "None",
                    }
                )
                ax_col = f"ax_{ax}"
                cph_lin, V_lin = fit_cox_and_robust_vcov(
                    sub[[ax_col, *covs, "time_ep", "ev_ep", "cluster_id"]],
                    penalizer=0.0,
                    duration_col="time_ep",
                    event_col="ev_ep",
                    cluster_col="cluster_id",
                )
                bl = float(cph_lin.params_[ax_col])
                sel = float(np.sqrt(V_lin.loc[ax_col, ax_col]))
                pl = float(2.0 * (1.0 - norm.cdf(abs(bl / sel))))
                persd_rows.append(
                    {
                        "cohort": cohort,
                        "endpoint": endpoint,
                        "model_type": "Single_Axis_M3",
                        "axis": ax,
                        "n": n_obs,
                        "events": ev_tot,
                        "py": py_tot,
                        "hr_per_sd": float(np.exp(bl)),
                        "ci_low": float(np.exp(bl - 1.96 * sel)),
                        "ci_high": float(np.exp(bl + 1.96 * sel)),
                        "p_raw": pl,
                        "simultaneous_5df_wald_chi2": np.nan,
                        "simultaneous_5df_wald_p": np.nan,
                        "vif": vif_z,
                        "converged": True,
                        "warnings": "; ".join(warn_msgs) if warn_msgs else "None",
                        "note": "Explanatory single-axis continuous per-SD effect (M3 clinical covs + start state; does not replace primary profile group tests)",
                    }
                )
            ax5_cols = [f"ax_{a}" for a in AXES]
            vifs_5, _ = calc_vif_for_cols(sub, ax5_cols + covs)
            cph_5, V_5 = fit_cox_and_robust_vcov(
                sub[[*ax5_cols, *covs, "time_ep", "ev_ep", "cluster_id"]],
                penalizer=0.0,
                duration_col="time_ep",
                event_col="ev_ep",
                cluster_col="cluster_id",
            )
            w5_chi2, _, w5_p = wald_chunk(cph_5.params_, V_5, ax5_cols)
            for ax in AXES:
                ax_col = f"ax_{ax}"
                b5 = float(cph_5.params_[ax_col])
                se5 = float(np.sqrt(V_5.loc[ax_col, ax_col]))
                p5 = float(2.0 * (1.0 - norm.cdf(abs(b5 / se5))))
                v5 = vifs_5[ax_col]
                w5_msg = (
                    f"High collinearity with M3 age/SBP (VIF={v5:.1f})"
                    if v5 >= 10.0
                    else "None"
                )
                persd_rows.append(
                    {
                        "cohort": cohort,
                        "endpoint": endpoint,
                        "model_type": "Simultaneous_5Axes_M3",
                        "axis": ax,
                        "n": n_obs,
                        "events": ev_tot,
                        "py": py_tot,
                        "hr_per_sd": float(np.exp(b5)),
                        "ci_low": float(np.exp(b5 - 1.96 * se5)),
                        "ci_high": float(np.exp(b5 + 1.96 * se5)),
                        "p_raw": p5,
                        "simultaneous_5df_wald_chi2": w5_chi2,
                        "simultaneous_5df_wald_p": w5_p,
                        "vif": v5,
                        "converged": True,
                        "warnings": w5_msg,
                        "note": "Explanatory mutually-adjusted 5-axis per-SD effect (all 5 continuous axes + M3 covs + start state; does not replace primary profile group tests)",
                    }
                )
    sum_df = pd.DataFrame(summary_rows)
    sum_df["overall_q_bh20"] = bh_fdr(sum_df["overall_p"].tolist())
    sum_df["nonlin_q_bh20"] = bh_fdr(sum_df["nonlin_p"].tolist())
    psd_df = pd.DataFrame(persd_rows)
    psd_df["q_bh20"] = np.nan
    for mt in ["Single_Axis_M3", "Simultaneous_5Axes_M3"]:
        mask = psd_df["model_type"] == mt
        psd_df.loc[mask, "q_bh20"] = bh_fdr(psd_df.loc[mask, "p_raw"].tolist())
    grid_df = pd.DataFrame(grid_rows)[
        ["cohort", "endpoint", "axis", "z", "hr", "lo", "hi"]
    ]
    grid_df.to_csv(SUP / "spline_grid.csv", index=False, encoding="utf-8-sig")
    sum_df.to_csv(SUP / "spline_summary.csv", index=False, encoding="utf-8-sig")
    psd_df.to_csv(SUP / "spline_per_sd_hr.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    REV, SUP = locations()
    main()
