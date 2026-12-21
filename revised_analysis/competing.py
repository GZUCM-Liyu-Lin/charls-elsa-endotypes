from pathlib import Path
import tempfile, subprocess, os, shutil
from paths import locations
import pandas as pd
import numpy as np
from scipy.stats import chi2
from lifelines import KaplanMeierFitter
from model_core import fit_cox_and_robust_vcov, expand_design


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


def verify_in_r(sample, tc, sc, cluster):
    rscript = os.environ.get("COHORT_RSCRIPT") or shutil.which("Rscript")
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        shutil.copyfile(Path(__file__).with_name("incidence.R"), t / "incidence.R")
        frame = sample[[tc, sc, "profile_p4", cluster]].copy()
        frame.columns = ["time", "status", "profile", "community"]
        assert frame.community.notna().all()
        frame["community"] = pd.factorize(frame.community)[0] + 1
        frame.to_csv(t / "aj_input.csv", index=False)
        subprocess.run(
            [rscript, "--vanilla", "incidence.R", "aj_input.csv", "aj_result.csv"],
            cwd=t,
            check=True,
        )
        return pd.read_csv(t / "aj_result.csv")


def cumulative_incidence(sample, tc, sc):
    results = []
    for level, g in sample.groupby("profile_p4"):
        if not np.all(g[tc] > 0):
            raise ValueError("Invalid follow-up time")
        counts = pd.crosstab(g[tc], g[sc]).reindex(columns=[0, 1, 2], fill_value=0)
        risk = counts.sum(axis=1)[::-1].cumsum()[::-1]
        survival = (1 - (counts[1] + counts[2]) / risk).cumprod().shift(1, fill_value=1)
        for code, label in [(1, "CMM_Incident"), (2, "Competing_Death")]:
            cif = (survival * counts[code] / risk).cumsum()
            for year in range(2, 7):
                vals = cif.loc[cif.index <= year]
                val = vals.iloc[-1] if len(vals) else 0.0
                results.append(
                    dict(
                        profile="P" + str(int(level)),
                        event_type=label,
                        time_yr=year,
                        n_at_risk_t=int((g[tc] >= year).sum()),
                        cif_pct=100 * val,
                    )
                )
    return pd.DataFrame(results)


def main(root, out):
    path = root / "pre2b/individual_records"
    rows = []
    for co in ["CHARLS", "ELSA"]:
        if co == "CHARLS":
            source = "charls_p2b_modeling_9925.csv"
            profile = "profile_p4"
            censor = "CritA_LiveOnly_cmm"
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
            cluster = "communityID"
            available = "m3_cov_rawSkip_2med_ok"
            state = "start4_CritA"
        else:
            source = "elsa_p2b_modeling_path1_3281.csv"
            profile = "profile_m1_local_proj"
            censor = "CritA_WinW5W6_CompDeath_cmm"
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
            cluster = "hh4hhid"
            available = "m3_cov_rawgate_2med_ok"
            state = "start4_CritA_Retain_Prior"
        time = censor + "_time_mid"
        status = censor + "_status_mid"
        df = pd.read_csv(
            path / source,
            usecols=[profile, cluster, available, state, time, status, *covs],
        )
        sample = df.loc[
            df[status].isin([0, 1, 2]) & df[time].gt(0) & df[available].eq(1)
        ].copy()
        if co == "CHARLS":
            sample[time] = sample[time].round(10)
            grouped = cumulative_incidence(sample, time, status)
            grouped.to_csv(out / "charls_cif_grouped_times_check.csv", index=False)
            estimates_r = verify_in_r(sample, time, status, cluster)
            audited = estimates_r.merge(
                grouped,
                on=["profile", "event_type", "time_yr", "n_at_risk_t"],
                suffixes=("_r", "_python"),
                how="outer",
                validate="1:1",
            )
            assert len(audited) == 40 and audited.notna().all().all()
            assert np.allclose(
                audited.cif_pct_r, audited.cif_pct_python, atol=1e-10, rtol=0
            )
            assert (
                (audited.ci_lo_pct < audited.cif_pct_r)
                & (audited.ci_hi_pct > audited.cif_pct_r)
            ).all()
            estimates_r.insert(0, "population", f"CHARLS_Primary_M3_N{len(sample)}")
            estimates_r.to_csv(out / "charls_cif.csv", index=False)
        estimates = fit_fine_gray_clustered(
            sample, profile, 1, covs, time, status, cluster, state
        )
        rows.append(
            estimates.assign(cohort=co, window="Full" if co == "CHARLS" else "W5-W6")
        )
    pd.concat(rows, ignore_index=True).to_csv(out / "competing.csv", index=False)


if __name__ == "__main__":
    main(*locations())
