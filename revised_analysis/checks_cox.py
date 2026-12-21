from study import folder, PRE2B_IND, RSCRIPT

OUT_DIR = folder("phase2b_reverify")
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import chi2
from cmm import fit_cox_and_robust_vcov, expand_design, holm_adjust, norm_id_charls

IND_DIR = OUT_DIR / "individual_records"
R_OUT_TMP = IND_DIR / "r_raw_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IND_DIR.mkdir(parents=True, exist_ok=True)
R_OUT_TMP.mkdir(parents=True, exist_ok=True)
R_SCRIPT_FILE = Path(__file__).resolve().parent / "verify_cox.R"


def main():
    ch = pd.read_csv(PRE2B_IND / "charls_p2b_modeling_9925.csv", low_memory=False)
    ch["ID"] = norm_id_charls(ch["ID"])
    el = pd.read_csv(PRE2B_IND / "elsa_p2b_modeling_path1_3281.csv", low_memory=False)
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
    ch_m3_unk = [
        *ch_m2,
        "sbp_clean",
        "dyslip_harm_v2b",
        "egfr_clean",
        "med_htn_3lvl_raw",
        "med_lipid_3lvl_raw",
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
    el_m3_unk = [
        *el_m2,
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_3lvl_rawgate",
        "med_lipid_3lvl_rawgate",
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
    export_specs = [
        (
            "CH_Raw_Crude",
            "CHARLS",
            "1_Primary_RawSkip_2Med",
            "Crude",
            ch_m3_raw_df,
            "profile_p4",
            [],
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            None,
            None,
            0,
        ),
        (
            "CH_Raw_M1",
            "CHARLS",
            "1_Primary_RawSkip_2Med",
            "Model1",
            ch_m3_raw_df,
            "profile_p4",
            ch_m1,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            None,
            None,
            0,
        ),
        (
            "CH_Raw_M2",
            "CHARLS",
            "1_Primary_RawSkip_2Med",
            "Model2",
            ch_m3_raw_df,
            "profile_p4",
            ch_m2,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            None,
            None,
            0,
        ),
        (
            "CH_Raw_M3",
            "CHARLS",
            "1_Primary_RawSkip_2Med",
            "Model3_Primary",
            ch_m3_raw_df,
            "profile_p4",
            ch_m3_raw,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            1,
        ),
        (
            "CH_Raw_M3Strat",
            "CHARLS",
            "1_Primary_RawSkip_2Med",
            "Model3_Stratified_Start4",
            ch_m3_raw_df,
            "profile_p4",
            ch_m3_raw,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            None,
            "start4_CritA",
            1,
        ),
        (
            "CH_HCH_M3",
            "CHARLS",
            "2_Companion_HCHARLS_2Med",
            "Model3_Primary",
            ch_m3_hch_df,
            "profile_p4",
            ch_m3_hch,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            1,
        ),
        (
            "CH_HCH_M3Strat",
            "CHARLS",
            "2_Companion_HCHARLS_2Med",
            "Model3_Stratified_Start4",
            ch_m3_hch_df,
            "profile_p4",
            ch_m3_hch,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            None,
            "start4_CritA",
            1,
        ),
        (
            "CH_Unk_M3",
            "CHARLS",
            "3_Companion_UnkCat_2Med",
            "Model3_Primary",
            ch_m3_unk_df,
            "profile_p4",
            ch_m3_unk,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            1,
        ),
        (
            "CH_3Med_M3",
            "CHARLS",
            "4_Companion_HCHARLS_3Med_InclDiab",
            "Model3_Primary",
            ch_m3_3md_df,
            "profile_p4",
            ch_m3_hch,
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            None,
            0,
        ),
        (
            "EL_Raw_Crude",
            "ELSA",
            "1_Primary_RawSkip_2Med",
            "Crude",
            el_m3_raw_df,
            "profile_m1_local_proj",
            [],
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            None,
            None,
            0,
        ),
        (
            "EL_Raw_M1",
            "ELSA",
            "1_Primary_RawSkip_2Med",
            "Model1",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m1,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            None,
            None,
            0,
        ),
        (
            "EL_Raw_M2",
            "ELSA",
            "1_Primary_RawSkip_2Med",
            "Model2",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m2,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            None,
            None,
            0,
        ),
        (
            "EL_Raw_M3",
            "ELSA",
            "1_Primary_RawSkip_2Med",
            "Model3_Primary",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m3_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            1,
        ),
        (
            "EL_Raw_M3Strat",
            "ELSA",
            "1_Primary_RawSkip_2Med",
            "Model3_Stratified_Start4",
            el_m3_raw_df,
            "profile_m1_local_proj",
            el_m3_raw,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            None,
            "start4_CritA_Retain_Prior",
            1,
        ),
        (
            "EL_Item_M3",
            "ELSA",
            "2_Companion_ItemFix_2Med",
            "Model3_Primary",
            el_m3_item_df,
            "profile_m1_local_proj",
            el_m3_item,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            1,
        ),
        (
            "EL_Item_M3Strat",
            "ELSA",
            "2_Companion_ItemFix_2Med",
            "Model3_Stratified_Start4",
            el_m3_item_df,
            "profile_m1_local_proj",
            el_m3_item,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            None,
            "start4_CritA_Retain_Prior",
            1,
        ),
        (
            "EL_Unk_M3",
            "ELSA",
            "3_Companion_UnkCat_2Med",
            "Model3_Primary",
            el_m3_unk_df,
            "profile_m1_local_proj",
            el_m3_unk,
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            None,
            1,
        ),
    ]
    manifest_rows = []
    py_fits = {}
    for (
        mid,
        coh,
        fam,
        mspec,
        df_use,
        pcol,
        covs,
        tc,
        sc,
        clc,
        s4c,
        stratc,
        run_zph,
    ) in export_specs:
        extra = []
        if "edu_cat" in covs:
            extra.append("edu_cat")
        if s4c:
            extra.append(s4c)
        elif stratc:
            extra.append(stratc)
        sub, exp_terms, kept_covs = expand_design(
            df_use,
            pcol,
            1,
            covs,
            tc,
            sc,
            cluster_col=clc,
            strata_col=stratc,
            start4_col=s4c,
            extra_cols=extra,
        )
        sub["ev"] = (sub[sc] == 1).astype(int)
        xcols = [t for _, t in exp_terms] + kept_covs
        fit_cols = [*xcols, tc, "ev", clc] + ([stratc] if stratc else [])
        fit_kw = {
            "duration_col": tc,
            "event_col": "ev",
            "robust": True,
            "cluster_col": clc,
        }
        if stratc:
            fit_kw["strata"] = [stratc]
        cph, v_rob = fit_cox_and_robust_vcov(
            sub[fit_cols].copy(), penalizer=0.0, **fit_kw
        )
        py_fits[mid] = (cph, v_rob, xcols)
        r_df = pd.DataFrame(
            {
                "time": sub[tc].to_numpy(),
                "ev": sub["ev"].to_numpy(),
                "profile": sub[pcol].astype(int).to_numpy(),
                "cluster_id": pd.factorize(sub[clc])[0] + 1,
            }
        )
        for xc in xcols:
            r_df[xc] = sub[xc].to_numpy()
        if "edu_cat" in sub.columns:
            r_df["edu_cat"] = sub["edu_cat"].astype(int).to_numpy()
        if s4c is not None:
            r_df["start4"] = sub[s4c].astype(str).to_numpy()
        elif stratc is not None:
            r_df["start4"] = sub[stratc].astype(str).to_numpy()
        fn = f"r_in_{mid}.csv"
        r_df.to_csv(IND_DIR / fn, index=False, float_format="%.17g")
        manifest_rows.append(
            {
                "model_id": mid,
                "cohort": coh,
                "family": fam,
                "model_spec": mspec,
                "filename": fn,
                "covs": ";".join(kept_covs),
                "strata_col": "start4" if stratc else "",
                "run_zph": run_zph,
            }
        )
    pd.DataFrame(manifest_rows).to_csv(IND_DIR / "r_verify_manifest.csv", index=False)
    cmd = [str(RSCRIPT), "--vanilla", str(R_SCRIPT_FILE), ".", "r_raw_outputs"]
    proc = subprocess.run(
        cmd,
        cwd=IND_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"R script failed with exit code {proc.returncode}: {proc.stderr}"
        )
    r_sum = pd.read_csv(R_OUT_TMP / "r_coxph_summaries.csv")
    r_ties = pd.read_csv(R_OUT_TMP / "r_timefix_near_ties.csv")
    r_zph = pd.read_csv(R_OUT_TMP / "r_coxzph_rank_all.csv")
    r_remed = pd.read_csv(R_OUT_TMP / "r_ph_remediation_models.csv")
    comp_rows = []
    for _, rr in r_sum.iterrows():
        mid = rr["model_id"]
        cph, v_rob, xcols = py_fits[mid]
        bp_py = cph.params_.loc[["P2", "P3", "P4"]].to_numpy()
        Vp_py = v_rob.loc[["P2", "P3", "P4"], ["P2", "P3", "P4"]].to_numpy()
        w3_py = float(bp_py @ np.linalg.solve(Vp_py, bp_py))
        pw3_py = float(chi2.sf(w3_py, 3))
        tf_tag = "tfTRUE" if bool(rr["timefix"]) else "tfFALSE"
        v_path = R_OUT_TMP / f"vcov_{mid}_{tf_tag}.csv"
        max_v_all = np.nan
        max_v_prof = np.nan
        max_v_rel_prof = np.nan
        max_b_all = np.nan
        if v_path.exists():
            V_r = pd.read_csv(v_path, index_col=0)
            V_r = V_r.loc[xcols, xcols].to_numpy()
            V_p = v_rob.loc[xcols, xcols].to_numpy()
            max_v_all = float(np.max(np.abs(V_r - V_p)))
            Vp_r = (
                pd.read_csv(v_path, index_col=0)
                .loc[["P2", "P3", "P4"], ["P2", "P3", "P4"]]
                .to_numpy()
            )
            max_v_prof = float(np.max(np.abs(Vp_r - Vp_py)))
            max_v_rel_prof = float(
                np.max(np.abs(Vp_r - Vp_py) / np.maximum(np.abs(Vp_py), 1e-12))
            )
            c_r = (
                pd.read_csv(R_OUT_TMP / f"coef_{mid}_{tf_tag}.csv")
                .set_index("term")
                .loc[xcols, "beta"]
                .to_numpy()
            )
            c_p = cph.params_.loc[xcols].to_numpy()
            max_b_all = float(np.max(np.abs(c_r - c_p)))
        max_hr_diff = max(
            abs(rr["P2_hr"] - float(np.exp(bp_py[0]))),
            abs(rr["P3_hr"] - float(np.exp(bp_py[1]))),
            abs(rr["P4_hr"] - float(np.exp(bp_py[2]))),
        )
        max_se_diff = max(
            abs(rr["P2_se"] - float(np.sqrt(Vp_py[0, 0]))),
            abs(rr["P3_se"] - float(np.sqrt(Vp_py[1, 1]))),
            abs(rr["P4_se"] - float(np.sqrt(Vp_py[2, 2]))),
        )
        comp_rows.append(
            {
                "model_id": mid,
                "cohort": rr["cohort"],
                "family": rr["family"],
                "model_spec": rr["model_spec"],
                "timefix": bool(rr["timefix"]),
                "n": int(rr["n"]),
                "events": int(rr["events"]),
                "n_clusters": int(rr["n_clusters"]),
                "P2_hr_R": rr["P2_hr"],
                "P2_hr_Py": float(np.exp(bp_py[0])),
                "P3_hr_R": rr["P3_hr"],
                "P3_hr_Py": float(np.exp(bp_py[1])),
                "P4_hr_R": rr["P4_hr"],
                "P4_hr_Py": float(np.exp(bp_py[2])),
                "P2_p_R": rr["P2_p"],
                "P3_p_R": rr["P3_p"],
                "P4_p_R": rr["P4_p"],
                "wald3_R": rr["wald_3df_chi2"],
                "wald3_Py": w3_py,
                "wald3_p_R": rr["wald_3df_p"],
                "wald3_p_Py": pw3_py,
                "max_abs_dHR_prof": max_hr_diff,
                "max_abs_dBeta_all": max_b_all,
                "max_abs_dSE_prof": max_se_diff,
                "max_abs_dVcov_prof3x3": max_v_prof,
                "max_rel_dVcov_prof3x3": max_v_rel_prof,
                "max_abs_dVcov_all": max_v_all,
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    holm_rows = []
    pairs = [
        ("Primary_RawSkip_M3", "CH_Raw_M3", "EL_Raw_M3"),
        ("Primary_RawSkip_M3Strat", "CH_Raw_M3Strat", "EL_Raw_M3Strat"),
        ("Companion_HCH_Item_M3", "CH_HCH_M3", "EL_Item_M3"),
        ("Companion_UnkCat_M3", "CH_Unk_M3", "EL_Unk_M3"),
    ]
    for pname, ch_id, el_id in pairs:
        for eng, tf_val in [
            ("R_timefix_TRUE", True),
            ("R_timefix_FALSE", False),
            ("Python_lifelines", False),
        ]:
            rc = comp_df[
                (comp_df["model_id"] == ch_id) & (comp_df["timefix"] == tf_val)
            ].iloc[0]
            re = comp_df[
                (comp_df["model_id"] == el_id) & (comp_df["timefix"] == tf_val)
            ].iloc[0]
            if eng == "Python_lifelines":
                c_ch, v_ch, _ = py_fits[ch_id]
                c_el, v_el, _ = py_fits[el_id]
                p2_raw = [rc["wald3_p_Py"], re["wald3_p_Py"]]
                p6_raw = [
                    float(c_ch.summary.loc["P2", "p"]),
                    float(c_ch.summary.loc["P3", "p"]),
                    float(c_ch.summary.loc["P4", "p"]),
                    float(c_el.summary.loc["P2", "p"]),
                    float(c_el.summary.loc["P3", "p"]),
                    float(c_el.summary.loc["P4", "p"]),
                ]
            else:
                p2_raw = [rc["wald3_p_R"], re["wald3_p_R"]]
                p6_raw = [
                    rc["P2_p_R"],
                    rc["P3_p_R"],
                    rc["P4_p_R"],
                    re["P2_p_R"],
                    re["P3_p_R"],
                    re["P4_p_R"],
                ]
            p2_h = holm_adjust(p2_raw)
            p6_h = holm_adjust(p6_raw)
            holm_rows.append(
                {
                    "family": pname,
                    "engine": eng,
                    "CH_wald3_p_raw": p2_raw[0],
                    "CH_wald3_p_holm2": p2_h[0],
                    "EL_wald3_p_raw": p2_raw[1],
                    "EL_wald3_p_holm2": p2_h[1],
                    "CH_P2_holm6": p6_h[0],
                    "CH_P3_holm6": p6_h[1],
                    "CH_P4_holm6": p6_h[2],
                    "EL_P2_holm6": p6_h[3],
                    "EL_P3_holm6": p6_h[4],
                    "EL_P4_holm6": p6_h[5],
                    "both_overall_pass_005": bool(p2_h[0] < 0.05 and p2_h[1] < 0.05),
                    "sig_set_holm6": ",".join(
                        [
                            lbl
                            for lbl, pv in zip(
                                ["CH_P2", "CH_P3", "CH_P4", "EL_P2", "EL_P3", "EL_P4"],
                                p6_h,
                            )
                            if pv < 0.05
                        ]
                    ),
                }
            )
    holm_df = pd.DataFrame(holm_rows)
    comp_df.to_csv(OUT_DIR / "R2B_02a_r_vs_python_hr_vcov.csv", index=False)
    r_ties.to_csv(OUT_DIR / "R2B_02b_timefix_near_ties_audit.csv", index=False)
    holm_df.to_csv(OUT_DIR / "R2B_02c_holm_conclusions_r_vs_python.csv", index=False)
    r_zph.to_csv(OUT_DIR / "R2B_03_r_coxzph_rank_full_diagnostics.csv", index=False)
    r_remed.to_csv(
        OUT_DIR / "R2B_04_ph_remediation_strata_and_tt_controls.csv", index=False
    )


if __name__ == "__main__":
    main()
