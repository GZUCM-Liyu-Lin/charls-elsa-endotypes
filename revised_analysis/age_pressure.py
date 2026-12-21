from study import folder, P2A_IND, P2A_JSON, PRE2B_IND

OUT_DIR = folder("phase2c/age_bp")
import json
import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2, norm
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
)
from sklearn.model_selection import GroupKFold
from cmm import fit_cox_and_robust_vcov, expand_design, norm_id_charls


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
        "condition_number": cond if np.isfinite(cond) else np.inf,
        "max_vif_profile": max_vif_exp if np.isfinite(max_vif_exp) else np.inf,
        "max_vif_age_bp": max_vif_agebp if np.isfinite(max_vif_agebp) else np.inf,
    }


def fit_cox_with_extra_cols(
    df,
    prof_col,
    base_covs,
    extra_design_df,
    bp_age_cols,
    time_col,
    status_col,
    cluster_col,
    start4_col=None,
    strata_cols=None,
):
    sub, exp_terms, kept_covs = expand_design(
        df,
        prof_col,
        1,
        base_covs,
        time_col,
        status_col,
        cluster_col=cluster_col,
        start4_col=start4_col,
        extra_cols=list(strata_cols) if strata_cols else (),
    )
    sub["ev"] = (sub[status_col] == 1).astype(int)
    exp_names = [t for _, t in exp_terms]
    ext = extra_design_df.loc[sub.index].copy()
    for c in ext.columns:
        sub[c] = ext[c].to_numpy()
    use_x = exp_names + kept_covs + list(ext.columns)
    diag = compute_vif_and_rank(sub[use_x], exp_names, bp_age_cols)
    fit_cols = [*use_x, time_col, "ev", cluster_col]
    fit_kw = {
        "duration_col": time_col,
        "event_col": "ev",
        "robust": True,
        "cluster_col": cluster_col,
    }
    if strata_cols:
        for sc in strata_cols:
            if sc not in fit_cols:
                fit_cols.append(sc)
        fit_kw["strata"] = list(strata_cols)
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
        **diag,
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
    return out


def align_4d(new_c, ref_c):
    cost = np.linalg.norm(new_c[:, None, :] - ref_c[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(cost)
    return ({int(r): int(c) + 1 for r, c in zip(ri, ci)}, cost)


def bootstrap_4axis_stability(Z4, ref_labels, ref_centroids_4d, n_rounds=200, seed=42):
    rng = np.random.default_rng(seed)
    n = Z4.shape[0]
    signs4 = np.array([1.0, 1.0, 1.0, -1.0])
    aris = []
    jaccs = {1: [], 2: [], 3: [], 4: []}
    p1_lowest_hits = 0
    for b in range(n_rounds):
        idx = rng.integers(0, n, size=n)
        km = KMeans(n_clusters=4, random_state=seed + b + 1, n_init=20)
        km.fit(Z4[idx])
        dists = np.linalg.norm(Z4[:, None, :] - km.cluster_centers_[None, :, :], axis=2)
        raw_all = np.argmin(dists, axis=1)
        mapping, _ = align_4d(km.cluster_centers_, ref_centroids_4d)
        al = np.array([mapping[int(k)] for k in raw_all], dtype=int)
        aris.append(adjusted_rand_score(ref_labels, al))
        for p in [1, 2, 3, 4]:
            inter = np.sum((ref_labels == p) & (al == p))
            union = np.sum((ref_labels == p) | (al == p))
            jaccs[p].append(inter / union if union > 0 else np.nan)
        c_al = np.vstack(
            [
                km.cluster_centers_[rk]
                for rk in [k for k, v in sorted(mapping.items(), key=lambda kv: kv[1])]
            ]
        )
        burdens = [float(np.mean(c_al[p - 1] * signs4)) for p in [1, 2, 3, 4]]
        if int(np.argmin(burdens)) == 0:
            p1_lowest_hits += 1
    return {
        "boot_rounds": n_rounds,
        "boot_ari_median": float(np.median(aris)),
        "boot_ari_iqr": f"{np.quantile(aris, 0.25):.4f}-{np.quantile(aris, 0.75):.4f}",
        "boot_ari_min": float(np.min(aris)),
        "boot_p1_lowest_burden_pct": 100.0 * p1_lowest_hits / n_rounds,
        "boot_jacc_P1_med": float(np.median(jaccs[1])),
        "boot_jacc_P2_med": float(np.median(jaccs[2])),
        "boot_jacc_P3_med": float(np.median(jaccs[3])),
        "boot_jacc_P4_med": float(np.median(jaccs[4])),
    }


def main():
    locked = json.loads(P2A_JSON.read_text(encoding="utf-8"))
    ch_cl = pd.read_csv(P2A_IND / "charls_phase2a_clustered.csv", low_memory=False)
    ch_cl["ID"] = norm_id_charls(ch_cl["ID"])
    ch_m = pd.read_csv(PRE2B_IND / "charls_p2b_modeling_9925.csv", low_memory=False)
    ch_m = ch_m.copy()
    ch_m["ID"] = norm_id_charls(ch_m["ID"])
    ch_m["map_clean"] = ch_m["dbp_clean"] + 0.4 * (
        ch_m["sbp_clean"] - ch_m["dbp_clean"]
    )
    el_cl = pd.read_csv(P2A_IND / "elsa_phase2a_path1_clustered.csv", low_memory=False)
    el_cl["idauniq"] = pd.to_numeric(el_cl["idauniq"], errors="coerce").astype("Int64")
    el_m = pd.read_csv(PRE2B_IND / "elsa_p2b_modeling_path1_3281.csv", low_memory=False)
    el_m = el_m.copy()
    el_m["idauniq"] = pd.to_numeric(el_m["idauniq"], errors="coerce").astype("Int64")
    el_m["map_clean"] = el_m["dbp_clean"] + 0.4 * (
        el_m["sbp_clean"] - el_m["dbp_clean"]
    )
    dist_rows = []
    cv_rows = []
    for coh, df_t, pcol, age_c, cl_c in [
        ("CHARLS", ch_cl, "profile_p4", "age", "communityID"),
        ("ELSA", el_cl, "profile_m1_local_proj", "age_core_pref", "hh4hhid"),
    ]:
        for p in [1, 2, 3, 4]:
            g = df_t[df_t[pcol] == p]
            for vcol, vlbl in [
                (age_c, "Age (years)"),
                ("sbp_clean", "SBP (mmHg)"),
                ("dbp_clean", "DBP (mmHg)"),
                ("map_clean", "MAP (mmHg)"),
                ("epwv", "ePWV (m/s)"),
            ]:
                x = g[vcol].dropna()
                dist_rows.append(
                    {
                        "cohort": coh,
                        "profile": f"P{p}",
                        "n": len(g),
                        "variable": vlbl,
                        "mean": float(x.mean()),
                        "sd": float(x.std()),
                        "p05": float(np.quantile(x, 0.05)),
                        "q25": float(np.quantile(x, 0.25)),
                        "median": float(x.median()),
                        "q75": float(np.quantile(x, 0.75)),
                        "p95": float(np.quantile(x, 0.95)),
                    }
                )
        y_p3 = (df_t[pcol] == 3).astype(int).to_numpy()
        groups = df_t[cl_c].fillna(-1).astype(str).to_numpy()
        a = df_t[age_c].to_numpy()
        a_z = (a - a.mean()) / a.std()
        mp = df_t["map_clean"].to_numpy()
        mp_z = (mp - mp.mean()) / mp.std()
        sbp = df_t["sbp_clean"].to_numpy()
        sbp_z = (sbp - sbp.mean()) / sbp.std()
        dbp = df_t["dbp_clean"].to_numpy()
        dbp_z = (dbp - dbp.mean()) / dbp.std()
        ep = df_t["epwv"].to_numpy()
        ep_z = (ep - ep.mean()) / ep.std()
        feat_sets = [
            ("1_Age_Linear_Quad", np.column_stack([a_z, a_z**2])),
            ("2_MAP_Linear_Quad", np.column_stack([mp_z, mp_z**2])),
            (
                "3_Age_MAP_Poly2_Inter",
                np.column_stack([a_z, mp_z, a_z**2, mp_z**2, a_z * mp_z]),
            ),
            (
                "4_Age_SBP_DBP_Poly2_Inter",
                np.column_stack(
                    [
                        a_z,
                        sbp_z,
                        dbp_z,
                        a_z**2,
                        sbp_z**2,
                        dbp_z**2,
                        a_z * sbp_z,
                        a_z * dbp_z,
                    ]
                ),
            ),
            ("5_ePWV_Alone", np.column_stack([ep_z, ep_z**2])),
        ]
        gkf = GroupKFold(n_splits=5)
        for fname, Xf in feat_sets:
            oof_prob = np.zeros(len(df_t))
            for tr_i, te_i in gkf.split(Xf, y_p3, groups):
                lr = LogisticRegression(C=10.0, max_iter=1000)
                lr.fit(Xf[tr_i], y_p3[tr_i])
                oof_prob[te_i] = lr.predict_proba(Xf[te_i])[:, 1]
            auc = float(roc_auc_score(y_p3, oof_prob))
            pred_05 = (oof_prob >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_p3, pred_05).ravel()
            thr_prev = float(np.quantile(oof_prob, 1.0 - y_p3.mean()))
            pred_prev = (oof_prob >= thr_prev).astype(int)
            tn2, fp2, fn2, tp2 = confusion_matrix(y_p3, pred_prev).ravel()
            cv_rows.append(
                {
                    "cohort": coh,
                    "predictor_set": fname,
                    "n": len(df_t),
                    "true_P3_n": int(y_p3.sum()),
                    "true_P3_pct": 100.0 * y_p3.mean(),
                    "cv5_roc_auc": auc,
                    "pred05_share_pct": 100.0 * pred_05.mean(),
                    "pred05_bal_acc": float(balanced_accuracy_score(y_p3, pred_05)),
                    "pred05_TP_FP_FN_TN": f"{tp}/{fp}/{fn}/{tn}",
                    "pred05_sens": tp / max(tp + fn, 1),
                    "pred05_spec": tn / max(tn + fp, 1),
                    "pred05_ppv": tp / max(tp + fp, 1),
                    "prevMatch_bal_acc": float(
                        balanced_accuracy_score(y_p3, pred_prev)
                    ),
                    "prevMatch_sens_eq_ppv": tp2 / max(tp2 + fn2, 1),
                }
            )
    pd.DataFrame(dist_rows).to_csv(
        OUT_DIR / "T2C_R13_01a_age_bp_distributions_by_profile.csv", index=False
    )
    pd.DataFrame(cv_rows).to_csv(
        OUT_DIR / "T2C_R13_01b_p3_cv_discrimination_age_map.csv", index=False
    )
    z4_ch_cols = ["z_hgi", "z_rcii", "z_whtr", "z_hgs_bmi"]
    z4_el_loc_cols = ["z_local_hgi", "z_local_rcii", "z_local_whtr", "z_local_hgs_bmi"]
    z4_el_lck_cols = [
        "z_locked_hgi",
        "z_locked_rcii",
        "z_locked_whtr",
        "z_locked_hgs_bmi",
    ]
    ref_ch_c4 = np.array(
        [
            [locked["charls_centroids_P1_to_P4"][f"P{p}"][j] for j in [0, 1, 3, 4]]
            for p in [1, 2, 3, 4]
        ]
    )
    Z4_ch = ch_cl[z4_ch_cols].to_numpy()
    km_ch4 = KMeans(n_clusters=4, random_state=42, n_init=100).fit(Z4_ch)
    map_ch4, cost_ch4 = align_4d(km_ch4.cluster_centers_, ref_ch_c4)
    ch_cl["prof_no_epwv"] = [map_ch4[int(k)] for k in km_ch4.labels_]
    cent_ch4_al = np.vstack(
        [
            km_ch4.cluster_centers_[rk]
            for rk in [k for k, v in sorted(map_ch4.items(), key=lambda kv: kv[1])]
        ]
    )
    signs4 = np.array([1.0, 1.0, 1.0, -1.0])
    [float(np.mean(cent_ch4_al[p - 1] * signs4)) for p in [1, 2, 3, 4]]
    ch_boot4 = bootstrap_4axis_stability(
        Z4_ch, ch_cl["prof_no_epwv"].to_numpy(), cent_ch4_al, n_rounds=200, seed=42
    )
    Z4_el_loc = el_cl[z4_el_loc_cols].to_numpy()
    Z4_el_lck = el_cl[z4_el_lck_cols].to_numpy()
    el_cl["prof_no_epwv_m1_local"] = (
        np.argmin(
            np.linalg.norm(Z4_el_loc[:, None, :] - cent_ch4_al[None, :, :], axis=2),
            axis=1,
        )
        + 1
    )
    el_cl["prof_no_epwv_m2_locked"] = (
        np.argmin(
            np.linalg.norm(Z4_el_lck[:, None, :] - cent_ch4_al[None, :, :], axis=2),
            axis=1,
        )
        + 1
    )
    km_el4 = KMeans(n_clusters=4, random_state=42, n_init=100).fit(Z4_el_loc)
    map_el4, _ = align_4d(km_el4.cluster_centers_, cent_ch4_al)
    el_cl["prof_no_epwv_m3_denovo"] = [map_el4[int(k)] for k in km_el4.labels_]
    cent_el4_al = np.vstack(
        [
            km_el4.cluster_centers_[rk]
            for rk in [k for k, v in sorted(map_el4.items(), key=lambda kv: kv[1])]
        ]
    )
    el_boot4 = bootstrap_4axis_stability(
        Z4_el_loc,
        el_cl["prof_no_epwv_m3_denovo"].to_numpy(),
        cent_el4_al,
        n_rounds=200,
        seed=42,
    )
    mig_rows = []
    stab_rows = []
    for coh, df_t, orig_c, new_c, boot_d, mode_lbl, z4_cols, age_c in [
        (
            "CHARLS",
            ch_cl,
            "profile_p4",
            "prof_no_epwv",
            ch_boot4,
            "CHARLS_4Axis_No_ePWV",
            z4_ch_cols,
            "age",
        ),
        (
            "ELSA",
            el_cl,
            "profile_m1_local_proj",
            "prof_no_epwv_m1_local",
            {},
            "ELSA_M1_LocalProj_No_ePWV",
            z4_el_loc_cols,
            "age_core_pref",
        ),
        (
            "ELSA",
            el_cl,
            "profile_m2_locked_charls_proj",
            "prof_no_epwv_m2_locked",
            {},
            "ELSA_M2_LockedProj_No_ePWV",
            z4_el_lck_cols,
            "age_core_pref",
        ),
        (
            "ELSA",
            el_cl,
            "profile_m3_denovo",
            "prof_no_epwv_m3_denovo",
            el_boot4,
            "ELSA_M3_DeNovo_No_ePWV",
            z4_el_loc_cols,
            "age_core_pref",
        ),
    ]:
        o_l = df_t[orig_c].astype(int).to_numpy()
        n_l = df_t[new_c].astype(int).to_numpy()
        ari_5v4 = float(adjusted_rand_score(o_l, n_l))
        mig_pct = float(100.0 * np.mean(o_l != n_l))
        j_5v4 = {
            p: float(
                np.sum((o_l == p) & (n_l == p))
                / max(np.sum((o_l == p) | (n_l == p)), 1)
            )
            for p in [1, 2, 3, 4]
        }
        p3_m = o_l == 3
        p3_dest = [100.0 * np.mean(n_l[p3_m] == q) for q in [1, 2, 3, 4]]
        p3_max_dest_pct = max(p3_dest)
        stab_rows.append(
            {
                "cohort": coh,
                "mode": mode_lbl,
                "train_n": len(df_t),
                "ari_vs_5axis": ari_5v4,
                "overall_migration_pct": mig_pct,
                "jacc_5v4_P1": j_5v4[1],
                "jacc_5v4_P2": j_5v4[2],
                "jacc_5v4_P3": j_5v4[3],
                "jacc_5v4_P4": j_5v4[4],
                "orig_P3_dest_pct_to_C1_C2_C3_C4": "/".join(map(str, p3_dest)),
                "orig_P3_fragmented_flag": bool(p3_max_dest_pct < 60.0),
                "new_shares_C1_C4": "/".join(
                    (f"{100.0 * np.mean(n_l == p):.1f}" for p in [1, 2, 3, 4])
                ),
                **boot_d,
            }
        )
        for op in [1, 2, 3, 4]:
            tot = int(np.sum(o_l == op))
            rd = {
                "cohort": coh,
                "mode": mode_lbl,
                "orig_5axis_profile": f"P{op}",
                "orig_n": tot,
            }
            for np_ in [1, 2, 3, 4]:
                cnt = int(np.sum((o_l == op) & (n_l == np_)))
                rd[f"to_noEPWV_C{np_}_n"] = cnt
                rd[f"to_noEPWV_C{np_}_pct"] = 100.0 * cnt / max(tot, 1)
            mig_rows.append(rd)
    cent4_rows = []
    for coh, df_t, new_c, z4_cols, age_c in [
        ("CHARLS", ch_cl, "prof_no_epwv", z4_ch_cols, "age"),
        ("ELSA_M1", el_cl, "prof_no_epwv_m1_local", z4_el_loc_cols, "age_core_pref"),
        ("ELSA_M3", el_cl, "prof_no_epwv_m3_denovo", z4_el_loc_cols, "age_core_pref"),
    ]:
        for p in [1, 2, 3, 4]:
            g = df_t[df_t[new_c] == p]
            zmeans = [float(g[zc].mean()) for zc in z4_cols]
            b4 = float(np.mean(np.array(zmeans) * signs4))
            cent4_rows.append(
                {
                    "cohort": coh,
                    "no_epwv_cluster": f"C{p}_aligned_to_P{p}",
                    "n": len(g),
                    "pct": 100.0 * len(g) / len(df_t),
                    "z_hgi": zmeans[0],
                    "z_rcii": zmeans[1],
                    "z_whtr": zmeans[2],
                    "z_hgs_bmi": zmeans[3],
                    "burden_4axis": b4,
                    "mean_age": float(g[age_c].mean()),
                    "mean_map": float(g["map_clean"].mean()),
                    "mean_epwv": float(g["epwv"].mean()),
                }
            )
    pd.DataFrame(stab_rows).to_csv(
        OUT_DIR / "T2C_R13_02a_no_epwv_stability_and_p3_fragmentation.csv", index=False
    )
    pd.DataFrame(mig_rows).to_csv(
        OUT_DIR / "T2C_R13_02b_no_epwv_migration_4x4.csv", index=False
    )
    pd.DataFrame(cent4_rows).to_csv(
        OUT_DIR / "T2C_R13_02c_no_epwv_centroids_and_age_map.csv", index=False
    )
    ch_m3_df = ch_m[
        ch_m["CritA_LiveOnly_cmm_status_mid"].notna()
        & ch_m["m3_cov_rawSkip_2med_ok"].eq(1)
    ].copy()
    ch_m3_df["prof_no_epwv"] = ch_m3_df["ID"].map(ch_cl.set_index("ID")["prof_no_epwv"])
    el_m3_df = el_m[
        el_m["CritA_Retain_Prior_cmm_status_mid"].notna()
        & el_m["m3_cov_rawgate_2med_ok"].eq(1)
    ].copy()
    el_m3_df = el_m3_df.merge(
        el_cl[
            [
                "idauniq",
                "prof_no_epwv_m1_local",
                "prof_no_epwv_m2_locked",
                "prof_no_epwv_m3_denovo",
            ]
        ],
        on="idauniq",
        how="left",
    )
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
    ch_m3_covs = [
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
    el_m3_covs = [
        *el_m2,
        "sbp_clean",
        "dyslip_new_harm",
        "med_htn_rawgate_strict",
        "med_lipid_rawgate_strict",
    ]
    noepwv_hr_rows = []
    for coh, df_u, pcol, m_list, tc, sc, clc, s4c in [
        (
            "CHARLS",
            ch_m3_df,
            "prof_no_epwv",
            [
                ("Crude", [], None),
                ("Model1", ch_m1, None),
                ("Model2", ch_m2, None),
                ("Model3_Primary", ch_m3_covs, "start4_CritA"),
            ],
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
        ),
        (
            "ELSA_M1_Local",
            el_m3_df,
            "prof_no_epwv_m1_local",
            [
                ("Crude", [], None),
                ("Model1", el_m1, None),
                ("Model2", el_m2, None),
                ("Model3_Primary", el_m3_covs, "start4_CritA_Retain_Prior"),
            ],
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
        ),
        (
            "ELSA_M2_Locked",
            el_m3_df,
            "prof_no_epwv_m2_locked",
            [("Model3_Primary", el_m3_covs, "start4_CritA_Retain_Prior")],
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
        ),
        (
            "ELSA_M3_DeNovo",
            el_m3_df,
            "prof_no_epwv_m3_denovo",
            [("Model3_Primary", el_m3_covs, "start4_CritA_Retain_Prior")],
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
        ),
    ]:
        for mlbl, covs, s4u in m_list:
            empty_ext = pd.DataFrame(index=df_u.index)
            rr = fit_cox_with_extra_cols(
                df_u, pcol, covs, empty_ext, [], tc, sc, clc, start4_col=s4u
            )
            noepwv_hr_rows.append(
                {"cohort": coh, "exposure": pcol, "model_spec": mlbl, **rr}
            )
    pd.DataFrame(noepwv_hr_rows).to_csv(
        OUT_DIR / "T2C_R13_02d_no_epwv_cmm_hr.csv", index=False
    )
    run_flex_age_bp(ch_m3_df, el_m3_df)


def run_flex_age_bp(ch_m3_df, el_m3_df):
    flex_rows = []
    for coh, df_u, pcol, age_c, non_agebp_covs, tc, sc, clc, s4c, extra_strat in [
        (
            "CHARLS",
            ch_m3_df,
            "profile_p4",
            "age",
            [
                "female",
                "edu_cat",
                "rural_status",
                "marry_status",
                "smoke_cur",
                "drink_cur",
                "dyslip_harm_v2b",
                "egfr_clean",
                "med_htn_raw_strict",
                "med_lipid_raw_strict",
            ],
            "CritA_LiveOnly_cmm_time_mid",
            "CritA_LiveOnly_cmm_status_mid",
            "communityID",
            "start4_CritA",
            ["start4_CritA", "edu_cat"],
        ),
        (
            "ELSA",
            el_m3_df,
            "profile_m1_local_proj",
            "age_core_pref",
            [
                "female",
                "edu_cat",
                "marry_status",
                "smoke_cur",
                "drink_cur",
                "dyslip_new_harm",
                "med_htn_rawgate_strict",
                "med_lipid_rawgate_strict",
            ],
            "CritA_Retain_Prior_cmm_time_mid",
            "CritA_Retain_Prior_cmm_status_mid",
            "hh4hhid",
            "start4_CritA_Retain_Prior",
            ["start4_CritA_Retain_Prior", "drink_cur"],
        ),
    ]:
        d_sub = df_u.copy()
        d_sub["_age"] = d_sub[age_c].to_numpy()
        d_sub["_sbp"] = d_sub["sbp_clean"].to_numpy()
        d_sub["_dbp"] = d_sub["dbp_clean"].to_numpy()
        d_sub["_map"] = d_sub["map_clean"].to_numpy()
        d_sub["_age_z"] = (d_sub["_age"] - d_sub["_age"].mean()) / d_sub["_age"].std()
        d_sub["_map_z"] = (d_sub["_map"] - d_sub["_map"].mean()) / d_sub["_map"].std()

        def make_rcs(df_in, col, df_k, pref):
            M = dmatrix(
                f"cr({col}, df={df_k}, constraints='center') - 1",
                df_in,
                return_type="dataframe",
            )
            M.columns = [f"{pref}_rcs{i + 1}" for i in range(M.shape[1])]
            for c in M.columns:
                M[c] = (M[c] - M[c].mean()) / M[c].std()
            return M

        age_s4 = make_rcs(d_sub, "_age", 4, "age")
        map_s4 = make_rcs(d_sub, "_map", 4, "map")
        sbp_s4 = make_rcs(d_sub, "_sbp", 4, "sbp")
        dbp_s4 = make_rcs(d_sub, "_dbp", 4, "dbp")
        age_s3 = make_rcs(d_sub, "_age", 3, "age3")
        map_s3 = make_rcs(d_sub, "_map", 3, "map3")
        inter_lin = pd.DataFrame(
            {"age_x_map": d_sub["_age_z"] * d_sub["_map_z"]}, index=d_sub.index
        )
        inter_tens = pd.DataFrame(
            {
                f"a{i}_m{j}": age_s3.iloc[:, i] * map_s3.iloc[:, j]
                for i in range(age_s3.shape[1])
                for j in range(map_s3.shape[1])
            },
            index=d_sub.index,
        )
        for c in inter_tens.columns:
            inter_tens[c] = (inter_tens[c] - inter_tens[c].mean()) / inter_tens[c].std()
        neg_df = pd.concat(
            [
                d_sub[["_age", "_sbp", "_dbp", "_map"]],
                pd.get_dummies(
                    d_sub[pcol].astype(int), prefix="P", drop_first=True, dtype=float
                ),
            ],
            axis=1,
        )
        neg_diag = compute_vif_and_rank(
            neg_df, ["P_2", "P_3", "P_4"], ["_age", "_sbp", "_dbp", "_map"]
        )
        flex_rows.append(
            {
                "cohort": coh,
                "spec_id": "DIAG_ONLY_Redundant_MAP_plus_SBP_DBP",
                "description": "Diagnostic ONLY (NOT fitted): demonstrates deterministic rank deficiency when MAP, SBP, DBP are combined",
                "n": len(d_sub),
                "events": int((d_sub[sc] == 1).sum()),
                "py": float(d_sub[tc].sum()),
                "wald3_chi2": np.nan,
                "wald3_p": np.nan,
                **neg_diag,
                "P2_se_ratio_vs_F0": np.nan,
                "P3_se_ratio_vs_F0": np.nan,
                "P4_se_ratio_vs_F0": np.nan,
                "P2_hr": np.nan,
                "P2_lo": np.nan,
                "P2_hi": np.nan,
                "P2_p": np.nan,
                "P3_hr": np.nan,
                "P3_lo": np.nan,
                "P3_hi": np.nan,
                "P3_p": np.nan,
                "P4_hr": np.nan,
                "P4_lo": np.nan,
                "P4_hi": np.nan,
                "P4_p": np.nan,
            }
        )
        specs = [
            (
                "F0_Primary_Linear_Age_SBP",
                "Locked 2B Primary M3: linear Age + linear SBP",
                d_sub,
                d_sub[["_age", "_sbp"]],
                s4c,
                None,
            ),
            (
                "F1_Linear_Age_MAP",
                "Replace SBP with linear MAP (no SBP/DBP)",
                d_sub,
                d_sub[["_age", "_map"]],
                s4c,
                None,
            ),
            (
                "F2_RCS4_Age_plus_RCS4_MAP",
                "Natural cubic splines (df=4) for Age + MAP",
                d_sub,
                pd.concat([age_s4, map_s4], axis=1),
                s4c,
                None,
            ),
            (
                "F3a_RCS4_Age_MAP_plus_LinearInter",
                "RCS(Age,4) + RCS(MAP,4) + Age_z*MAP_z interaction",
                d_sub,
                pd.concat([age_s4, map_s4, inter_lin], axis=1),
                s4c,
                None,
            ),
            (
                "F3b_RCS3_Age_MAP_TensorInter",
                "RCS(Age,3) + RCS(MAP,3) + full 3x3 spline tensor interaction",
                d_sub,
                pd.concat([age_s3, map_s3, inter_tens], axis=1),
                s4c,
                None,
            ),
            (
                "F4_Linear_Age_SBP_DBP",
                "Linear Age + SBP + DBP (no MAP)",
                d_sub,
                d_sub[["_age", "_sbp", "_dbp"]],
                s4c,
                None,
            ),
            (
                "F5_RCS4_Age_SBP_DBP",
                "Natural cubic splines (df=4) for Age + SBP + DBP (no MAP)",
                d_sub,
                pd.concat([age_s4, sbp_s4, dbp_s4], axis=1),
                s4c,
                None,
            ),
            (
                "F6_RCS4_Age_MAP_Inter_StrataStart4",
                "RCS(Age,4) + RCS(MAP,4) + Age*MAP + strata(start4)",
                d_sub,
                pd.concat([age_s4, map_s4, inter_lin], axis=1),
                None,
                [s4c],
            ),
            (
                "F7_AgeOverlap_55_to_75_RCS4_Age_MAP",
                "Common Age Overlap Window (55-75y) + RCS(Age,4) + RCS(MAP,4)",
                d_sub[(d_sub["_age"] >= 55) & (d_sub["_age"] <= 75)],
                pd.concat([age_s4, map_s4, inter_lin], axis=1),
                s4c,
                None,
            ),
        ]
        f0_ses = None
        for sid, sdesc, df_fit, ext_df, s4u, strat_u in specs:
            rr = fit_cox_with_extra_cols(
                df_fit,
                pcol,
                non_agebp_covs,
                ext_df,
                list(ext_df.columns),
                tc,
                sc,
                clc,
                start4_col=s4u,
                strata_cols=strat_u,
            )
            if sid == "F0_Primary_Linear_Age_SBP":
                f0_ses = (rr["P2_se"], rr["P3_se"], rr["P4_se"])
            rr["P2_se_ratio_vs_F0"] = rr["P2_se"] / f0_ses[0]
            rr["P3_se_ratio_vs_F0"] = rr["P3_se"] / f0_ses[1]
            rr["P4_se_ratio_vs_F0"] = rr["P4_se"] / f0_ses[2]
            flex_rows.append(
                {"cohort": coh, "spec_id": sid, "description": sdesc, **rr}
            )
    flex_df = pd.DataFrame(flex_rows)
    flex_df.to_csv(
        OUT_DIR / "T2C_R13_03_flexible_age_bp_m3_and_collinearity.csv", index=False
    )


if __name__ == "__main__":
    main()
