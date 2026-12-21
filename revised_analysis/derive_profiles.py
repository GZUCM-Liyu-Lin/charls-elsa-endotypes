from study import P2A_IND

IND_DIR = P2A_IND
OUT_DIR = IND_DIR.parent
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2, pearsonr, rankdata, spearmanr
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from threadpoolctl import threadpool_limits

AXES = ["hgi", "rcii", "epwv", "whtr", "hgs_bmi"]
BURDEN_SIGNS = np.array([1.0, 1.0, 1.0, 1.0, -1.0])
SEED = 42
N_BOOT_CLUSTER = 250
N_BOOT_CORR = 500


def norm_id(series):
    return (
        series.astype(str)
        .str.replace("\\.0$", "", regex=True)
        .str.strip()
        .str.zfill(12)
    )


def fit_hgi_ols(glu, hba1c):
    ok = glu.notna() & hba1c.notna()
    x = glu[ok].to_numpy(dtype=float)
    y = hba1c[ok].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    return {
        "n_fit": int(ok.sum()),
        "intercept": float(intercept),
        "slope_per_mgdl": float(slope),
        "pearson_r": r,
        "r2": float(r**2),
        "glu_mean": float(np.mean(x)),
        "glu_sd": float(np.std(x, ddof=0)),
        "hba1c_mean": float(np.mean(y)),
        "hba1c_sd": float(np.std(y, ddof=0)),
    }


def apply_hgi(glu, hba1c, hgi_eq):
    return (hba1c - (hgi_eq["intercept"] + hgi_eq["slope_per_mgdl"] * glu)).where(
        glu.notna() & hba1c.notna()
    )


def fit_sex_z_params(df, axes=AXES):
    params = {}
    for sv in [0.0, 1.0]:
        sub = df[df["female"] == sv]
        params[sv] = {}
        for ax in axes:
            arr = sub[ax].to_numpy(dtype=float)
            params[sv][ax] = {
                "n": int(len(arr)),
                "mean": float(np.mean(arr)),
                "sd": float(np.std(arr, ddof=0)),
            }
    return params


def apply_sex_z(df, params, axes=AXES, clip=4.0):
    Z = pd.DataFrame(index=df.index)
    clip_stats = {}
    for ax in axes:
        mu = (
            df["female"]
            .map({0.0: params[0.0][ax]["mean"], 1.0: params[1.0][ax]["mean"]})
            .to_numpy(dtype=float)
        )
        sd = (
            df["female"]
            .map({0.0: params[0.0][ax]["sd"], 1.0: params[1.0][ax]["sd"]})
            .to_numpy(dtype=float)
        )
        z_raw = (df[ax].to_numpy(dtype=float) - mu) / sd
        n_lo = int(np.sum(z_raw < -clip)) if clip is not None else 0
        n_hi = int(np.sum(z_raw > clip)) if clip is not None else 0
        z = np.clip(z_raw, -clip, clip) if clip is not None else z_raw
        Z[ax] = z
        clip_stats[ax] = {
            "n_lo": n_lo,
            "n_hi": n_hi,
            "pct_clipped": 100.0 * (n_lo + n_hi) / len(z_raw),
        }
    return (Z, clip_stats)


def compute_burden(centers):
    return (centers * BURDEN_SIGNS[None, :]).mean(axis=1)


def order_profiles_v21(centers, raw_labels):
    k = centers.shape[0]
    burdens = compute_burden(centers)
    counts = np.array([int(np.sum(raw_labels == c)) for c in range(k)])
    p1_key = lambda c: (burdens[c], -counts[c], tuple(centers[c].tolist()))
    p1_raw = min(range(k), key=p1_key)
    rem = [c for c in range(k) if c != p1_raw]
    rem_sorted = sorted(
        rem, key=lambda c: (-counts[c], burdens[c], tuple(centers[c].tolist()))
    )
    ordered_raw = [p1_raw] + rem_sorted
    mapping = {raw_c: new_idx + 1 for new_idx, raw_c in enumerate(ordered_raw)}
    ordered_centers = np.vstack([centers[raw_c] for raw_c in ordered_raw])
    ordered_labels = np.array([mapping[l] for l in raw_labels], dtype=int)
    burdens_ord = compute_burden(ordered_centers)
    return (ordered_centers, ordered_labels, mapping, burdens_ord)


def hungarian_match_centers(ref_centers, new_centers):
    k = ref_centers.shape[0]
    cost = np.linalg.norm(ref_centers[:, None, :] - new_centers[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)
    new_to_ref = {int(col_ind[i]): int(row_ind[i]) for i in range(k)}
    matched_centers = np.zeros_like(new_centers)
    for new_c, ref_c in new_to_ref.items():
        matched_centers[ref_c] = new_centers[new_c]
    return (matched_centers, new_to_ref, cost)


def assign_nearest_arr(Z_arr, centers):
    dists = np.linalg.norm(Z_arr[:, None, :] - centers[None, :, :], axis=2)
    return (np.argmin(dists, axis=1), dists)


def bootstrap_full_reassignment(
    Z_arr, base_centers, base_labels_0based, k, n_boot=N_BOOT_CLUSTER, track_p1=False
):
    rng = np.random.default_rng(SEED)
    n = len(Z_arr)
    aris = []
    jacc = {c: [] for c in range(k)}
    p1_stays_lowest = []
    b_gaps = []
    b_p1_list = []
    b_2nd_list = []
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        km = KMeans(n_clusters=k, n_init=20, max_iter=500, random_state=SEED + 1 + b)
        km.fit(Z_arr[idx])
        m_centers, _, _ = hungarian_match_centers(base_centers, km.cluster_centers_)
        reassigned, _ = assign_nearest_arr(Z_arr, m_centers)
        aris.append(float(adjusted_rand_score(base_labels_0based, reassigned)))
        for c in range(k):
            in_ref = base_labels_0based == c
            in_b = reassigned == c
            u = int(np.sum(in_ref | in_b))
            inter = int(np.sum(in_ref & in_b))
            jacc[c].append(inter / u if u > 0 else 0.0)
        if track_p1:
            bs = compute_burden(m_centers)
            order_b = np.argsort(bs)
            p1_stays_lowest.append(int(order_b[0] == 0))
            b_p1_list.append(float(bs[order_b[0]]))
            b_2nd_list.append(float(bs[order_b[1]]))
            b_gaps.append(float(bs[order_b[1]] - bs[order_b[0]]))
    res = {
        "n_boot": n_boot,
        "ari_median": float(np.median(aris)),
        "ari_q25": float(np.percentile(aris, 25)),
        "ari_q75": float(np.percentile(aris, 75)),
        "ari_min": float(np.min(aris)),
        "jaccard_per_cluster": {
            c: {
                "median": float(np.median(jacc[c])),
                "q25": float(np.percentile(jacc[c], 25)),
                "q75": float(np.percentile(jacc[c], 75)),
                "min": float(np.min(jacc[c])),
            }
            for c in range(k)
        },
        "jaccard_mean_of_medians": float(
            np.mean([np.median(jacc[c]) for c in range(k)])
        ),
        "jaccard_min_of_medians": float(np.min([np.median(jacc[c]) for c in range(k)])),
    }
    if track_p1:
        res["p1_lowest_burden_freq_pct"] = 100.0 * float(np.mean(p1_stays_lowest))
        res["p1_lowest_burden_count"] = int(np.sum(p1_stays_lowest))
        res["b_gap_2nd_minus_1st_median"] = float(np.median(b_gaps))
        res["b_gap_2nd_minus_1st_q25"] = float(np.percentile(b_gaps, 25))
        res["b_gap_2nd_minus_1st_q75"] = float(np.percentile(b_gaps, 75))
        res["b_gap_2nd_minus_1st_min"] = float(np.min(b_gaps))
    return res


def cluster_boot_axis_correlations(df, cohort_name, cluster_col, n_boot=N_BOOT_CORR):
    rows = []
    [(AXES[i], AXES[j]) for i in range(len(AXES)) for j in range(i + 1, len(AXES))]
    for sex_lbl, mask in [
        ("Overall", pd.Series(True, index=df.index)),
        ("Male", df["female"].eq(0.0)),
        ("Female", df["female"].eq(1.0)),
    ]:
        sub = df[mask].copy()
        cl_ids = sub[cluster_col].fillna("MISSING_CLUSTER").astype(str).to_numpy()
        uniq_cl, inv = np.unique(cl_ids, return_inverse=True)
        cl_rows = [np.where(inv == ci)[0] for ci in range(len(uniq_cl))]
        X = sub[AXES].to_numpy(dtype=float)
        sp_pt, pe_pt = ({}, {})
        for i in range(len(AXES)):
            for j in range(i + 1, len(AXES)):
                sp_pt[i, j] = float(spearmanr(X[:, i], X[:, j]).statistic)
                pe_pt[i, j] = float(pearsonr(X[:, i], X[:, j]).statistic)
        rng = np.random.default_rng(
            SEED + (0 if sex_lbl == "Overall" else 1 if sex_lbl == "Male" else 2)
        )
        sp_boot = {
            (i, j): np.empty(n_boot)
            for i in range(len(AXES))
            for j in range(i + 1, len(AXES))
        }
        pe_boot = {
            (i, j): np.empty(n_boot)
            for i in range(len(AXES))
            for j in range(i + 1, len(AXES))
        }
        n_cl = len(uniq_cl)
        for b in range(n_boot):
            chosen = rng.integers(0, n_cl, size=n_cl)
            row_idx = np.concatenate([cl_rows[c] for c in chosen])
            Xb = X[row_idx]
            pe_mat = np.corrcoef(Xb, rowvar=False)
            ranks = rankdata(Xb, axis=0)
            sp_mat = np.corrcoef(ranks, rowvar=False)
            for i in range(len(AXES)):
                for j in range(i + 1, len(AXES)):
                    pe_boot[i, j][b] = pe_mat[i, j]
                    sp_boot[i, j][b] = sp_mat[i, j]
        for i in range(len(AXES)):
            for j in range(i + 1, len(AXES)):
                a1, a2 = (AXES[i], AXES[j])
                rows.append(
                    {
                        "cohort": cohort_name,
                        "stratum": sex_lbl,
                        "n": len(sub),
                        "n_clusters": n_cl,
                        "cluster_unit": cluster_col,
                        "n_boot": n_boot,
                        "axis_1": a1,
                        "axis_2": a2,
                        "spearman_r": sp_pt[i, j],
                        "spearman_ci_lo": float(np.percentile(sp_boot[i, j], 2.5)),
                        "spearman_ci_hi": float(np.percentile(sp_boot[i, j], 97.5)),
                        "pearson_r": pe_pt[i, j],
                        "pearson_ci_lo": float(np.percentile(pe_boot[i, j], 2.5)),
                        "pearson_ci_hi": float(np.percentile(pe_boot[i, j], 97.5)),
                    }
                )
    return pd.DataFrame(rows)


def evaluate_5d_separation_and_pca(Z_arr, labels_1based, centers_ordered, cohort_name):
    k = centers_ordered.shape[0]
    labels_0 = labels_1based - 1
    sil_vals = silhouette_samples(Z_arr, labels_0)
    dists = np.linalg.norm(Z_arr[:, None, :] - centers_ordered[None, :, :], axis=2)
    sorted_d = np.sort(dists, axis=1)
    d1 = sorted_d[:, 0]
    d2 = sorted_d[:, 1]
    margin = d2 - d1
    ratio = d1 / np.maximum(d2, 1e-12)
    sep_rows = []
    for lbl, mask in [("Overall", np.ones(len(Z_arr), dtype=bool))] + [
        (f"P{p}", labels_1based == p) for p in range(1, k + 1)
    ]:
        s_m = sil_vals[mask]
        m_m = margin[mask]
        r_m = ratio[mask]
        d1_m = d1[mask]
        d2_m = d2[mask]
        sep_rows.append(
            {
                "cohort": cohort_name,
                "profile": lbl,
                "n": int(np.sum(mask)),
                "sil_mean": float(np.mean(s_m)),
                "sil_median": float(np.median(s_m)),
                "sil_q25": float(np.percentile(s_m, 25)),
                "sil_q75": float(np.percentile(s_m, 75)),
                "sil_pct_negative": 100.0 * float(np.mean(s_m < 0)),
                "sil_pct_ge_025": 100.0 * float(np.mean(s_m >= 0.25)),
                "d1_median": float(np.median(d1_m)),
                "d2_median": float(np.median(d2_m)),
                "margin_d2_minus_d1_median": float(np.median(m_m)),
                "margin_q25": float(np.percentile(m_m, 25)),
                "margin_q75": float(np.percentile(m_m, 75)),
                "ratio_d1_over_d2_median": float(np.median(r_m)),
                "ratio_q25": float(np.percentile(r_m, 25)),
                "ratio_q75": float(np.percentile(r_m, 75)),
                "pct_near_boundary_ratio_gt085": 100.0 * float(np.mean(r_m > 0.85)),
                "pct_close_margin_lt025": 100.0 * float(np.mean(m_m < 0.25)),
            }
        )
    sep_df = pd.DataFrame(sep_rows)
    cdist_rows = []
    for i in range(k):
        for j in range(i + 1, k):
            cdist_rows.append(
                {
                    "cohort": cohort_name,
                    "pair": f"P{i + 1}_vs_P{j + 1}",
                    "centroid_5d_euclid_dist": float(
                        np.linalg.norm(centers_ordered[i] - centers_ordered[j])
                    ),
                    "centroid_5d_cosine": float(
                        np.dot(centers_ordered[i], centers_ordered[j])
                        / (
                            np.linalg.norm(centers_ordered[i])
                            * np.linalg.norm(centers_ordered[j])
                        )
                    ),
                }
            )
    pca = PCA(n_components=5, random_state=SEED)
    pcs = pca.fit_transform(Z_arr)
    pca_rows = []
    cum = 0.0
    for c_idx in range(5):
        ve = float(pca.explained_variance_ratio_[c_idx])
        cum += ve
        row = {
            "cohort": cohort_name,
            "component": f"PC{c_idx + 1}",
            "explained_var_ratio": ve,
            "explained_var_pct": 100.0 * ve,
            "cumulative_var_pct": 100.0 * cum,
        }
        for a_idx, ax in enumerate(AXES):
            row[f"loading_{ax}"] = float(pca.components_[c_idx, a_idx])
        pca_rows.append(row)
    pca_df = pd.DataFrame(pca_rows)
    chi2_68 = float(chi2.ppf(0.68, df=2))
    pc12 = pcs[:, :2]
    ell_params = {}
    for p in range(1, k + 1):
        pts = pc12[labels_1based == p]
        mu = np.mean(pts, axis=0)
        cov = np.cov(pts, rowvar=False)
        inv_cov = np.linalg.inv(cov)
        ell_params[p] = (mu, cov, inv_cov, pts)
    x_min, x_max = (
        np.percentile(pc12[:, 0], 0.1) - 1.5,
        np.percentile(pc12[:, 0], 99.9) + 1.5,
    )
    y_min, y_max = (
        np.percentile(pc12[:, 1], 0.1) - 1.5,
        np.percentile(pc12[:, 1], 99.9) + 1.5,
    )
    gx = np.linspace(x_min, x_max, 400)
    gy = np.linspace(y_min, y_max, 400)
    XX, YY = np.meshgrid(gx, gy)
    grid = np.column_stack([XX.ravel(), YY.ravel()])
    in_ell_grid = {}
    for p in range(1, k + 1):
        mu, _, inv_cov, _ = ell_params[p]
        diff = grid - mu
        md2 = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
        in_ell_grid[p] = md2 <= chi2_68
    ell_rows = []
    for i in range(1, k + 1):
        for j in range(i + 1, k + 1):
            inter = int(np.sum(in_ell_grid[i] & in_ell_grid[j]))
            union = int(np.sum(in_ell_grid[i] | in_ell_grid[j]))
            jacc_area = inter / union if union > 0 else 0.0
            mu_j, _, inv_j, _ = ell_params[j]
            pts_i = ell_params[i][3]
            md2_i_in_j = np.einsum("ij,jk,ik->i", pts_i - mu_j, inv_j, pts_i - mu_j)
            pct_i_in_j = 100.0 * float(np.mean(md2_i_in_j <= chi2_68))
            mu_i, _, inv_i, _ = ell_params[i]
            pts_j = ell_params[j][3]
            md2_j_in_i = np.einsum("ij,jk,ik->i", pts_j - mu_i, inv_i, pts_j - mu_i)
            pct_j_in_i = 100.0 * float(np.mean(md2_j_in_i <= chi2_68))
            ell_rows.append(
                {
                    "cohort": cohort_name,
                    "pair": f"P{i}_vs_P{j}",
                    "ellipse_68pct_area_jaccard": float(jacc_area),
                    "pct_Pi_inside_Pj_68cov_ellipse": pct_i_in_j,
                    "pct_Pj_inside_Pi_68cov_ellipse": pct_j_in_i,
                    "pc12_centroid_dist": float(np.linalg.norm(mu_i - mu_j)),
                    "centroid_5d_euclid_dist": float(
                        np.linalg.norm(centers_ordered[i - 1] - centers_ordered[j - 1])
                    ),
                }
            )
    ell_df = pd.DataFrame(ell_rows)
    return (sep_df, pd.DataFrame(cdist_rows), pca_df, ell_df, pcs)


def compare_partitions(
    lab_a, lab_b, k=4, label_prefix_a="A", label_prefix_b="B", align_by_hungarian=False
):
    a = np.asarray(lab_a, dtype=int)
    b = np.asarray(lab_b, dtype=int)
    assert len(a) == len(b)
    ari = float(adjusted_rand_score(a, b))
    ct = pd.crosstab(
        pd.Series(a, name=label_prefix_a), pd.Series(b, name=label_prefix_b)
    ).reindex(index=range(1, k + 1), columns=range(1, k + 1), fill_value=0)
    mapping = {i: i for i in range(1, k + 1)}
    if align_by_hungarian:
        row_ind, col_ind = linear_sum_assignment(-ct.to_numpy())
        b_to_a = {int(col_ind[i] + 1): int(row_ind[i] + 1) for i in range(k)}
        b_aligned = np.array([b_to_a[x] for x in b], dtype=int)
        mapping = b_to_a
    else:
        b_aligned = b
    acc = float(np.mean(a == b_aligned))
    reassignment_rate = 1.0 - acc
    jacc = {}
    for c in range(1, k + 1):
        in_a = a == c
        in_b = b_aligned == c
        u = int(np.sum(in_a | in_b))
        jacc[c] = float(np.sum(in_a & in_b) / u) if u > 0 else 0.0
    return (
        {
            "n_common": int(len(a)),
            "ari": ari,
            "exact_agreement_pct": 100.0 * acc,
            "exact_reassignment_rate_pct": 100.0 * reassignment_rate,
            "n_reassigned": int(np.sum(a != b_aligned)),
            "jacc_P1": jacc[1],
            "jacc_P2": jacc[2],
            "jacc_P3": jacc[3],
            "jacc_P4": jacc[4],
            "jacc_mean": float(np.mean(list(jacc.values()))),
            "mapping_B_to_A": str(mapping),
        },
        ct,
    )


def summarize_profiles(
    df, Z_df, lab_col, cohort_label, centers_z=None, extra_cols=None
):
    rows = []
    n_tot = len(df)
    for p in range(1, 5):
        m = df[lab_col].eq(p)
        sub = df[m]
        z_sub = Z_df.loc[sub.index]
        z_vec = (
            centers_z[p - 1]
            if centers_z is not None
            else z_sub[AXES].mean().to_numpy(dtype=float)
        )
        burden = float(np.dot(z_vec, BURDEN_SIGNS) / 5.0)
        row = {
            "cohort_method": cohort_label,
            "profile": f"P{p}",
            "profile_num": p,
            "n": len(sub),
            "pct": 100.0 * len(sub) / n_tot,
            "female_pct": 100.0 * float(sub["female"].mean()),
            "age_mean": float(sub["age_use"].mean()),
            "age_sd": float(sub["age_use"].std(ddof=1)),
            "age_median": float(sub["age_use"].median()),
            "composite_burden_B": burden,
        }
        for idx_a, ax in enumerate(AXES):
            row[f"z_{ax}"] = float(z_vec[idx_a])
            row[f"raw_mean_{ax}"] = float(sub[ax].mean())
            row[f"raw_sd_{ax}"] = float(sub[ax].std(ddof=1))
            row[f"raw_med_{ax}"] = float(sub[ax].median())
            row[f"raw_q25_{ax}"] = float(sub[ax].quantile(0.25))
            row[f"raw_q75_{ax}"] = float(sub[ax].quantile(0.75))
        if extra_cols:
            for c_nm, col in extra_cols:
                row[f"{c_nm}_mean"] = float(sub[col].mean())
                row[f"{c_nm}_sd"] = float(sub[col].std(ddof=1))
                row[f"{c_nm}_med"] = float(sub[col].median())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ch = pd.read_csv(
        IND_DIR / "charls_phase2a_training.csv", index_col="ID", low_memory=False
    )
    ch.index = norm_id(ch.index.to_series())
    ch_all = pd.read_csv(
        IND_DIR / "charls_phase2a_w3_all_ge45.csv", index_col="ID", low_memory=False
    )
    ch_all.index = norm_id(ch_all.index.to_series())
    el = pd.read_csv(
        IND_DIR / "elsa_phase2a_path1_training.csv",
        index_col="idauniq",
        low_memory=False,
    )
    el_all = pd.read_csv(
        IND_DIR / "elsa_phase2a_w4_all_ge45.csv", index_col="idauniq", low_memory=False
    )
    assert len(ch) > 0 and (not ch.index.duplicated().any())
    assert len(el) > 0 and (not el.index.duplicated().any())
    ch["age_use"] = ch["age"]
    el["age_use"] = el["age_core_pref"]
    if True:
        hgi_ch_train = fit_hgi_ols(ch["glu_clean"], ch["hba1c_clean"])
        hgi_ch_allfast = fit_hgi_ols(ch_all["glu_clean"], ch_all["hba1c_clean"])
    hgi_el_train = fit_hgi_ols(el["glu_clean"], el["hba1c_clean"])
    m_el_p1_blood = (
        el_all["ge45_core_rule"].eq(1)
        & el_all["fastelig"].eq(1)
        & el_all["glu_clean"].notna()
        & el_all["hba1c_clean"].notna()
        & el_all["rc_clean"].notna()
        & el_all["crp_clean"].notna()
    )
    hgi_el_allfast = fit_hgi_ols(
        el_all.loc[m_el_p1_blood, "glu_clean"], el_all.loc[m_el_p1_blood, "hba1c_clean"]
    )
    hgi_rows = [
        {
            "version": "CHARLS_Phase2A_Training_LOCKED",
            "role": "Primary Locked CHARLS HGI",
            **hgi_ch_train,
        },
        {
            "version": "CHARLS_All_W3_Fasting_Blood",
            "role": "Sensitivity Comparison (All W3 Fasting)",
            **hgi_ch_allfast,
        },
        {
            "version": "ELSA_Path1_Phase2A_Training_LOCAL",
            "role": "ELSA Method 1 & 3 Local HGI",
            **hgi_el_train,
        },
        {
            "version": "ELSA_Path1_All_W4_Fasting_Blood",
            "role": "Sensitivity Comparison (All Path1 Blood)",
            **hgi_el_allfast,
        },
    ]
    hgi_df = pd.DataFrame(hgi_rows)
    hgi_df.to_csv(
        OUT_DIR / "T2A_02a_hgi_regression_equations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    ch["hgi"] = apply_hgi(ch["glu_clean"], ch["hba1c_clean"], hgi_ch_train)
    ch["hgi_allfast"] = apply_hgi(ch["glu_clean"], ch["hba1c_clean"], hgi_ch_allfast)
    ch["rcii"] = ch["rcii_raw"]
    ch["epwv"] = ch["epwv_raw"]
    ch["whtr"] = ch["whtr_raw"]
    ch["hgs_bmi"] = ch["hgs_bmi_raw"]
    ch["map_clean"] = ch["dbp_clean"] + 0.4 * (ch["sbp_clean"] - ch["dbp_clean"])
    el["hgi"] = apply_hgi(el["glu_clean"], el["hba1c_clean"], hgi_el_train)
    el["hgi_charls_locked"] = apply_hgi(
        el["glu_clean"], el["hba1c_clean"], hgi_ch_train
    )
    el["rcii"] = el["rcii_raw"]
    el["epwv"] = el["epwv_core_age"]
    el["whtr"] = el["whtr_raw"]
    el["hgs_bmi"] = el["hgs_bmi_raw"]
    el["map_clean"] = el["dbp_clean"] + 0.4 * (el["sbp_clean"] - el["dbp_clean"])
    if True:
        ch_z_params = fit_sex_z_params(ch, AXES)
    el_z_params = fit_sex_z_params(el, AXES)
    Z_ch, ch_clip = apply_sex_z(ch, ch_z_params, AXES, clip=4.0)
    Z_ch_noclip, _ = apply_sex_z(ch, ch_z_params, AXES, clip=None)
    Z_el_local, el_clip_local = apply_sex_z(el, el_z_params, AXES, clip=4.0)
    el_for_m2 = el.copy()
    el_for_m2["hgi"] = el["hgi_charls_locked"]
    Z_el_locked, el_clip_locked = apply_sex_z(el_for_m2, ch_z_params, AXES, clip=4.0)
    zparam_rows = []
    for cname, zp, cstats in [
        (f"CHARLS_Phase2A_{len(ch)}_LOCKED", ch_z_params, ch_clip),
        (f"ELSA_Path1_{len(el)}_LOCAL", el_z_params, el_clip_local),
    ]:
        for sv, sn in [(0.0, "Male"), (1.0, "Female")]:
            for ax in AXES:
                zparam_rows.append(
                    {
                        "cohort": cname,
                        "sex": sn,
                        "axis": ax,
                        "n_sex": zp[sv][ax]["n"],
                        "mean": zp[sv][ax]["mean"],
                        "sd_ddof0": zp[sv][ax]["sd"],
                        "total_n_clipped_lo_m4": cstats[ax]["n_lo"],
                        "total_n_clipped_hi_p4": cstats[ax]["n_hi"],
                        "total_pct_clipped": cstats[ax]["pct_clipped"],
                    }
                )
    zparam_df = pd.DataFrame(zparam_rows)
    zparam_df.to_csv(
        OUT_DIR / "T2A_02b_locked_sex_z_parameters.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if True:
        corr_ch = cluster_boot_axis_correlations(
            ch, f"CHARLS_W3_{len(ch)}", "communityID", n_boot=N_BOOT_CORR
        )
    corr_el = cluster_boot_axis_correlations(
        el, f"ELSA_W4_Path1_{len(el)}", "hh4hhid", n_boot=N_BOOT_CORR
    )
    corr_df = pd.concat([corr_ch, corr_el], ignore_index=True)
    corr_df.to_csv(
        OUT_DIR / "T2A_03_axis_correlations_bootCI.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if True:
        Z_arr = Z_ch[AXES].to_numpy(dtype=float)
        k_rows = []
        boot_k4_detail = None
        k4_model = None
        k_models = {}
        with threadpool_limits(limits=1), config_context(working_memory=96):
            for k in range(2, 7):
                km = KMeans(n_clusters=k, n_init=100, max_iter=1000, random_state=SEED)
                raw_lab = km.fit_predict(Z_arr)
                sil = float(silhouette_score(Z_arr, raw_lab))
                ch_sc = float(calinski_harabasz_score(Z_arr, raw_lab))
                db_sc = float(davies_bouldin_score(Z_arr, raw_lab))
                ord_centers, ord_lab_1b, ord_map, burdens_ord = order_profiles_v21(
                    km.cluster_centers_, raw_lab
                )
                ord_lab_0b = ord_lab_1b - 1
                props = pd.Series(ord_lab_1b).value_counts(normalize=True)
                fem_by = ch["female"].groupby(ord_lab_1b).mean()
                b_res = bootstrap_full_reassignment(
                    Z_arr,
                    ord_centers,
                    ord_lab_0b,
                    k,
                    n_boot=N_BOOT_CLUSTER,
                    track_p1=k == 4,
                )
                row = {
                    "k": k,
                    "n_train": len(Z_arr),
                    "n_init": 100,
                    "seed": SEED,
                    "silhouette": sil,
                    "calinski_harabasz": ch_sc,
                    "davies_bouldin": db_sc,
                    "inertia": float(km.inertia_),
                    "min_cluster_pct": float(props.min() * 100),
                    "max_cluster_pct": float(props.max() * 100),
                    "female_pct_min": float(fem_by.min() * 100),
                    "female_pct_max": float(fem_by.max() * 100),
                    "n_boot_full_reassign": N_BOOT_CLUSTER,
                    "boot_ari_median": b_res["ari_median"],
                    "boot_ari_q25": b_res["ari_q25"],
                    "boot_ari_q75": b_res["ari_q75"],
                    "boot_ari_min": b_res["ari_min"],
                    "boot_jaccard_mean_of_medians": b_res["jaccard_mean_of_medians"],
                    "boot_jaccard_min_of_medians": b_res["jaccard_min_of_medians"],
                    "p1_lowest_burden_freq_pct": b_res.get(
                        "p1_lowest_burden_freq_pct", np.nan
                    ),
                    "b_gap_2nd_minus_1st_median": b_res.get(
                        "b_gap_2nd_minus_1st_median", np.nan
                    ),
                    "b_gap_2nd_minus_1st_q25": b_res.get(
                        "b_gap_2nd_minus_1st_q25", np.nan
                    ),
                    "b_gap_2nd_minus_1st_q75": b_res.get(
                        "b_gap_2nd_minus_1st_q75", np.nan
                    ),
                }
                for c in range(k):
                    row[f"jacc_c{c + 1}_med"] = b_res["jaccard_per_cluster"][c][
                        "median"
                    ]
                    row[f"jacc_c{c + 1}_q25"] = b_res["jaccard_per_cluster"][c]["q25"]
                    row[f"jacc_c{c + 1}_q75"] = b_res["jaccard_per_cluster"][c]["q75"]
                k_rows.append(row)
                k_models[k] = (km, ord_centers, ord_lab_1b, burdens_ord, b_res)
                if k == 4:
                    k4_model = (km, ord_centers, ord_lab_1b, burdens_ord)
                    boot_k4_detail = b_res
        pd.DataFrame(k_rows).to_csv(
            OUT_DIR / "T2A_04a_kmeans_k2_to_k6_stability.csv",
            index=False,
            encoding="utf-8-sig",
        )
        km4, centers_p4, lab_ch_p4, burdens_p4 = k4_model
        ch["profile_p4"] = lab_ch_p4
        ch["profile_p3"] = k_models[3][2]
        ch["profile_p5"] = k_models[5][2]
        boot_p4_rows = []
        for p in range(1, 5):
            jc = boot_k4_detail["jaccard_per_cluster"][p - 1]
            boot_p4_rows.append(
                {
                    "profile": f"P{p}",
                    "n_full_sample": int(np.sum(lab_ch_p4 == p)),
                    "pct_full_sample": 100.0 * float(np.mean(lab_ch_p4 == p)),
                    "composite_burden_B": float(burdens_p4[p - 1]),
                    "is_p1_lowest_burden": int(p == 1),
                    "is_largest_cluster": int(
                        np.sum(lab_ch_p4 == p)
                        == max((np.sum(lab_ch_p4 == q) for q in range(1, 5)))
                    ),
                    "boot_jaccard_median": jc["median"],
                    "boot_jaccard_q25": jc["q25"],
                    "boot_jaccard_q75": jc["q75"],
                    "boot_jaccard_min": jc["min"],
                    "overall_boot_ari_median": boot_k4_detail["ari_median"],
                    "overall_boot_ari_q25": boot_k4_detail["ari_q25"],
                    "overall_boot_ari_q75": boot_k4_detail["ari_q75"],
                    "p1_lowest_burden_freq_pct": boot_k4_detail[
                        "p1_lowest_burden_freq_pct"
                    ],
                    "b_gap_2nd_minus_1st_median": boot_k4_detail[
                        "b_gap_2nd_minus_1st_median"
                    ],
                    "b_gap_2nd_minus_1st_q25": boot_k4_detail[
                        "b_gap_2nd_minus_1st_q25"
                    ],
                    "b_gap_2nd_minus_1st_q75": boot_k4_detail[
                        "b_gap_2nd_minus_1st_q75"
                    ],
                    "b_gap_2nd_minus_1st_min": boot_k4_detail[
                        "b_gap_2nd_minus_1st_min"
                    ],
                }
            )
        pd.DataFrame(boot_p4_rows).to_csv(
            OUT_DIR / "T2A_04b_k4_bootstrap_and_p1_stability.csv",
            index=False,
            encoding="utf-8-sig",
        )
        extra_ch = [
            ("fpg_mgdl", "glu_clean"),
            ("hba1c_pct", "hba1c_clean"),
            ("rc_mgdl", "rc_clean"),
            ("crp_mgl", "crp_clean"),
            ("sbp_mmhg", "sbp_clean"),
            ("dbp_mmhg", "dbp_clean"),
            ("map_mmhg", "map_clean"),
            ("waist_cm", "waist_clean"),
            ("bmi_kgm2", "bmi_clean"),
            ("hgs_kg", "hgs_clean"),
        ]
        ch_cent_df = summarize_profiles(
            ch,
            Z_ch,
            "profile_p4",
            f"CHARLS_W3_{len(ch)}_Primary",
            centers_z=centers_p4,
            extra_cols=extra_ch,
        )
        ch_cent_df["is_largest_cluster"] = (
            ch_cent_df["n"] == ch_cent_df["n"].max()
        ).astype(int)
        ch_cent_df.to_csv(
            OUT_DIR / "T2A_05_charls_centroids_and_burden.csv",
            index=False,
            encoding="utf-8-sig",
        )
        sens_rows = []
        Z_nc_arr = Z_ch_noclip[AXES].to_numpy(dtype=float)
        km_nc = KMeans(n_clusters=4, n_init=100, max_iter=1000, random_state=SEED)
        lab_nc_raw = km_nc.fit_predict(Z_nc_arr)
        nc_centers_matched, nc_to_p, _ = hungarian_match_centers(
            centers_p4, km_nc.cluster_centers_
        )
        lab_nc_aligned = np.array([nc_to_p[l] + 1 for l in lab_nc_raw], dtype=int)
        nc_burdens = compute_burden(nc_centers_matched)
        comp_nc, _ = compare_partitions(lab_ch_p4, lab_nc_aligned, k=4)
        sens_rows.append(
            {
                "sensitivity": "1_CHARLS_Unclipped_No4SD",
                "n": len(ch),
                **comp_nc,
                "p1_still_lowest_burden": int(np.argmin(nc_burdens) == 0),
                "p1_burden": float(nc_burdens[0]),
                "second_lowest_burden": float(np.sort(nc_burdens)[1]),
                "max_centroid_shift_l2": float(
                    np.max(np.linalg.norm(centers_p4 - nc_centers_matched, axis=1))
                ),
                "notes": "No +/-4 SD clipping prior to K-means; Hungarian-matched to locked P1-P4",
            }
        )
        ch["profile_p4_unclipped"] = lab_nc_aligned
        ch_af = ch.copy()
        ch_af["hgi"] = ch["hgi_allfast"]
        Z_af, _ = apply_sex_z(ch_af, fit_sex_z_params(ch_af, AXES), AXES, clip=4.0)
        km_af = KMeans(n_clusters=4, n_init=100, max_iter=1000, random_state=SEED)
        lab_af_raw = km_af.fit_predict(Z_af[AXES].to_numpy(dtype=float))
        af_centers_matched, af_to_p, _ = hungarian_match_centers(
            centers_p4, km_af.cluster_centers_
        )
        lab_af_aligned = np.array([af_to_p[l] + 1 for l in lab_af_raw], dtype=int)
        comp_af, _ = compare_partitions(lab_ch_p4, lab_af_aligned, k=4)
        n_af = int(hgi_ch_allfast["n_fit"])
        sens_rows.append(
            {
                "sensitivity": f"2_CHARLS_HGI_FitOnAllFasting{n_af}",
                "n": len(ch),
                **comp_af,
                "p1_still_lowest_burden": int(
                    np.argmin(compute_burden(af_centers_matched)) == 0
                ),
                "p1_burden": float(compute_burden(af_centers_matched)[0]),
                "second_lowest_burden": float(
                    np.sort(compute_burden(af_centers_matched))[1]
                ),
                "max_centroid_shift_l2": float(
                    np.max(np.linalg.norm(centers_p4 - af_centers_matched, axis=1))
                ),
                "notes": f"HGI OLS fit on all W3 fasting draws ({n_af:,}) instead of training set ({len(ch):,})",
            }
        )
        Z_ns = ((ch[AXES] - ch[AXES].mean()) / ch[AXES].std(ddof=0)).clip(-4.0, 4.0)
        km_ns = KMeans(n_clusters=4, n_init=100, max_iter=1000, random_state=SEED)
        lab_ns_raw = km_ns.fit_predict(Z_ns[AXES].to_numpy(dtype=float))
        ns_fem = ch["female"].groupby(lab_ns_raw).mean() * 100
        comp_ns, _ = compare_partitions(
            lab_ch_p4, lab_ns_raw + 1, k=4, align_by_hungarian=True
        )
        sens_rows.append(
            {
                "sensitivity": "3_CHARLS_NonSexStandardized_SexSplitTrap",
                "n": len(ch),
                **comp_ns,
                "p1_still_lowest_burden": np.nan,
                "p1_burden": np.nan,
                "second_lowest_burden": np.nan,
                "max_centroid_shift_l2": np.nan,
                "notes": f"Female % range across 4 clusters WITHOUT sex-Z: {ns_fem.min():.1f}% to {ns_fem.max():.1f}% (confirms sex-split artifact!)",
            }
        )
        pd.DataFrame(sens_rows).to_csv(
            OUT_DIR / "T2A_06b_clustering_sensitivities.csv",
            index=False,
            encoding="utf-8-sig",
        )
        ch_sep, _, ch_pca, ch_ell, ch_pcs = evaluate_5d_separation_and_pca(
            Z_arr, lab_ch_p4, centers_p4, f"CHARLS_W3_{len(ch)}"
        )
        ch["pc1"], ch["pc2"] = (ch_pcs[:, 0], ch_pcs[:, 1])
        for ax in AXES:
            ch[f"z_{ax}"] = Z_ch[ax]
        ch.to_csv(
            IND_DIR / "charls_phase2a_clustered.csv", index=True, encoding="utf-8-sig"
        )
    Z_el_local_arr = Z_el_local[AXES].to_numpy(dtype=float)
    Z_el_locked_arr = Z_el_locked[AXES].to_numpy(dtype=float)
    el_m1_0b, _ = assign_nearest_arr(Z_el_local_arr, centers_p4)
    el["profile_m1_local_proj"] = el_m1_0b + 1
    el_m2_0b, _ = assign_nearest_arr(Z_el_locked_arr, centers_p4)
    el["profile_m2_locked_charls_proj"] = el_m2_0b + 1
    with threadpool_limits(limits=1), config_context(working_memory=96):
        km_el = KMeans(n_clusters=4, n_init=100, max_iter=1000, random_state=SEED)
        el_m3_raw = km_el.fit_predict(Z_el_local_arr)
        el_dn_centers_matched, el_dn_to_p, _ = hungarian_match_centers(
            centers_p4, km_el.cluster_centers_
        )
        el_m3_0b = np.array([el_dn_to_p[l] for l in el_m3_raw], dtype=int)
        el["profile_m3_denovo"] = el_m3_0b + 1
        el_boot = bootstrap_full_reassignment(
            Z_el_local_arr,
            el_dn_centers_matched,
            el_m3_0b,
            4,
            n_boot=N_BOOT_CLUSTER,
            track_p1=True,
        )
    el_dn_burdens = compute_burden(el_dn_centers_matched)
    locked_json = {
        "seed": SEED,
        "k": 4,
        "n_init": 100,
        "bootstrap_n_init": 20,
        "bootstrap_rounds": N_BOOT_CLUSTER,
        "clip_sd": 4.0,
        "axes_order": AXES,
        "burden_formula": "(z_hgi + z_rcii + z_epwv + z_whtr - z_hgs_bmi) / 5",
        "ordering_rule": "P1=lowest unrounded B_k; P2..P4=descending cluster N",
        "charls_train_n": int(len(ch)),
        "elsa_path1_train_n": int(len(el)),
        "charls_hgi_eq": hgi_ch_train,
        "elsa_local_hgi_eq": hgi_el_train,
        "charls_sex_z_params": {"male": ch_z_params[0.0], "female": ch_z_params[1.0]},
        "elsa_local_sex_z_params": {
            "male": el_z_params[0.0],
            "female": el_z_params[1.0],
        },
        "charls_centroids_P1_to_P4": {
            f"P{p}": centers_p4[p - 1].tolist() for p in range(1, 5)
        },
        "charls_burdens_P1_to_P4": {
            f"P{p}": float(burdens_p4[p - 1]) for p in range(1, 5)
        },
        "elsa_denovo_centroids_P1_to_P4": {
            f"P{p}": el_dn_centers_matched[p - 1].tolist() for p in range(1, 5)
        },
        "elsa_denovo_burdens_P1_to_P4": {
            f"P{p}": float(el_dn_burdens[p - 1]) for p in range(1, 5)
        },
        "elsa_denovo_boot_ari": {
            "median": el_boot["ari_median"],
            "q25": el_boot["ari_q25"],
            "q75": el_boot["ari_q75"],
            "min": el_boot["ari_min"],
        },
        "elsa_denovo_boot_p1_lowest_burden_freq_pct": el_boot[
            "p1_lowest_burden_freq_pct"
        ],
        "elsa_denovo_boot_jaccard_median": {
            f"P{p}": el_boot["jaccard_per_cluster"][p - 1]["median"]
            for p in range(1, 5)
        },
    }
    (OUT_DIR / "phase2a_locked_parameters.json").write_text(
        json.dumps(locked_json, indent=2), encoding="utf-8"
    )
    comp_m1_m3, ct_m1_m3 = compare_partitions(
        el["profile_m1_local_proj"],
        el["profile_m3_denovo"],
        k=4,
        label_prefix_a="ELSA_M1_LocalProj",
        label_prefix_b="ELSA_M3_DeNovo",
    )
    comp_m1_m2, ct_m1_m2 = compare_partitions(
        el["profile_m1_local_proj"],
        el["profile_m2_locked_charls_proj"],
        k=4,
        label_prefix_a="ELSA_M1_LocalProj",
        label_prefix_b="ELSA_M2_LockedCHARLS",
    )
    comp_m2_m3, ct_m2_m3 = compare_partitions(
        el["profile_m2_locked_charls_proj"],
        el["profile_m3_denovo"],
        k=4,
        label_prefix_a="ELSA_M2_LockedCHARLS",
        label_prefix_b="ELSA_M3_DeNovo",
    )
    Z_el_mix, _ = apply_sex_z(el, ch_z_params, AXES, clip=4.0)
    el_m2_mix_0b, _ = assign_nearest_arr(
        Z_el_mix[AXES].to_numpy(dtype=float), centers_p4
    )
    comp_m2_hgieq, _ = compare_partitions(
        el["profile_m2_locked_charls_proj"], el_m2_mix_0b + 1, k=4
    )
    el_r4f6 = el_all[el_all["train_phase2a_path1_r4f6only"].eq(1)].copy()
    el_r4f6["age_use"] = el_r4f6["age_core_pref"]
    hgi_el_r4f6 = fit_hgi_ols(el_r4f6["glu_clean"], el_r4f6["hba1c_clean"])
    el_r4f6["hgi"] = apply_hgi(
        el_r4f6["glu_clean"], el_r4f6["hba1c_clean"], hgi_el_r4f6
    )
    el_r4f6["rcii"], el_r4f6["epwv"], el_r4f6["whtr"], el_r4f6["hgs_bmi"] = (
        el_r4f6["rcii_raw"],
        el_r4f6["epwv_core_age"],
        el_r4f6["whtr_raw"],
        el_r4f6["hgs_bmi_raw"],
    )
    Z_el_r4f6, _ = apply_sex_z(el_r4f6, fit_sex_z_params(el_r4f6, AXES), AXES, clip=4.0)
    m1_r4f6_s = pd.Series(
        assign_nearest_arr(Z_el_r4f6[AXES].to_numpy(dtype=float), centers_p4)[0] + 1,
        index=el_r4f6.index,
    )
    comp_r4f6, _ = compare_partitions(
        el["profile_m1_local_proj"], m1_r4f6_s.reindex(el.index), k=4
    )
    el_na = el.copy()
    el_na["epwv"] = el["epwv_nurse_age"]
    Z_el_na, _ = apply_sex_z(el_na, fit_sex_z_params(el_na, AXES), AXES, clip=4.0)
    m1_na = assign_nearest_arr(Z_el_na[AXES].to_numpy(dtype=float), centers_p4)[0] + 1
    comp_core_vs_nurse_age, _ = compare_partitions(
        el["profile_m1_local_proj"], m1_na, k=4
    )
    m1_means = np.vstack(
        [
            Z_el_local.loc[el["profile_m1_local_proj"].eq(p), AXES]
            .mean()
            .to_numpy(dtype=float)
            for p in range(1, 5)
        ]
    )
    m2_means_locked = np.vstack(
        [
            Z_el_locked.loc[el["profile_m2_locked_charls_proj"].eq(p), AXES]
            .mean()
            .to_numpy(dtype=float)
            for p in range(1, 5)
        ]
    )

    def centroid_sim_metrics(c_ref, c_cmp):
        eucs = [float(np.linalg.norm(c_ref[i] - c_cmp[i])) for i in range(4)]
        coss = [
            float(
                np.dot(c_ref[i], c_cmp[i])
                / (np.linalg.norm(c_ref[i]) * np.linalg.norm(c_cmp[i]))
            )
            for i in range(4)
        ]
        prs = [float(pearsonr(c_ref[i], c_cmp[i]).statistic) for i in range(4)]
        return (eucs, coss, prs)

    euc_m1, cos_m1, pr_m1 = centroid_sim_metrics(centers_p4, m1_means)
    euc_m2l, cos_m2l, pr_m2l = centroid_sim_metrics(centers_p4, m2_means_locked)
    euc_m3, cos_m3, pr_m3 = centroid_sim_metrics(centers_p4, el_dn_centers_matched)

    def ari_qual(v):
        if v >= 0.8:
            return "strong"
        elif v >= 0.65:
            return "substantial"
        elif v >= 0.5:
            return "moderate"
        else:
            return "fair_to_low"

    rep_summary = [
        {
            "comparison": "ELSA_M1_LocalProj_vs_M3_DeNovo",
            **comp_m1_m3,
            "concordance_descriptor": ari_qual(comp_m1_m3["ari"]),
            "centroid_cos_mean_vs_CHARLS": float(np.mean(cos_m3)),
            "centroid_pearson_mean_vs_CHARLS": float(np.mean(pr_m3)),
            "notes": "Primary external clustering concordance (R1.m3); exact reassignment rate from aligned 4x4 crosstab",
        },
        {
            "comparison": "ELSA_M1_LocalProj_vs_M2_LockedCHARLS",
            **comp_m1_m2,
            "concordance_descriptor": ari_qual(comp_m1_m2["ari"]),
            "centroid_cos_mean_vs_CHARLS": float(np.mean(cos_m2l)),
            "centroid_pearson_mean_vs_CHARLS": float(np.mean(pr_m2l)),
            "notes": "Sensitivity to cross-cohort standardization reference (locking BOTH CHARLS HGI equation and CHARLS sex-Z mean/SD; not attributed to any single axis)",
        },
        {
            "comparison": "ELSA_M2_LockedCHARLS_vs_M3_DeNovo",
            **comp_m2_m3,
            "concordance_descriptor": ari_qual(comp_m2_m3["ari"]),
            "centroid_cos_mean_vs_CHARLS": float(np.mean(cos_m2l)),
            "centroid_pearson_mean_vs_CHARLS": float(np.mean(pr_m2l)),
            "notes": "Locked CHARLS parameters projection vs ELSA independent de novo K-means",
        },
        {
            "comparison": "ELSA_Sens_M2_LockedHGI_vs_LocalHGI_SameCHARLSZ",
            **comp_m2_hgieq,
            "concordance_descriptor": ari_qual(comp_m2_hgieq["ari"]),
            "centroid_cos_mean_vs_CHARLS": np.nan,
            "centroid_pearson_mean_vs_CHARLS": np.nan,
            "notes": "Isolates impact of CHARLS HGI equation vs ELSA local HGI equation while holding CHARLS sex-Z fixed",
        },
        {
            "comparison": f"ELSA_Sens_{len(el)}_vs_{len(el_r4f6)}_r4f6only",
            **comp_r4f6,
            "concordance_descriptor": ari_qual(comp_r4f6["ari"]),
            "centroid_cos_mean_vs_CHARLS": np.nan,
            "centroid_pearson_mean_vs_CHARLS": np.nan,
            "notes": "Impact of excluding the 3 r4cancrf=3 hedbmca in {2,3} cancer-survivor/current-cancer cases",
        },
        {
            "comparison": "ELSA_Sens_CoreAge_vs_NurseAge_ePWV",
            **comp_core_vs_nurse_age,
            "concordance_descriptor": ari_qual(comp_core_vs_nurse_age["ari"]),
            "centroid_cos_mean_vs_CHARLS": np.nan,
            "centroid_pearson_mean_vs_CHARLS": np.nan,
            "notes": "Impact of using W4 core age (r4agey) vs nurse confage for ePWV",
        },
    ]
    rep_df = pd.DataFrame(rep_summary)
    rep_df.to_csv(
        OUT_DIR / "T2A_08_elsa_3way_replication.csv", index=False, encoding="utf-8-sig"
    )
    psim_rows = []
    for i in range(4):
        p = i + 1
        psim_rows.append(
            {
                "profile": f"P{p}",
                "charls_n": int(np.sum(lab_ch_p4 == p)),
                "charls_pct": 100.0 * float(np.mean(lab_ch_p4 == p)),
                "elsa_m1_n": int(np.sum(el["profile_m1_local_proj"] == p)),
                "elsa_m1_pct": 100.0 * float(np.mean(el["profile_m1_local_proj"] == p)),
                "elsa_m2_n": int(np.sum(el["profile_m2_locked_charls_proj"] == p)),
                "elsa_m2_pct": 100.0
                * float(np.mean(el["profile_m2_locked_charls_proj"] == p)),
                "elsa_m3_n": int(np.sum(el["profile_m3_denovo"] == p)),
                "elsa_m3_pct": 100.0 * float(np.mean(el["profile_m3_denovo"] == p)),
                "m1_vs_m3_jaccard": comp_m1_m3[f"jacc_P{p}"],
                "m1_vs_m2_jaccard": comp_m1_m2[f"jacc_P{p}"],
                "m3_vs_charls_euclid": euc_m3[i],
                "m3_vs_charls_cosine": cos_m3[i],
                "m3_vs_charls_pearson_r": pr_m3[i],
                "m1_vs_charls_euclid": euc_m1[i],
                "m1_vs_charls_cosine": cos_m1[i],
                "m1_vs_charls_pearson_r": pr_m1[i],
                "m2_lockedZ_vs_charls_euclid": euc_m2l[i],
                "m2_lockedZ_vs_charls_cosine": cos_m2l[i],
                "m2_lockedZ_vs_charls_pearson_r": pr_m2l[i],
                "elsa_denovo_boot_jacc_med": el_boot["jaccard_per_cluster"][i][
                    "median"
                ],
                "elsa_denovo_boot_ari_med": el_boot["ari_median"],
                "elsa_denovo_boot_ari_q25": el_boot["ari_q25"],
                "elsa_denovo_boot_ari_q75": el_boot["ari_q75"],
                "elsa_denovo_boot_p1_lowest_freq_pct": el_boot[
                    "p1_lowest_burden_freq_pct"
                ],
                "elsa_denovo_burden_B": float(el_dn_burdens[i]),
            }
        )
    psim_df = pd.DataFrame(psim_rows)
    psim_df.to_csv(
        OUT_DIR / "T2A_08b_elsa_per_profile_similarity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    ct_long = []
    for ct_name, ct_mat, r_pref, c_pref in [
        ("ELSA_M1_LocalProj_x_M3_DeNovo", ct_m1_m3, "M1_P", "M3_P"),
        ("ELSA_M1_LocalProj_x_M2_LockedCHARLS", ct_m1_m2, "M1_P", "M2_P"),
        ("ELSA_M2_LockedCHARLS_x_M3_DeNovo", ct_m2_m3, "M2_P", "M3_P"),
    ]:
        for r in [1, 2, 3, 4]:
            rt = int(ct_mat.loc[r].sum())
            row = {"crosstab": ct_name, "row_group": f"{r_pref}{r}", "row_total": rt}
            for c in [1, 2, 3, 4]:
                row[f"col_{c}"] = int(ct_mat.loc[r, c])
                row[f"col_{c}_pct"] = 100.0 * int(ct_mat.loc[r, c]) / rt if rt else 0.0
            ct_long.append(row)
    pd.DataFrame(ct_long).to_csv(
        OUT_DIR / "T2A_09_alignment_crosstabs.csv", index=False, encoding="utf-8-sig"
    )
    extra_el = [
        ("fpg_mgdl", "glu_clean"),
        ("hba1c_pct", "hba1c_clean"),
        ("rc_mgdl", "rc_clean"),
        ("crp_mgl", "crp_clean"),
        ("sbp_mmhg", "sbp_clean"),
        ("dbp_mmhg", "dbp_clean"),
        ("map_mmhg", "map_clean"),
        ("waist_cm", "waist_clean"),
        ("bmi_kgm2", "bmi_clean"),
        ("hgs_kg", "hgs_clean"),
    ]
    el_for_m2["profile_m2_locked_charls_proj"] = el["profile_m2_locked_charls_proj"]
    el_c1 = summarize_profiles(
        el,
        Z_el_local,
        "profile_m1_local_proj",
        "ELSA_M1_LocalZ_Proj",
        centers_z=m1_means,
        extra_cols=extra_el,
    )
    el_c2 = summarize_profiles(
        el_for_m2,
        Z_el_locked,
        "profile_m2_locked_charls_proj",
        "ELSA_M2_LockedCHARLS_Proj",
        centers_z=m2_means_locked,
        extra_cols=extra_el,
    )
    el_c3 = summarize_profiles(
        el,
        Z_el_local,
        "profile_m3_denovo",
        "ELSA_M3_DeNovo_KMeans",
        centers_z=el_dn_centers_matched,
        extra_cols=extra_el,
    )
    pd.concat([el_c1, el_c2, el_c3], ignore_index=True).to_csv(
        OUT_DIR / "T2A_10_elsa_centroids_3methods.csv",
        index=False,
        encoding="utf-8-sig",
    )
    el_sep_m1, _, el_pca, el_ell_m1, el_pcs = evaluate_5d_separation_and_pca(
        Z_el_local_arr,
        el["profile_m1_local_proj"].to_numpy(),
        centers_p4,
        f"ELSA_M1_LocalProj_{len(el)}",
    )
    el_sep_m3, _, _, el_ell_m3, _ = evaluate_5d_separation_and_pca(
        Z_el_local_arr,
        el["profile_m3_denovo"].to_numpy(),
        el_dn_centers_matched,
        f"ELSA_M3_DeNovo_{len(el)}",
    )
    el["pc1"], el["pc2"] = (el_pcs[:, 0], el_pcs[:, 1])
    pd.concat([ch_sep, el_sep_m1, el_sep_m3], ignore_index=True).to_csv(
        OUT_DIR / "T2A_07a_5d_separation_and_boundary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat([ch_pca, el_pca], ignore_index=True).to_csv(
        OUT_DIR / "T2A_07b_pca_variance_and_loadings.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat([ch_ell, el_ell_m1, el_ell_m3], ignore_index=True).to_csv(
        OUT_DIR / "T2A_07c_pca_68pct_ellipse_overlap.csv",
        index=False,
        encoding="utf-8-sig",
    )
    for ax in AXES:
        el[f"z_local_{ax}"] = Z_el_local[ax]
        el[f"z_locked_{ax}"] = Z_el_locked[ax]
    el.to_csv(
        IND_DIR / "elsa_phase2a_path1_clustered.csv", index=True, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
