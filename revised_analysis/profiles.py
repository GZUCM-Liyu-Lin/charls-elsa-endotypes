from paths import locations
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment

AXES = ["hgi", "rcii", "epwv", "whtr", "hgs_bmi"]
BURDEN_SIGNS = np.array([1.0, 1.0, 1.0, 1.0, -1.0])
SEED = 42
N_BOOT_CLUSTER = 250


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


def order_profiles(centers, raw_labels):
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


def run(root, out):
    counts = []
    checks = []
    correlations = []
    stability = []
    for co, name, kref in [
        ("CHARLS", "charls_phase2a_clustered", "profile_p4"),
        ("ELSA", "elsa_phase2a_path1_clustered", "profile_m1_local_proj"),
    ]:
        d = pd.read_csv(
            root / "phase2a/individual_records" / f"{name}.csv", low_memory=False
        )
        h = fit_hgi_ols(d["glu_clean"], d["hba1c_clean"])
        d["hgi"] = apply_hgi(d.glu_clean, d.hba1c_clean, h)
        for key in AXES[1:]:
            d[key] = d[
                "epwv_core_age" if co == "ELSA" and key == "epwv" else key + "_raw"
            ]
        z, _ = apply_sex_z(d, fit_sex_z_params(d))
        for col in AXES:
            stored = d[("z_local_" if co == "ELSA" else "z_") + col]
            if not np.allclose(stored, z[col], atol=1e-07):
                raise ValueError((co, col, "input standardization mismatch"))
        arr = z[AXES].to_numpy(dtype=float)
        fit = KMeans(n_clusters=4, n_init=100, max_iter=1000, random_state=SEED)
        raw = fit.fit_predict(arr)
        if co == "CHARLS":
            centers, ref, _, _ = order_profiles(fit.cluster_centers_, raw)
            base = centers.copy()
            assigned = ref
        else:
            assigned = assign_nearest_arr(arr, base)[0] + 1
            centers, lookup, _ = hungarian_match_centers(base, fit.cluster_centers_)
            ref = np.array([lookup[x] + 1 for x in raw])
            if not np.array_equal(ref, d.profile_m3_denovo.to_numpy()):
                raise ValueError("ELSA refit mismatch")
            pd.DataFrame(
                [
                    {
                        "n": len(ref),
                        "agreement_n": int((assigned == ref).sum()),
                        "ari": adjusted_rand_score(ref, assigned),
                    }
                ]
            ).to_csv(out / "agreement.csv", index=False)
        if not np.array_equal(assigned, d[kref].to_numpy()):
            raise ValueError("Assignment mismatch in " + co)
        for i in range(4):
            part = d[assigned == i + 1]
            counts.append(
                dict(
                    cohort=co,
                    profile=f"P{i + 1}",
                    n=len(part),
                    mean_sbp=part.sbp_clean.mean(),
                    mean_age=part.age_use.mean(),
                    grip_kg=part.hgs_clean.mean(),
                    **{x: float(part[x].mean()) for x in AXES},
                )
            )
            checks.append(
                dict(
                    cohort=co,
                    profile=f"P{i + 1}",
                    **{k: centers[i, j] for j, k in enumerate(AXES)},
                )
            )
        for i, x in enumerate(AXES):
            for y in AXES[i + 1 :]:
                correlations.append(
                    dict(
                        cohort=co,
                        first=x,
                        second=y,
                        spearman_r=d[x].corr(d[y], method="spearman"),
                    )
                )
        print(co, "all four profile assignments verified", flush=True)
        boot = bootstrap_full_reassignment(
            arr, centers, ref - 1, 4, n_boot=N_BOOT_CLUSTER, track_p1=True
        )
        stability.append(
            {
                "cohort": co,
                **{k: boot[k] for k in ["n_boot", "ari_median", "ari_q25", "ari_q75"]},
            }
        )
    for label, rows in [
        ("profiles", counts),
        ("centers", checks),
        ("axis_correlations", correlations),
        ("bootstrap", stability),
    ]:
        pd.DataFrame(rows).to_csv(out / (label + ".csv"), index=False)


if __name__ == "__main__":
    run(*locations())
