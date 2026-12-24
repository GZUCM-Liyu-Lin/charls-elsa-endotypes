from pathlib import Path
import os
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import norm
from blood_weights import fit_weighted_cox
from model_core import bh_adjust
from cohort_rules import (
    COHORTS,
    START,
    STATES,
    MODEL_FILE,
    PROFILE_FILE,
    PRIMARY_PROFILE,
    PREFIX,
    CLUSTER,
    read_indexed,
)
from paired import fit_added_info_test
from study import REV, PRE2B_IND, P2A_IND, RSCRIPT

RESULTS = Path(os.environ["COHORT_STATS"])
BOOTSTRAPS = 2000
SEED = 20261221
PRIMARY_COVARIATES = {
    "CHARLS": [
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
    ],
    "ELSA": [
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
    ],
}


def stats(key):
    return pd.read_csv(RESULTS / (key + ".csv"))


def write_stats(df, key):
    df.to_csv(RESULTS / (key + ".csv"), index=False)


def analysis_frame(cohort):
    m = read_indexed(PRE2B_IND / MODEL_FILE[cohort], cohort)
    b = read_indexed(P2A_IND / PROFILE_FILE[cohort], cohort)
    r = read_indexed(PRE2B_IND / "risk_sets" / f"{cohort}_cmm.csv", cohort)
    w = "bloodweight" if cohort == "CHARLS" else "w4bldwt"
    time = PREFIX[cohort] + "cmm_time_mid"
    status = PREFIX[cohort] + "cmm_status_mid"
    profile = PRIMARY_PROFILE[cohort]
    z = m.loc[r.index].join(b[[w]], validate="one_to_one")
    assert z[status].eq(r.status).all() and z[profile].eq(r.profile).all()
    assert np.allclose(z[time], r.time, rtol=0, atol=1e-10)
    assert z[START[cohort]].isin(STATES).all() and z[time].gt(0).all()
    return z, w, time, status, profile


def association(cohort, z, weight, time, status, profile):
    covs = PRIMARY_COVARIATES[cohort]
    model_args = profile, covs, time, status, CLUSTER[cohort], START[cohort]
    out, cph, V = fit_weighted_cox(z, *model_args, None)
    main = stats("cmm_bh").set_index("cohort").loc[cohort]
    assert out["n"] == len(z) == main.n
    for k in ["P2_hr", "P3_hr", "P4_hr", "P4_lo", "P4_hi"]:
        assert np.isclose(out[k], main[k], atol=1e-8, rtol=0)
    contrasts = []
    for ref in ["P2", "P3"]:
        theta = cph.params_["P4"] - cph.params_[ref]
        s = np.sqrt(V.loc["P4", "P4"] + V.loc[ref, ref] - 2 * V.loc["P4", ref])
        contrasts.append(
            dict(
                cohort=cohort,
                contrast=f"P4 vs {ref}",
                n=out["n"],
                events=out["events"],
                hr=np.exp(theta),
                lo=np.exp(theta - norm.ppf(0.975) * s),
                hi=np.exp(theta + norm.ppf(0.975) * s),
                p=2 * norm.sf(abs(theta / s)),
            )
        )
    s = z.loc[z[weight].gt(0)].copy()
    a = fit_weighted_cox(s, *model_args, None)[0]
    v = s[weight].to_numpy()
    high = np.sort(v)[-int(np.ceil(len(v) / 100)) :].sum() / v.sum()

    def contrasts_vs_p1(result):
        return {
            f"{group}_{field}": result[f"{group}_{field}"]
            for group in ("P2", "P3", "P4")
            for field in ("hr", "lo", "hi")
        }

    rows = [
        dict(
            cohort=cohort,
            method="eligible_unweighted",
            n=len(s),
            events=a["events"],
            ess=len(s),
            hr=a["P4_hr"],
            lo=a["P4_lo"],
            hi=a["P4_hi"],
            **contrasts_vs_p1(a),
            top_one_pct_share=np.nan,
        )
    ]
    weights = stats("blood_weights").query("cohort==@cohort").set_index("method")
    for tag in ["original", "capped"]:
        q = weights.loc[tag]
        assert int(q.n) == len(s) and int(q.events) == a["events"]
        w = np.clip(v, *np.quantile(v, [0.01, 0.99])) if tag == "capped" else v
        assert np.isclose(q.ess, w.sum() ** 2 / np.square(w).sum())
        rows.append(
            dict(
                cohort=cohort,
                method=tag,
                n=int(q.n),
                events=int(q.events),
                ess=q.ess,
                hr=q.P4_hr,
                lo=q.P4_lo,
                hi=q.P4_hi,
                **contrasts_vs_p1(q),
                top_one_pct_share=high if tag == "original" else np.nan,
            )
        )
    return rows, contrasts


def mix(z, time, status, profile):
    group = z[profile].astype(int).to_numpy()
    t = z[time].to_numpy().round(10)
    y = z[status].to_numpy(dtype=int)
    a, s = pd.factorize(z[START["CHARLS"]], sort=True)
    assert list(s) == list(STATES)
    cluster, units = pd.factorize(z[CLUSTER["CHARLS"]])
    assert cluster.min() >= 0

    def cell(mask):
        ix = np.flatnonzero(mask)
        ts, order = np.unique(t[ix], return_inverse=True)
        return ix, order, y[ix], int((ts <= 6).sum())

    cells = [
        [cell(group == k), *[cell((group == k) & (a == j)) for j in range(4)]]
        for k in range(1, 5)
    ]

    def aj(cellinfo, ws):
        ix, position, state, n = cellinfo
        count = ws[ix]
        at = np.bincount(position, count)[::-1].cumsum()[::-1][:n]
        if len(at) == 0 or at[-1] <= 0:
            raise ArithmeticError("An empty cell prevents estimation")
        ev = np.bincount(position, count * (state == 1))[:n]
        leaving = np.bincount(position, count * (state > 0))[:n]
        surv = np.cumprod(1 - leaving / at)
        return np.sum(np.r_[1, surv[:-1]] * ev / at)

    def estimate(freq):
        ws = freq[cluster]
        weights = np.bincount(a, weights=ws) / ws.sum()
        initial = np.array([[aj(part, ws) for part in items] for items in cells])
        crude = initial[:, 0]
        std = initial[:, 1:] @ weights
        return np.column_stack([crude, std, crude - crude[0], std - std[0]]) * 100

    n = len(units)
    point = estimate(np.ones(n))
    rng = np.random.default_rng(SEED)
    draws = np.stack(
        [
            estimate(np.bincount(rng.integers(n, size=n), minlength=n))
            for _ in range(BOOTSTRAPS)
        ]
    )
    assert np.isfinite(draws).all()
    ll, ul = np.quantile(draws, [0.025, 0.975], axis=0)
    published = (
        stats("charls_cif")
        .query("event_type=='CMM_Incident' and time_yr==6")
        .sort_values("profile")
    )
    assert np.allclose(point[:, 0], published.cif_pct, atol=1e-8)
    rows = []
    for i in range(4):
        m = group == i + 1
        row = dict(
            cohort="CHARLS",
            profile=f"P{i + 1}",
            n=m.sum(),
            events=(m & (y == 1)).sum(),
            cluster_count=n,
            repetitions=len(draws),
            seed=SEED,
        )
        for j, k in enumerate(STATES):
            row["state_" + str(j) + "_n"] = int((m & (a == j)).sum())
            row["state_" + str(j) + "_target"] = float(np.mean(a == j))
        for j, name in enumerate(
            ["crude", "standardized", "raw_difference", "standardized_difference"]
        ):
            row[name] = point[i, j]
            row[name + "_lo"] = ll[i, j]
            row[name + "_hi"] = ul[i, j]
        rows.append(row)
    return rows


def paired_check(cohort, endpoint):
    folder = REV / "phase3/individual_records"
    co = cohort.lower()
    filename = folder / f"p3_01_paired_{co}_{endpoint}_m3.csv"
    full = folder / (
        "p3_01_charls_w1_w3_paired_full.csv"
        if co == "charls"
        else "p3_01_elsa_w2_w4_paired_full.csv"
    )
    dat = read_indexed(filename, cohort).rename(columns={"cluster_id": CLUSTER[cohort]})
    earlier = read_indexed(full, cohort)
    col = "cum_cmm_A" if endpoint == "cmm" else "cum_cvd"
    keep = earlier.loc[dat.index, col].eq(0)
    assert keep.index.equals(dat.index)
    alt = dat.loc[keep].copy()
    flow = pd.read_csv(next((REV / "phase3/p3_1_transitions").glob("T3_01a2_*.csv")))
    ref = flow.loc[
        flow.cohort.eq(cohort)
        & flow.endpoint.eq(endpoint.upper())
        & flow.window_excl_mode.eq("Cumulative_Window_Sens")
    ]
    assert len(ref) == 1 and len(alt) == int(ref.iloc[0].final_m3_n)
    assert int(alt.ev_ep.sum()) == int(ref.iloc[0].events)
    assert np.isclose(alt.time_ep.sum(), ref.iloc[0].person_years)
    _, audit = fit_added_info_test(
        alt, cohort, endpoint, "prior_prof", "curr_prof", "Cumulative_history", None
    )
    assert int(audit["prior_added_df"]) == 3 and np.isfinite(
        audit["prior_added_wald_p"]
    )
    return dict(
        cohort=cohort,
        endpoint=endpoint.upper(),
        primary_n=len(dat),
        primary_events=int(dat.ev_ep.sum()),
        n=len(alt),
        events=int(alt.ev_ep.sum()),
        excluded_n=int((~keep).sum()),
        excluded_events=int(dat.loc[~keep, "ev_ep"].sum()),
        joint_df=3,
        joint_p=audit["prior_added_wald_p"],
    )


def elsa_selection():
    source = read_indexed(PRE2B_IND / "elsa_pre2b_baseline.csv", "ELSA")
    out = []
    for name, flag in [
        ("Age 80 or older at core interview", source.age_core_pref.ge(80)),
        ("Diabetes medication recorded", source.med_diab_strict_p2b.eq(1)),
    ]:
        total = int(flag.sum())
        excluded = int((flag & source.fastelig.ne(1)).sum())
        out.append(
            dict(
                group=name,
                source_n=total,
                not_fasting_eligible_n=excluded,
                not_fasting_eligible_pct=100 * excluded / total,
                primary_profiles=int((flag & source.train_phase2a_path1.eq(1)).sum()),
                expanded_profiles=int(
                    (flag & source.train_phase2a_expanded.eq(1)).sum()
                ),
            )
        )
    return out


def incremental():
    d = stats("prediction_concordance")
    take = d.window.eq("Full_FU") & d.model.eq("M3_Conv_plus_Profiles")
    take &= ((d.cohort == "CHARLS") & (d.cv_mode == "Internal_Refit")) | (
        (d.cohort == "ELSA") & (d.cv_mode == "LockedCHARLS_Proj")
    )
    rr = []
    for r in d[take].itertuples():
        b = d.loc[
            d.cohort.eq(r.cohort)
            & d.endpoint.eq(r.endpoint)
            & d.window.eq(r.window)
            & d.cv_mode.eq(r.cv_mode)
            & d.model.eq("M3_plus_Conv_HbA1c_FPG_BMI")
        ]
        assert len(b) == 1 and r.n == b.iloc[0].n and r.boot_success == 500
        assert abs(r.delta_c_vs_M3Conv - (r.c_index - b.iloc[0].c_index)) < 1e-10
        rr.append(
            dict(
                cohort=r.cohort,
                endpoint=r.endpoint,
                n=r.n,
                events=r.events,
                c_routine=b.iloc[0].c_index,
                c_profiles=r.c_index,
                delta=r.delta_c_vs_M3Conv,
                lo=r.delta_c_vs_M3Conv_ci_low,
                hi=r.delta_c_vs_M3Conv_ci_high,
            )
        )
    assert len(rr) == 4
    return rr


def independent_check(cif):
    script = Path(__file__).resolve().with_name("state_checks.R")
    subprocess.run(
        [str(RSCRIPT), "--vanilla", str(script)],
        env={**os.environ, "LANG": "C", "LC_ALL": "C"},
        check=True,
    )
    z = stats("independent_incidence")
    assert np.allclose(z.unadjusted, cif.crude, rtol=0, atol=1e-8)
    assert np.allclose(z.standardized, cif.standardized, rtol=0, atol=1e-8)
    fg = stats("finegray_check")
    old = stats("competing")
    for r in fg.itertuples():
        prev = old[old.cohort.eq(r.cohort) & old.profile.eq(r.profile)]
        assert len(prev) == 1 and abs(prev.iloc[0].shr - r.shr) < 0.02
    return len(fg)


def main():
    wr = []
    contrasts = []
    pa = []
    for cohort in COHORTS:
        dat, w, t, sc, grp = analysis_frame(cohort)
        a, b = association(cohort, dat, w, t, sc, grp)
        wr.extend(a)
        contrasts.extend(b)
        if cohort == "CHARLS":
            cif = pd.DataFrame(mix(dat, t, sc, grp))
        for endpoint in ["cmm", "cvd"]:
            pa.append(paired_check(cohort, endpoint))
    extra = pd.DataFrame(contrasts)
    extra["q_bh4"] = bh_adjust(extra.p.to_numpy())
    write_stats(extra, "exploratory_contrasts")
    write_stats(cif, "state_standardization")
    write_stats(pd.DataFrame(wr), "same_sample_weights")
    write_stats(pd.DataFrame(pa), "cumulative_profile_test")
    write_stats(pd.DataFrame(elsa_selection()), "elsa_fasting_protocol")
    write_stats(pd.DataFrame(incremental()), "routine_increment")
    nfg = independent_check(cif)
    print(
        "Additional sensitivity analyses checked. Community resamples",
        BOOTSTRAPS,
        "and R subdistribution estimates",
        nfg,
    )


if __name__ == "__main__":
    main()
