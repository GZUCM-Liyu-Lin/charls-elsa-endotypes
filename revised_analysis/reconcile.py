from results import STATS, ROOT, base, primary, tab, one, sub, pm, pred, gs
from cohort_rules import (
    COHORTS,
    ENDPOINTS,
    KEY,
    PRIMARY_PROFILE,
    START,
    MODEL_FILE,
    PROFILE_FILE,
    M3,
    CLUSTER,
    PREFIX,
    normalized,
    read_indexed,
    common_frame,
)
import numpy as np
import pandas as pd
import prediction, short_window, continuous, subgroups
from statsmodels.stats.multitest import multipletests
from pathlib import Path
import json


def main():
    checks = []

    def check(label, ok):
        if not ok:
            raise AssertionError(label)
        checks.append(label)

    def same_num(x, y, tol=1e-8):
        return np.allclose(x, y, atol=tol, rtol=1e-10, equal_nan=True)

    def verify_frame(sample, risk, co, ep, module, event_only=False):
        label = f"{co} {ep} {module}"
        d = sample.copy()
        d.index = normalized(d.index, co)
        check(
            label + " participants",
            len(d) == len(risk) and not len(risk.index.difference(d.index)),
        )
        d = d.loc[risk.index]
        check(label + " time", same_num(d.time_ep, risk.time))
        check(
            label + " event indicators",
            same_num(d.ev_ep, risk.status.eq(1).astype(int)),
        )
        if not event_only:
            check(label + " outcome status", same_num(d.status_ep, risk.status))
        if "curr_prof" in d:
            pr = d.curr_prof.str.replace("P", "", regex=False).astype(int)
        elif PRIMARY_PROFILE[co] in d:
            pr = d[PRIMARY_PROFILE[co]].astype(int)
        else:
            raise ValueError("Profile column unavailable")
        check(label + " baseline profiles", same_num(pr, risk.profile))

    for m in (prediction, short_window, continuous, subgroups):
        m.REV = ROOT
    short_window.PRIV = ROOT / "phase3_support/individual_records"
    inf = ROOT / "pre2b/individual_records"
    ledger = []
    paired = []
    strata = subgroups.load_full_cohorts()
    for co, wide in zip(COHORTS, strata):
        source = read_indexed(inf / MODEL_FILE[co], co)
        profiles = read_indexed(
            ROOT / "phase2a/individual_records" / PROFILE_FILE[co], co
        )
        col = PRIMARY_PROFILE[co]
        check(co + " profile population", source.index.equals(profiles.index))
        check(co + " assigned profile", same_num(source[col], profiles[col]))
        check(
            co + " contemporaneous negative cancer history",
            profiles.base_cancer_contemp.eq(0).all(),
        )
        if co == "ELSA":
            states = read_indexed(inf / "elsa_pre2b_baseline.csv", co)
            for h in ["base_heart_contemp", "base_stroke_contemp", "base_dm_A_contemp"]:
                source[h] = states.loc[source.index, h]
        for ep in ENDPOINTS:
            label = f"{co} {ep}"
            risk = read_indexed(inf / "risk_sets" / f"{co}_{ep}.csv", co)
            check(label + " subset", risk.index.isin(source.index).all())
            orig = source.loc[risk.index]
            check(label + " assignment", same_num(risk.profile, orig[col]))
            check(
                label + " complete covariates",
                orig[M3[co]].eq(1).all() and orig.cluster_unit_ok.eq(1).all(),
            )
            check(
                label + " positive time",
                risk.time.gt(0).all() and risk.status.isin([0, 1, 2]).all(),
            )
            if ep != "mortality":
                tc = PREFIX[co] + ep + "_time_mid"
                sc = PREFIX[co] + ep + "_status_mid"
                check(
                    label + " primary clock",
                    same_num(risk.time, orig[tc]) and same_num(risk.status, orig[sc]),
                )
                if ep in ("cmm", "cvd"):
                    ref = common_frame(source, co, ep, tc, sc)
                    check(label + " canonical risk set", ref.index.equals(risk.index))
            n = len(risk)
            events = int((risk.status == 1).sum())
            comp = int((risk.status == 2).sum())
            py = float(risk.time.sum())
            profs = "/".join(str(int(risk.profile.eq(j).sum())) for j in range(1, 5))
            cases = "/".join(
                str(int((risk.profile.eq(j) & risk.status.eq(1)).sum()))
                for j in range(1, 5)
            )
            for tier in range(4):
                r = base(co, ep, tier)
                check(
                    label + f" tier {tier} counts",
                    r.n == n
                    and r.events == events
                    and r.comp_deaths == comp
                    and r.censored == n - events - comp,
                )
                check(
                    label + f" tier {tier} distribution",
                    r.n_by_P1_P4 == profs and r.ev_by_P1_P4 == cases,
                )
                check(label + f" tier {tier} time", abs(r.py - py) < 0.0051)
            no_time = sum(
                int(r[k])
                for k in [
                    "excl_no_fu_ltfu",
                    "excl_no_fu_dead",
                    "excl_death_date_inv",
                    "excl_date_nonpos",
                ]
            )
            check(
                label + " flow",
                len(profiles)
                == r.train_N
                == r.excl_base_prevalent
                + r.excl_base_unknown
                + no_time
                + r.excl_cov_missing
                + n,
            )
            ledger.append(
                dict(
                    cohort=co,
                    endpoint=ep,
                    baseline_n=len(source),
                    prevalent=int(r.excl_base_prevalent),
                    unknown=int(r.excl_base_unknown),
                    no_eligible_time=no_time,
                    covariate_exclusions=int(r.excl_cov_missing),
                    model_n=n,
                    events=events,
                    observed_competing_deaths=comp
                    if co == "CHARLS" and ep != "mortality"
                    else None,
                    censored=n - events - comp,
                    person_years=py,
                    profile_n=profs,
                    profile_events=cases,
                )
            )
            if ep == "cmm":
                q = primary(co)
                check(
                    label + " starting states",
                    q.n.sum() == n and q.events_cmm.sum() == events,
                )
                for st, g in q.groupby("starting_state"):
                    s = orig[START[co]].eq(st)
                    check(
                        label + " " + st,
                        g.n.sum() == s.sum()
                        and g.events_cmm.sum() == (s & risk.status.eq(1)).sum()
                        and abs(g.py.sum() - risk.time[s].sum()) < 0.021,
                    )
                no_history = orig[START[co]].eq("1_0CMD")
                subset = orig.loc[no_history & risk.status.eq(1)]
                waves = subset[
                    [
                        PREFIX[co] + disease + "_first_w"
                        for disease in ("diabetes", "heart", "stroke")
                    ]
                ]
                visit = subset[PREFIX[co] + "cmm_first_w"]
                multiple = waves.eq(visit, axis=0).sum(axis=1).ge(2)
                earlier = (waves.gt(0) & waves.lt(visit, axis=0)).any(axis=1)
                stages = (
                    pd.read_csv(
                        ROOT / "phase3_support/multistate_riskset_differences.csv"
                    )
                    .set_index("cohort")
                    .loc[co]
                )
                check(
                    label + " multiple at qualifying visit",
                    multiple.sum()
                    == q.loc[q.starting_state.eq("1_0CMD"), "n_Simul_Dual"].sum(),
                )
                check(
                    label + " multiple at first positive visit",
                    (multiple & ~earlier).sum() == stages.t1_sim_cmm_n,
                )
                check(
                    label + " no prior report implies simultaneous CMM",
                    (multiple | earlier).all(),
                )
                z = gs(co, "cmm", "G02_")
                check(
                    label + " glycemic primary estimates",
                    same_num([z.P4_hr, z.P4_lo, z.P4_hi], [r.P4_hr, r.P4_lo, r.P4_hi]),
                )
                w = "bloodweight" if co == "CHARLS" else "w4bldwt"
                positive = profiles.loc[risk.index, w].gt(0)
                for kind in ["unweighted", "original", "capped"]:
                    row = (
                        one(
                            "cR11_02b",
                            cohort=co,
                            trimming="untrimmed" if kind == "original" else "trim_1_99",
                        )
                        if kind != "unweighted"
                        else one(
                            pd.read_csv(STATS / "blood_weights.csv"),
                            cohort=co,
                            method=kind,
                        )
                    )
                    mask = (
                        positive
                        if kind != "unweighted"
                        else pd.Series(True, index=risk.index)
                    )
                    check(
                        label + " blood sample " + kind,
                        row.n == mask.sum()
                        and row.events == (risk.status.eq(1) & mask).sum(),
                    )
                core = one(
                    "r02a",
                    model_id="CH_Raw_M3" if co == "CHARLS" else "EL_Raw_M3",
                    timefix=False,
                )
                check(
                    label + " R coefficient replication",
                    core.n == n
                    and core.events == events
                    and core.max_abs_dHR_prof < 0.00001,
                )
            if ep in ("cmm", "cvd"):
                verify_frame(
                    prediction.load_cohort_endpoint_frame(co, ep),
                    risk,
                    co,
                    ep,
                    "prediction",
                )
                verify_frame(
                    subgroups.get_m3_frame(wide, co, ep), risk, co, ep, "subgroups"
                )
                verify_frame(
                    continuous.load_m3_dataset(co, ep.upper())[0],
                    risk,
                    co,
                    ep,
                    "continuous",
                    True,
                )
                cf = pm(co, ep.upper())
                check(
                    label + " full follow-up validation",
                    cf.n == n and cf.events == events,
                )
                pf = read_indexed(
                    ROOT
                    / "phase3/individual_records"
                    / f"p3_01_paired_{co.lower()}_{ep}_m3.csv",
                    co,
                )
                check(label + " paired nested", pf.index.isin(risk.index).all())
                verify_frame(pf, risk.loc[pf.index], co, ep, "paired", True)
                group = one(
                    "d01a2", cohort=co, endpoint=ep.upper(), window_excl_mode="Primary*"
                )
                check(
                    label + " paired sample size, events and time",
                    group.final_m3_n == len(pf)
                    and group.events == pf.ev_ep.sum()
                    and same_num(group.person_years, pf.time_ep.sum()),
                )
                check(
                    label + " paired interview totals",
                    group.paired_5axes_n == sub("d01c", cohort=co).n_paired_all.sum(),
                )
                for tier in ["Crude", "Model1", "Model2", "Model3"]:
                    p0 = sub(
                        "d01d",
                        cohort=co,
                        endpoint=ep.upper(),
                        spec="Primary_Locked",
                        model_tier=tier,
                    )
                    check(
                        label + " paired tiers " + tier,
                        len(p0) == 4
                        and p0.n_group.sum() == len(pf)
                        and p0.events_group.sum() == pf.ev_ep.sum(),
                    )
                paired.append(
                    dict(
                        cohort=co,
                        endpoint=ep,
                        paired_n=int(group.paired_5axes_n),
                        model_n=len(pf),
                        events=int(pf.ev_ep.sum()),
                        person_years=pf.time_ep.sum(),
                        mean_years=pf.time_ep.mean(),
                        start="second assessment",
                    )
                )
    short = []
    for ep in ("cmm", "cvd"):
        if ep == "cmm":
            df = prediction.load_cohort_endpoint_frame("ELSA", "cmm", True)
            summary = pred("ELSA", "CMM", "M3_Clinical_Base")
            ev, dead = summary.events_by_t, summary.deaths_by_t
        else:
            df, _ = short_window.load_and_reconcile_elsa_w5w6_cvd()
            summary = one(
                pd.read_csv(STATS / "elsa_cvd_4y_calibration.csv"),
                cv_mode="LockedCHARLS_Proj",
                model="M3_Clinical_Base",
            )
            ev, dead = summary.events_by_t4y, summary.deaths_by_t4y
        check(
            "ELSA 4y " + ep,
            summary.n == len(df)
            and ev == (df.time_ep.le(4) & df.status_ep.eq(1)).sum()
            and dead == (df.time_ep.le(4) & df.status_ep.eq(2)).sum(),
        )
        short.append(
            dict(
                cohort="ELSA",
                endpoint=ep,
                n=len(df),
                events=ev,
                deaths=dead,
                py_capped_at_four_years=df.time_ep.clip(upper=4).sum(),
                py_whole_W5_W6=df.time_ep.sum(),
                events_all_W5_W6=int(df.ev_ep.sum()),
            )
        )
    c = pd.read_csv(STATS / "cmm_holm.csv")
    check(
        "Two overall tests Holm",
        len(c) == 2
        and same_num(c.holm_overall, multipletests(c.wald3_p, method="holm")[1]),
    )
    check(
        "Six contrasts Holm",
        same_num(
            c[["P2_holm", "P3_holm", "P4_holm"]].to_numpy().ravel(),
            multipletests(
                c[["P2_p", "P3_p", "P4_p"]].to_numpy().ravel(), method="holm"
            )[1],
        ),
    )
    ph = pd.read_csv(STATS / "interactions.csv")
    ps = ph.loc[ph.in_primary_P3C_fdr, "p_int_raw"]
    check("Primary interaction family", len(ps) == 26 and ps.notna().sum() == 21)
    qmask = multipletests(ps.fillna(1.0), method="fdr_bh")[1]
    ms = pd.read_csv(
        ROOT / "phase3_support/multistate_reconciled_bh_fdr_and_r_verify.csv"
    )
    ms = ms[ms.in_primary_P3B_fdr]
    check(
        "Multistate test family",
        len(ms) == 12
        and ms.p_raw.notna().sum() == 10
        and ms.q_bh_p3b.lt(0.05).sum() == 4,
    )
    for name, rows in [
        ("risk_set_flow", ledger),
        ("paired_followup", paired),
        ("mortality_covered_windows", short),
    ]:
        pd.DataFrame(rows).to_csv(STATS / (name + ".csv"), index=False)
    (STATS / "cross_checks.json").write_text(
        json.dumps(
            {
                "verified": len(checks),
                "checks": checks,
                "interaction_sensitivity_min_q": float(min(qmask)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(len(checks), "cohort, timing and model checks passed")


if __name__ == "__main__":
    main()
