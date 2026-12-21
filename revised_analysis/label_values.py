from results import CO, PLOTS, ROOT, cent, tab, one, sub, base, pm, gs
import json
import pandas as pd


def compute():
    nums = {}

    def value(name, x):
        nums[name] = x

    a = tab("cR11_01b")

    def flow(co, category):
        return int(one(a, cohort=co, category=category).n)

    def ch(name):
        return flow("CHARLS", name)

    def el(name):
        return flow("ELSA", name)

    n = ch("W3_Source_Age_ge45")
    cancer = ch("Excl_Cancer_or_CancerUnknown")
    no_blood = ch("Excl_No_Blood_Biomarkers")
    fast = ch("Excl_NonFasting_Blood") + ch(
        "Excl_Missing_Glu_HbA1c_RC_or_CRP_among_Fasting"
    )
    exam = ch("Excl_Missing_Physical_BP_WHtR_HGSBMI")
    ct = ch("Final_Phase2A_Training")
    assert n - cancer - no_blood - fast - exam == ct == cent().n.sum()
    m = el("W4_Nurse_Age_ge45_Total")
    ef = el("Excl_Not_Fasting_Eligible_fastelig_ne1")
    eb = el("Excl_Fasting_No_Valid_BloodSample_bsoutc_345") + el(
        "Excl_Fasting_Missing_Glu_HbA1c_RC_or_CRP"
    )
    ex = el("Excl_Missing_Physical_BP_WHtR_HGSBMI")
    ec = el("Excl_Cancer_or_CancerUnknown")
    et = el("Final_Path1_Training")
    assert m - ef - eb - ex - ec == et == cent(1).n.sum()
    nums.update(
        ch_adults=f"Adults ≥45 yr (n = {n:,})",
        el_adults=f"Nurse visit ≥45 yr (n = {m:,})",
        exclusions=f"Fasting or assay criteria ({no_blood + fast:,} / {ef + eb:,})     Physical measures missing ({exam:,} / {ex:,})",
        cancer=f"Cancer history positive or unknown ({cancer:,} / {ec:,})",
        wave_ch=f"W3 (2015, {ct:,})",
        wave_el=f"W4 (08/09, {et:,})",
        ch_age=f"Age ≥45 years ({n:,})",
        ch_free=f"No cancer history ({n - cancer:,})",
        ch_draw=f"Blood sample ({n - cancer - no_blood:,})",
        ch_assay=f"Fasting assays ({ct + exam:,})",
        ch_total=f"Five-axis profiles ({ct:,})",
        ch_ex1=f"{cancer:,} cancer or unknown",
        ch_ex2=f"{no_blood:,} no usable sample",
        ch_ex3=f"{fast:,} fasting or assay",
        ch_ex4=f"{exam:,} physical measures",
        el_age=f"Age ≥45 at visit ({m:,})",
        el_fast=f"Fasting eligible ({m - ef:,})",
        el_assay=f"Fasting assays ({m - ef - eb:,})",
        el_exam=f"Five measures ({et + ec:,})",
        el_total=f"Five-axis profiles ({et:,})",
        el_ex1=f"{ef:,} fasting criteria",
        el_ex2=f"{eb:,} sample or assay",
        el_ex3=f"{ex:,} physical measures",
        el_ex4=f"{ec:,} cancer or unknown",
        pca_n=f"CHARLS PCA projection (n = {ct:,})",
        ch_label=f"CHARLS W3 (n = {ct:,})",
        el_label=f"ELSA W4 (n = {et:,})",
    )
    pars = json.loads(
        (ROOT / "phase2a/phase2a_locked_parameters.json").read_text(encoding="utf8")
    )
    a4 = one("a04a", k=4).boot_ari_median
    e4 = pars["elsa_denovo_boot_ari"]["median"]
    agree = one("a08", comparison="ELSA_M1_LocalProj_vs_M3_DeNovo")
    a = tab("a09")
    same = int(
        sub(a, crosstab="ELSA_M1_LocalProj_x_M3_DeNovo")[
            [f"col_{j}" for j in range(1, 5)]
        ]
        .to_numpy()
        .trace()
    )
    assert same == et - agree.n_reassigned
    for i in [1, 2]:
        p = tab("a07b").iloc[i - 1].explained_var_pct
        value(f"pc_{i}", f"PC{i} ({p:.2f}%)")
        value(f"pc_{i}_var", f"PC{i} ({p:.2f}% variance)")
    for j, r in enumerate(cent().itertuples(), 1):
        value(f"share_{j}", f"{100 * r.n / ct:.1f}%")
    nums.update(
        kmeans=f"CHARLS K-means (K = 4, ARI = {a4:.3f})",
        k4=f"K = 4\nARI = {a4:.2f}",
        agree_short=f"ELSA projection vs refit\nARI {agree.ari:.3f} · {agree.exact_agreement_pct:.1f}% agreement",
        agree_main=f"ELSA projection vs refit (ARI = {agree.ari:.3f})",
        agree_long=f"{same:,} of {et:,} participants retained the same label ({100 * same / et:.2f}%). Adjusted Rand index = {agree.ari:.3f}.",
        ari_boot=f"Median ARI   CHARLS {a4:.3f}    ELSA {e4:.3f}",
        boot_n=f"{pars['bootstrap_rounds']} resamples per cohort, fixed standardized measures",
        assignment_note=f"Assignment changes are evaluated in the same {et:,} people. The last row compares refitting with fixed projection in that subset.",
    )
    nums["expansion_n"] = int(
        pd.read_csv(
            ROOT
            / "phase2a/individual_records/elsa_phase2a_expanded_hba1c_training.csv",
            usecols=["idauniq"],
        ).shape[0]
    )
    nums["main_n"] = et
    assert nums["expansion_n"] > et
    jp = []
    delta = []
    primary_hrs = []
    for co, short, n0 in zip(CO, ["ch", "el"], [ct, et]):
        c = base(co)
        n2 = int(one("d01a", cohort=co, category="Paired_5Axes_Valid").n)
        assert n2 == int(sub("d01c", cohort=co).n_paired_all.sum())
        value(
            short + "_losses",
            [
                int(c.excl_base_prevalent + c.excl_base_unknown),
                int(
                    c.train_N
                    - c.excl_base_prevalent
                    - c.excl_base_unknown
                    - c.fu_avail_N
                ),
                int(c.excl_cov_missing),
            ],
        )
        assert sum(nums[short + "_losses"]) + c.n == n0
        value(short + "_profiles", f"{co} profiles (n = {n0:,})")
        value(short + "_paired", f"CMM model {c.n:,} | Paired {n2:,}")
        value(short + "_duration", f"{c.median_obs_fu:.1f} yr")
        value(short + "_median", f"{co} (median {c.median_obs_fu:.1f} yr)")
        value(
            short + "_events", f"{c.events:,} CMM events over {c.py:,.0f} person-years"
        )
        value(short + "_panel", f"{co} CMM (n = {c.n:,})")
        a = sub(
            "cR11_01", cohort=co, stage_comparison="1_*" if co == "CHARLS" else "1a_*"
        ).iloc[0]
        assert a.n_included_grp == n0
        value(
            short + "_excluded", f"{n0:,} included   /   {a.n_excluded_grp:,} excluded"
        )
        jp.append(
            one(
                "d01e2", cohort=co, endpoint="CMM", spec="Primary_M3"
            ).prior_added_wald_p
        )
        delta.append(pm(co, "CMM").delta_c_vs_M3)
        primary_hrs.append(c.P4_hr)
    c = one("b05b", profile="P4", event_type="CMM_Incident", time_yr=6).cif_pct
    b = one("b05b", profile="P1", event_type="CMM_Incident", time_yr=6).cif_pct
    e = one("b05b", profile="P3", event_type="Competing_Death", time_yr=6).cif_pct
    wt = pd.read_csv(PLOTS / "supplement/values/same_sample_weights.csv")
    weighted = [one(wt, cohort=co, method="original").hr for co in CO]
    nums.update(
        joint=f"Joint P for prior profile    CH {jp[0]:.3f}    EL {jp[1]:.3f}",
        c_index=f"CHARLS  {delta[0]:+.4f}\nELSA      {delta[1]:+.4f}".replace("-", "−"),
        adj=f"Adjusted HRs for P4 vs P1 were {primary_hrs[0]:.2f} (CH) and {primary_hrs[1]:.2f} (EL).\nWith blood-sample weights, HRs were {weighted[0]:.2f} (CH) and {weighted[1]:.2f} (EL).",
        six_year=f"{c:.2f}% vs {b:.2f}%",
        six_year_p4=f"P4 {c:.2f}%  ·  P1 {b:.2f}%",
        death_p3=f"P3  {e:.2f}%",
    )
    a = sub(
        "d03a",
        cohort="ELSA",
        endpoint="CMM",
        subgroup="Age_Group",
        stratum="1_Age_lt60",
    )
    assert len(a) == 4
    t = a[a.profile == "P3"].iloc[0]
    assert int(t.events_profile) == 0
    nums["young_note"] = (
        f"In participants younger than 60, P3 had {int(t.events_profile)}/{int(t.n_profile)} events. The estimable contrasts in this stratum used {int(t.n_stratum - t.n_profile):,} participants."
    )
    it = sub("d03b", endpoint="CMM")
    nums["interaction_q"] = (
        f"Primary q values use {it.q_bh_p3c_primary.notna().sum()} estimable interactions. Exploratory q values use the expanded set of {it.q_bh_p3c_incl_nested.notna().sum()} tests."
    )
    return nums


if __name__ == "__main__":
    (PLOTS / "labels.json").write_text(
        json.dumps(compute(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
