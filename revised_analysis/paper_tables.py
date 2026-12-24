from results import *
from collections import OrderedDict
import csv, itertools

tables = OrderedDict()


def register(k, cols, rows):
    rows = [[str(v) for v in row] for row in rows]
    assert len(rows) > 0 and all((len(row) == len(cols) for row in rows)), k
    assert not any(
        (x.lower() in ["nan", "inf", "none."] for row in rows for x in row)
    ), k
    tables[k] = len(rows)
    with (TABLES / ("Table_" + k + ".csv")).open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        csv.writer(f).writerows([cols] + rows)


def intn(x):
    return f"{int(x):,}"


def fmt(x, j=1):
    y = float(x)
    if abs(y) >= 1000:
        y = round(y, 9)
    return f"{y:,.{j}f}"


def pair(a, b):
    return intn(a) + " / " + intn(b)


def ci(r, i=4):
    return hrf(*arr(r, i))


def bkey(s):
    return "CHARLS" if s.startswith("CHARLS") else "ELSA"


def tblbase(co):
    it = CO.index(co)
    a = (
        ROOT
        / "phase2a/individual_records"
        / ["charls_phase2a_clustered.csv", "elsa_phase2a_path1_clustered.csv"][it]
    )
    b = (
        ROOT
        / "pre2b/individual_records"
        / ["charls_p2b_modeling_9925.csv", "elsa_p2b_modeling_path1_3281.csv"][it]
    )
    k = ["ID", "idauniq"][it]
    cat = ["profile_p4", "profile_m1_local_proj"][it]
    d = pd.read_csv(a, low_memory=False, dtype={k: str})
    mod = pd.read_csv(b, low_memory=False, dtype={k: str})
    st = ["start4_CritA", "start4_CritA_Retain_Prior"][it]
    d = d.merge(
        mod[[k, st, cat, "edu_cat", "smoke_cur", "marry_status", "drink_cur"]],
        on=k,
        suffixes=("_orig", ""),
        validate="1:1",
    )
    assert (d[cat] == d[cat + "_orig"]).all() and len(d) == [9925, 3281][it]
    groups = [d] + [d[d[cat].eq(i)] for i in range(1, 5)]
    assert [len(g) for g in groups[1:]] == cent(it).n.to_list()

    def fraction(a, b):
        return f"{intn(a)} ({100 * a / b:.1f})"

    def pct(v):
        return fraction(v.eq(1).sum(), v.notna().sum())

    def stat(g, col, dig):
        x = g[col]
        assert x.isna().sum() == 0
        return f"{x.mean():.{dig}f} ({x.std():.{dig}f})".replace("-0.00 (", "0.00 (")

    def med(g, col):
        x = g[col]
        assert x.isna().sum() == 0
        return f"{x.median():.1f} ({x.quantile(0.25):.1f}–{x.quantile(0.75):.1f})"

    rows = [["Participants, n"] + [intn(len(g)) for g in groups]]
    for l, c, dig in [
        ("Age, years", "age_use", 1),
        ("Women", "female", "n"),
        ("Married or partnered", "marry_status", "n"),
        ("Current smoking", "smoke_cur", "n"),
        ("Reported alcohol use", "drink_cur", "n"),
        ("Systolic BP, mmHg", "sbp_clean", 1),
        ("Diastolic BP, mmHg", "dbp_clean", 1),
        ("HbA1c, %", "hba1c_clean", 2),
        ("Glucose, mg/dL", "glu_clean", 1),
        ("RC, mg/dL", "rc_clean", "i"),
        ("hs-CRP, mg/L", "crp_clean", "i"),
        ("Waist, cm", "waist_clean", 1),
        ("BMI, kg/m²", "bmi_clean", 1),
        ("Grip strength, kg", "hgs_clean", 1),
        ("HGI, %-points", "hgi", 2),
        ("log-RCII", "rcii", 2),
        ("ePWV, m/s", "epwv", 2),
        ("WHtR", "whtr", 2),
        ("HGS/BMI", "hgs_bmi", 2),
    ]:
        rows.append(
            [l]
            + [
                pct(g[c])
                if dig == "n"
                else med(g, c)
                if dig == "i"
                else stat(g, c, dig)
                for g in groups
            ]
        )
    for j, nm in enumerate(
        [
            "None of the three",
            "Diabetes only",
            "Heart disease only",
            "Stroke only",
            "Two or more",
            "History uncertain",
        ]
    ):
        rows.append(
            [nm]
            + [
                fraction(g[st].str.startswith(str(j + 1) + "_").sum(), len(g))
                for g in groups
            ]
        )
    (
        "Values are mean (SD), median (IQR) for remnant cholesterol (RC) and high-sensitivity C-reactive protein (hs-CRP), or n (% of available observations). The last six rows classify baseline diabetes, heart disease and stroke. Missing for marital status, smoking and alcohol use, respectively, were "
        + ["1, 7 and 6", "0, 18 and 228"][it]
        + ". BP, blood pressure. HGI, hemoglobin glycation index. RCII, remnant cholesterol inflammatory index. ePWV, estimated pulse wave velocity. WHtR, waist-to-height ratio. HGS/BMI, maximal grip strength divided by body mass index."
    )
    register(["1", "S3"][it], ["Characteristic", "Overall", *PRO], rows)


def main_tables():
    tblbase("CHARLS")
    for i, co in enumerate(CO):
        rows = []
        for en, nm in zip(ENDS, ELAB):
            m = [base(co, en, j) for j in range(4)]
            r = m[3]
            N = list(map(int, r.n_by_P1_P4.split("/")))
            ev = list(map(int, r.ev_by_P1_P4.split("/")))
            assert sum(N) == r.n and sum(ev) == r.events
            for k in range(4):
                rows.append(
                    [nm if not k else "", PRO[k], pair(ev[k], N[k])]
                    + (["Ref."] * 4 if k == 0 else [ci(x, k + 1) for x in m])
                )
        s = (
            "The sample for each outcome is held fixed across models. M1 adjusts for age and sex. M2 adds education, marital status, smoking, alcohol use"
            + (" and residence" if not i else "")
            + ". M3 adds systolic blood pressure, dyslipidemia, antihypertensive and lipid-lowering medications, "
            + ("estimated glomerular filtration rate, " if not i else "")
            + "and the relevant baseline disease history. Intervals are pointwise. Table S9 gives adjusted tests. CMM, cardiometabolic multimorbidity. CVD, heart disease or stroke."
        )
        if i:
            s += " Nonfatal follow-up extends to wave 10. Death is restricted to waves 5–6 and is exploratory."
        else:
            s += " Death before a nonfatal event is a competing event."
        register(
            str(i + 2),
            [
                "Outcome",
                "Group",
                "Events / N",
                "Crude HR\n(95% CI)",
                "M1 HR\n(95% CI)",
                "M2 HR\n(95% CI)",
                "M3 HR\n(95% CI)",
            ],
            rows,
        )
    rows = []
    for co, ep in itertools.product(CO, ["CMM", "CVD"]):
        m = [
            tr(co, ep, m=k).reset_index(drop=True)
            for k in ["Crude", "Model1", "Model2", "Model3"]
        ]
        for j, lab in enumerate(["Stayed in P1", "Into P1", "Out of P1", "Outside P1"]):
            r = m[-1].iloc[j]
            assert all(
                (
                    x.iloc[j].n_group == r.n_group
                    and x.iloc[j].events_group == r.events_group
                    for x in m
                )
            )
            rows.append(
                [
                    co + "\n" + ep if not j else "",
                    lab,
                    pair(r.events_group, r.n_group),
                    fmt(r.rate_1000py, 2),
                ]
                + (
                    ["Ref."] * 4
                    if not j
                    else [
                        hrf(x.iloc[j].hr, x.iloc[j].ci_low, x.iloc[j].ci_high)
                        for x in m
                    ]
                )
            )
    register(
        "4",
        [
            "Cohort",
            "Transition",
            "Events / N",
            "Rate",
            "Crude HR\n(95% CI)",
            "M1 HR\n(95% CI)",
            "M2 HR\n(95% CI)",
            "M3 HR\n(95% CI)",
        ],
        rows,
    )


def s123():
    rows = []
    for co in CO:
        d = sub(
            "cR11_01", cohort=co, stage_comparison="1_*" if co == "CHARLS" else "1a_*"
        )
        for i, r in enumerate(d.itertuples()):
            if r.variable.startswith("Observed") or r.variable.startswith(
                "Baseline diabetes"
            ):
                continue
            name = (
                r.variable.replace(
                    "Household wealth (asinh 10k CNY)", "Wealth, transformed"
                )
                .replace("Household wealth (asinh 10k GBP)", "Wealth, transformed")
                .replace(" >=1", " ≥1")
                .replace(" (%)", "")
            )
            rows.append(
                [
                    co if i == 0 else "",
                    name,
                    r.inc_summary,
                    r.exc_summary,
                    fmt(r.inc_miss_pct) + " / " + fmt(r.exc_miss_pct),
                    f"{r.smd_inc_vs_exc:.3f}",
                ]
            )
    register(
        "S1a",
        [
            "Cohort",
            "Characteristic",
            "Included",
            "Excluded",
            "Missing (%)\nIn / out",
            "SMD",
        ],
        rows,
    )
    rows = []
    for co in CO:
        for j, (en, nm) in enumerate(zip(ENDS, ELAB)):
            r = base(co, en)
            rows.append(
                [
                    co if j == 0 else "",
                    nm,
                    intn(r.train_N),
                    intn(r.excl_base_prevalent),
                    intn(r.excl_base_unknown),
                    intn(
                        r.excl_no_fu_ltfu
                        + r.excl_no_fu_dead
                        + r.excl_death_date_inv
                        + r.excl_date_nonpos
                    ),
                    intn(r.excl_cov_missing),
                    intn(r.n),
                ]
            )
    register(
        "S1b",
        [
            "Cohort",
            "Outcome",
            "Baseline",
            "Prevalent",
            "Unknown",
            "No valid time",
            "Covariates absent",
            "Model N",
        ],
        rows,
    )
    rows = []
    for i, (nm, r) in enumerate(
        zip(
            [
                "HGI, projected",
                "HGI, refitted",
                "HbA1c, refitted",
                "HbA1c, broader sample, projected",
                "HbA1c, broader sample, refitted",
            ],
            tab("cR11_04a").itertuples(),
        )
    ):
        rows.append(
            [
                nm,
                "3,281" if i < 3 else "5,074",
                pair(r.events, r.n),
                fmt(r.py, 1),
                "—" if not i else fmt(r.ari_vs_prev_arm, 3),
                "—" if not i else fmt(r.migration_pct_vs_prev, 2),
                hrf(r.P4_hr, r.P4_lo, r.P4_hi),
            ]
        )
    register(
        "S1c",
        [
            "Analysis",
            "Baseline N",
            "Events / N",
            "Person-years",
            "ARI",
            "Changed (%)",
            "Group 4 vs 1\nHR (95% CI)",
        ],
        rows,
    )
    rows = []
    for i, r in enumerate(tab("a04a").itertuples()):
        rows.append(
            [
                str(r.k),
                fmt(r.silhouette, 3),
                fmt(r.calinski_harabasz, 1),
                fmt(r.davies_bouldin, 3),
                f"{r.min_cluster_pct:.1f}–{r.max_cluster_pct:.1f}",
                f"{r.boot_ari_median:.3f} ({r.boot_ari_q25:.3f}–{r.boot_ari_q75:.3f})",
            ]
        )
    register(
        "S2a",
        [
            "K",
            "Silhouette",
            "Calinski–Harabasz",
            "Davies–Bouldin",
            "Group size (%)",
            "Bootstrap ARI, median (IQR)",
        ],
        rows,
    )
    rows = []
    for _, r in tab("a02b").iterrows():
        rows.append(
            [
                bkey(r.cohort),
                r.sex,
                LAB[AX.index(r.axis)],
                intn(r.n_sex),
                fmt(r["mean"], 5),
                fmt(r.sd_ddof0, 5),
                str(int(r.total_n_clipped_lo_m4 + r.total_n_clipped_hi_p4)),
            ]
        )
    register(
        "S2b", ["Cohort", "Sex", "Measure", "N", "Mean", "SD", "Values capped"], rows
    )
    rows = []
    for j, nm in [(0, "CHARLS"), (1, "ELSA projected"), (3, "ELSA refitted")]:
        for _, r in cent(j).iterrows():
            rows.append(
                [nm, r["profile"], intn(r["n"])] + [fmt(r["z_" + col], 4) for col in AX]
            )
    register("S2c", ["Method", "Profile", "N", *LAB], rows)
    tblbase("ELSA")


def s45():
    rows = []
    for co in CO:
        for i, r in enumerate(sub("cR13_03", cohort=co).iloc[1:].itertuples()):
            lab = [
                "Linear age and SBP",
                "Linear age and MAP",
                "Age and MAP splines",
                "Splines + linear interaction",
                "Tensor interaction",
                "Linear age, SBP and DBP",
                "Age, SBP and DBP splines",
                "Splines, interaction and strata",
                "Age 55–75 years, splines",
            ][i]
            rows.append(
                [
                    co if i == 0 else "",
                    lab,
                    pair(r.events, r.n),
                    fmt(r.max_vif_profile, 2),
                    fmt(r.P3_se, 3),
                    hrf(r.P3_hr, r.P3_lo, r.P3_hi),
                ]
            )
        assignments = (
            [("CHARLS", "CHARLS refit")]
            if co == "CHARLS"
            else [
                ("ELSA_M1_Local", "ELSA scaling"),
                ("ELSA_M2_Locked", "CHARLS scaling"),
                ("ELSA_M3_DeNovo", "ELSA refit"),
            ]
        )
        for source, assignment in assignments:
            v = one("cR13_02d", cohort=source, model_spec="Model3_Primary")
            rows.append(
                [
                    "",
                    "Omit ePWV, " + assignment,
                    pair(v.events, v.n),
                    fmt(v.max_vif_profile, 2),
                    fmt(v.P3_se, 3),
                    ci(v, 3),
                ]
            )
    register(
        "S4a",
        [
            "Cohort",
            "Adjustment or grouping",
            "Events / N",
            "Max VIF",
            "SE (log HR)",
            "HR (95% CI)",
        ],
        rows,
    )
    for ep, key in [("diabetes", "S4b"), ("cmm", "S4c")]:
        rows = []
        for co in CO:
            ids = [
                ("G01_", "History or medication"),
                ("G02_", "Add HbA1c (primary)"),
                ("G03_", "Also add fasting glucose"),
                ("G04_", "Primary + linear glycemia"),
                ("G05_", "Primary + glycemic splines"),
            ]
            if ep == "cmm":
                ids += [
                    ("G06a", "No baseline diabetes"),
                    ("G06b", "None of the three conditions"),
                ]
            ids += [
                ("G07_", "Both tests normal"),
                ("G08_", "HbA1c <5.7%"),
                ("G09a", "Two-year landmark"),
                ("G09b", "First follow-up visit"),
                ("G10_No", "Four measures without HGI"),
                ("G11_", "No HGI + glycemic splines"),
            ]
            for i, (sid, label) in enumerate(ids):
                r = gs(co, ep, sid)
                rows.append(
                    [
                        co if i == 0 else "",
                        label,
                        pair(r.events, r.n),
                        fmt(r.py),
                        ci(r, 2),
                        ci(r, 3),
                        ci(r, 4),
                    ]
                )
        register(
            key,
            [
                "Cohort",
                "Specification",
                "Events / N",
                "PY",
                "P2 vs P1",
                "P3 vs P1",
                "P4 vs P1",
            ],
            rows,
        )
    rows = []
    for co in CO:
        for i, pr in enumerate(PRO):
            d = sub("cR16_02", cohort=co, profile=pr, denominator="2_*")
            rr = [co if i == 0 else "", pr, intn(d.n.sum())]
            for j in [2, 3, 4, 5, 6]:
                dd = d[d.glycemic_tier.str.startswith(str(j) + "_")]
                rr += [pair(dd.events.sum(), dd.n.sum())]
            rows.append(rr)
    register(
        "S4d",
        [
            "Cohort",
            "Profile",
            "N",
            "HbA1c ≥6.5%",
            "Glucose only",
            "Near either cutoff",
            "Intermediate",
            "Both normal",
        ],
        rows,
    )
    rows = []
    for i, r in enumerate(tab("d01a2").itertuples()):
        prev = (
            r.excl_prevalent_at_start
            + r.excl_incident_during_4yr_window
            + r.excl_prevalent_at_end_start_unk
        )
        assert (
            r.paired_5axes_n
            - prev
            - r.excl_insufficient_disease_data_end
            - r.excl_no_post2nd_fu_total
            - r.excl_m3_covariate_missing
            == r.final_m3_n
        )
        rows.append(
            [
                r.cohort + " " + r.endpoint,
                "At second visit" if i % 2 == 0 else "Cumulative",
                intn(r.paired_5axes_n),
                intn(prev),
                str(r.excl_insufficient_disease_data_end),
                str(r.excl_no_post2nd_fu_total),
                str(r.excl_m3_covariate_missing),
                pair(r.events, r.final_m3_n),
                fmt(r.person_years),
            ]
        )
    register(
        "S5a",
        [
            "Population",
            "Rule",
            "Paired",
            "Positive",
            "Unknown",
            "No follow-up",
            "Missing M3",
            "Events / N",
            "PY",
        ],
        rows,
    )
    rows = []
    for x in tab("d01e2").itertuples():
        if x.spec != "Primary_M3":
            continue
        dt = sub(
            "d01e",
            cohort=x.cohort,
            endpoint=x.endpoint,
            spec=x.spec,
            term_block="Prior_Profile_Given_Current",
        )
        wt = one("d01e2", cohort=x.cohort, endpoint=x.endpoint, spec="SurvIPW_M3")
        rows.append(
            [x.cohort + " " + x.endpoint, pair(x.events_model, x.n_model)]
            + [hrf(a.hr, a.ci_low, a.ci_high) for a in dt.iloc[1:].itertuples()]
            + [
                pvals(x.prior_added_wald_p),
                pvals(x.q_bh_p3a),
                pvals(wt.prior_added_wald_p),
                pvals(
                    one(
                        pd.read_csv(STATS / "cumulative_profile_test.csv"),
                        cohort=x.cohort,
                        endpoint=x.endpoint,
                    ).joint_p
                ),
            ]
        )
    register(
        "S5b",
        [
            "Population",
            "Events / N",
            "Prior P2",
            "Prior P3",
            "Prior P4",
            "Joint P",
            "q",
            "IPW P",
            "Strict P",
        ],
        rows,
    )
    rows = []
    for co, ep in itertools.product(CO, ["CMM", "CVD"]):
        for i, (spec, mod, lab) in enumerate(
            [
                ("Primary_Locked", "Model3", "Primary"),
                ("Sens_CumWindowExcl", "Model3", "Cumulative history"),
                ("Primary_Locked", "Model3_SurvIPW", "Weighted"),
            ]
        ):
            d = tr(co, ep, spec, mod)
            v = d.iloc[1]
            rows.append(
                [co + " " + ep if i == 0 else "", lab, pair(v.events_model, v.n_model)]
                + [hrf(a.hr, a.ci_low, a.ci_high) for a in d.iloc[1:].itertuples()]
                + [pvals(v.overall_wald_p)]
            )
    register(
        "S5c",
        [
            "Population",
            "Definition",
            "Events / N",
            "Into P1",
            "Out of P1",
            "Non-P1 twice",
            "Joint P",
        ],
        rows,
    )


def s67():
    for i, (co, ep) in enumerate(itertools.product(CO, ["CMM", "CVD"])):
        rows = []
        for (g, st), d in subgroup(co, ep):
            v = d.iloc[0]
            u = oneint(co, ep, g)
            assert (
                d.n_profile.sum() == v.n_stratum
                and d.events_profile.sum() == v.events_stratum
            )
            estimates = [
                hrf(r.hr_vs_P1, r.ci_low, r.ci_high) for r in d.iloc[1:].itertuples()
            ]
            a = (
                [pvals(u.p_int_raw, 4), pvals(u.q_bh_p3c_primary)]
                if st.startswith("1_")
                else ["", ""]
            )
            rows.append(
                [
                    sglab(st),
                    pair(v.events_stratum, v.n_stratum),
                    fmt(v.py_stratum),
                    fmt(v.py_stratum / v.n_stratum, 2),
                    *estimates,
                    *a,
                ]
            )
        note = "HRs (95% CIs) are relative to P1 in each stratum. PY denotes person-years and years is the arithmetic mean of observed follow-up. The joint interaction test is shown once per factor. CKM denotes a study proxy. A sparse or empty cell prevented the full CKM interaction and comparisons in the highest category. NE, not estimable."
        if co == "ELSA" and ep == "CMM":
            note += " Among those younger than 60, P3 had no events in 20 participants. The two remaining estimates use 889 participants and 39 events. The full age interaction is not estimable."
        register(
            "S6" + "abcd"[i],
            [
                "Subgroup",
                "Events / N",
                "PY",
                "Years",
                "P2 vs P1",
                "P3 vs P1",
                "P4 vs P1",
                "P int",
                "q",
            ],
            rows,
        )
    modnames = [
        "Age ≥60 vs <60",
        "Women vs men",
        "Urban vs rural",
        "Higher vs lower education",
        "Current vs not current smoking",
        "Diabetes only vs none",
        "Heart disease only vs none",
        "Stroke only vs none",
        "CKM 2 vs 0–1",
        "CKM 3 vs 0–1",
        "One condition vs none",
        "Diabetes vs no diabetes",
    ]
    keys = [
        "Age_ge60_vs_lt60",
        "Female_vs_Male",
        "Urban_vs_Rural",
        "MidHigh_vs_LowEdu",
        "CurrentSmoker_vs_Non",
        "DM_only_vs_0CMD",
        "Heart_only_vs_0CMD",
        "Stroke_only_vs_0CMD",
        "Stage2_vs_Stage0_1",
        "Stage3_vs_Stage0_1",
        "1CMD_vs_0CMD",
        "BaselineDM_vs_NoDM",
    ]
    for j, ep in enumerate(["CMM", "CVD"]):
        rows = []
        for co in CO:
            for k, ((sg, md), d) in enumerate(
                sub("d03b2", cohort=co, endpoint=ep).groupby(
                    ["subgroup", "modifier_contrast"], sort=False
                )
            ):
                rr = []
                for i in [2, 3, 4]:
                    v = one(d, profile_contrast="P" + str(i) + " vs P1")
                    rr.append(
                        hrf(v.interaction_hr_ratio, v.ci_low, v.ci_high)
                        + "\nP "
                        + pvals(v.p_term)
                        if np.isfinite(v.interaction_hr_ratio)
                        else "NE"
                    )
                rows.append([co if not k else "", modnames[keys.index(md)], *rr])
        register(
            "S6" + "ef"[j],
            ["Cohort", "Modifier contrast", "P2 vs P1", "P3 vs P1", "P4 vs P1"],
            rows,
        )
    rows = []
    for co in CO:
        for idx, (en, nm) in enumerate(zip(ENDS, ELAB)):
            v = base(co, en)
            comp = (
                "—"
                if en == "mortality"
                else intn(v.comp_deaths)
                if co == "CHARLS"
                else "Incomplete"
            )
            rows.append(
                [
                    co if idx == 0 else "",
                    nm,
                    pair(v.events, v.n),
                    f"{float(v.median_obs_fu):.2f} ({v.iqr_obs_fu.replace('-', '–')})",
                    fmt(v.py, 2),
                    fmt(v.ir_1000py, 2),
                    comp,
                    intn(v.censored),
                ]
            )
    register(
        "S7a",
        [
            "Cohort",
            "Outcome",
            "Events / N",
            "Years, median (IQR)",
            "PY",
            "Rate",
            "Competing deaths",
            "Censored",
        ],
        rows,
    )
    rows = []
    for co in CO:
        d = primary(co)
        for k, (st, g) in enumerate(d.groupby("starting_state")):
            v = g.sum(numeric_only=True)
            rows.append(
                [
                    co if k == 0 else "",
                    sglab(st),
                    pair(v.events_cmm, v.n),
                    fmt(v.py),
                    fmt(1000 * v.events_cmm / v.py, 2),
                ]
                + [
                    intn(v[f]) if i != k else "—"
                    for i, f in enumerate(
                        ["n_2nd_DM", "n_2nd_Heart", "n_2nd_Stroke", "n_Simul_Dual"], 1
                    )
                ]
            )
            assert (
                sum(
                    (
                        v[x]
                        for x in [
                            "n_2nd_DM",
                            "n_2nd_Heart",
                            "n_2nd_Stroke",
                            "n_Simul_Dual",
                        ]
                    )
                )
                == v.events_cmm
            )
    register(
        "S7b",
        [
            "Cohort",
            "Starting state",
            "Events / N",
            "PY",
            "Rate",
            "Diabetes",
            "Heart",
            "Stroke",
            "Multiple",
        ],
        rows,
    )
    rows = []
    for j, co in enumerate(CO):
        lst = (
            [
                ("Primary model", 1),
                ("Alternative medication coding", 2),
                ("Medication unknown as category", 3),
                ("Stratify by starting state", 6),
                ("Common covariates", 7),
                ("First positive visit", 11),
                ("Death at interval start", 12),
                ("Death at interval end", 13),
                ("Strict exit history", 14),
                ("Broader exit history", 15),
            ]
            if not j
            else [
                ("Primary model", 1),
                ("Alternative medication coding", 2),
                ("Medication unknown as category", 3),
                ("Omit alcohol intake", 5),
                ("Stratify by starting state", 7),
                ("First positive visit", 11),
                ("Withdraw disputed diagnoses", 12),
                ("Disputed diagnoses unknown", 14),
                ("Follow-up through wave 9", 15),
                ("Fixed CHARLS scaling", 16),
                ("Independent ELSA clustering", 17),
            ]
        )
        for i, (name, sid) in enumerate(lst):
            v = sens(co, sid)
            vals = []
            for pr in PRO[1:]:
                a = sens(co, sid, pr)
                vals.append(hrf(a.hr, a.ci_lo, a.ci_hi))
            rows.append(
                [
                    co if not i else "",
                    name,
                    pair(v.events_total_model, v.n_total_model),
                    *vals,
                ]
            )
    register(
        "S7c",
        ["Cohort", "Specification", "Events / N", "P2 vs P1", "P3 vs P1", "P4 vs P1"],
        rows,
    )
    rows = []
    for co in CO:
        for i, (prefix, lab) in enumerate(
            [
                ("01_", "Primary"),
                ("02_", "Stratify by disease state"),
                (
                    "04_",
                    "Also stratify by "
                    + ("education" if co == "CHARLS" else "alcohol use"),
                ),
            ]
        ):
            v = one("r04", cohort=co, family="1_*", remediation_model=prefix + "*")
            rows.append(
                [
                    co if i == 0 else "",
                    lab,
                    ci(v),
                    pvals(v.zph_profile_3df_p, 4),
                    pvals(v.zph_global_p, 4),
                ]
            )
    register(
        "S7d",
        [
            "Cohort",
            "Cox specification",
            "P4 vs P1, HR (95% CI)",
            "Profile P",
            "Global P",
        ],
        rows,
    )
    rows = []
    for i, (co, sp) in enumerate(
        [
            ("CHARLS", "FineGray_Model3_Primary"),
            ("ELSA", "CauseSpecific_Model3_W5W6"),
            ("ELSA", "FineGray_Model3_W5W6"),
        ]
    ):
        d = sub("b05a", med_rule_family="1*", model_spec=sp)
        rows.append(
            [
                co,
                "Cause-specific" if i == 1 else "Fine–Gray",
                pair(d.events.sum(), d.n.sum()),
                intn(d.comp_deaths.sum()),
            ]
            + [hrf(v.shr, v.ci_lo, v.ci_hi) for v in d.iloc[1:].itertuples()]
        )
    register(
        "S7e",
        ["Cohort", "Model", "Events / N", "Deaths", "P2 vs P1", "P3 vs P1", "P4 vs P1"],
        rows,
    )


def s8910():
    rows = []
    methods = {
        "M3_Clinical_Base": "M3",
        "M3_plus_Profiles": "M3 + profiles",
        "M3_plus_5Axes_Cont": "M3 + five measures",
        "M3_plus_Conv_HbA1c_FPG_BMI": "M3 + routine measures",
        "M3_Conv_plus_Profiles": "M3 + routine + profiles",
    }

    def delta(v, l, u):
        return f"{v:+.4f} ({l:+.4f}, {u:+.4f})".replace("-", "−")

    for co, ep in itertools.product(CO, ["CMM", "CVD"]):
        for j, (key, nm) in enumerate(methods.items()):
            r = pm(co, ep, key)
            diff = (
                delta(r.delta_c_vs_M3, r.delta_c_vs_M3_ci_low, r.delta_c_vs_M3_ci_high)
                if j
                else "Reference"
            )
            rows.append(
                [
                    co + " " + ep if j == 0 else "",
                    nm,
                    pair(r.events, r.n),
                    hrf(r.c_index, r.c_ci_low, r.c_ci_high, 4),
                    diff,
                ]
            )
    register(
        "S8a",
        [
            "Population",
            "Predictors",
            "Events / N",
            "Harrell C (95% CI)",
            "ΔC vs M3 (95% CI)",
        ],
        rows,
    )
    rows = []
    for co, ep in itertools.product(CO, ["CMM", "CVD"]):
        for j, (key, nm) in enumerate(list(methods.items())[:4]):
            if ep == "CVD" and co == "ELSA":
                r = one(
                    addfile("elsa_shortwin_cvd_calibration_brier"),
                    model=key,
                    cv_mode="LockedCHARLS_Proj",
                )
                events, death = (r.events_by_t4y, r.deaths_by_t4y)
            else:
                r = pred(co, ep, key)
                events, death = (r.events_by_t, r.deaths_by_t)
            rows.append(
                [
                    co + " " + ep if not j else "",
                    nm,
                    pair(events, r.n),
                    intn(death),
                    fmt(r.obs_ipcw_risk * 100, 2),
                    fmt(r.mean_pred_cif * 100, 2),
                    fmt(r.oe_ratio, 3),
                    fmt(r.cal_slope, 3),
                    fmt(r.ipcw_brier, 5),
                ]
            )
    register(
        "S8b",
        [
            "Population",
            "Model",
            "Events / N",
            "Deaths",
            "Obs. %",
            "Pred. %",
            "O/E",
            "Slope",
            "Brier",
        ],
        rows,
    )
    rows = []
    for e in ["CMM", "CVD"]:
        for j, (key, lab) in enumerate(
            [
                ("LockedCHARLS_Proj", "Local scaling, CHARLS centers"),
                ("Internal_Refit", "ELSA refit"),
                ("FullyLockedCHARLS_M2", "CHARLS equation, scaling and centers"),
            ]
        ):
            r = pm("ELSA", e, "M3_plus_Profiles", mode=key)
            rows.append(
                [
                    e if j == 0 else "",
                    lab,
                    fmt(r.c_index, 4),
                    delta(
                        r.delta_c_vs_M3, r.delta_c_vs_M3_ci_low, r.delta_c_vs_M3_ci_high
                    ),
                ]
            )
    register(
        "S8c", ["Outcome", "Profile assignment in ELSA", "C", "ΔC vs M3 (95% CI)"], rows
    )
    rows = []
    for co in CO:
        r = oneadj(co)
        rows.append(
            [
                "Overall",
                co,
                "CMM, all profiles",
                3,
                pvals(r.wald3_p_raw, 6),
                pvals(r.family_adj_p_or_q, 6),
            ]
        )
    for co in CO:
        r = oneadj(co)
        for j in range(2, 5):
            rows.append(
                [
                    "Contrasts",
                    co,
                    f"CMM, P{j} vs P1",
                    1,
                    pvals(r[f"P{j}_p_raw"], 6),
                    pvals(r[f"P{j}_q_bh6_py"], 6),
                ]
            )
    for co in CO:
        for k, r in enumerate(ENDS[1:], 1):
            if co == "ELSA" and k == 5:
                continue
            x = base(co, r)
            rows.append(
                [
                    "Secondary",
                    co,
                    ELAB[k],
                    3,
                    pvals(x.wald3_p, 5),
                    pvals(x.q_bh_secondary_family, 5),
                ]
            )
    for r in tab("d01g").itertuples():
        rows.append(
            [
                "Paired",
                r.cohort,
                r.endpoint
                + (
                    " transition groups"
                    if r.test_type.startswith("Transition")
                    else " prior given current"
                ),
                3,
                pvals(r.p_raw, 5),
                pvals(r.q_bh_p3a, 5),
            ]
        )
    register("S9a", ["Family", "Cohort", "Question", "df", "Raw P", "BH q"], rows)
    labels = {
        "Age_Group": "Age",
        "Sex": "Sex",
        "Residence": "Residence",
        "Education": "Education",
        "Current_Smoking": "Current smoking",
        "Baseline_Start4": "Four starting states",
        "CKM_Proxy": "Three CKM strata",
        "Baseline_Diabetes_A": "Baseline diabetes",
        "Age_Group_ExclP3_Restricted": "Age, excluding P3",
        "Baseline_CMD_0vs1_Nested": "Zero vs one condition",
        "CKM_Proxy_Stage01_vs_Stage2_Restricted": "CKM 0–1 vs 2",
    }
    for i, ep in enumerate(["CMM", "CVD"]):
        rows = []
        for r in sub("d03b", endpoint=ep).itertuples():
            rows.append(
                [
                    r.cohort,
                    labels[r.subgroup],
                    pair(r.events_model, r.n_model),
                    str(int(r.wald_df)) if pd.notna(r.wald_df) else "NE",
                    pvals(r.p_int_raw, 4),
                    pvals(r.q_bh_p3c_primary, 4) if r.in_primary_P3C_fdr else "—",
                    pvals(r.q_bh_p3c_incl_nested, 4),
                ]
            )
        register(
            "S9" + "bc"[i],
            ["Cohort", "Factor", "Events / N", "df", "Raw P", "Main q", "Expanded q"],
            rows,
        )
    rows = []
    types = {
        "1": "No CMD to one",
        "S": "No CMD to ≥2 at one visit",
        "2": "No CMD to death",
        "3": "First CMD to CMM",
        "3f": "First CMD to CMM, delayed entry",
        "4": "First CMD to death",
        "5": "Baseline CMM to death",
    }
    for co in CO:
        for i, (k, nm) in enumerate(types.items()):
            d = multi(co, k)
            v = d.iloc[0]
            rows.append(
                [
                    co if not i else "",
                    nm,
                    pair(v.events_total, v.n_at_risk),
                    fmt(v.py_total),
                ]
                + [
                    hrf(r.hr_vs_P1, r.ci_low, r.ci_high)
                    for r in d.iloc[1:].itertuples()
                ]
                + [
                    pvals(v.overall_wald_p, 4),
                    "—" if k == "3f" else pvals(v.q_bh_p3b, 4),
                ]
            )
    register(
        "S10",
        [
            "Cohort",
            "Pathway",
            "Events / N",
            "PY",
            "P2 vs P1",
            "P3 vs P1",
            "P4 vs P1",
            "P",
            "q",
        ],
        rows,
    )
    rows = []
    sm = addfile("spline_summary")
    for r in sm.itertuples():
        rows.append(
            [
                r.cohort,
                r.endpoint,
                LAB[AX.index(r.axis)],
                ", ".join(
                    (
                        fmt(x, 2)
                        for x in [r.knot1_p05, r.knot2_p35, r.knot3_p65, r.knot4_p95]
                    )
                ),
                pvals(r.overall_p, 4),
                pvals(r.overall_q_bh20, 4),
                pvals(r.nonlin_p, 4),
                pvals(r.nonlin_q_bh20, 4),
            ]
        )
    register(
        "S11a",
        [
            "Cohort",
            "Outcome",
            "Measure",
            "Knots (SD units)",
            "Overall P",
            "Overall q",
            "Nonlinear P",
            "Nonlinear q",
        ],
        rows,
    )
    rows = []
    df = addfile("spline_per_sd_hr")
    for co, ep, axis in itertools.product(CO, ["CMM", "CVD"], AX):
        z = [co, ep, LAB[AX.index(axis)]]
        for m in ["Single_Axis_M3", "Simultaneous_5Axes_M3"]:
            v = one(df, cohort=co, endpoint=ep, axis=axis, model_type=m)
            z.extend([hrf(v.hr_per_sd, v.ci_low, v.ci_high), pvals(v.q_bh20, 4)])
        rows.append(z)
    register(
        "S11b",
        [
            "Cohort",
            "Outcome",
            "Measure",
            "Single HR (95% CI)",
            "q",
            "Joint HR (95% CI)",
            "q",
        ],
        rows,
    )


def additional_tables():
    def interval(r, k):
        return hrf(r[k], r[k + "_lo"], r[k + "_hi"])

    def signed4(x):
        return (f"{x:+.5f}" if 0 < abs(x) < 0.00005 else f"{x:+.4f}").replace("-", "−")

    df = pd.read_csv(STATS / "state_standardization.csv")
    rows = []
    for i, r in df.iterrows():
        rows.append(
            [
                r.profile,
                pair(r.events, r.n),
                interval(r, "crude"),
                interval(r, "standardized"),
                interval(r, "standardized_difference") if i else "Ref.",
            ]
        )
    register(
        "S12a",
        [
            "Profile",
            "Events / N",
            "Observed % (95% CI)",
            "Standardized % (95% CI)",
            "Difference vs P1, pp (95% CI)",
        ],
        rows,
    )
    wt = pd.read_csv(STATS / "same_sample_weights.csv")
    rows = []
    labs = {
        "eligible_unweighted": "Unweighted",
        "original": "Blood weights",
        "capped": "Capped weights",
    }
    for co in CO:
        g = wt[wt.cohort.eq(co)]
        assert g.method.tolist() == list(labs)
        assert g.n.nunique() == g.events.nunique() == 1
        for i, (_, r) in enumerate(g.iterrows()):
            rows.append(
                [
                    co if not i else "",
                    labs[r.method],
                    pair(r.events, r.n),
                    f"{r.ess:,.0f}",
                    *[ci(r, j) for j in (2, 3, 4)],
                ]
            )
    register(
        "S12b",
        ["Cohort", "Weighting", "Events / N", "Effective N", "P2 vs P1", "P3 vs P1", "P4 vs P1"],
        rows,
    )
    df = pd.read_csv(STATS / "exploratory_contrasts.csv")
    rows = []
    for j, r in enumerate(df.itertuples()):
        rows.append(
            [
                r.cohort if j % 2 == 0 else "",
                r.contrast,
                pair(r.events, r.n),
                hrf(r.hr, r.lo, r.hi),
                f"{r.p:.5f}",
                f"{r.q_bh4:.5f}",
            ]
        )
    register(
        "S12c",
        ["Cohort", "Contrast", "Events / N", "HR (95% CI)", "Raw P", "BH q"],
        rows,
    )
    df = pd.read_csv(STATS / "routine_increment.csv")
    rows = []
    for r in df.itertuples():
        rows.append(
            [
                r.cohort + " " + r.endpoint,
                pair(r.events, r.n),
                f"{r.c_routine:.4f}",
                f"{r.c_profiles:.4f}",
                f"{signed4(r.delta)} ({signed4(r.lo)}, {signed4(r.hi)})",
            ]
        )
    register(
        "S12d",
        [
            "Population",
            "Events / N",
            "C, routine",
            "C, + profiles",
            "ΔC vs routine (95% CI)",
        ],
        rows,
    )


def build():
    main_tables()
    s123()
    s45()
    s67()
    s8910()
    additional_tables()
    assert len(tables) == 42


if __name__ == "__main__":
    build()
