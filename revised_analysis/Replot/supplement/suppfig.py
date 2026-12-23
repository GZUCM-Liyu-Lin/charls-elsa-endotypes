from panels import *
import json
from pathlib import Path

caption_values = json.loads(
    (Path(__file__).resolve().parents[1] / "labels.json").read_text(encoding="utf8")
)


def s1():
    init("FigureS1", 411)
    panel(4, 8, "A", "Selection into the baseline samples")
    for j, co in enumerate(CO):
        x0 = 4 + 257 * j
        d = sub("cR11_01", cohort=co, stage_comparison=["1_*", "1a_*"][j])
        text(x0, 26, co, 7.7, "left", D[j], True)
        text(
            x0 + 46,
            26,
            [
                caption_values["ch_excluded"],
                caption_values["el_excluded"],
            ][j],
            6.8,
        )
        xx = axisx(
            x0 + 96, 37, 115, 126, -0.55, 0.55, [-0.5, -0.25, 0, 0.25, 0.5], 0, False
        )
        for ii, v in enumerate([-0.1, 0.1]):
            line(xx(v), 37, xx(v), 163, LINE, 0.45, ":")
        for i, (k, lab) in enumerate(
            [
                ("Age (", "Age"),
                ("Female", "Female"),
                ("Tertiary education", "Tertiary education"),
                ("Married", "Married or partnered"),
                ("Household wealth", "Household wealth"),
                ("Fair or poor", "Fair or poor health"),
                ("ADL", "ADL limitation"),
                ("IADL", "IADL limitation"),
                (
                    "Word recall",
                    "Word recall",
                ),
                ("Proxy", "Proxy interview"),
                ("Baseline heart", "Heart disease"),
                ("Baseline stroke", "Stroke"),
            ]
        ):
            v = one(d, variable=k + "*").smd_inc_vs_exc
            y = 42 + i * 10.45
            text(x0 + 1, y, lab, 6.8)
            line(xx(0), y, xx(v), y, C[j], 0.82)
            dot(xx(v), y, C[j], 3.8, SE[j])
            end(x0 + 241, y, sig(v, 4), 6.45, D[j])
        mid(x0 + 153, 183, "Standardized difference, included minus excluded", 6.4, L)
    panel(4, 205, "B", "ELSA · Profile assignment by measurement and sample")
    arms = tab("cR11_04a").iloc[:5]
    for j, (x, l) in enumerate(
        zip(
            [5, 138, 196, 250, 321, 440],
            [
                "Profile definition",
                "Baseline N",
                "Changed (%)",
                "ARI",
                "Events / N",
                "Group 4 vs 1, HR (95% CI)",
            ],
        )
    ):
        text(x, 221, l, 6.65, "left" if j == 0 else "center", L, True)
    xf = axisx(367, 229, 65, 66, 0.8, 8, [1, 2, 4, 8])
    for i, (_, r) in enumerate(arms.iterrows()):
        y = 235.5 + i * 13.2
        if i % 2 == 0:
            rect(4, y - 6.35, 508, 12.9, ALT)
        text(
            6,
            y,
            [
                "HGI, projected",
                "HGI, refitted",
                "HbA1c, refitted",
                "HbA1c, expanded, projected",
                "HbA1c, expanded, refitted",
            ][i],
            6.65,
        )
        mid(138, y, num(caption_values["main_n" if i < 3 else "expansion_n"]), 6.7)
        if i > 0:
            rect(166, y - 2.7, 0.79 * r.migration_pct_vs_prev, 5.4, blend(B2, 0.62))
            end(225, y, f"{r.migration_pct_vs_prev:.2f}", 6.65)
        else:
            mid(196, y, "—")
        mid(250, y, f"{r.ari_vs_prev_arm:.3f}" if i else "—", 6.7)
        mid(321, y, f"{num(r.events)} / {num(r.n)}", 6.8)
        ci(xf, y, *arr(r), B2, SE[1])
        mid(474, y, hrf(*arr(r)), 6.5)
    mid(
        258,
        313,
        caption_values["assignment_note"],
        6.55,
        L,
    )
    panel(
        4,
        333,
        "C",
        "CMM associations in the same participants with positive blood-sample weights",
    )
    for j, co in enumerate(CO):
        x = 5 + j * 256
        d = sub("same_sample_weights", cohort=co)
        text(x, 348, co, 7.3, "left", D[j], True)
        mid(x + 90, 348, "Effective N", 6.45, L, True)
        mid(x + 205, 348, "P4 vs P1, HR (95% CI)", 6.45, L, True)
        xf = axisx(x + 114, 354, 46, 38, 0.5, 5.5, [0.5, 1, 2, 4])
        for i, r in enumerate(d.itertuples()):
            y = 361 + i * 12
            text(x, y, ["Unweighted", "Original weights", "Capped at 1st/99th"][i], 6.4)
            mid(x + 90, y, f"{r.ess:,.0f}", 6.55)
            ci(xf, y, r.hr, r.lo, r.hi, C[j], SE[j], hollow=i == 0)
            mid(x + 205, y, labelhr(r.hr, r.lo, r.hi), 6.7)
    save()


def s2():
    init("FigureS2", 370)
    panel(4, 8, "A", "ELSA · Projection versus independent clustering")
    m = sub("a09", crosstab="ELSA_M1_LocalProj_x_M3_DeNovo")[
        [f"col_{i}" for i in range(1, 5)]
    ].to_numpy()
    alluvial(9, 42, 216, 116, m, "ELSA", 40, 7, 4.9)
    mid(46, 29, "Projected", 7.3, T, True)
    mid(192, 29, "Local refit", 7.3, T, True)
    mid(379, 26, "Independent ELSA fit", 7.4, T, True)
    v = m / m.sum(1, keepdims=True) * 100
    for j in range(4):
        mid(311 + 42 * j, 42, PRO[j], 7, D[j], True)
        end(284, 59 + 27 * j, PRO[j] + "   n = " + num(m[j].sum()), 6.65, D[j], True)
        for k in range(4):
            col = blend(B1, 0.035 + 0.91 * v[j, k] / 100)
            rect(290 + k * 42, 46 + 27 * j, 42, 27, col, "white", 0.65)
            mid(311 + k * 42, 54 + 27 * j, str(m[j, k]), 7.2, txtcolor(col), j == k)
            mid(311 + k * 42, 65 + 27 * j, f"{v[j, k]:.1f}%", 6.4, txtcolor(col))
    end(284, 42, "Projection", 6.7, T, True)
    mid(
        258,
        174,
        caption_values["agree_long"],
        7.15,
        T,
        True,
    )
    panel(4, 196, "B", "Within-cohort stability", 233)
    panel(254, 196, "C", "Sensitivity to preprocessing and assignment", 255)
    text(5, 215, "Group", 6.6, "left", L, True)
    mid(95, 215, "Bootstrap Jaccard index", 6.55, L, True)
    xx = axisx(40, 225, 110, 84, 0.5, 1, [0.5, 0.6, 0.7, 0.8, 0.9, 1], 1, False)
    for j, co in enumerate(CO):
        mid(180 + 43 * j, 215, co, 6.35, D[j], True)
    q = tab("a08b")
    for i, r in enumerate(q.itertuples()):
        y = 235 + 21 * i
        text(8, y, r.profile, 7.4, "left", D[i], True)
        vals = [tab("a04b").iloc[i].boot_jaccard_median, r.elsa_denovo_boot_jacc_med]
        line(xx(vals[0]), y - 2, xx(vals[1]), y + 2, LINE, 0.85)
        for j, vv in enumerate(vals):
            dot(xx(vv), y + (j - 0.5) * 4, C[j], 4, SE[j])
            mid(180 + 43 * j, y, f"{vv:.3f}", 6.75, D[j])
    mid(117, 334, caption_values["boot_n"], 6.5, L)
    mid(117, 348, caption_values["ari_boot"], 6.9, T, True)
    x = axisx(377, 224, 93, 105, 0, 1, [0, 0.25, 0.5, 0.75, 1], 1, False)
    text(257, 214, "Alternative definition", 6.6, "left", L, True)
    mid(424, 214, "Agreement with reference", 6.5, L, True)
    mid(495, 214, "ARI", 6.6, L, True)
    q0 = tab("a06b")
    q1 = tab("a08")
    for i, (nm, r, j) in enumerate(
        [
            ("No ±4 SD cap", q0.iloc[0], 0),
            ("Broader HGI calibration", q0.iloc[1], 0),
            ("Pooled-sex standardization", q0.iloc[2], 0),
            ("Independent ELSA fit", q1.iloc[0], 1),
            ("Fixed CHARLS parameters", q1.iloc[1], 1),
        ]
    ):
        y = 234 + i * 20
        text(257, y, nm, 6.7)
        rect(x(0), y - 2.8, x(r.ari) - x(0), 5.6, blend(C[j], 0.86))
        mid(495, y, f"{r.ari:.3f}", 6.8, D[j], True)
    dot(270, 353, B1, 4, "o")
    text(276, 353, "CHARLS", 6.6)
    dot(338, 353, B2, 4, "s")
    text(345, 353, "ELSA", 6.6)
    save()


def s3():
    init("FigureS3", 418)
    panel(4, 9, "A", "Proximity to glycemic thresholds before laboratory exclusions")
    kc = [B1, "#A8C2D8", "#E8AC52", "#AC667B", R]
    leg = [
        "Both normal",
        "Intermediate",
        "Near a cutoff",
        "Glucose ≥126 mg/dL only",
        "HbA1c ≥6.5%",
    ]
    for i, x in enumerate([6, 94, 178, 263, 381]):
        rect(x, 21, 6, 6, kc[i])
        text(x + 9, 24, leg[i], 6.65)
    for j, co in enumerate(CO):
        x0 = 6 + 257 * j
        text(x0, 39, co, 7.5, "left", D[j], True)
        end(x0 + 243, 39, "Participants", 6.35, L, True)
        for i, pr in enumerate(PRO):
            dd = sub("cR16_02", cohort=co, denominator="2_*", profile=pr)
            total = dd.n.sum()
            assert total == dd.profile_n.iloc[0]
            y = 53 + 15 * i
            left = x0 + 19
            text(x0, y, pr, 7, "left", D[i], True)
            for g, idx in enumerate([6, 5, 4, 3, 2]):
                cn = dd[dd.glycemic_tier.str.startswith(str(idx) + "_")].n.sum()
                pct = cn / total
                w = 192 * pct
                rect(left, y - 5.7, w, 11.4, kc[g])
                if w >= 20:
                    mid(
                        left + w / 2, y, f"{100 * pct:.1f}%", 6.3, txtcolor(kc[g]), True
                    )
                left += w
            end(x0 + 241, y, num(total), 6.9)
    panel(4, 125, "B", "P4 versus P1 after accounting for baseline glycemia")
    xys = [(5, 0), (262, 1)]
    for x, j in xys:
        co = CO[j]
        text(x, 141, co, 7.3, "left", D[j], True)
        mid(x + 156, 141, "HR (log scale)", 6.65, L, True)
        mid(x + 218, 141, "HR (95% CI)", 6.65, L, True)
        xx = axisx(x + 102, 149, 81, 141, 0.2, 18, [0.25, 0.5, 1, 2, 4, 8, 16])
        for m, ep in enumerate(["diabetes", "cmm"]):
            y0 = 149 + m * 70
            text(x, y0 + 5, ["Diabetes", "CMM"][m], 7, "left", T, True)
            for i, (sid, lab) in enumerate(
                [
                    ("G01_", "History or treatment"),
                    ("G02_", "+ HbA1c (primary)"),
                    ("G03_", "+ survey fasting glucose"),
                    ("G05_", "Primary + glycemic splines"),
                    ("G07_", "Both tests normal"),
                ]
            ):
                r = gs(co, ep, sid)
                y = y0 + 16 + i * 11.6
                text(x + 4, y, lab, 6.55, "left", T, i == 1, 95)
                ci(xx, y, *arr(r), C[j], SE[j], 3.65)
                mid(x + 218, y, hrf(*arr(r)), 6.55, T, i == 1)
    panel(4, 324, "C", "Reclustering after removal of a measure")
    for k, lab in zip(
        [6, 129, 207, 284, 373, 465],
        [
            "Measure omitted",
            "Cohort",
            "ARI",
            "Retention",
            "Contrast",
            "CMM HR (95% CI)",
        ],
    ):
        text(k, 340, lab, 6.75, "left" if k == 6 else "center", L, True)
    for i, (ax2, co) in enumerate(itertools.product(["ePWV", "HGI"], CO)):
        idx = CO.index(co)
        y = 355 + i * 14.3
        if i % 2 == 0:
            rect(4, y - 6.7, 508, 13.4, ALT)
        d = tab("cR13_02a" if i < 2 else "cR16_04a").iloc[idx]
        r = (
            one(
                "cR13_02d",
                cohort=["CHARLS", "ELSA_M1_Local"][idx],
                model_spec="Model3_Primary",
            )
            if i < 2
            else gs(co, "cmm", "G10_No")
        )
        k = 3 if i < 2 else 4
        frac = f"{float(d[f'orig_P{k}_dest_pct_to_C1_C2_C3_C4'].split('/')[k - 1]):.1f}"
        text(6, y, ax2, 7)
        mid(129, y, co, 7, D[idx], True)
        mid(207, y, f"{d.ari_vs_5axis:.3f}", 7)
        mid(284, y, f"P{k} → C{k}   {frac}%", 6.8)
        mid(373, y, f"C{k} vs C1", 6.85)
        mid(465, y, hrf(*arr(r, k)), 7)
    mid(
        258,
        411,
        "C1–C4 denote newly assigned groups matched on the remaining four measures.",
        6.5,
        L,
    )
    save()


def s4():
    init("FigureS4", 518)
    panel(4, 9, "A", "Cause-specific and subdistribution hazard ratios for CMM")
    for j, co in enumerate(CO):
        x0 = 5 + j * 256
        mid(
            x0 + 122,
            27,
            ["CHARLS · Full follow-up", "ELSA · Waves 5–6 only"][j],
            7.35,
            D[j],
            True,
        )
        mid(x0 + 143, 42, "Cause-specific HR", 6.7, L, True)
        mid(x0 + 215, 42, "Fine–Gray SHR", 6.7, L, True)
        xx = axisx(x0 + 27, 50, 75, 65, 0.25, 10, [0.5, 1, 2, 4, 8])
        fg = sub(
            "b05a",
            med_rule_family="1*",
            model_spec=["FineGray_Model3_Primary", "FineGray_Model3_W5W6"][j],
        )
        cs = (
            cmm(co)
            if not j
            else sub(
                "b05a", med_rule_family="1*", model_spec="CauseSpecific_Model3_W5W6"
            )
        )
        for i in range(1, 4):
            y = 50 + (i - 0.5) * 65 / 3
            text(x0 + 3, y, PRO[i], 7.2, "left", D[i], True)
            for k, d in enumerate([cs, fg]):
                rr = one(d, profile=PRO[i])
                v = rr.shr if (j or k) else rr.hr
                ci(
                    xx,
                    y + 5 * k - 2.5,
                    v,
                    rr.ci_lo,
                    rr.ci_hi,
                    C[i],
                    SE[i],
                    3.5,
                    hollow=k == 1,
                )
                mid(x0 + 143 + 72 * k, y, hrf(v, rr.ci_lo, rr.ci_hi), 6.55)
        mid(
            x0 + 126,
            135,
            f"{num(fg.events.sum())} CMM events     {num(fg.comp_deaths.sum())} competing deaths     N = {num(fg.n.sum())}",
            6.75,
            L,
        )
    panel(4, 156, "B", "Sensitivity to event timing, prior diagnoses and adjustment")
    specs = [
        [
            ("Primary model", 1),
            ("Stratify by starting condition", 6),
            ("Shared clinical covariates", 7),
            ("Unknown medication category", 3),
            ("Date at first positive visit", 11),
            ("Death at interval start", 12),
            ("Death at interval end", 13),
            ("Include dated exit diagnoses", 14),
        ],
        [
            ("Primary model", 1),
            ("Stratify by starting condition", 7),
            ("Unknown medication category", 3),
            ("Date at first positive visit", 11),
            ("Withdraw disputed diagnoses", 12),
            ("Disputed histories unknown", 14),
            ("End at wave 9", 15),
            ("Independent clustering", 17),
        ],
    ]
    for j, co in enumerate(CO):
        x0 = 6 + j * 256
        text(x0, 174, co, 7.4, "left", D[j], True)
        mid(x0 + 137, 174, "Events / N", 6.65, L, True)
        mid(x0 + 216, 174, "P4 vs P1 (95% CI)", 6.65, L, True)
        xx = axisx(x0 + 164, 183, 29, 119, 0.75, 6.25, [1, 2, 4])
        for i, (nm, sid) in enumerate(specs[j]):
            y = 190 + i * 14.8
            if i % 2 == 0:
                rect(x0 - 1, y - 7, 249, 14, ALT)
            r = sens(co, sid)
            text(x0 + 1, y, nm, 6.65, "left", T, i == 0, 108)
            mid(x0 + 137, y, f"{num(r.events_total_model)}/{num(r.n_total_model)}", 6.4)
            ci(xx, y, r.hr, r.ci_lo, r.ci_hi, C[j], SE[j], 3.2, 1.25)
            mid(x0 + 221, y, hrf(r.hr, r.ci_lo, r.ci_hi), 6.1, T, i == 0, 55)
    panel(4, 334, "C", "Sensitivity to nonproportional covariate hazards")
    for i, co in enumerate(CO):
        x0 = 4 + i * 256
        text(x0 + 1, 350, co, 7.25, "left", D[i], True)
        mid(x0 + 146, 350, "HR (95% CI)", 6.6, L, True)
        mid(x0 + 199, 350, "Profile P", 6.3, L, True)
        mid(x0 + 233, 350, "Global P", 6.3, L, True)
        for j, (sid, nm) in enumerate(
            [
                ("01", "Primary model"),
                ("02", "Stratify by starting condition"),
                ("04", ["+ education strata", "+ alcohol strata"][i]),
            ]
        ):
            r = one("r04", cohort=co, family="1_*", remediation_model=sid + "*")
            y = 363 + 13 * j
            text(x0 + 2, y, nm, 6.65)
            mid(x0 + 146, y, hrf(*arr(r)), 6.65)
            mid(x0 + 199, y, fmtp(r.zph_profile_3df_p), 6.65)
            mid(x0 + 233, y, fmtp(r.zph_global_p), 6.65)
    mid(
        258,
        400,
        "Panel C gives P4 versus P1 and rank-time proportional hazards tests. Panels A and B use logarithmic axes.",
        6.45,
        L,
    )
    panel(
        4, 417, "D", "CHARLS  ·  Six-year CMM incidence by baseline disease composition"
    )
    mid(25, 435, "Profile", 6.8, L, True)
    mid(122, 435, "Cumulative incidence (%)", 6.8, L, True)
    mid(263, 435, "Observed", 6.8, L, True)
    mid(340, 435, "Standardized", 6.8, L, True)
    mid(452, 435, "Std. difference vs P1 (pp)", 6.8, L, True)
    xx = axisx(57, 443, 136, 54, 0, 23, [0, 5, 10, 15, 20], None, False, fs=6.25)
    for i, r in enumerate(tab("state_standardization").itertuples()):
        yy = 450 + 13.15 * i
        mid(25, yy, r.profile, 7.05, D[i], True)
        ci(xx, yy - 2.25, r.crude, r.crude_lo, r.crude_hi, C[i], "o", 3.2, 1.1, True)
        ci(
            xx,
            yy + 2.25,
            r.standardized,
            r.standardized_lo,
            r.standardized_hi,
            C[i],
            "s",
            3.2,
            1.1,
        )
        mid(263, yy, f"{r.crude:.2f}%", 6.7, T, False)
        mid(340, yy, f"{r.standardized:.2f}%", 6.7, T, True)
        delta = (
            "Reference"
            if not i
            else hrf(
                r.standardized_difference,
                r.standardized_difference_lo,
                r.standardized_difference_hi,
            )
        )
        mid(452, yy, delta, 6.65, T, i == 3)
    dot(226, 435, L, 3.4, "o", True)
    dot(305, 435, L, 3.4, "s")
    mid(
        332,
        508,
        "Common distribution of starting conditions. Differences in percentage points (pp) with 95% CIs.",
        6.2,
        L,
    )
    save()


def s5():
    init("FigureS5", 429)
    panel(4, 9, "A", "Who completed a second assessment?")
    for j, co in enumerate(CO):
        x = 6 + 256 * j
        f0 = sub("d01a", cohort=co)
        f0 = f0.iloc[[0, 1, 2, 3, 4, 5] if j == 0 else [0, 3, 1, 2, 4, 5]]
        assert f0.iloc[1].n == [1633, 463][j] and f0.iloc[3].n == [486, 464][j]
        n = f0.n.sum()
        text(x, 25, co, 7.6, "left", D[j], True)
        end(
            x + 243,
            25,
            ["W1 to W3", "W2 to W4"][j] + f"    Initial N = {num(n)}",
            6.8,
            L,
        )
        nms = [
            "Two usable visits",
            "No blood or nurse assessment",
            "Incomplete or nonfasting",
            "No second interview",
            "Known death",
            "Cancer or unknown history",
        ]
        for i, r in enumerate(f0.itertuples()):
            y = 42 + 12 * i
            text(x, y, nms[i], 6.6, "left", T, i == 0)
            rect(x + 105, y - 2.9, 80, 5.8, GRID)
            rect(
                x + 105, y - 2.9, 80 * r.n / n / 0.6, 5.8, C[j] if not i else "#8EA7B6"
            )
            end(x + 244, y, f"{num(r.n)} ({100 * r.n / n:.1f}%)", 6.55, T, i == 0)
    panel(4, 125, "B", "Earlier and current profiles in the paired samples")
    for j, co in enumerate(CO):
        x = 6 + j * 256
        mid(x + 113, 141, co + " · Current profile", 7.45, D[j], True)
        mat = genmat(co)
        left = x + 52
        for i in range(4):
            mid(left + 38 * i + 19, 156, PRO[i], 7, D[i], True)
            end(left - 5, 173 + i * 20, PRO[i], 7, D[i], True)
            for k in range(4):
                frac = mat[i, k] / mat[i].sum()
                col = blend(C[j], 0.025 + frac)
                rect(left + 38 * k, 163 + i * 20, 38, 20, col, "white", 0.6)
                mid(
                    left + 38 * k + 19,
                    173 + i * 20,
                    f"{mat[i, k]:,}",
                    7,
                    txtcolor(col),
                    k == i,
                )
            mid(x + 225, 173 + i * 20, f"{mat[i, i] / mat[i].sum():.1%}", 6.7, T)
        mid(x + 225, 153, "Same\nprofile", 6.4, L, True)
        mid(x + 14, 203, "Earlier profile", 6.75, L, True, rot=90)
        mid(
            x + 128,
            254,
            "Rows show the earlier assignment. Shading reflects row shares.",
            6.2,
            L,
        )
    panel(4, 276, "C", "Earlier profile conditional on current profile")
    end(511, 276, "CMM · Model 3", 7, L, True)
    for j, co in enumerate(CO):
        x = 5 + j * 256
        text(x + 2, 293, co, 7.45, "left", D[j], True)
        mid(x + 77, 293, "Events / N", 6.65, L, True)
        mid(x + 211, 293, "HR (95% CI)", 6.65, L, True)
        xx = axisx(x + 107, 301, 69, 57, 0.25, 5, [0.5, 1, 2, 4])
        d = sub(
            "d01e",
            cohort=co,
            endpoint="CMM",
            spec="Primary_M3",
            term_block="Prior_Profile_Given_Current",
        )
        for i, r in enumerate(d.itertuples()):
            y = 308 + i * 14.2
            if i % 2:
                rect(x + 1, y - 6.7, 247, 13.5, ALT)
            text(x + 3, y, PRO[i] + " earlier", 6.75, "left", D[i], True)
            mid(x + 77, y, str(int(r.events_level)) + " / " + num(r.n_level), 6.6)
            if i:
                ci(xx, y, r.hr, r.ci_low, r.ci_high, C[i], SE[i])
            mid(
                x + 211,
                y,
                "Reference" if not i else hrf(r.hr, r.ci_low, r.ci_high),
                6.55,
            )
        lab = []
        for sid in ["Primary_M3", "SurvIPW_M3"]:
            m = one("d01e2", cohort=co, endpoint="CMM", spec=sid)
            lab.append(f"{m.prior_added_wald_p:.3f}")
        mid(
            x + 126,
            384,
            "Joint P = " + lab[0] + "     Reassessment IPW P = " + lab[1],
            6.7,
            D[j],
            True,
        )
        stricter = one("cumulative_profile_test", cohort=co, endpoint="CMM")
        mid(
            x + 126,
            398,
            f"Cumulative history   {int(stricter.events):,} / {int(stricter.n):,}     Joint P = {stricter.joint_p:.3f}",
            6.65,
            L,
        )
    mid(
        258,
        415,
        "The outcome clock begins at the second assessment. Repeated measurements were unavailable for participants who died earlier.",
        6.5,
        L,
    )
    save()


def s6():
    init("FigureS6", 554)
    draw_curves("ELSA", 8)
    panel(4, 146, "B", "ELSA · CMM associations by clinical subgroup")
    for i in range(1, 4):
        xx = 339 + i * 43
        line(xx - 5, 146, xx + 5, 146, C[i], 0.85)
        dot(xx, 146, C[i], 3, "o")
        text(xx + 7, 146, PRO[i], 6.8, "left", D[i], True)
    bot = sgforest("ELSA", 168, 15.6)
    mid(
        258,
        bot + 21,
        "The axis is truncated at 0.22 and 25. Arrows indicate intervals beyond these limits. Full intervals are given in the adjacent columns.",
        6.55,
        L,
    )
    mid(
        258,
        bot + 33,
        caption_values["young_note"],
        6.55,
        L,
    )
    panel(
        4,
        bot + 56,
        "C",
        "Full and exploratory interaction tests for CMM in both cohorts",
    )
    for i, (co, basek) in enumerate(zip(CO, [4, 262])):
        x = basek
        text(x + 2, bot + 73, co, 7.3, "left", D[i], True)
        mid(x + 170, bot + 73, "df", 6.6, L, True)
        mid(x + 197, bot + 73, "P", 6.6, L, True)
        mid(x + 233, bot + 73, "q", 6.6, L, True)
        for j, (nm, k) in enumerate(
            [
                ("Four starting conditions", "Baseline_Start4"),
                ("Three CKM proxy strata", "CKM_Proxy"),
                ("Zero vs one condition", "Baseline_CMD_0vs1_Nested"),
                ("CKM 0–1 vs 2 only", "CKM_Proxy_Stage01_vs_Stage2_Restricted"),
            ]
        ):
            v = oneint(co, "CMM", k)
            y = bot + 87 + 13 * j
            text(x + 2, y, nm + (" (exploratory)" if j >= 2 else ""), 6.7)
            mid(x + 170, y, str(int(v.wald_df)) if np.isfinite(v.wald_df) else "—", 6.8)
            mid(x + 197, y, fmtp(v.p_int_raw, 4), 6.65)
            mid(
                x + 233,
                y,
                fmtp(v.q_bh_p3c_primary if j < 2 else v.q_bh_p3c_incl_nested),
                6.65,
            )
    mid(
        258,
        546,
        caption_values["interaction_q"],
        6.5,
        L,
    )
    save()


if __name__ == "__main__":
    for plot in [s1, s2, s3, s4, s5, s6]:
        plot()
