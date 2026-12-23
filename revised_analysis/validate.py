import csv
import math
from pathlib import Path
import argparse


def validate(out):
    checks = []

    def check(name, where, expect):
        with (out / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            hits = [
                row
                for row in csv.DictReader(f)
                if all(row[k] == v for k, v in where.items())
            ]
        if len(hits) != 1:
            raise RuntimeError(
                f"Expected one row in {name} for {where}, got {len(hits)}"
            )
        for k, (expected, digits) in expect.items():
            x = float(hits[0][k])
            if not math.isfinite(x) or f"{x:.{digits}f}" != f"{expected:.{digits}f}":
                raise ValueError((name, where, k, x, expected))
            checks.append((name, k))

    def hr(h, l, u):
        return dict(P4_hr=(h, 2), P4_lo=(l, 2), P4_hi=(u, 2))

    check("agreement", {}, dict(n=(3281, 0), agreement_n=(2772, 0), ari=(0.633, 3)))
    check("profiles", dict(cohort="CHARLS", profile="P3"), dict(mean_sbp=(139.8, 1)))
    check(
        "glycemia_sensitivity",
        dict(
            cohort="CHARLS", endpoint="diabetes", sensitivity_id="G03_CritB_PlusFPG126"
        ),
        hr(2.57, 1.85, 3.59),
    )
    check(
        "glycemia_sensitivity",
        dict(
            cohort="CHARLS", endpoint="cmm", sensitivity_id="G06a_CMM_BaseDMFree_CritA"
        ),
        hr(1.64, 1.14, 2.36),
    )
    for j, c in enumerate(["CHARLS", "ELSA"]):
        check("bootstrap", dict(cohort=c), dict(ari_median=([0.889, 0.854][j], 3)))
        check(
            "cmm_bh",
            dict(cohort=c),
            dict(
                n=([8358, 2551][j], 0),
                events=([798, 184][j], 0),
                bh_overall=([0.0034, 0.0005][j], 4),
                P2_bh=([0.0025, 0.0368][j], 4),
                P3_bh=([0.0756, 0.5124][j], 4),
                P4_bh=([0.0104, 0.0025][j], 4),
                **hr(*[(1.48, 1.13, 1.96), (2.55, 1.47, 4.42)][j]),
            ),
        )
        check(
            "blood_weights",
            dict(cohort=c, method="original"),
            dict(
                n=([8247, 2415][j], 0),
                ess=([2650, 2096][j], 0),
                **hr(*[(1.01, 0.60, 1.72), (2.60, 1.42, 4.76)][j]),
            ),
        )
        check(
            "blood_weights",
            dict(cohort=c, method="capped"),
            dict(
                ess=([5486, 2122][j], 0),
                **hr(*[(1.36, 0.98, 1.90), (2.65, 1.45, 4.82)][j]),
            ),
        )
        check(
            "glycemia_sensitivity",
            dict(
                cohort=c,
                endpoint="cmm",
                sensitivity_id="G11_No_HGI_4Axis_Plus_RCS4_HbA1c_FPG",
            ),
            hr(*[(1.45, 1.11, 1.91), (2.42, 1.37, 4.28)][j]),
        )
        check(
            "paired_joint_tests",
            dict(cohort=c, endpoint="cmm", test="earlier_given_current"),
            dict(p=([0.890, 0.899][j], 3)),
        )
        check(
            "subgroups",
            dict(
                cohort=c,
                endpoint="CMM",
                profile="P4",
                subgroup="Baseline_Start4",
                stratum="1_0CMD",
            ),
            dict(hr_vs_P1=([1.93, 3.18][j], 2)),
        )
        check("competing", dict(cohort=c, profile="P4"), dict(shr=([1.49, 2.53][j], 2)))
        check(
            "axis_correlations",
            dict(cohort=c, first="whtr", second="hgs_bmi"),
            dict(spearman_r=([-0.51, -0.31][j], 2)),
        )
        for model, expected in [
            ("M3_Clinical_Base", [0.8110, 0.7728]),
            ("M3_plus_Profiles", [-0.0005, 0.0081]),
            ("M3_plus_Conv_HbA1c_FPG_BMI", [0.0019, 0.0145]),
        ]:
            check(
                "prediction_concordance",
                dict(
                    cohort=c,
                    endpoint="CMM",
                    window="Full_FU",
                    model=model,
                    cv_mode=["Internal_Refit", "LockedCHARLS_Proj"][j],
                ),
                {
                    "c_index" if model == "M3_Clinical_Base" else "delta_c_vs_M3": (
                        expected[j],
                        4,
                    )
                },
            )
    check(
        "spline_per_sd_hr",
        dict(
            cohort="ELSA", endpoint="CMM", model_type="Single_Axis_M3", axis="hgs_bmi"
        ),
        dict(
            hr_per_sd=(0.78, 2), q_bh20=(0.0045, 4), ci_low=(0.67, 2), ci_high=(0.90, 2)
        ),
    )
    check(
        "spline_summary",
        dict(cohort="ELSA", endpoint="CMM", axis="hgs_bmi"),
        dict(overall_q_bh20=(0.0025, 4), nonlin_q_bh20=(0.0402, 4)),
    )
    check(
        "elsa_cvd_4y_calibration",
        dict(cv_mode="LockedCHARLS_Proj", model="M3_Clinical_Base"),
        dict(n=(2214, 0), events_by_t4y=(157, 0)),
    )
    for j, level in enumerate(("P1", "P2", "P3", "P4")):
        check(
            "charls_cif",
            dict(profile=level, event_type="CMM_Incident", time_yr="6"),
            dict(cif_pct=([4.10, 8.20, 10.79, 18.97][j], 2)),
        )
        check(
            "charls_cif",
            dict(profile=level, event_type="Competing_Death", time_yr="6"),
            dict(cif_pct=([3.63, 4.41, 16.75, 11.20][j], 2)),
        )
    check(
        "glycemia_sensitivity",
        dict(cohort="ELSA", sensitivity_id="G12_Diabetes_RepeatedConfirm_ge2Waves"),
        dict(n=(2436, 0), events=(100, 0)),
    )
    print(len(checks), "aggregate reference checks passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    validate(p.parse_args().out)
