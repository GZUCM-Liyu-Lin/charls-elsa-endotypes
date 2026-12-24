# Five-axis physiological profiles and cardiometabolic multimorbidity

This release reconstructs the revised CHARLS and ELSA cohort analyses. It uses authorized survey releases, including a prepared longitudinal CHARLS panel. The source package contains no interview records, individual predictions, manuscript or correspondence. The software license in `LICENSE` applies to code. Each cohort retains its own data access conditions.

## Multiplicity adjustment in v2.0.0

The updated analysis applies Benjamini–Hochberg adjustment at a 5% false discovery rate separately within three existing families. Table S9a reports the two overall CMM tests and the six comparisons against P1. Table S12c reports the four exploratory comparisons of P4 against P2 and P3. See `cmm_bh.csv` and `exploratory_contrasts.csv` in the analysis output. The adjustment changed after preliminary results were reviewed. Cohorts, models, hazard ratios, pointwise intervals and raw P values are unchanged. Figure S3C now shows retention percentages to one decimal place.

## Running the analysis

Use Python 3.12 and R with the survival package. The reference installation used Windows, Python 3.12.7, R 4.6.1, survival 3.8-6 and Arial. Use short, separate directories for the code, licensed inputs and each fresh run. Keep all run directories outside a version-controlled project.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
Rscript --vanilla -e "print(packageVersion('survival'))"
.\.venv\Scripts\python.exe reproduce.py --raw D:\data\study --out D:\analysis\check --check-only
.\.venv\Scripts\python.exe reproduce.py --raw D:\data\study --out D:\analysis\run1 --jobs 5
```

If Rscript is outside the system search path, pass `--rscript "C:\path\to\Rscript.exe"` to both calls. On a Unix-like system, use `python3.12` to create the environment and `.venv/bin/python` in place of the Windows executable. The full Windows route is the reference implementation. The additional platforms have not been tested.

`requirements-lock.txt` pins the full working environment. The shorter `requirements.txt` specifies the direct dependencies. Run from a new environment. The survival library used here, lifelines 0.30.3, declares a dependency on pandas below version 3. The lock uses pandas 2.3.3. System-wide scientific Python environments may contain incompatible installed versions.

`--check-only` checks the software, filenames, required panel fields and archive members, then records an input manifest. It uses a different output folder from the analysis. Byte-level differences from the licensed reference releases are listed in `private/input_differences.json`. Recompressed archives may differ in bytes. Verify release equivalence when this list is nonempty. Use the same releases to reproduce the numerical reference checks.

`--jobs` controls the number of independent Python processes, from 1 through 6. Each uses a single numerical thread. Run without Python optimization flags so that all checks execute. `--preview` creates lower-resolution previews after the full statistical work. Omit it to produce and verify the publication files. `run_all.py` is an alias for the same command.

## Inputs and provenance

Read `INPUTS.md` for all 20 source files and the panel contract. The program searches the input tree by exact basename and rejects conflicting duplicate files. It does not download data or connect to a repository. It requires no old fitted model, profile assignment, study-specific intermediate risk set, frozen figure, or table of prior estimates. The input checksums in `release_inputs.json` are for verification only. The constants in `validate.py` serve as regression tests. Neither supplies values to an estimator or a figure.

## Cohorts and analytic sequence

1. `baseline.py`, `eligibility.py` and `derive_profiles.py` identify adults aged at least 45 years at CHARLS wave 3 or ELSA wave 4, assess cancer history, apply cohort-specific fasting, assay and physical-measurement rules, and derive the five measures. Profile construction does not require a later visit or a complete set of model covariates. The broader ELSA HbA1c sample is a separate sensitivity analysis.
2. The four-profile solution uses within-sex standardization, clipping at ±4 SD and seed 42. CHARLS centers are projected after local scaling in ELSA. Independent ELSA clustering and fully fixed CHARLS scaling are separate comparisons. K from 2 through 6, bootstrap reassignment, PCA and overlap diagnostics are regenerated. The question of a unique optimal number of clusters remains open.
3. `baseline_states.py` and `clocks.py` rebuild disease and treatment histories and the event clocks. Diabetes at baseline uses history, treatment or HbA1c ≥6.5%. The alternative adding fasting glucose ≥126 mg/dL is a sensitivity analysis. Nonfatal events are dated halfway between the last negative and first positive assessments. In CHARLS, the primary history uses live interviews. The ELSA primary analysis retains prior reports, with alternative dispute rules examined separately.
4. `cohort_rules.py` and `outcomes.py` form an endpoint-specific clinical sample with positive observation time, known eligibility, covariates and sampling unit. Crude, M1, M2 and M3 use the same records within each endpoint. CMM distinguishes no disease, diabetes only, heart disease only and stroke only. Cases require at least two different conditions. P1 is the reference.
5. `cmm.py`, `checks_cox.py`, `competing.py` and the two R scripts check the primary models, proportional hazards and competing events. Cox models use Efron ties and community or household sandwich variances. R checks use the same records and also examine near ties. The primary regression implementation supplies the reported HRs and adjusted tests. Differences in tie and covariance implementations can produce small differences in standard errors between software packages.
6. Annual CHARLS cumulative incidence uses a grouped Aalen–Johansen update. Times are rounded to ten decimal places in years to remove floating-point noise. All events through the cutoff are included. Numbers at risk refer to the instant just before the cutoff. Censoring follows events at tied times. Python and R independently estimate each of the 40 profile-by-time-by-event points. R supplies community-clustered, pointwise log–log confidence intervals. There is no random shifting of times. The clinical Cox time columns retain their original precision.
7. `transitions.py`, `paired.py` and `multistate.py` apply the same profile equations at both visits. The paired analysis starts at the second assessment, with the outcome excluded at that visit. Cumulative exclusion of earlier discordant reports is a sensitivity analysis. Progression after a first diagnosis starts at the reporting visit and requires further observable follow-up. The timing audit in `timing.py` counts recalled reports. It does not estimate neurological incidence.
8. `selection.py`, `blood_weights.py`, `age_pressure.py`, `continuous.py` and `subgroups.py` cover selection, blood weights, clustering without individual measures, flexible adjustment, continuous associations and interaction families. The selection table uses harmonized fair or poor health, codes 4 and 5 on the excellent-to-poor scale, and 0–20 word recall. The additional G12 diabetes analysis counts positive evidence at two or more waves using the same observed wave items as the endpoint process. It is a supplementary diagnostic and requires subsequent observation.
9. `prediction.py` and `short_window.py` produce grouped five-fold out-of-fold predictions. Full follow-up discrimination and short-window calibration answer separate questions. Long-term ELSA nonfatal models do not assume complete mortality data. Competing-death calibration in ELSA uses waves 5–6 and clips observation time at four years. All time through wave 6 is tabulated separately. Differences in C are paired estimates before rounding.
10. `results.py`, `paper_tables.py`, `figure_data.py`, `label_values.py`, `companion_plots.py` and `Replot/` build the tables, plotted values, dynamic numerical annotations and figures. Confidence limits are formatted from estimates at working precision. Tiny numerical differences in large person-year totals are removed before display. Every clinical sample, figure input and plot is generated anew.

## Additional analyses in the revised release

After the original testing families are evaluated, `robustness.py` reads the same restricted risk sets. These post hoc comparisons are separate from the original two overall and six P1-reference tests. They neither relabel participants nor redefine eligibility for the primary analyses.

- `state_standardization.csv` gives six-year CHARLS CMM cumulative incidence by profile. Use each profile's four state-specific Aalen–Johansen estimates and the four starting-state proportions in all 8,358 clinical-model participants. Differences versus P1 are in percentage points. The 2,000 percentile bootstrap replicates sample whole communities with replacement, hold the profile assignments fixed and re-estimate the target proportions. Seed 20261221. Standardization is limited to the starting condition and is separate from sampling weights. `state_checks.R` independently verifies both sets of risks.
- `same_sample_weights.csv` contains Model 3 hazard ratios and pointwise 95% confidence intervals for P2, P3 and P4 versus P1. Table S12b (`publication/Aggregates/Table_S12b.csv`) reports these three contrasts under unweighted, original and capped weights among the same positive-weight participants in each cohort. The unweighted row here uses the eligible subset. The unweighted row of `blood_weights.csv` uses the full cohort. Figures 6E and S1C illustrate P4 versus P1.
- `elsa_fasting_protocol.csv` compares the survey fasting flag in older participants and those with diabetes treatment. These overlapping groups are defined using core age and reported treatment.
- `exploratory_contrasts.csv` reports P4 versus P2 and P4 versus P3 from Model 3 using its full cluster-robust covariance matrix. The four additional comparisons have their own Benjamini–Hochberg (BH) false discovery rate adjustment. The pointwise intervals are not simultaneous intervals. The comparisons were selected during revision and are exploratory.
- `cumulative_profile_test.csv` repeats the three-degree-of-freedom test of prior profile conditional on current profile and clinical factors, separately within the stricter cumulative-history risk sets for CMM and CVD. The original eight-test family and its adjustment are unchanged.
- `routine_increment.csv` uses paired differences in out-of-fold concordance for adding profiles after HbA1c, fasting glucose and BMI are already included in Model 3. The comparison differs from the common clinical reference in Table S8a.
- `finegray_check.csv` reports a separate survival::finegray and clustered coxph check. The Python sensitivity model uses 0.5-year updates to extended risk-set weights, a floor of 0.05 for the censoring survival and a weight ratio bounded between 0.05 and 5. The R check uses event-time weighting and records results both with and without near-tie correction. The primary Cox models are unchanged.

The published display tables for the additional checks are S5b and S12a–d. Figure 6E and Figure S1C include the same-sample comparison. Figure S4D displays crude and standardized six-year incidence. Figure S5C displays the cumulative history test. A separate horizontal graphical abstract is rendered in 920 by 300 pixel PNG and editable SVG formats under `publication/journal/`. It is a size adaptation of the original three-part graphical abstract.

## Outputs and safeguards

| Path in the run directory | Contents |
|---|---|
| `private/` | Restricted participant-level intermediates, event clocks, temporary model frames, model logs and input manifest. Keep private. |
| `results/risk_set_flow.csv` | Exclusions, model denominators, events and person-years for each cohort and outcome. Empty competing-death cells indicate an inapplicable or incompletely covered comparison. |
| `results/paired_followup.csv` and `mortality_covered_windows.csv` | Paired and short-window denominators with explicitly defined time origins and truncation. |
| `results/` | Aggregate models, sensitivity analyses and checks. Review small cells against each data agreement before disclosure. |
| `publication/Aggregates/` | The four main and 38 supplementary tables, in display order. |
| `publication/Replot/` | Self-contained drawing code, computed display data, labels and rendered scatter layers. |
| `publication/finalfigs/` | Graphical abstract, six main and six supplementary figures as TIFF, PNG, PDF and SVG. |
| `publication/companion/` | Four supporting plots for concordance, retention, near-threshold glycemia and PCA dispersion. |
| `versions.json` and `checksums.json` | Imported package versions and file-integrity checks. |

Analysis stages stop on mismatches. The clock scenarios are in `private/pre2b/P2B_02a_unit_tests_21_scenarios.csv`. The numerical checks run independently of the estimators. `results/cross_checks.json` records person-level agreement tests without identifiers. `results/publication_check.json` records the numerical checks against rendered charts. A complete run requires these checks, a zero process exit status and `checksums.json`. The checksums identify files from a particular run. Compare statistical values and displayed tables across platforms, since fonts, PDF metadata and numerical libraries may affect bytes.

Only the revised analyses are in scope. The historical submission, correspondence, Word files and licensed data are excluded. No publishing operation is part of the program.
