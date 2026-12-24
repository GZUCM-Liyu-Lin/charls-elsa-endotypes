# Five-axis physiological profiles and cardiometabolic multimorbidity

This repository contains the analysis code for a study of baseline physiological profiles, four-year transitions and subsequent cardiometabolic multimorbidity in CHARLS and ELSA.

## Revised analysis

**Use [version 2.0.0](https://github.com/GZUCM-Liyu-Lin/charls-elsa-endotypes/releases/tag/v2.0.0) to reproduce the revised results.** The [standalone ZIP](https://github.com/GZUCM-Liyu-Lin/charls-elsa-endotypes/releases/download/v2.0.0/CHARLS_ELSA_revised_analysis_v2.0.0.zip) contains only the revised analysis. If you clone the whole repository, start in [`revised_analysis/`](revised_analysis/).

1. Obtain the authorized survey files listed in [`INPUTS.md`](revised_analysis/INPUTS.md), including the linked CHARLS panel or equivalent authorized fields.
2. Install the Python dependencies and the R `survival` package using the [setup guide](revised_analysis/README.md#running-the-analysis).
3. Run `reproduce.py` with `--check-only` to verify the inputs. Choose a new empty output directory for the complete run. Keep all survey records and run directories outside this repository.

The standard run exports Table S12b with P2, P3 and P4 versus P1 for the same positive-weight participants under all three weighting specifications. Figures 6E and S1C display the P4 contrast.

The revised workflow constructs an analysis sample for each outcome. It distinguishes four starting disease states and begins follow-up for paired analyses at the second assessment. It generates the estimates, tables and figures from the same cohort definitions.

Version 2.0.0 applies Benjamini–Hochberg adjustment separately to the two overall CMM tests, the six comparisons with P1 and the four exploratory direct contrasts. The [earlier analysis](https://github.com/GZUCM-Liyu-Lin/charls-elsa-endotypes/tree/ac096de25e0b828f0ecef64e338bdc622c953348/revised_analysis) is preserved in the commit history.

### Selected reproducibility checks

| Analysis | Source and output |
| --- | --- |
| Four-axis profiles without estimated pulse wave velocity | [`age_pressure.py`](revised_analysis/age_pressure.py) computes the two ELSA projections and an independent ELSA refit for Table S4a. The projections use the same CHARLS centers. The source of the HGI equation and sex-specific scaling differs. |
| Earlier profile given the current profile | [`robustness.py`](revised_analysis/robustness.py) repeats the conditional test under cumulative disease-history exclusions in Table S5b. |
| Six-year cumulative incidence | [`state_checks.R`](revised_analysis/state_checks.R) independently checks the observed estimates and the estimates standardized for the starting disease distribution in Table S12a. |
| Blood-sample weights, profile contrasts and incremental discrimination | [`robustness.py`](revised_analysis/robustness.py) produces the comparisons in Tables S12b–d. |

## Original submission

The [original submission](https://github.com/GZUCM-Liyu-Lin/charls-elsa-endotypes/tree/original-submission) is preserved for reference. The root-level `config.py`, `run_all.py`, `requirements.txt` and the `src/` directory belong to that version. They implement earlier eligibility and outcome definitions. Use the revised workflow above for current estimates.

## Data access

Survey records are available separately through [CHARLS](https://charls.pku.edu.cn/) and the [UK Data Service, ELSA study 5050](https://datacatalogue.ukdataservice.ac.uk/studies/study/5050). The [MIT license](LICENSE) applies to the code. The data providers set their own access and redistribution conditions.
