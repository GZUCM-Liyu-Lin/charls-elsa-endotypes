# Authorized inputs

Obtain each release through the applicable data custodian. The code needs one authorized input tree. Names are case sensitive on some systems. Keep the CHARLS archives intact and the ELSA Stata files extracted. Duplicate basenames are allowed when the files are byte-identical. Data rights and consent remain governed by the cohort providers.

## CHARLS

| File | Use |
|---|---|
| `charls.dta` | The prepared CHARLS longitudinal panel based on Harmonized CHARLS D. Uses interviews from waves 1–3, including the linked fasting and blood variables. See the panel contract below. |
| `H_CHARLS_D_Data.dta` | Harmonized CHARLS D, wide file. Disease histories, treatment, educational attainment, dates, functional and recall items and household variables. |
| `CHARLS2013_Dataset.zip` | Wave 2 raw health history. Requires `Health_Status_and_Functioning.dta`. |
| `CHARLS2015r.zip` | Wave 3 raw health and sample information, including treatment routing and proxy response. |
| `CHARLS2018r.zip` | Wave 4 live-interview outcomes, dates and vital status. |
| `CHARLS2020r.zip` | Wave 5 live-interview outcomes, dates, vital status and `Exit_Module.dta`. |
| `CHARLS_W6.zip` | Wave 6. Health modules from the 2021, 2022 and 2023 folders and `CHARLS-W6-2023/Sample_Infor.dta`. Match response year to the sample record. |

The two files named `charls.dta` and `H_CHARLS_D_Data.dta` serve different purposes. Renaming the wide file does not provide the laboratory data. The study used an existing authorized long panel. Acquiring that panel or its equivalent fields is a prerequisite. The code does not reconstruct assay measurements that the data provider has not supplied.

### Long-panel contract

One interview row per 12-digit harmonized `ID` and `wave`. String identifiers retain leading zeroes. The first three waves contain 17,708, 18,612 and 21,097 interviews before application of the study criteria. Interview order is increasing harmonized ID within each wave for deterministic resampling. Use missing values for unavailable observations.

| Required names | Meaning |
|---|---|
| `ID`, `wave`, `communityID`, `iwy`, `iwm` | Harmonized interview key, community cluster, year and month |
| `age`, `gender`, `edu`, `rural`, `marry`, `smoken`, `drinkl` | Panel age in years, female 0 or male 1, education 1–4, rural residence, married or partnered, current smoking and past-year drinking. The last four are binary. The analyses prefer harmonized education when observed. |
| `diabe`, `hearte`, `stroke`, `kidneye`, `cancre`, `memrye`, `hibpe`, `dyslipe` | Panel history indicators. The disease algorithms also use the original questionnaire and treatment data. A missing history is not a negative answer. |
| `systo`, `diasto`, `lgrip`, `rgrip`, `mheight`, `mwaist`, `bmi` | Blood pressure in mmHg, grip strength in kg, height in metres, waist in cm and BMI in kg/m² |
| `adlab_c`, `iadl`, `total_cognition` | Activity limitation counts and the panel cognition score used in the timing audit. Selection comparisons use harmonized 0–20 recall in both cohorts. |
| `bl_fasting`, `bl_glu`, `bl_hbalc`, `bl_cho`, `bl_hdl`, `bl_ldl`, `bl_tg`, `bl_crp`, `bl_crea`, `bloodweight` | 1 indicates fasting. Glucose, total cholesterol, HDL, LDL, triglycerides and creatinine use mg/dL, HbA1c uses %, CRP uses mg/L. The panel spells the HbA1c column `bl_hbalc` with a lowercase letter l. The positive blood-sample weight is used only for the weighting checks. |

The analytic variables and their transformations are defined in `baseline.py`, `eligibility.py`, `baseline_states.py`, `clocks.py` and `transitions.py`. The Harmonized CHARLS self-rating field `r3shlt` and Harmonized ELSA `r4shlt` both code excellent through poor from 1 to 5. The differently ordered panel field `srh` is not used for this comparison.

### Optional narrow-panel adapter

`panel_adapter.py` demonstrates which columns are taken directly from the wide file and which require an authorized supplementary extract. If the original panel is available, the following round-trip test writes a restricted fields CSV and reconstructs a 40-column panel from it and the wide file. It requires exact agreement across all 57,417 wave 1–3 interviews in the reference release.

```bash
python panel_adapter.py --harmonized H_CHARLS_D_Data.dta --source-panel charls.dta --out private_roundtrip
```

If the custodian can provide the same supplementary fields in long form, use the alternative command below. The exact CSV header is given by `FIELDS` in `panel_adapter.py`.

```bash
python panel_adapter.py --harmonized H_CHARLS_D_Data.dta --fields authorized_fields.csv --out private_long
```

Use one copy of `charls.dta` in the input tree. The rebuilt Stata file has different file-level checksums from the full panel. The adapter checks membership and storage precision. The full study reference checks still apply. Keep the adapter directory, the CSV and its Stata output private.

## ELSA

| File | Use |
|---|---|
| `h_elsa_g3.dta` | Harmonized ELSA G3, including core age, previous history, dates, covariates, household clusters and short-window mortality |
| `wave_1_core_data_v3.dta` | Baseline history reconstruction |
| `wave_2_core_data_v4.dta` | Baseline history and earlier paired assessment |
| `wave_2_nurse_data_v2.dta` | Earlier paired blood and physical measurements |
| `wave_3_elsa_data_v4.dta` | Prior and intervening history |
| `wave_4_elsa_data_v3.dta` | Core baseline interview, treatment routing and prior history |
| `wave_4_nurse_data.dta` | Baseline nurse measurements, fasting eligibility and blood weight |
| `wave_5_elsa_data_v4.dta` | Nonfatal outcomes within the mortality-covered period |
| `wave_6_elsa_data_v2.dta` | Nonfatal outcomes within the mortality-covered period |
| `wave_7_elsa_data.dta` | Later nonfatal outcomes |
| `wave_8_elsa_data_eul_v2.dta` | Later nonfatal outcomes |
| `wave_9_elsa_data_eul_v2.dta` | Later nonfatal outcomes |
| `wave_10_elsa_data_eul_v4.dta` | Final nonfatal assessment and disputed history |

ELSA uses `idauniq` as the participant key. Store the files with their original numeric and missing-value codes. The 8,628 nurse-age denominator includes one participant below 45 at the core interview. This participant enters neither profile set. Baseline time is the later of the core and nurse assessments.

## Special calendar and data-handling details

`lunar_months.py` contains calendar-month start dates and lengths for regular lunar months in 2010–2024, derived from the .NET Chinese lunisolar calendar. Only regular lunar months were needed for the observed CHARLS exit records. The table is calendar metadata. It contains no participant records.

Keep originals read-only. Any new analysis output is separate from the source files. The code does not assign data access rights, acquire records, publish files or submit an article.
