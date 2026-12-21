from study import REV, raw
import os
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import statsmodels.api as sm


def norm_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace("\\.0$", "", regex=True).str.strip().str.zfill(12)


def norm_prof(s: pd.Series) -> pd.Series:
    return s.map(
        {
            1: "P1",
            2: "P2",
            3: "P3",
            4: "P4",
            "1": "P1",
            "2": "P2",
            "3": "P3",
            "4": "P4",
            "P1": "P1",
            "P2": "P2",
            "P3": "P3",
            "P4": "P4",
        }
    )


def strict_3state(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    return pd.Series(
        np.where(num.isin([0, 1]), num.astype(float), np.nan), index=s.index
    )


def timing_availability():
    p2a = pd.read_csv(
        REV / "phase2a/individual_records/charls_phase2a_clustered.csv",
        low_memory=False,
    )
    p2a["ID"] = norm_id(p2a["ID"])
    p2a = p2a.set_index("ID")
    p2b = pd.read_csv(
        REV / "pre2b/individual_records/charls_p2b_modeling_9925.csv", low_memory=False
    )
    p2b["ID"] = norm_id(p2b["ID"])
    p2b = p2b.set_index("ID")
    df = p2b.copy()
    for c in ["total_cognition", "adlab_c", "iadl"]:
        if c not in df.columns and c in p2a.columns:
            df[c] = p2a[c].reindex(df.index)
    df["prof"] = norm_prof(df["profile_p4"])
    h_fp = raw("H_CHARLS_D_Data.dta")
    h = pd.read_stata(
        h_fp,
        columns=["ID", "r1memrye", "r2memrye", "r3memrye", "r3iwy"],
        convert_categoricals=False,
    )
    h["ID"] = norm_id(h["ID"])
    h = h.drop_duplicates("ID").set_index("ID")
    df = df.join(h, how="left")
    w3_zip = raw("CHARLS2015r.zip")
    with ZipFile(w3_zip) as z:
        w3h = pd.read_stata(
            BytesIO(z.read("Health_Status_and_Functioning.dta")),
            columns=[
                "ID",
                "da007_12_",
                "zda007_12_",
                "da007_w2_1_12_",
                "da007_w2_2_12_",
                "proxy",
            ],
            convert_categoricals=False,
        )
        w3h["ID"] = norm_id(w3h["ID"])
        w3h = w3h.drop_duplicates("ID").set_index("ID")
        w3s = pd.read_stata(
            BytesIO(z.read("Sample_Infor.dta")),
            columns=["ID", "iyear", "imonth"],
            convert_categoricals=False,
        )
        w3s["ID"] = norm_id(w3s["ID"])
        w3s = w3s.drop_duplicates("ID").set_index("ID")
    w3_mem_pos = (
        w3h["da007_12_"].eq(1)
        | w3h["da007_w2_2_12_"].eq(1)
        | w3h["zda007_12_"].eq(1) & w3h["da007_w2_1_12_"].eq(1)
        | ~w3h["zda007_12_"].eq(1) & w3h["da007_w2_1_12_"].eq(2)
    )
    df["w3_raw_mem_pos"] = w3_mem_pos.reindex(df.index).fillna(False).astype(int)
    df["w3_any_mem_pos"] = (df["w3_raw_mem_pos"].eq(1) | df["r3memrye"].eq(1)).astype(
        int
    )
    df["w3_proxy"] = w3h["proxy"].reindex(df.index)
    df["w3_iyear"] = (
        pd.to_numeric(w3s["iyear"], errors="coerce")
        .reindex(df.index)
        .fillna(df["r3iwy"])
        .fillna(2015.0)
    )
    w5_zip = raw("CHARLS2020r.zip")
    with ZipFile(w5_zip) as z:
        w5h = pd.read_stata(
            BytesIO(z.read("Health_Status_and_Functioning.dta")),
            columns=[
                "ID",
                "da003_12_",
                "da002_12_",
                "da003_13_",
                "xchrodistype_12_",
                "xchrodistype_13_",
            ],
            convert_categoricals=False,
        )
        w5h["ID"] = norm_id(w5h["ID"])
        w5h = w5h.drop_duplicates("ID").set_index("ID")
    w5_mem_pos = w5h["da003_12_"].eq(1) | w5h["da002_12_"].isin([1, 2, 3])
    df["w5_mem_merged_pos"] = w5_mem_pos.reindex(df.index, fill_value=False).astype(int)
    w6_zip = raw("CHARLS_W6.zip")
    im_codes = [3, 4, 5, 6]
    surg_codes = [8, 9]
    care_cols = ["ec001", "ec004"]
    for p in (1, 2, 3):
        care_cols.extend([f"ec017_{p}__s{c}" for c in im_codes])
        care_cols.extend([f"ec018_{p}__s{c}" for c in surg_codes])
    h_cols = [
        "ID",
        "proxy",
        "da011_12_",
        "da012_12_",
        "da016_1_12_",
        "da016_2_12_",
        "da011_13_",
        "da012_13_",
        "da016_1_13_",
        "da016_2_13_",
        "da028_7_",
        "da031_8_",
        "da139",
    ]
    with ZipFile(w6_zip) as z:
        si = pd.read_stata(
            BytesIO(z.read("CHARLS-W6-2023/Sample_Infor.dta")),
            columns=["ID", "res_wave", "iyear", "imonth", "died"],
            convert_categoricals=False,
        )
        si["ID"] = norm_id(si["ID"])
        si = si.drop_duplicates("ID").set_index("ID")
        h_list, c_list = ([], [])
        for yr in (2021, 2022, 2023):
            hd = pd.read_stata(
                BytesIO(z.read(f"CHARLS-W6-{yr}/Health_Status_and_Functioning.dta")),
                columns=h_cols,
                convert_categoricals=False,
            )
            hd["ID"] = norm_id(hd["ID"])
            hd["file_year"] = yr
            h_list.append(hd)
            with pd.io.stata.StataReader(
                BytesIO(z.read(f"CHARLS-W6-{yr}/Health_Care_Insurance.dta")),
                convert_categoricals=False,
            ) as rdr:
                avail = set(rdr.variable_labels().keys())
                use_c = [c for c in ["ID", *care_cols] if c in avail]
                cd = rdr.read(columns=use_c)
            cd["ID"] = norm_id(cd["ID"])
            cd["file_year"] = yr
            c_list.append(cd)
    health = (
        pd.concat(h_list, ignore_index=True)
        .set_index("ID")
        .join(si[["res_wave", "iyear", "died"]], how="inner")
    )
    health = health[(health["died"] == 0) & (health["file_year"] == health["res_wave"])]
    health = health[~health.index.duplicated()]
    care = (
        pd.concat(c_list, ignore_index=True)
        .set_index("ID")
        .join(si[["res_wave", "died"]], how="inner")
    )
    care = care[(care["died"] == 0) & (care["file_year"] == care["res_wave"])]
    care = care[~care.index.duplicated()]
    df["w6_in_sample_info"] = df.index.isin(si.index).astype(int)
    df["w6_died_si"] = si["died"].reindex(df.index)
    df["w6_alive_health"] = df.index.isin(health.index).astype(int)
    df["w6_proxy"] = health["proxy"].reindex(df.index)
    df["w6_iyear"] = pd.to_numeric(health["iyear"], errors="coerce").reindex(df.index)
    for tag, code in [("dem", 12), ("atr", 13)]:
        df[f"w6_{tag}_raw"] = pd.to_numeric(
            health[f"da011_{code}_"], errors="coerce"
        ).reindex(df.index)
        df[f"w6_{tag}_da012"] = pd.to_numeric(
            health[f"da012_{code}_"], errors="coerce"
        ).reindex(df.index)
        df[f"w6_{tag}_yr"] = pd.to_numeric(
            health[f"da016_1_{code}_"], errors="coerce"
        ).reindex(df.index)
        df[f"w6_{tag}_age"] = pd.to_numeric(
            health[f"da016_2_{code}_"], errors="coerce"
        ).reindex(df.index)
        df[f"w6_{tag}"] = np.where(
            df[f"w6_{tag}_raw"].eq(1),
            1.0,
            np.where(df[f"w6_{tag}_raw"].eq(2), 0.0, np.nan),
        )
    df["w6_dem_atr"] = np.where(
        df["w6_dem"].eq(1) | df["w6_atr"].eq(1),
        1.0,
        np.where(df["w6_dem"].eq(0) & df["w6_atr"].eq(0), 0.0, np.nan),
    )
    df["w6_da139"] = pd.to_numeric(health["da139"], errors="coerce").reindex(df.index)
    df["w6_heart_attack"] = np.where(
        health["da028_7_"].reindex(df.index).eq(1),
        1.0,
        np.where(health["da028_7_"].reindex(df.index).eq(2), 0.0, np.nan),
    )
    hosp_valid = care["ec001"].isin([1, 2])
    cm_dept = pd.Series(False, index=care.index)
    card_dept = pd.Series(False, index=care.index)
    for p in (1, 2, 3):
        for c in im_codes:
            col = f"ec017_{p}__s{c}"
            if col in care.columns:
                cm_dept |= care[col].eq(c)
                if c == 3:
                    card_dept |= care[col].eq(c)
        for c in surg_codes:
            col = f"ec018_{p}__s{c}"
            if col in care.columns:
                cm_dept |= care[col].eq(c)
                if c == 8:
                    card_dept |= care[col].eq(c)
    df["w6_cm_hosp"] = pd.Series(
        np.where(hosp_valid, np.where(care["ec001"].eq(1) & cm_dept, 1.0, 0.0), np.nan),
        index=care.index,
    ).reindex(df.index)
    df["w6_card_hosp"] = pd.Series(
        np.where(
            hosp_valid, np.where(care["ec001"].eq(1) & card_dept, 1.0, 0.0), np.nan
        ),
        index=care.index,
    ).reindex(df.index)
    cog_ok = df[["total_cognition", "age", "edu_cat"]].dropna().copy()
    X_cog = sm.add_constant(
        pd.DataFrame(
            {
                "age": cog_ok["age"],
                "edu2": (cog_ok["edu_cat"] == 2).astype(float),
                "edu3": (cog_ok["edu_cat"] == 3).astype(float),
            }
        )
    )
    ols_cog = sm.OLS(cog_ok["total_cognition"], X_cog).fit()
    resid_cog = cog_ok["total_cognition"] - ols_cog.predict(X_cog)
    p10_cut = float(np.percentile(resid_cog, 10.0))
    df["w3_low10_cog"] = (resid_cog < p10_cut).reindex(df.index)

    def classify_timing(r, tag: str) -> str:
        if r[f"w6_{tag}"] != 1.0:
            return "Not_Positive"
        yr = r[f"w6_{tag}_yr"]
        ag = r[f"w6_{tag}_age"]
        w3y = r["w3_iyear"]
        w3a = r["age"]
        valid_yr = pd.notna(yr) and 1920 <= yr <= 2024
        valid_ag = pd.notna(ag) and 1 <= ag <= 110
        if valid_yr:
            if yr < w3y:
                return "1_Clearly_Pre_W3_Year"
            elif yr == w3y:
                return "2_Same_Year_As_W3_Ambiguous"
            else:
                return "4_Clearly_Post_W3_Year"
        elif valid_ag:
            if ag < np.floor(w3a) - 1:
                return "1_Clearly_Pre_W3_Age"
            elif ag <= np.ceil(w3a):
                return "3_Age_Interval_Spanning_W3"
            else:
                return "4_Clearly_Post_W3_Age"
        return "5_Timing_Missing_or_Invalid"

    df["dem_timing"] = df.apply(lambda r: classify_timing(r, "dem"), axis=1)
    df["atr_timing"] = df.apply(lambda r: classify_timing(r, "atr"), axis=1)

    def comb_timing(r) -> str:
        if r["w6_dem_atr"] != 1.0:
            return "Not_Positive"
        ts = [x for x in [r["dem_timing"], r["atr_timing"]] if x != "Not_Positive"]
        if any((x.startswith("1_") for x in ts)):
            return "1_Clearly_Pre_W3"
        if any((x.startswith("2_") for x in ts)):
            return "2_Same_Year_As_W3_Ambiguous"
        if any((x.startswith("3_") for x in ts)):
            return "3_Age_Interval_Spanning_W3"
        if all((x.startswith("4_") for x in ts)):
            return "4_Clearly_Post_W3"
        return "5_Timing_Missing_or_Invalid"

    df["dem_atr_timing"] = df.apply(comb_timing, axis=1)
    audit_rows = []
    tot = len(df)
    died_pre_w6 = df["died_any"].eq(1) | df["w6_died_si"].eq(1)
    alive_w6 = df["w6_alive_health"].eq(1)
    ltfu_no_w6 = ~alive_w6 & ~died_pre_w6
    audit_rows.append(
        {
            "section": "1_Cohort_Attrition_to_W6",
            "outcome": "All_Neuro",
            "category": "CHARLS_Phase2A_Training_N",
            "n": tot,
            "pct": 100.0,
            "note": "Locked W3 age>=45 cancer-free 5-axis cohort",
        }
    )
    audit_rows.append(
        {
            "section": "1_Cohort_Attrition_to_W6",
            "outcome": "All_Neuro",
            "category": "Died_Before_or_By_W6",
            "n": int(died_pre_w6.sum()),
            "pct": float(died_pre_w6.mean() * 100),
            "note": "Unobserved for W6 cross-sectional neuro items (severe survivor selection)",
        }
    )
    audit_rows.append(
        {
            "section": "1_Cohort_Attrition_to_W6",
            "outcome": "All_Neuro",
            "category": "LTFU_or_Not_Interviewed_W6",
            "n": int(ltfu_no_w6.sum()),
            "pct": float(ltfu_no_w6.mean() * 100),
            "note": "Alive/unknown vital status without W6 health interview",
        }
    )
    audit_rows.append(
        {
            "section": "1_Cohort_Attrition_to_W6",
            "outcome": "All_Neuro",
            "category": "Alive_Interviewed_W6_Health",
            "n": int(alive_w6.sum()),
            "pct": float(alive_w6.mean() * 100),
            "note": f"Of whom proxy==1: {int((alive_w6 & df['w6_proxy'].eq(1)).sum())}; self-report proxy==0/2: {int((alive_w6 & ~df['w6_proxy'].eq(1)).sum())}",
        }
    )
    audit_rows.append(
        {
            "section": "2_Baseline_W3_Confounders_in_9925",
            "outcome": "All_Neuro",
            "category": "W3_Merged_Memory_Disease_Pos",
            "n": int(df["w3_any_mem_pos"].sum()),
            "pct": float(df["w3_any_mem_pos"].mean() * 100),
            "note": "W3 merged item (Alzheimer/brain atrophy/Parkinson combined)",
        }
    )
    audit_rows.append(
        {
            "section": "2_Baseline_W3_Confounders_in_9925",
            "outcome": "All_Neuro",
            "category": "W3_Baseline_Stroke_Pos",
            "n": int(strict_3state(df["base_stroke_contemp"]).eq(1).sum()),
            "pct": float(strict_3state(df["base_stroke_contemp"]).eq(1).mean() * 100),
            "note": "Vascular dementia/post-stroke atrophy confounder",
        }
    )
    audit_rows.append(
        {
            "section": "2_Baseline_W3_Confounders_in_9925",
            "outcome": "All_Neuro",
            "category": "W3_Bottom10pct_AgeEdu_Cognition",
            "n": int(df["w3_low10_cog"].eq(True).sum()),
            "pct": float(df["w3_low10_cog"].eq(True).mean() * 100),
            "note": f"Valid W3 cognition N={len(cog_ok)}; missing cognition N={int(df['total_cognition'].isna().sum())}",
        }
    )
    audit_rows.append(
        {
            "section": "2_Baseline_W3_Confounders_in_9925",
            "outcome": "All_Neuro",
            "category": "W6_da012_12_and_da012_13_NonMissing",
            "n": int(
                df["w6_dem_da012"].notna().sum() + df["w6_atr_da012"].notna().sum()
            ),
            "pct": 0.0,
            "note": "0/9925 have prior-wave comparison (da012) because W6 newly split dementia (12) and brain atrophy (13) from W3/W5 merged item!",
        }
    )
    for out_nm, col_bin, col_tim in [
        ("W6_Dementia_da011_12", "w6_dem", "dem_timing"),
        ("W6_BrainAtrophy_da011_13", "w6_atr", "atr_timing"),
        ("W6_Combined_DemOrAtr", "w6_dem_atr", "dem_atr_timing"),
    ]:
        valid_n = int(df[col_bin].notna().sum())
        pos_m = df[col_bin].eq(1.0)
        pos_n = int(pos_m.sum())
        audit_rows.append(
            {
                "section": "3_W6_Case_Counts_and_Timing",
                "outcome": out_nm,
                "category": "Valid_Answered_W6",
                "n": valid_n,
                "pct": float(valid_n / tot * 100),
                "note": f"Positive={pos_n} ({pos_n / valid_n * 100:.2f}% of W6 respondents)",
            }
        )
        audit_rows.append(
            {
                "section": "3_W6_Case_Counts_and_Timing",
                "outcome": out_nm,
                "category": "Positive_Total",
                "n": pos_n,
                "pct": float(pos_n / valid_n * 100) if valid_n else 0.0,
                "note": f"W3_mem_pos={int((pos_m & df['w3_any_mem_pos'].eq(1)).sum())}; W3_stroke_pos={int((pos_m & strict_3state(df['base_stroke_contemp']).eq(1)).sum())}; W3_low10_cog={int((pos_m & df['w3_low10_cog'].eq(True)).sum())}; W6_proxy={int((pos_m & df['w6_proxy'].eq(1)).sum())}",
            }
        )
        for tk, tv in sorted(df.loc[pos_m, col_tim].value_counts().items()):
            audit_rows.append(
                {
                    "section": "3_W6_Case_Counts_and_Timing",
                    "outcome": out_nm,
                    "category": f"Timing::{tk}",
                    "n": int(tv),
                    "pct": float(tv / pos_n * 100) if pos_n else 0.0,
                    "note": "Breakdown of W6 positive cases by da016_1 (year) / da016_2 (age) vs W3 interview",
                }
            )
    return pd.DataFrame(audit_rows)


if __name__ == "__main__":
    timing_availability().to_csv(
        Path(os.environ["COHORT_STATS"]) / "date_ascertainment.csv", index=False
    )
