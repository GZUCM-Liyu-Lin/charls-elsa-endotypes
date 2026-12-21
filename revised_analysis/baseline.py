from study import raw, P11_IND

IND_DIR = P11_IND
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd

DISEASES = {"diabetes": 3, "cancer": 4, "heart": 7, "stroke": 8, "kidney": 9}


def norm_id(series):
    return (
        series.astype(str)
        .str.replace("\\.0$", "", regex=True)
        .str.strip()
        .str.zfill(12)
    )


def clean_neg(s):
    s = pd.to_numeric(s, errors="coerce")
    return s.where(s >= 0)


def ckd_epi_2021(crea, age, female):
    cr = crea.where(crea.between(0.2, 15.0))
    kappa = np.where(female == 1, 0.7, 0.9)
    alpha = np.where(female == 1, -0.241, -0.302)
    ratio = cr / kappa
    egfr = (
        142.0
        * np.minimum(ratio, 1.0) ** alpha
        * np.maximum(ratio, 1.0) ** (-1.2)
        * 0.9938**age
        * np.where(female == 1, 1.012, 1.0)
    )
    return pd.Series(egfr, index=crea.index).where(cr.notna() & age.notna())


def read_charls_w3_raw_strict(archive_path):
    direct = ["da007", "da007_w2_1", "da007_w2_2", "zda007"]
    dcols = [f"{p}_{k}_" for k in [*DISEASES.values(), 1, 2] for p in direct]
    meds = ["da014s1", "da014s2", "da014s3"]
    with ZipFile(archive_path) as z:
        with pd.io.stata.StataReader(
            BytesIO(z.read("Health_Status_and_Functioning.dta"))
        ) as rdr:
            avail = set(rdr.variable_labels().keys())
        use = [c for c in ["ID", *dcols, *meds] if c in avail]
        raw = pd.read_stata(
            BytesIO(z.read("Health_Status_and_Functioning.dta")),
            columns=use,
            convert_categoricals=False,
        )
    raw["ID"] = norm_id(raw["ID"])
    raw = raw.drop_duplicates("ID").set_index("ID")
    out = pd.DataFrame(index=raw.index)
    for d, k in {**DISEASES, "htn": 1, "dyslip": 2}.items():
        new = raw[f"da007_{k}_"]
        since = raw[f"da007_w2_2_{k}_"]
        pre = raw[f"zda007_{k}_"].eq(1)
        ver = raw[f"da007_w2_1_{k}_"]
        pos = new.eq(1) | since.eq(1) | pre & ver.eq(1) | ~pre & ver.eq(2)
        neg = ~pos & (new.eq(2) | since.eq(2) | ~pre & ver.eq(1))
        out[f"w3raw_{d}"] = np.where(pos, 1.0, np.where(neg, 0.0, np.nan))
        out[f"w3raw_{d}_disputed"] = (pre & ver.eq(2)).astype(int)
    has_any_med_ans = raw[meds].notna().any(axis=1)
    takes_med = raw[meds].isin([1, 2, 3]).any(axis=1)
    out["w3raw_med_diab"] = np.where(
        takes_med, 1.0, np.where(has_any_med_ans, 0.0, np.nan)
    )
    out["cancer_preloaded"] = raw["zda007_4_"].eq(1)
    out["cancer_negative_response"] = raw["da007_4_"].eq(2) | raw["da007_w2_2_4_"].eq(2)
    return out


def charls_baseline():
    dta_path = raw("charls.dta")
    cols = [
        "ID",
        "wave",
        "communityID",
        "iwy",
        "iwm",
        "age",
        "gender",
        "edu",
        "rural",
        "marry",
        "smoken",
        "drinkl",
        "diabe",
        "hearte",
        "stroke",
        "kidneye",
        "cancre",
        "memrye",
        "hibpe",
        "dyslipe",
        "systo",
        "diasto",
        "lgrip",
        "rgrip",
        "mheight",
        "mwaist",
        "bmi",
        "bl_fasting",
        "bl_glu",
        "bl_hbalc",
        "bl_cho",
        "bl_hdl",
        "bl_ldl",
        "bl_tg",
        "bl_crp",
        "bl_crea",
        "adlab_c",
        "iadl",
        "total_cognition",
        "bloodweight",
    ]
    panel = pd.read_stata(dta_path, columns=cols, convert_categoricals=False)
    panel["ID"] = norm_id(panel["ID"])
    panel["female"] = np.where(
        panel["gender"].eq(0), 1.0, np.where(panel["gender"].eq(1), 0.0, np.nan)
    )
    w1 = panel[panel["wave"].eq(1)].drop_duplicates("ID").set_index("ID")
    w2 = panel[panel["wave"].eq(2)].drop_duplicates("ID").set_index("ID")
    w3 = panel[panel["wave"].eq(3)].drop_duplicates("ID").set_index("ID")
    h_fp = raw("H_CHARLS_D_Data.dta")
    h_cols = [
        "ID",
        "r3rxhibp_c",
        "r3rxdiab_c",
        "r3rxdiabi",
        "r3rxdyslip_c",
        "raeducl",
        "r1cancre",
        "r2cancre",
        "r3cancrf",
        "r3cancre",
        "r3diabe",
        "r3hearte",
        "r3stroke",
        "r3hibpe",
    ]
    h_df = pd.read_stata(h_fp, columns=h_cols, convert_categoricals=False)
    h_df["ID"] = norm_id(h_df["ID"])
    h_df = h_df.drop_duplicates("ID").set_index("ID")
    w3_raw = read_charls_w3_raw_strict(raw("CHARLS2015r.zip"))
    df = w3[w3["age"].between(45, 110)].copy()
    fast1 = df["bl_fasting"].eq(1)
    glu = df["bl_glu"].where(fast1 & df["bl_glu"].between(40, 500))
    hba1c = df["bl_hbalc"].where(df["bl_hbalc"].between(3.5, 18.5))
    cho = df["bl_cho"].where(df["bl_cho"].between(35, 650))
    hdl = df["bl_hdl"].where(df["bl_hdl"].between(5, 200))
    ldl = df["bl_ldl"].where(df["bl_ldl"].between(5, 500))
    tg = df["bl_tg"].where(fast1 & df["bl_tg"].between(20, 1000))
    rc = (cho - hdl - ldl).where(cho - hdl - ldl > 0)
    crp = df["bl_crp"].where(df["bl_crp"] > 0)
    sbp = df["systo"].where(df["systo"].between(60, 260))
    dbp = df["diasto"].where(df["diasto"].between(40, 180))
    bp_ok = sbp.notna() & dbp.notna() & (sbp > dbp)
    sbp, dbp = (sbp.where(bp_ok), dbp.where(bp_ok))
    waist = df["mwaist"].where(df["mwaist"].between(45, 180))
    height_m = df["mheight"].where(df["mheight"].between(1.1, 2.2))
    bmi = df["bmi"].where(df["bmi"].between(12, 65))
    lg = df["lgrip"].where(df["lgrip"].gt(0) & df["lgrip"].le(90))
    rg = df["rgrip"].where(df["rgrip"].gt(0) & df["rgrip"].le(90))
    hgs = pd.concat([lg, rg], axis=1).max(axis=1)
    df["glu_clean"], df["hba1c_clean"], df["rc_clean"], df["crp_clean"] = (
        glu,
        hba1c,
        rc,
        crp,
    )
    (
        df["sbp_clean"],
        df["dbp_clean"],
        df["waist_clean"],
        df["height_m_clean"],
        df["bmi_clean"],
        df["hgs_clean"],
    ) = (sbp, dbp, waist, height_m, bmi, hgs)
    df["cho_clean"], df["hdl_clean"], df["ldl_clean"], df["tg_clean"] = (
        cho,
        hdl,
        ldl,
        tg,
    )
    df["egfr_clean"] = ckd_epi_2021(df["bl_crea"], df["age"], df["female"])
    df["has_5axes"] = (
        glu.notna()
        & hba1c.notna()
        & rc.notna()
        & crp.notna()
        & bp_ok
        & waist.notna()
        & height_m.notna()
        & bmi.notna()
        & hgs.notna()
    ).astype(int)
    for d, pcol, hcol in [
        ("diabetes", "diabe", "r3diabe"),
        ("heart", "hearte", "r3hearte"),
        ("stroke", "stroke", "r3stroke"),
        ("cancer", "cancre", "r3cancre"),
    ]:
        v1 = w1[pcol].reindex(df.index)
        v2 = w2[pcol].reindex(df.index)
        v3p = df[pcol]
        v3r = w3_raw[f"w3raw_{d}"].reindex(df.index)
        v3h = h_df[hcol].reindex(df.index)
        prior_pos = v1.eq(1) | v2.eq(1)
        prior_neg_only = ~prior_pos & (v1.eq(0) | v2.eq(0))
        w3_pos = v3p.eq(1) | v3r.eq(1) | v3h.eq(1)
        w3_neg = ~w3_pos & (v3p.eq(0) | v3r.eq(0) | v3h.eq(0))
        w3_miss = ~w3_pos & ~w3_neg
        p1_prev = np.where(
            prior_pos | w3_pos, 1.0, np.where(prior_neg_only | w3_neg, 0.0, np.nan)
        )
        strict_3st = np.where(prior_pos | w3_pos, 1.0, np.where(w3_neg, 0.0, np.nan))
        old_bin = (prior_pos | v3p.eq(1) | v3r.eq(1)).astype(float)
        df[f"base_{d}_oldbin"] = old_bin
        df[f"base_{d}_p1flawed"] = p1_prev
        df[f"base_{d}_strict3st"] = strict_3st
        df[f"base_{d}_w12neg_w3miss"] = (prior_neg_only & w3_miss).astype(int)
    med_defs = [
        (
            "med_diab",
            h_df["r3rxdiab_c"].reindex(df.index).eq(1)
            | h_df["r3rxdiabi"].reindex(df.index).eq(1)
            | w3_raw["w3raw_med_diab"].reindex(df.index).eq(1),
            h_df["r3rxdiab_c"].reindex(df.index).eq(0)
            | h_df["r3rxdiabi"].reindex(df.index).eq(0)
            | w3_raw["w3raw_med_diab"].reindex(df.index).eq(0),
            df["base_diabetes_strict3st"].eq(0),
        ),
        (
            "med_htn",
            h_df["r3rxhibp_c"].reindex(df.index).eq(1),
            h_df["r3rxhibp_c"].reindex(df.index).eq(0),
            df["hibpe"].eq(0) | w3_raw["w3raw_htn"].reindex(df.index).eq(0),
        ),
        (
            "med_lipid",
            h_df["r3rxdyslip_c"].reindex(df.index).eq(1),
            h_df["r3rxdyslip_c"].reindex(df.index).eq(0),
            df["dyslipe"].eq(0) | w3_raw["w3raw_dyslip"].reindex(df.index).eq(0),
        ),
    ]
    for mname, m_yes, m_no, dis_neg in med_defs:
        m_cat = np.select(
            [m_yes, m_no, dis_neg],
            ["1_Yes", "2_Explicit_No", "3_Skip_DiseaseFree"],
            default="4_Unknown",
        )
        df[f"{mname}_cat"] = m_cat
        df[f"{mname}_strict"] = np.where(
            m_yes, 1.0, np.where(m_no | dis_neg, 0.0, np.nan)
        )
        df[f"{mname}_old0"] = m_yes.astype(float)
    df["base_dm_C"] = np.where(
        df["base_diabetes_strict3st"].eq(1) | df["med_diab_old0"].eq(1),
        1.0,
        np.where(df["base_diabetes_strict3st"].eq(0), 0.0, np.nan),
    )
    df["base_dm_A"] = np.where(
        df["base_dm_C"].eq(1) | (df["hba1c_clean"] >= 6.5),
        1.0,
        np.where(df["base_dm_C"].eq(0) & df["hba1c_clean"].lt(6.5), 0.0, np.nan),
    )
    df["base_dm_B"] = np.where(
        df["base_dm_C"].eq(1) | (df["hba1c_clean"] >= 6.5) | (df["glu_clean"] >= 126.0),
        1.0,
        np.where(
            df["base_dm_C"].eq(0)
            & df["hba1c_clean"].lt(6.5)
            & df["glu_clean"].lt(126.0),
            0.0,
            np.nan,
        ),
    )
    raedu = h_df["raeducl"].reindex(df.index)
    df["edu_cat"] = np.where(
        raedu.isin([1, 2, 3]),
        raedu,
        np.where(
            df["edu"].isin([1, 2]),
            1.0,
            np.where(df["edu"].eq(3), 2.0, np.where(df["edu"].eq(4), 3.0, np.nan)),
        ),
    )
    df["rural_status"] = df["rural"].where(df["rural"].isin([0, 1]))
    df["marry_status"] = df["marry"].where(df["marry"].isin([0, 1]))
    df["smoke_cur"] = df["smoken"].where(df["smoken"].isin([0, 1]))
    df["drink_cur"] = df["drinkl"].where(df["drinkl"].isin([0, 1]))
    df["m2_complete"] = (
        df[
            [
                "age",
                "female",
                "edu_cat",
                "rural_status",
                "marry_status",
                "smoke_cur",
                "drink_cur",
            ]
        ]
        .notna()
        .all(axis=1)
        .astype(int)
    )
    df["htn_old"] = np.where(
        df["hibpe"].eq(1)
        | df["med_htn_old0"].eq(1)
        | (df["sbp_clean"] >= 140)
        | (df["dbp_clean"] >= 90),
        1.0,
        np.where(
            df["hibpe"].eq(0) & df["sbp_clean"].lt(140) & df["dbp_clean"].lt(90),
            0.0,
            np.nan,
        ),
    )
    df["dyslip_old"] = np.where(
        df["dyslipe"].eq(1)
        | df["med_lipid_old0"].eq(1)
        | (df["cho_clean"] >= 240)
        | (df["tg_clean"] >= 200)
        | (df["hdl_clean"] < 40),
        1.0,
        np.where(df["dyslipe"].eq(0), 0.0, np.nan),
    )
    lip_meas = (
        df["cho_clean"].notna() & df["hdl_clean"].notna() & df["ldl_clean"].notna()
    )
    df["dyslip_new_harm"] = np.where(
        df["med_lipid_old0"].eq(1)
        | (df["cho_clean"] >= 240)
        | (df["tg_clean"] >= 200)
        | (df["hdl_clean"] < 40)
        | (df["ldl_clean"] >= 160),
        1.0,
        np.where(lip_meas, 0.0, np.nan),
    )
    df["train_new_strict_cancer"] = (
        df["has_5axes"].eq(1) & df["base_cancer_strict3st"].eq(0)
    ).astype(int)
    df["train_new_old_cancer"] = (
        df["has_5axes"].eq(1) & df["base_cancer_oldbin"].eq(0)
    ).astype(int)
    for crit, dcol in [
        ("CritC_HistMed", "base_dm_C"),
        ("CritA_HbA1c6.5_Primary", "base_dm_A"),
        ("CritB_HbA1c_or_FPG126", "base_dm_B"),
    ]:
        d = df[dcol]
        h = df["base_heart_strict3st"]
        s = df["base_stroke_strict3st"]
        n_pos = d.eq(1).astype(int) + h.eq(1).astype(int) + s.eq(1).astype(int)
        any_unk = d.isna() | h.isna() | s.isna()
        st4 = np.select(
            [n_pos >= 2, any_unk, n_pos == 0, d.eq(1), h.eq(1), s.eq(1)],
            [
                "5_Prevalent_CMM_ge2",
                "6_Baseline_CMD_Unknown",
                "1_0CMD",
                "2_DM_only",
                "3_Heart_only",
                "4_Stroke_only",
            ],
            default="6_Baseline_CMD_Unknown",
        )
        df[f"start4_{crit}"] = st4
    keep_cols = [
        "age",
        "female",
        "communityID",
        "has_5axes",
        "train_new_strict_cancer",
        "train_new_old_cancer",
        "m2_complete",
        "base_diabetes_strict3st",
        "base_heart_strict3st",
        "base_stroke_strict3st",
        "base_cancer_strict3st",
        "base_diabetes_w12neg_w3miss",
        "base_heart_w12neg_w3miss",
        "base_stroke_w12neg_w3miss",
        "base_cancer_w12neg_w3miss",
        "med_diab_cat",
        "med_htn_cat",
        "med_lipid_cat",
        "med_htn_strict",
        "med_lipid_strict",
        "base_dm_C",
        "base_dm_A",
        "base_dm_B",
        "start4_CritC_HistMed",
        "start4_CritA_HbA1c6.5_Primary",
        "start4_CritB_HbA1c_or_FPG126",
        "glu_clean",
        "hba1c_clean",
        "rc_clean",
        "crp_clean",
        "sbp_clean",
        "dbp_clean",
        "waist_clean",
        "height_m_clean",
        "bmi_clean",
        "hgs_clean",
        "egfr_clean",
        "htn_old",
        "dyslip_old",
        "dyslip_new_harm",
        "edu_cat",
        "rural_status",
        "marry_status",
        "smoke_cur",
        "drink_cur",
        "adlab_c",
        "iadl",
        "total_cognition",
        "bloodweight",
        "bl_fasting",
    ]
    response = w3_raw["cancer_negative_response"].reindex(df.index).eq(True)
    with ZipFile(raw("CHARLS2013_Dataset.zip")) as z:
        key = next(
            k
            for k in z.namelist()
            if "health_status" in k.lower() and k.endswith(".dta")
        )
        history = pd.read_stata(
            BytesIO(z.read(key)),
            columns=["ID", "zda007_4_", "da007_4_", "da007_w2_1_4_", "da007_w2_2_4_"],
            convert_categoricals=False,
        )
    history["ID"] = norm_id(history["ID"])
    history = history.drop_duplicates("ID").set_index("ID").reindex(df.index)
    earlier = (
        history["da007_4_"].eq(1)
        | history["da007_w2_2_4_"].eq(1)
        | (history["zda007_4_"].eq(1) & history["da007_w2_1_4_"].eq(1))
        | (history["zda007_4_"].ne(1) & history["da007_w2_1_4_"].eq(2))
        | h_df[["r1cancre", "r2cancre"]].reindex(df.index).eq(1).any(axis=1)
    )
    current = w3_raw["w3raw_cancer"].reindex(df.index).eq(1) | w3_raw[
        "cancer_preloaded"
    ].reindex(df.index).eq(True)
    df["base_cancer_contemp"] = np.select(
        [earlier | current, response], [1.0, 0.0], default=np.nan
    )
    df["train_phase2a"] = (
        df["has_5axes"].eq(1)
        & df["base_cancer_contemp"].eq(0)
        & df["female"].isin([0, 1])
    ).astype(int)
    df["r3cancre"] = h_df["r3cancre"].reindex(df.index)
    df["r3cancrf"] = h_df["r3cancrf"].reindex(df.index)
    keep_cols += ["r3cancre", "r3cancrf", "base_cancer_contemp", "train_phase2a"]
    df[keep_cols].to_csv(
        IND_DIR / "charls_p11_baseline_individual.csv", index=True, encoding="utf-8-sig"
    )


def elsa_baseline():
    w4c = (
        pd.read_stata(
            raw("wave_4_elsa_data_v3.dta"),
            columns=["idauniq", "indager", "iintdaty", "iintdatm", "hechmd", "hechme"],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
    )
    n4_cols = [
        "idauniq",
        "confage",
        "hhage",
        "dhsex",
        "visyear",
        "vismon",
        "fastask",
        "fastelig",
        "bsoutc",
        "samptak",
        "w4bldwt",
        "fglu",
        "hba1c",
        "chol",
        "hdl",
        "ldl",
        "trig",
        "hscrp",
        "sysval",
        "diaval",
        "wstval",
        "htval",
        "bmival",
        "mmgsd1",
        "mmgsd2",
        "mmgsd3",
        "mmgsn1",
        "mmgsn2",
        "mmgsn3",
    ]
    n4 = (
        pd.read_stata(
            raw("wave_4_nurse_data.dta"), columns=n4_cols, convert_categoricals=False
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
    )
    g3_cols = [
        "idauniq",
        "ragender",
        "raeducl",
        "r4agey",
        "r4mstat",
        "r4smoken",
        "r4drink",
        "r4hibpe",
        "r4cancre",
        "r4hearte",
        "r4stroke",
        "r4diabe",
        "r4rxhibp",
        "r4rxdiab",
        "r4rxdiabi",
        "r4rxdiabo",
        "r4shlt",
        "r4adla",
        "r4iadla",
        "r4imrc",
        "r4dlrc",
        "r4proxy",
        "hh4hhid",
    ]
    g3 = (
        pd.read_stata(raw("h_elsa_g3.dta"), columns=g3_cols, convert_categoricals=False)
        .drop_duplicates("idauniq")
        .set_index("idauniq")
    )
    df = pd.DataFrame(index=n4.index)
    df["confage"] = pd.to_numeric(n4["confage"], errors="coerce")
    df["r4agey"] = clean_neg(g3["r4agey"]).reindex(df.index)
    df["indager"] = pd.to_numeric(w4c["indager"], errors="coerce").reindex(df.index)
    confage_clean = df["confage"].where(
        df["confage"].between(45, 89), np.where(df["confage"].eq(99), 90.0, np.nan)
    )
    df["age_core_pref"] = (
        df["r4agey"].where(df["r4agey"].between(0, 90)).fillna(confage_clean)
    )
    df["age_nurse_pref"] = confage_clean.fillna(
        df["r4agey"].where(df["r4agey"].between(0, 90))
    )
    df["age_topcoded_90plus"] = (
        df["confage"].eq(99) | df["indager"].eq(99) | df["r4agey"].ge(90)
    ).astype(int)
    df["ge45_core_rule"] = df["age_core_pref"].between(45, 90).astype(int)
    df["ge45_nurse_rule"] = df["age_nurse_pref"].between(45, 90).astype(int)
    df = df[(df["ge45_core_rule"] == 1) | (df["ge45_nurse_rule"] == 1)].copy()
    df["fastask"] = n4["fastask"].reindex(df.index)
    df["fastelig"] = n4["fastelig"].reindex(df.index)
    df["bsoutc"] = n4["bsoutc"].reindex(df.index)
    df["samptak"] = n4["samptak"].reindex(df.index)
    df["w4bldwt"] = pd.to_numeric(n4["w4bldwt"], errors="coerce").reindex(df.index)
    fglu = (
        clean_neg(n4["fglu"]).reindex(df.index).where(lambda s: s.between(2.0, 30.0))
        * 18.0182
    )
    hba1c = (
        clean_neg(n4["hba1c"]).reindex(df.index).where(lambda s: s.between(3.5, 18.5))
    )
    chol = (
        clean_neg(n4["chol"]).reindex(df.index).where(lambda s: s.between(1.0, 20.0))
        * 38.67
    )
    hdl = (
        clean_neg(n4["hdl"]).reindex(df.index).where(lambda s: s.between(0.2, 6.0))
        * 38.67
    )
    ldl = (
        clean_neg(n4["ldl"]).reindex(df.index).where(lambda s: s.between(0.2, 15.0))
        * 38.67
    )
    tg = (
        clean_neg(n4["trig"]).reindex(df.index).where(lambda s: s.between(0.2, 30.0))
        * 88.57
    )
    rc = (chol - hdl - ldl).where(lambda s: s > 0)
    crp = (
        clean_neg(n4["hscrp"])
        .reindex(df.index)
        .where(lambda s: s.between(0.001, 500.0))
    )
    sbp = clean_neg(n4["sysval"]).reindex(df.index).where(lambda s: s.between(60, 260))
    dbp = clean_neg(n4["diaval"]).reindex(df.index).where(lambda s: s.between(40, 180))
    bp_ok = sbp.notna() & dbp.notna() & (sbp > dbp)
    sbp, dbp = (sbp.where(bp_ok), dbp.where(bp_ok))
    waist = (
        clean_neg(n4["wstval"]).reindex(df.index).where(lambda s: s.between(45, 180))
    )
    ht_cm = (
        clean_neg(n4["htval"]).reindex(df.index).where(lambda s: s.between(110, 220))
    )
    bmi = clean_neg(n4["bmival"]).reindex(df.index).where(lambda s: s.between(12, 65))
    gmat = (
        n4[["mmgsd1", "mmgsd2", "mmgsd3", "mmgsn1", "mmgsn2", "mmgsn3"]]
        .reindex(df.index)
        .apply(
            lambda c: pd.to_numeric(c, errors="coerce").where(
                lambda s: s.between(1.0, 90.0)
            )
        )
    )
    hgs = gmat.max(axis=1)
    phys3_ok = bp_ok & waist.notna() & ht_cm.notna() & bmi.notna() & hgs.notna()
    df["glu_clean"], df["hba1c_clean"], df["rc_clean"], df["crp_clean"] = (
        fglu,
        hba1c,
        rc,
        crp,
    )
    (
        df["sbp_clean"],
        df["dbp_clean"],
        df["waist_clean"],
        df["ht_cm_clean"],
        df["bmi_clean"],
        df["hgs_clean"],
    ) = (sbp, dbp, waist, ht_cm, bmi, hgs)
    df["chol_clean"], df["hdl_clean"], df["ldl_clean"], df["tg_clean"] = (
        chol,
        hdl,
        ldl,
        tg,
    )
    df["phys3_ok"] = phys3_ok.astype(int)
    for d, gcol in [
        ("diabetes", "r4diabe"),
        ("heart", "r4hearte"),
        ("stroke", "r4stroke"),
        ("cancer", "r4cancre"),
    ]:
        raw_v = clean_neg(g3[gcol]).reindex(df.index).where(lambda s: s.isin([0, 1]))
        df[f"base_{d}_strict3st"] = raw_v
        df[f"base_{d}_oldbin"] = raw_v.eq(1).astype(float)
    r4_rxdiab = clean_neg(g3["r4rxdiab"]).reindex(df.index)
    r4_rxdiabi = clean_neg(g3["r4rxdiabi"]).reindex(df.index)
    r4_rxdiabo = clean_neg(g3["r4rxdiabo"]).reindex(df.index)
    r4_rxhibp = clean_neg(g3["r4rxhibp"]).reindex(df.index)
    hechmd = pd.to_numeric(w4c["hechmd"], errors="coerce").reindex(df.index)
    hechme = pd.to_numeric(w4c["hechme"], errors="coerce").reindex(df.index)
    md_yes = r4_rxdiab.eq(1) | r4_rxdiabi.eq(1) | r4_rxdiabo.eq(1)
    md_no = ~md_yes & (r4_rxdiab.eq(0) | r4_rxdiabi.eq(0) | r4_rxdiabo.eq(0))
    mh_yes = r4_rxhibp.eq(1)
    mh_no = r4_rxhibp.eq(0)
    ml_yes = hechmd.eq(1) | hechme.eq(1)
    ml_no = ~ml_yes & (hechmd.eq(2) | hechme.eq(2))
    ml_skip = ~ml_yes & ~ml_no & (hechmd.eq(-1) | hechme.eq(-1))
    df["med_diab_cat"] = np.select(
        [md_yes, md_no, df["base_diabetes_strict3st"].eq(0)],
        ["1_Yes", "2_Explicit_No", "3_Skip_DiseaseFree"],
        default="4_Unknown",
    )
    df["med_htn_cat"] = np.select(
        [mh_yes, mh_no, clean_neg(g3["r4hibpe"]).reindex(df.index).eq(0)],
        ["1_Yes", "2_Explicit_No", "3_Skip_DiseaseFree"],
        default="4_Unknown",
    )
    df["med_lipid_cat"] = np.select(
        [ml_yes, ml_no, ml_skip],
        ["1_Yes", "2_Explicit_No", "3_Skip_NotApplicable"],
        default="4_Unknown",
    )
    df["med_diab_old0"] = md_yes.astype(float)
    df["med_htn_old0"] = mh_yes.astype(float)
    df["med_lipid_old0"] = ml_yes.astype(float)
    df["med_htn_strict"] = np.where(
        mh_yes,
        1.0,
        np.where(mh_no | clean_neg(g3["r4hibpe"]).reindex(df.index).eq(0), 0.0, np.nan),
    )
    df["med_lipid_strict"] = np.where(
        ml_yes, 1.0, np.where(ml_no | ml_skip, 0.0, np.nan)
    )
    df["base_dm_C"] = np.where(
        df["base_diabetes_strict3st"].eq(1) | md_yes,
        1.0,
        np.where(df["base_diabetes_strict3st"].eq(0), 0.0, np.nan),
    )
    df["base_dm_A"] = np.where(
        df["base_dm_C"].eq(1) | (df["hba1c_clean"] >= 6.5),
        1.0,
        np.where(df["base_dm_C"].eq(0) & df["hba1c_clean"].lt(6.5), 0.0, np.nan),
    )
    df["base_dm_B"] = np.where(
        df["base_dm_C"].eq(1) | (df["hba1c_clean"] >= 6.5) | (df["glu_clean"] >= 126.0),
        1.0,
        np.where(
            df["base_dm_C"].eq(0)
            & df["hba1c_clean"].lt(6.5)
            & df["glu_clean"].lt(126.0),
            0.0,
            np.nan,
        ),
    )
    rag = (
        clean_neg(g3["ragender"])
        .reindex(df.index)
        .fillna(clean_neg(n4["dhsex"]).reindex(df.index))
    )
    df["female"] = np.where(rag.eq(2), 1.0, np.where(rag.eq(1), 0.0, np.nan))
    df["edu_cat"] = (
        clean_neg(g3["raeducl"]).reindex(df.index).where(lambda s: s.isin([1, 2, 3]))
    )
    mstat = clean_neg(g3["r4mstat"]).reindex(df.index)
    df["marry_status"] = np.where(
        mstat.isin([1, 2, 3]), 1.0, np.where(mstat.isin([4, 5, 7, 8]), 0.0, np.nan)
    )
    df["smoke_cur"] = (
        clean_neg(g3["r4smoken"]).reindex(df.index).where(lambda s: s.isin([0, 1]))
    )
    df["drink_cur"] = (
        clean_neg(g3["r4drink"]).reindex(df.index).where(lambda s: s.isin([0, 1]))
    )
    df["hh4hhid"] = g3["hh4hhid"].reindex(df.index)
    df["m2_complete"] = (
        df[
            [
                "age_core_pref",
                "female",
                "edu_cat",
                "marry_status",
                "smoke_cur",
                "drink_cur",
            ]
        ]
        .notna()
        .all(axis=1)
        .astype(int)
    )
    df["m2_nodrink_complete"] = (
        df[["age_core_pref", "female", "edu_cat", "marry_status", "smoke_cur"]]
        .notna()
        .all(axis=1)
        .astype(int)
    )
    hibpe_r = clean_neg(g3["r4hibpe"]).reindex(df.index)
    df["htn_old"] = np.where(
        hibpe_r.eq(1) | mh_yes | (sbp >= 140) | (dbp >= 90),
        1.0,
        np.where(hibpe_r.eq(0) & sbp.lt(140) & dbp.lt(90), 0.0, np.nan),
    )
    lip_meas = chol.notna() & hdl.notna() & ldl.notna()
    df["dyslip_old"] = np.where(
        ml_yes | (chol >= 240) | (tg >= 200) | (hdl < 40), 1.0, 0.0
    )
    df["dyslip_new_harm"] = np.where(
        ml_yes | (chol >= 240) | (tg >= 200) | (hdl < 40) | (ldl >= 160),
        1.0,
        np.where(lip_meas, 0.0, np.nan),
    )
    df["train_new_strict_cancer"] = (
        (df["ge45_core_rule"] == 1)
        & df["fastelig"].eq(1)
        & df["glu_clean"].notna()
        & df["hba1c_clean"].notna()
        & df["rc_clean"].notna()
        & df["crp_clean"].notna()
        & df["phys3_ok"].eq(1)
        & df["base_cancer_strict3st"].eq(0)
    ).astype(int)
    df["train_expanded_hba1c_strict_cancer"] = (
        (df["ge45_core_rule"] == 1)
        & df["hba1c_clean"].notna()
        & df["rc_clean"].notna()
        & df["crp_clean"].notna()
        & df["phys3_ok"].eq(1)
        & df["base_cancer_strict3st"].eq(0)
    ).astype(int)
    for crit, dcol in [
        ("CritC_HistMed", "base_dm_C"),
        ("CritA_HbA1c6.5_Primary", "base_dm_A"),
        ("CritB_HbA1c_or_FPG126", "base_dm_B"),
    ]:
        d = df[dcol]
        h = df["base_heart_strict3st"]
        s = df["base_stroke_strict3st"]
        n_pos = d.eq(1).astype(int) + h.eq(1).astype(int) + s.eq(1).astype(int)
        any_unk = d.isna() | h.isna() | s.isna()
        st4 = np.select(
            [n_pos >= 2, any_unk, n_pos == 0, d.eq(1), h.eq(1), s.eq(1)],
            [
                "5_Prevalent_CMM_ge2",
                "6_Baseline_CMD_Unknown",
                "1_0CMD",
                "2_DM_only",
                "3_Heart_only",
                "4_Stroke_only",
            ],
            default="6_Baseline_CMD_Unknown",
        )
        df[f"start4_{crit}"] = st4
    df.to_csv(
        IND_DIR / "elsa_p11_baseline_individual.csv", index=True, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    charls_baseline()
    elsa_baseline()
