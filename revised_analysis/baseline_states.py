from study import raw, P2A_IND, PRE2B_IND

OUT_DIR = PRE2B_IND.parent
IND_DIR = PRE2B_IND
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd


def norm_id(s):
    return s.astype(str).str.replace("\\.0$", "", regex=True).str.strip().str.zfill(12)


def clean_neg(s):
    s = pd.to_numeric(s, errors="coerce")
    return s.where(s >= 0)


def build_start4_and_cmm(bd, bh, bs):
    pos_cnt = (
        (bd == 1.0).astype(int) + (bh == 1.0).astype(int) + (bs == 1.0).astype(int)
    )
    unk_cnt = (
        np.isnan(bd).astype(int) + np.isnan(bh).astype(int) + np.isnan(bs).astype(int)
    )
    cmm = np.where(
        pos_cnt >= 2, 1.0, np.where((unk_cnt == 0) & (pos_cnt < 2), 0.0, np.nan)
    )
    start4 = np.select(
        [
            pos_cnt >= 2,
            unk_cnt > 0,
            pos_cnt == 0,
            (bd == 1.0) & (bh == 0.0) & (bs == 0.0),
            (bd == 0.0) & (bh == 1.0) & (bs == 0.0),
            (bd == 0.0) & (bh == 0.0) & (bs == 1.0),
        ],
        [
            "5_Prevalent_CMM",
            "6_Base_CMD_Unknown",
            "1_0CMD",
            "2_DM_only",
            "3_Heart_only",
            "4_Stroke_only",
        ],
        default="ERROR",
    )
    assert not (start4 == "ERROR").any()
    return (cmm, start4)


def charls_history(ch):
    idx = ch.index
    h_fp = raw("H_CHARLS_D_Data.dta")
    h_cols = [
        "ID",
        "r1diabe",
        "r2diabe",
        "r3diabe",
        "r1diabf",
        "r2diabf",
        "r3diabf",
        "r1hearte",
        "r2hearte",
        "r3hearte",
        "r1heartf",
        "r2heartf",
        "r3heartf",
        "r1stroke",
        "r2stroke",
        "r3stroke",
        "r1strokf",
        "r2strokf",
        "r3strokf",
    ]
    hdf = pd.read_stata(h_fp, columns=h_cols, convert_categoricals=False)
    hdf["ID"] = norm_id(hdf["ID"])
    hdf = hdf.drop_duplicates("ID").set_index("ID").reindex(idx)
    d_spec = [
        ("diabetes", 3, "r1diabe", "r2diabe", "r3diabe", "r3diabf"),
        ("heart", 7, "r1hearte", "r2hearte", "r3hearte", "r3heartf"),
        ("stroke", 8, "r1stroke", "r2stroke", "r3stroke", "r3strokf"),
    ]
    fields = ["ID"] + [
        f"{p}_{k}_"
        for _, k, *_ in d_spec
        for p in ("zda007", "da007", "da007_w2_1", "da007_w2_2")
    ]
    with ZipFile(raw("CHARLS2013_Dataset.zip")) as z:
        hsf2 = [
            n
            for n in z.namelist()
            if "health_status" in n.lower() and n.endswith(".dta")
        ][0]
        raw2 = pd.read_stata(
            BytesIO(z.read(hsf2)), columns=fields, convert_categoricals=False
        )
    raw2["ID"] = norm_id(raw2["ID"])
    raw2 = raw2.drop_duplicates("ID").set_index("ID").reindex(idx)
    with ZipFile(raw("CHARLS2015r.zip")) as z:
        raw3 = pd.read_stata(
            BytesIO(z.read("Health_Status_and_Functioning.dta")),
            columns=fields,
            convert_categoricals=False,
        )
    raw3["ID"] = norm_id(raw3["ID"])
    raw3 = raw3.drop_duplicates("ID").set_index("ID").reindex(idx)
    dis_rows = []
    for d, k, r1c, r2c, r3c, r3f in d_spec:
        w2_pos = (
            raw2[f"da007_{k}_"].eq(1)
            | raw2[f"da007_w2_2_{k}_"].eq(1)
            | raw2[f"zda007_{k}_"].eq(1) & raw2[f"da007_w2_1_{k}_"].eq(1)
            | raw2[f"zda007_{k}_"].ne(1) & raw2[f"da007_w2_1_{k}_"].eq(2)
        )
        prior_pos = (
            hdf[r1c].eq(1) | hdf[r2c].eq(1) | w2_pos | raw3[f"zda007_{k}_"].eq(1)
        )
        w3_pos = (
            raw3[f"da007_{k}_"].eq(1)
            | raw3[f"da007_w2_2_{k}_"].eq(1)
            | raw3[f"zda007_{k}_"].ne(1) & raw3[f"da007_w2_1_{k}_"].eq(2)
        )
        pos = prior_pos | w3_pos
        neg = ~pos & (raw3[f"da007_{k}_"].eq(2) | raw3[f"da007_w2_2_{k}_"].eq(2))
        contemp = np.where(pos, 1.0, np.where(neg, 0.0, np.nan))
        ch[f"base_{d}_contemp"] = contemp
        p11 = ch[f"base_{d}_strict3st"]
        inc_zda = (
            raw3[f"zda007_{k}_"].isna()
            & raw3[f"da007_{k}_"].isna()
            & raw3[f"da007_w2_1_{k}_"].eq(1)
            & raw3[f"da007_w2_2_{k}_"].isna()
        )
        f6 = hdf[r3f].eq(6)
        n_neg_to_unk = int((p11.eq(0) & np.isnan(contemp)).sum())
        n_neg_to_pos = int((p11.eq(0) & (contemp == 1.0)).sum())
        n_pos_to_neg = int((p11.eq(1) & (contemp == 0.0)).sum())
        n_unk_to_pos = int((p11.isna() & (contemp == 1.0)).sum())
        dis_rows.append(
            {
                "cohort": "CHARLS_9925",
                "disease": d,
                "pop_N": len(ch),
                "p11_pos": int(p11.eq(1).sum()),
                "p11_neg": int(p11.eq(0).sum()),
                "p11_unk": int(p11.isna().sum()),
                "contemp_pos": int(pos.sum()),
                "contemp_neg": int(neg.sum()),
                "contemp_unk": int((~pos & ~neg).sum()),
                "shift_0_to_1_W2raw_or_W4backfill": n_neg_to_pos,
                "shift_0_to_Unk_W3incomplete_ver1": n_neg_to_unk,
                "shift_Unk_to_1": n_unk_to_pos,
                "shift_1_to_0": n_pos_to_neg,
                "r3_backfill_f6_total": int(f6.sum()),
                "r3_backfill_f6_all_captured_pos": int(pos[f6].all()),
                "notes": f"inc_zda_ver1_sinceNaN={int(inc_zda.sum())}; r3f==6 ({int(f6.sum())}) all kept as W3 contemp Positive (0 W4 backfill entered disease-free)",
            }
        )
    return (ch, dis_rows)


def audit_charls_pre2b():
    ch = pd.read_csv(
        P2A_IND / "charls_phase2a_clustered.csv", index_col="ID", low_memory=False
    )
    ch.index = norm_id(ch.index.to_series())
    idx = ch.index
    assert len(ch) == 9925 and (not idx.duplicated().any())
    ch, dis_rows = charls_history(ch)
    md_yes = ch["med_diab_cat"].eq("1_Yes")
    md_no = ch["med_diab_cat"].eq("2_Explicit_No")
    ch["med_diab_cat_p2b"] = np.select(
        [md_yes, md_no, ch["base_diabetes_contemp"].eq(0)],
        ["1_Yes", "2_Explicit_No", "3_Skip_DiseaseFree"],
        default="4_Unknown",
    )
    ch["med_diab_strict_p2b"] = np.where(
        md_yes, 1.0, np.where(md_no | ch["base_diabetes_contemp"].eq(0), 0.0, np.nan)
    )
    assert (
        int(
            (ch["base_diabetes_contemp"].eq(0) & ch["med_diab_strict_p2b"].isna()).sum()
        )
        == 0
    )
    ch["base_dm_C_contemp"] = np.where(
        ch["base_diabetes_contemp"].eq(1) | md_yes,
        1.0,
        np.where(ch["base_diabetes_contemp"].eq(0), 0.0, np.nan),
    )
    ch["base_dm_A_contemp"] = np.where(
        ch["base_dm_C_contemp"].eq(1) | (ch["hba1c_clean"] >= 6.5),
        1.0,
        np.where(
            ch["base_dm_C_contemp"].eq(0) & ch["hba1c_clean"].lt(6.5), 0.0, np.nan
        ),
    )
    ch["base_dm_B_contemp"] = np.where(
        ch["base_dm_C_contemp"].eq(1)
        | (ch["hba1c_clean"] >= 6.5)
        | (ch["glu_clean"] >= 126.0),
        1.0,
        np.where(
            ch["base_dm_C_contemp"].eq(0)
            & ch["hba1c_clean"].lt(6.5)
            & ch["glu_clean"].lt(126.0),
            0.0,
            np.nan,
        ),
    )
    for tag, dm_col in [
        ("CritC", "base_dm_C_contemp"),
        ("CritA", "base_dm_A_contemp"),
        ("CritB", "base_dm_B_contemp"),
    ]:
        cmm, st4 = build_start4_and_cmm(
            ch[dm_col].to_numpy(),
            ch["base_heart_contemp"].to_numpy(),
            ch["base_stroke_contemp"].to_numpy(),
        )
        ch[f"base_cmm_{tag}"] = cmm
        ch[f"start4_{tag}"] = st4
    med_rows = []
    for pop_nm, pmask in [
        ("CHARLS_Train_9925", pd.Series(True, index=idx)),
        ("CHARLS_CMMfree_CritA", ch["base_cmm_CritA"].eq(0)),
    ]:
        s = ch[pmask]
        for mname, col in [
            ("med_diab", "med_diab_cat_p2b"),
            ("med_htn", "med_htn_cat"),
            ("med_lipid", "med_lipid_cat"),
        ]:
            vc = s[col].value_counts()
            med_rows.append(
                {
                    "cohort": "CHARLS",
                    "population": pop_nm,
                    "pop_N": len(s),
                    "medication": mname,
                    "n_Yes": int(vc.get("1_Yes", 0)),
                    "n_Explicit_No": int(vc.get("2_Explicit_No", 0)),
                    "n_Skip_DiseaseFree": int(vc.get("3_Skip_DiseaseFree", 0)),
                    "n_True_Unknown": int(vc.get("4_Unknown", 0)),
                    "pct_True_Unknown": 100.0 * int(vc.get("4_Unknown", 0)) / len(s),
                }
            )
    ch["cluster_unit_ok"] = ch["communityID"].notna().astype(int)
    ch["m1_cov_ok"] = (
        ch["age"].notna() & ch["female"].isin([0.0, 1.0]) & ch["cluster_unit_ok"].eq(1)
    ).astype(int)
    ch["m2_cov_ok"] = (ch["m1_cov_ok"].eq(1) & ch["m2_complete"].eq(1)).astype(int)
    base_m3_lab = (
        ch["m2_cov_ok"].eq(1)
        & ch["sbp_clean"].notna()
        & ch["dyslip_new_harm"].notna()
        & ch["egfr_clean"].notna()
    )
    ch["m3_cov_oldMed0_ok"] = base_m3_lab.astype(int)
    ch["m3_cov_strictMed_ok"] = (
        base_m3_lab
        & ch["med_htn_strict"].notna()
        & ch["med_lipid_strict"].notna()
        & ch["med_diab_strict_p2b"].notna()
    ).astype(int)
    ch["m3_cov_strictHtnLipMed_ok"] = (
        base_m3_lab & ch["med_htn_strict"].notna() & ch["med_lipid_strict"].notna()
    ).astype(int)
    ch["m3_cov_oldM3_hibpeDyslip_ok"] = (
        ch["m2_cov_ok"].eq(1)
        & ch["htn_old"].notna()
        & ch["dyslip_old"].notna()
        & ch["egfr_clean"].notna()
    ).astype(int)
    ch.to_csv(IND_DIR / "charls_pre2b_baseline.csv", index=True, encoding="utf-8-sig")
    return (ch, dis_rows, med_rows)


def derive_elsa_w1_to_w4_3diseases(w1, w2, w3, w4):
    w1_im_cols = [c for c in w1.columns if c.lower().startswith("hedim")]
    w1_ia_cols = [c for c in w1.columns if c.lower().startswith("hedia")]
    w2_im_cols = [c for c in w2.columns if c.lower().startswith("hedim0")]
    w2_ia_cols = [c for c in w2.columns if c.lower().startswith("hedia0")]
    sub_defs = [
        ("an", [2], "HeDiaC2", "HeDiaN2", "an", "an"),
        ("mi", [3], "HeDiaC3", "HeDiaN3", "mi", "mi"),
        ("hf", [4], "HeDiaC4", "HeDiaN4", "hf", "hf"),
        ("hm", [5], "HeDiaC5", "HeDiaN5", "hm", "hm"),
        ("ar", [6], "HeDiaC6", "HeDiaN6", "ar", "ar"),
        ("ot", [51, 52, 85], "HeDiaC9", "HeDiaN9", "ot", "95"),
        ("di", [7], "HeDiaC7", "HeDiaN7", "di", "di"),
        ("st", [8], "HeDiaC8", "HeDiaN8", "st", "st"),
    ]
    sub_pos, sub_neg, sub_unk, sub_w4_den = ({}, {}, {}, {})
    sub_w4_rem23 = {}
    for s, codes, c2, n2, ac_sfx, ia_sfx in sub_defs:
        if s == "ot":
            w1_valid = w1[w1_im_cols].isin([85]).any(axis=1)
            w1_invalid_ot = w1[w1_ia_cols].eq(95).any(axis=1) & ~w1_valid
            pos = w1_valid.copy()
            pos = pos & ~(w2[c2].eq(2) & w2[n2].isin([1, 4]))
            w2_c_valid = w2[c2].eq(1) & ~w1_invalid_ot
            pos = (
                pos
                | w2[w2_im_cols].isin(codes).any(axis=1)
                | w2_c_valid
                | w2[n2].isin([2, 3])
            )
        else:
            pos = w1[w1_im_cols].isin(codes).any(axis=1) | w1[w1_ia_cols].isin(
                codes
            ).any(axis=1)
            pos = pos & ~(w2[c2].eq(2) & w2[n2].isin([1, 4]))
            pos = (
                pos
                | w2[w2_im_cols].isin(codes).any(axis=1)
                | w2[w2_ia_cols].isin(codes).any(axis=1)
                | w2[c2].eq(1)
                | w2[n2].isin([2, 3])
            )
        if s == "di":
            pos = pos | w2["HeACd"].eq(1)
        w3_den = w3[f"hedac{ac_sfx}"].eq(2) & w3[f"hedan{ac_sfx}"].isin([1, 4])
        pos = pos & ~w3_den
        w3_new = w3[f"hedia{ia_sfx}"].eq(1)
        if s == "ot" and "hedim86" in w3.columns and ("hedim85" in w3.columns):
            w3_new = w3_new & ~(w3["hedim86"].eq(1) & ~w3["hedim85"].eq(1))
        pos = (
            pos
            | w3_new
            | w3[f"hedac{ac_sfx}"].eq(1)
            | w3[f"hedan{ac_sfx}"].isin([2, 3])
        )
        w4_den = w4[f"hedac{ac_sfx}"].eq(2) & w4[f"hedan{ac_sfx}"].isin([1, 4])
        w4_rem = w4[f"hedac{ac_sfx}"].eq(2) & w4[f"hedan{ac_sfx}"].isin([2, 3])
        pos = pos & ~w4_den
        if s == "ot":
            w4_new = w4["hedia95"].eq(1) & ~(w4["hedim86"].eq(1) & ~w4["hedim85"].eq(1))
        else:
            w4_new = w4[f"hedia{ia_sfx}"].eq(1) | w4[f"hedim{ia_sfx}"].eq(1)
        pos = pos | w4_new | w4[f"hedac{ac_sfx}"].eq(1) | w4_rem
        if s == "di":
            pos = pos | w4["heacd"].eq(1)
        exp_neg_w4 = w4[f"hedia{ia_sfx}"].eq(0) | w4_den
        if s != "ot":
            exp_neg_w4 = exp_neg_w4 | w4[f"hedim{ia_sfx}"].eq(0)
        else:
            exp_neg_w4 = exp_neg_w4 | w4["hedia95"].eq(1) & w4["hedim86"].eq(1) & ~w4[
                "hedim85"
            ].eq(1)
        if s == "di":
            exp_neg_w4 = exp_neg_w4 | w4["heacd"].eq(2)
        neg = exp_neg_w4 & ~pos
        unk = ~pos & ~neg
        sub_pos[s], sub_neg[s], sub_unk[s], sub_w4_den[s], sub_w4_rem23[s] = (
            pos,
            neg,
            unk,
            w4_den,
            w4_rem,
        )
    h_subs = ["an", "mi", "hf", "hm", "ar", "ot"]
    h_pos = np.logical_or.reduce([sub_pos[s] for s in h_subs])
    h_neg = ~h_pos & np.logical_and.reduce([sub_neg[s] for s in h_subs])
    h_unk = ~h_pos & ~h_neg
    out = {
        "diabetes": (sub_pos["di"], sub_neg["di"], sub_unk["di"], sub_w4_rem23["di"]),
        "heart": (
            h_pos,
            h_neg,
            h_unk,
            np.logical_or.reduce([sub_w4_rem23[s] for s in h_subs]),
        ),
        "stroke": (sub_pos["st"], sub_neg["st"], sub_unk["st"], sub_w4_rem23["st"]),
    }
    return (out, sub_pos, sub_neg, sub_unk)


def audit_elsa_pre2b():
    el = pd.read_csv(
        P2A_IND / "elsa_phase2a_w4_all_ge45.csv", index_col="idauniq", low_memory=False
    )
    el_cl = pd.read_csv(
        P2A_IND / "elsa_phase2a_path1_clustered.csv",
        index_col="idauniq",
        low_memory=False,
    )
    idx = el.index
    for col in [
        "profile_m1_local_proj",
        "profile_m2_locked_charls_proj",
        "profile_m3_denovo",
    ]:
        el[col] = el_cl[col].reindex(idx)
    g3 = (
        pd.read_stata(
            raw("h_elsa_g3.dta"),
            columns=[
                "idauniq",
                "r1diabe",
                "r2diabe",
                "r3diabe",
                "r4diabe",
                "r4diabf",
                "r1hearte",
                "r2hearte",
                "r3hearte",
                "r4hearte",
                "r4heartf",
                "r1stroke",
                "r2stroke",
                "r3stroke",
                "r4stroke",
                "r4strokf",
            ],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(idx)
    )
    w1_cols = [f"hedia{i:02d}" for i in range(1, 11)] + [
        f"hedim{i:02d}" for i in range(1, 8)
    ]
    w1 = (
        pd.read_stata(
            raw("wave_1_core_data_v3.dta"),
            columns=["idauniq", *w1_cols],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(idx)
    )
    w2_cols = (
        [f"HeDiaC{i}" for i in range(2, 10)]
        + [f"HeDiaN{i}" for i in range(2, 10)]
        + [f"hedia{i:02d}" for i in range(1, 10)]
        + [f"hedim{i:02d}" for i in range(1, 9)]
        + ["HeACd"]
    )
    w2 = (
        pd.read_stata(
            raw("wave_2_core_data_v4.dta"),
            columns=["idauniq", *w2_cols],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(idx)
    )
    subs = ["an", "mi", "hf", "hm", "ar", "di", "st"]
    w3_cols = [f"{p}{s}" for s in subs for p in ("hedac", "hedan", "hedia")] + [
        "hedacot",
        "hedanot",
        "hedia95",
    ]
    with pd.read_stata(raw("wave_3_elsa_data_v4.dta"), iterator=True) as reader:
        w3_avail = set(reader.variable_labels())
    for opt in ("hedim85", "hedim86"):
        if opt in w3_avail:
            w3_cols.append(opt)
    w3 = (
        pd.read_stata(
            raw("wave_3_elsa_data_v4.dta"),
            columns=["idauniq", *w3_cols],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(idx)
    )
    w4_cols = [
        f"{p}{s}" for s in subs for p in ("hedac", "hedan", "hedia", "hedim")
    ] + [
        "hedacot",
        "hedanot",
        "hedia95",
        "hedim85",
        "hedim86",
        "heacd",
        "hedia96",
        "hedim96",
    ]
    w4 = (
        pd.read_stata(
            raw("wave_4_elsa_data_v3.dta"),
            columns=["idauniq", *w4_cols],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(idx)
    )
    res3, sub_pos, sub_neg, sub_unk = derive_elsa_w1_to_w4_3diseases(w1, w2, w3, w4)
    for d in ["diabetes", "heart", "stroke"]:
        pos, neg, unk, _ = res3[d]
        el[f"base_{d}_contemp"] = np.where(pos, 1.0, np.where(neg, 0.0, np.nan))
    for s in ["an", "mi", "hf", "hm", "ar", "ot", "di", "st"]:
        el[f"base_sub_{s}_contemp"] = np.where(
            sub_pos[s], 1.0, np.where(sub_neg[s], 0.0, np.nan)
        )
    m_p1 = el["train_phase2a_path1"].eq(1)
    m_exp = el["train_phase2a_expanded"].eq(1)
    dis_rows = []
    for pop_nm, pmask in [
        (f"ELSA_Path1_{int(m_p1.sum())}", m_p1),
        (f"ELSA_Expanded_{int(m_exp.sum())}", m_exp),
    ]:
        for d, gcol, fcol in [
            ("diabetes", "r4diabe", "r4diabf"),
            ("heart", "r4hearte", "r4heartf"),
            ("stroke", "r4stroke", "r4strokf"),
        ]:
            pos, neg, unk, rem23 = res3[d]
            p11 = el[f"base_{d}_strict3st"]
            contemp = el[f"base_{d}_contemp"]
            f6 = g3[fcol].eq(6)
            f3 = g3[fcol].eq(3)
            n_0to1 = int((pmask & p11.eq(0) & contemp.eq(1)).sum())
            n_0to1_f6 = int((pmask & p11.eq(0) & contemp.eq(1) & f6).sum())
            n_0to1_f3 = int((pmask & p11.eq(0) & contemp.eq(1) & f3).sum())
            n_0to1_other = n_0to1 - n_0to1_f6 - n_0to1_f3
            n_0tounk = int((pmask & p11.eq(0) & contemp.isna()).sum())
            n_1to0 = int((pmask & p11.eq(1) & contemp.eq(0)).sum())
            int((pmask & p11.isna() & contemp.eq(1)).sum())
            n_f6_tot = int((pmask & f6).sum())
            n_f6_pos = int((pmask & f6 & pos).sum())
            n_f6_neg = int((pmask & f6 & neg).sum())
            dis_rows.append(
                {
                    "cohort": pop_nm,
                    "disease": d,
                    "pop_N": int(pmask.sum()),
                    "p11_pos": int((pmask & p11.eq(1)).sum()),
                    "p11_neg": int((pmask & p11.eq(0)).sum()),
                    "p11_unk": int((pmask & p11.isna()).sum()),
                    "contemp_pos": int((pmask & pos).sum()),
                    "contemp_neg": int((pmask & neg).sum()),
                    "contemp_unk": int((pmask & unk).sum()),
                    "shift_0_to_1_total": n_0to1,
                    "  from_r4f6_W5W9_backfill": n_0to1_f6,
                    "  from_r4f3_hedan2or3_remissionOrNow": n_0to1_f3,
                    "  from_r4f0_other": n_0to1_other,
                    "shift_0_to_Unk_W4_DK": n_0tounk,
                    "shift_1_to_0": n_1to0,
                    "r4_backfill_f6_total": n_f6_tot,
                    "r4_backfill_f6_W1W4_pos": n_f6_pos,
                    "r4_backfill_f6_zero_W1W4_retained0": n_f6_neg,
                }
            )
            if pop_nm.startswith("ELSA_Path1") and (
                n_1to0 > 0 or n_0to1_other > 0 or n_0tounk > 0
            ):
                if n_1to0 > 0:
                    m_diag = pmask & p11.eq(1) & contemp.eq(0)
                if n_0to1_other > 0:
                    m_diag = pmask & p11.eq(0) & contemp.eq(1) & ~f6 & ~f3
                    if d == "heart":
                        for s in ["an", "mi", "hf", "hm", "ar", "ot"]:
                            cnt_s = int((m_diag & sub_pos[s]).sum())
                            if cnt_s:
                                pass
                    else:
                        s = "di" if d == "diabetes" else "st"
    md_yes = el["med_diab_cat"].eq("1_Yes")
    md_no = el["med_diab_cat"].eq("2_Explicit_No")
    el["med_diab_cat_p2b"] = np.select(
        [md_yes, md_no, el["base_diabetes_contemp"].eq(0)],
        ["1_Yes", "2_Explicit_No", "3_Skip_DiseaseFree"],
        default="4_Unknown",
    )
    el["med_diab_strict_p2b"] = np.where(
        md_yes, 1.0, np.where(md_no | el["base_diabetes_contemp"].eq(0), 0.0, np.nan)
    )
    el["base_dm_C_contemp"] = np.where(
        el["base_diabetes_contemp"].eq(1) | md_yes,
        1.0,
        np.where(el["base_diabetes_contemp"].eq(0), 0.0, np.nan),
    )
    el["base_dm_A_contemp"] = np.where(
        el["base_dm_C_contemp"].eq(1) | (el["hba1c_clean"] >= 6.5),
        1.0,
        np.where(
            el["base_dm_C_contemp"].eq(0) & el["hba1c_clean"].lt(6.5), 0.0, np.nan
        ),
    )
    el["base_dm_B_contemp"] = np.where(
        el["base_dm_C_contemp"].eq(1)
        | (el["hba1c_clean"] >= 6.5)
        | (el["glu_clean"] >= 126.0),
        1.0,
        np.where(
            el["base_dm_C_contemp"].eq(0)
            & el["hba1c_clean"].lt(6.5)
            & el["glu_clean"].lt(126.0),
            0.0,
            np.nan,
        ),
    )
    for tag, dm_col in [
        ("CritC", "base_dm_C_contemp"),
        ("CritA", "base_dm_A_contemp"),
        ("CritB", "base_dm_B_contemp"),
    ]:
        cmm, st4 = build_start4_and_cmm(
            el[dm_col].to_numpy(),
            el["base_heart_contemp"].to_numpy(),
            el["base_stroke_contemp"].to_numpy(),
        )
        el[f"base_cmm_{tag}"] = cmm
        el[f"start4_{tag}"] = st4
    el["cluster_unit_ok"] = el["hh4hhid"].notna().astype(int)
    el["m1_cov_ok"] = (
        el["age_core_pref"].notna()
        & el["female"].isin([0.0, 1.0])
        & el["cluster_unit_ok"].eq(1)
    ).astype(int)
    el["m2_cov_ok"] = (el["m1_cov_ok"].eq(1) & el["m2_complete"].eq(1)).astype(int)
    el["m2_nodrink_cov_ok"] = (
        el["m1_cov_ok"].eq(1) & el["m2_nodrink_complete"].eq(1)
    ).astype(int)
    base_m3_el = (
        el["m2_cov_ok"].eq(1) & el["sbp_clean"].notna() & el["dyslip_new_harm"].notna()
    )
    base_m3_el_nd = (
        el["m2_nodrink_cov_ok"].eq(1)
        & el["sbp_clean"].notna()
        & el["dyslip_new_harm"].notna()
    )
    el["m3_cov_oldMed0_ok"] = base_m3_el.astype(int)
    el["m3_cov_strictMed_ok"] = (
        base_m3_el
        & el["med_htn_strict"].notna()
        & el["med_lipid_strict"].notna()
        & el["med_diab_strict_p2b"].notna()
    ).astype(int)
    el["m3_cov_strictHtnLipMed_ok"] = (
        base_m3_el & el["med_htn_strict"].notna() & el["med_lipid_strict"].notna()
    ).astype(int)
    el["m3_cov_oldM3_hibpeDyslip_ok"] = (
        el["m2_cov_ok"].eq(1) & el["htn_old"].notna() & el["dyslip_old"].notna()
    ).astype(int)
    el = el.copy()
    el["m3_cov_nodrink_strictMed_ok"] = (
        base_m3_el_nd
        & el["med_htn_strict"].notna()
        & el["med_lipid_strict"].notna()
        & el["med_diab_strict_p2b"].notna()
    ).astype(int)
    med_rows = []
    for pop_nm, pmask in [
        (f"ELSA_Path1_{int(m_p1.sum())}", m_p1),
        ("ELSA_Path1_CMMfree_CritA", m_p1 & el["base_cmm_CritA"].eq(0)),
        (f"ELSA_Expanded_{int(m_exp.sum())}", m_exp),
    ]:
        s = el[pmask]
        for mname, col in [
            ("med_diab", "med_diab_cat_p2b"),
            ("med_htn", "med_htn_cat"),
            ("med_lipid", "med_lipid_cat"),
        ]:
            vc = s[col].value_counts()
            n_skip = int(
                vc.get("3_Skip_DiseaseFree", 0) + vc.get("3_Skip_NotApplicable", 0)
            )
            med_rows.append(
                {
                    "cohort": "ELSA",
                    "population": pop_nm,
                    "pop_N": len(s),
                    "medication": mname,
                    "n_Yes": int(vc.get("1_Yes", 0)),
                    "n_Explicit_No": int(vc.get("2_Explicit_No", 0)),
                    "n_Skip_DiseaseFree": n_skip,
                    "n_True_Unknown": int(vc.get("4_Unknown", 0)),
                    "pct_True_Unknown": 100.0 * int(vc.get("4_Unknown", 0)) / len(s),
                }
            )
    el.to_csv(IND_DIR / "elsa_pre2b_baseline.csv", index=True, encoding="utf-8-sig")
    return (el, dis_rows, med_rows)


if __name__ == "__main__":
    audit_charls_pre2b()
    audit_elsa_pre2b()
