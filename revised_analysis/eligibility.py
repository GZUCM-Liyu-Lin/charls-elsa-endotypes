from study import raw, P11_IND, P2A_IND

IND_DIR = P2A_IND
import numpy as np
import pandas as pd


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


def compute_epwv(age, sbp, dbp):
    mbp = dbp + 0.4 * (sbp - dbp)
    return (
        9.587
        - 0.402 * age
        + 0.00456 * age**2
        - 2.621e-05 * age**2 * mbp
        + 0.003176 * age * mbp
        - 0.01832 * mbp
    ).where(age.notna() & mbp.notna())


def derive_elsa_w1_to_w4_contemp_cancer(w1, w2, w3, w4):
    w1_cols = [f"hedib{i:02d}" for i in range(1, 11)]
    w2_new_cols = [f"hedib{i:02d}" for i in range(1, 5)]
    pos = w1[w1_cols].eq(5).any(axis=1)
    pos = pos & ~(w2["HeDiaD5"].eq(2) & w2["HeDiaM5"].isin([1, 4]))
    pos = (
        pos
        | w2[w2_new_cols].eq(5).any(axis=1)
        | w2["HeDiaD5"].eq(1)
        | w2["HeDiaM5"].isin([2, 3])
    )
    w3_denied = w3["hedbdca"].eq(2) & w3["hedbmca"].isin([1, 4])
    pos = pos & ~w3_denied
    pos = (
        pos
        | w3["dhedibca"].eq(1)
        | w3["hedbdca"].eq(1)
        | w3["hedbmca"].isin([2, 3])
        | w3["heleuk"].isin([1, 2])
    )
    w4_denied = w4["hedbdca"].eq(2) & w4["hedbmca"].isin([1, 4])
    pos = pos & ~w4_denied
    pos = (
        pos
        | w4["hedibca"].eq(1)
        | w4["hedbdca"].eq(1)
        | w4["hedbmca"].isin([2, 3])
        | w4["heleuk"].isin([1, 2])
    )
    pos = pos | w4["hecanb"].eq(1) | w4["hecanbb"].eq(1)
    neg = (w4["hedibca"].eq(0) | w4_denied) & ~pos
    unk = ~pos & ~neg
    status = pd.Series(np.where(pos, 1.0, np.where(neg, 0.0, np.nan)), index=w4.index)
    return (status, pos, neg, unk, w4_denied)


def elsa_training():
    el_b = pd.read_csv(
        P11_IND / "elsa_p11_baseline_individual.csv",
        index_col="idauniq",
        low_memory=False,
    )
    assert not el_b.index.duplicated().any(), "Duplicate idauniq in ELSA baseline!"
    g3 = (
        pd.read_stata(
            raw("h_elsa_g3.dta"),
            columns=[
                "idauniq",
                "r1cancre",
                "r2cancre",
                "r3cancre",
                "r4cancre",
                "r4cancrf",
            ],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(el_b.index)
    )
    w1 = (
        pd.read_stata(
            raw("wave_1_core_data_v3.dta"),
            columns=["idauniq", *[f"hedib{i:02d}" for i in range(1, 11)]],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(el_b.index)
    )
    w2 = (
        pd.read_stata(
            raw("wave_2_core_data_v4.dta"),
            columns=[
                "idauniq",
                "HeDibW5",
                "HeDiaD5",
                "HeDiaM5",
                "HeDiDS5",
                "hedib01",
                "hedib02",
                "hedib03",
                "hedib04",
            ],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(el_b.index)
    )
    w3 = (
        pd.read_stata(
            raw("wave_3_elsa_data_v4.dta"),
            columns=[
                "idauniq",
                "hedbwca",
                "hedbdca",
                "hedbmca",
                "hedbsca",
                "dhedibca",
                "hedibca",
                "heleuk",
            ],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(el_b.index)
    )
    w4 = (
        pd.read_stata(
            raw("wave_4_elsa_data_v3.dta"),
            columns=[
                "idauniq",
                "HeBdiaCA",
                "hedbwca",
                "hedbdca",
                "hedbmca",
                "hedbsca",
                "hedibca",
                "hedib96",
                "heleuk",
                "hecanb",
                "hecanbb",
            ],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(el_b.index)
    )
    cancer_3st, pos, neg, unk, w4_denied = derive_elsa_w1_to_w4_contemp_cancer(
        w1, w2, w3, w4
    )
    el_b["base_cancer_contemp"] = cancer_3st
    pos_no_r4f3 = pos & ~(w4["hedbdca"].eq(2) & w4["hedbmca"].isin([2, 3]))
    neg_no_r4f3 = (w4["hedibca"].eq(0) | w4["hedbdca"].eq(2)) & ~pos_no_r4f3
    el_b["base_cancer_contemp_r4f6only"] = np.where(
        pos_no_r4f3, 1.0, np.where(neg_no_r4f3, 0.0, np.nan)
    )
    r4c_clean = clean_neg(g3["r4cancre"]).where(lambda s: s.isin([0.0, 1.0]))
    r4f = g3["r4cancrf"]
    pos_w4_direct = (
        w4["hedibca"].eq(1)
        | w4["hedbdca"].eq(1)
        | w4["hecanb"].eq(1)
        | w4["hecanbb"].eq(1)
        | w4["heleuk"].isin([1, 2])
    )
    pos_w4_remission_or_now = w4["hedbdca"].eq(2) & w4["hedbmca"].isin([2, 3])
    w2["HeDiaD5"].eq(2) & w2["HeDiaM5"].isin([1, 4])
    triple_neg8_g3zero = (
        unk
        & r4c_clean.eq(0.0)
        & w4[["hedibca", "HeBdiaCA", "hedib96"]].eq(-8).all(axis=1)
    )
    el_b["r4cancrf"] = r4f
    el_b["w4_direct_cancer_pos"] = pos_w4_direct.astype(int)
    el_b["w4_remission_or_now_pos"] = pos_w4_remission_or_now.astype(int)
    el_b["w4_triple_neg8_g3zero_unk"] = triple_neg8_g3zero.astype(int)
    el_b["rcii_raw"] = np.log(el_b["rc_clean"] * el_b["crp_clean"] / 10.0)
    el_b["epwv_core_age"] = compute_epwv(
        el_b["age_core_pref"], el_b["sbp_clean"], el_b["dbp_clean"]
    )
    el_b["epwv_nurse_age"] = compute_epwv(
        el_b["age_nurse_pref"], el_b["sbp_clean"], el_b["dbp_clean"]
    )
    el_b["whtr_raw"] = el_b["waist_clean"] / el_b["ht_cm_clean"]
    el_b["hgs_bmi_raw"] = el_b["hgs_clean"] / el_b["bmi_clean"]
    m_p1_5ax = (
        el_b["ge45_core_rule"].eq(1)
        & el_b["fastelig"].eq(1)
        & el_b["glu_clean"].notna()
        & el_b["hba1c_clean"].notna()
        & el_b["rc_clean"].notna()
        & el_b["crp_clean"].notna()
        & el_b["phys3_ok"].eq(1)
    )
    m_exp_5ax = (
        el_b["ge45_core_rule"].eq(1)
        & el_b["hba1c_clean"].notna()
        & el_b["rc_clean"].notna()
        & el_b["crp_clean"].notna()
        & el_b["phys3_ok"].eq(1)
    )
    el_b["train_phase2a_path1"] = (
        m_p1_5ax & el_b["base_cancer_contemp"].eq(0) & el_b["female"].isin([0.0, 1.0])
    ).astype(int)
    el_b["train_phase2a_path1_r4f6only"] = (
        m_p1_5ax
        & el_b["base_cancer_contemp_r4f6only"].eq(0)
        & el_b["female"].isin([0.0, 1.0])
    ).astype(int)
    el_b["train_phase2a_expanded"] = (
        m_exp_5ax & el_b["base_cancer_contemp"].eq(0) & el_b["female"].isin([0.0, 1.0])
    ).astype(int)
    tr_p1 = el_b[el_b["train_phase2a_path1"].eq(1)].copy()
    tr_exp = el_b[el_b["train_phase2a_expanded"].eq(1)].copy()
    for lbl, tr_df, req_cols in [
        (
            "ELSA_Path1",
            tr_p1,
            [
                "glu_clean",
                "hba1c_clean",
                "rcii_raw",
                "epwv_core_age",
                "epwv_nurse_age",
                "whtr_raw",
                "hgs_bmi_raw",
            ],
        ),
        (
            "ELSA_Expanded",
            tr_exp,
            [
                "hba1c_clean",
                "rcii_raw",
                "epwv_core_age",
                "epwv_nurse_age",
                "whtr_raw",
                "hgs_bmi_raw",
            ],
        ),
    ]:
        assert not tr_df.index.duplicated().any(), f"Duplicate IDs in {lbl}!"
        assert tr_df["female"].isin([0.0, 1.0]).all(), f"Invalid sex in {lbl}!"
        assert tr_df["age_core_pref"].between(45, 90).all(), f"Invalid age in {lbl}!"
        for col in req_cols:
            assert tr_df[col].notna().all() and np.isfinite(tr_df[col]).all(), (
                f"Non-finite {col} in {lbl}!"
            )
    tr_p1.to_csv(
        IND_DIR / "elsa_phase2a_path1_training.csv", index=True, encoding="utf-8-sig"
    )
    tr_exp.to_csv(
        IND_DIR / "elsa_phase2a_expanded_hba1c_training.csv",
        index=True,
        encoding="utf-8-sig",
    )
    el_b.to_csv(
        IND_DIR / "elsa_phase2a_w4_all_ge45.csv", index=True, encoding="utf-8-sig"
    )


def charls_training():
    d = pd.read_csv(
        P11_IND / "charls_p11_baseline_individual.csv", index_col="ID", low_memory=False
    )
    d.index = norm_id(d.index.to_series())
    assert d.index.is_unique
    d.to_csv(P2A_IND / "charls_phase2a_w3_all_ge45.csv", encoding="utf-8-sig")
    x = d.loc[d.train_phase2a.eq(1)].copy()
    x["rcii_raw"] = np.log(x.rc_clean * x.crp_clean / 10)
    x["epwv_raw"] = compute_epwv(x.age, x.sbp_clean, x.dbp_clean)
    x["whtr_raw"] = x.waist_clean / (100 * x.height_m_clean)
    x["hgs_bmi_raw"] = x.hgs_clean / x.bmi_clean
    assert (
        np.isfinite(x[["rcii_raw", "epwv_raw", "whtr_raw", "hgs_bmi_raw"]]).all().all()
    )
    x.to_csv(P2A_IND / "charls_phase2a_training.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    charls_training()
    elsa_training()
