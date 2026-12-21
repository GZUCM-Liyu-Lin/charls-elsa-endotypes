from __future__ import annotations
from study import REV, raw, RSCRIPT
import subprocess
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

SUP = REV / "phase3_support"
PRIV = SUP / "individual_records"
SUP.mkdir(parents=True, exist_ok=True)
PRIV.mkdir(parents=True, exist_ok=True)
from clocks import (
    ELSA_HEART_SUBTYPES,
    ELSA_SUBTYPES,
    build_cmm_3state,
    clean_neg,
    compute_endpoint_clock,
    reconstruct_elsa_wave_by_wave_revocation,
)
from model_core import fit_cox_and_robust_vcov

PROFILES = ["P1", "P2", "P3", "P4"]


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


def poisson_rate_ci(events: int, py: float) -> tuple[float, float, float]:
    if py <= 0 or np.isnan(py):
        return (np.nan, np.nan, np.nan)
    rate = events / py * 1000.0
    lo = 0.0 if events == 0 else 0.5 * chi2.ppf(0.025, 2 * events) / py * 1000.0
    hi = 0.5 * chi2.ppf(0.975, 2 * (events + 1)) / py * 1000.0
    return (float(rate), float(lo), float(hi))


def bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    valid = ~np.isnan(arr)
    q = np.full_like(arr, np.nan)
    m = int(valid.sum())
    if m == 0:
        return q.tolist()
    pv = arr[valid]
    order = np.argsort(pv)
    ranks = np.arange(1, m + 1, dtype=float)
    q_ord = np.minimum.accumulate((pv[order] * m / ranks)[::-1])[::-1]
    q_ord = np.clip(q_ord, 0.0, 1.0)
    qv = np.empty(m, dtype=float)
    qv[order] = q_ord
    q[valid] = qv
    return q.tolist()


def wald_chunk(
    params: pd.Series, V: pd.DataFrame, terms: list[str]
) -> tuple[float, int, float]:
    b = params.loc[terms].to_numpy(dtype=float)
    Vm = V.loc[terms, terms].to_numpy(dtype=float)
    stat = float(b.T @ np.linalg.solve(Vm, b))
    p = float(1.0 - chi2.cdf(max(stat, 0.0), df=len(terms)))
    return (stat, len(terms), p)


def reconstruct_approved_charls_waves() -> dict:
    ch_mod = pd.read_csv(
        REV / "pre2b/individual_records/charls_p2b_modeling_9925.csv", low_memory=False
    )
    ch_mod["ID"] = norm_id(ch_mod["ID"])
    ch_mod = ch_mod.set_index("ID")
    idx = ch_mod.index
    n = len(idx)
    assert n == 9925
    w4_zip, w5_zip, w6_zip = (
        raw("CHARLS2018r.zip"),
        raw("CHARLS2020r.zip"),
        raw("CHARLS_W6.zip"),
    )

    def read_z(zp, mem, cols):
        with ZipFile(zp) as z:
            d = pd.read_stata(
                BytesIO(z.read(mem)), columns=cols, convert_categoricals=False
            )
        d["ID"] = norm_id(d["ID"])
        return d.drop_duplicates("ID").set_index("ID").reindex(idx)

    w4_si = read_z(w4_zip, "Sample_Infor.dta", ["ID", "iyear", "imonth", "died"])
    w5_si = read_z(w5_zip, "Sample_Infor.dta", ["ID", "iyear", "imonth", "died"])
    w6_si = read_z(
        w6_zip,
        "CHARLS-W6-2023/Sample_Infor.dta",
        ["ID", "res_wave", "iyear", "imonth", "died"],
    )

    def get_3st(zp, mem, direct, comp):
        raw = read_z(
            zp, mem, ["ID"] + [f"{p}_{k}_" for k in (3, 7, 8) for p in (direct, comp)]
        )
        return {
            d: np.select(
                [
                    raw[f"{direct}_{k}_"].eq(1) | raw[f"{comp}_{k}_"].isin([1, 2, 3]),
                    raw[f"{direct}_{k}_"].eq(2),
                ],
                [1.0, 0.0],
                default=np.nan,
            )
            for d, k in [("diabetes", 3), ("heart", 7), ("stroke", 8)]
        }

    w4_d = get_3st(w4_zip, "Health_Status_and_Functioning.dta", "da007", "da010_w2_2")
    w5_d = get_3st(w5_zip, "Health_Status_and_Functioning.dta", "da003", "da002")
    with ZipFile(w6_zip) as z:
        h6_l = []
        c6 = ["ID"] + [f"{p}_{k}_" for k in (3, 7, 8) for p in ("da011", "da012")]
        for yr in (2021, 2022, 2023):
            hd = pd.read_stata(
                BytesIO(z.read(f"CHARLS-W6-{yr}/Health_Status_and_Functioning.dta")),
                columns=c6,
                convert_categoricals=False,
            )
            hd["ID"] = norm_id(hd["ID"])
            hd["file_year"] = yr
            h6_l.append(hd)
    h6 = (
        pd.concat(h6_l, ignore_index=True)
        .set_index("ID")
        .join(w6_si[["res_wave", "died"]], how="inner")
    )
    h6 = h6.loc[h6["died"].eq(0) & h6["file_year"].eq(h6["res_wave"])]
    h6 = h6.loc[~h6.index.duplicated()].reindex(idx)
    w6_d = {
        d: np.select(
            [
                h6[f"da011_{k}_"].eq(1) | h6[f"da012_{k}_"].isin([1, 2, 3]),
                h6[f"da011_{k}_"].eq(2),
            ],
            [1.0, 0.0],
            default=np.nan,
        )
        for d, k in [("diabetes", 3), ("heart", 7), ("stroke", 8)]
    }
    wd = {}
    fbs = {4: 2018.5, 5: 2020.5, 6: 2022.0}
    for wn, si in [(4, w4_si), (5, w5_si), (6, w6_si)]:
        yr, mo = (
            pd.to_numeric(si["iyear"], errors="coerce"),
            pd.to_numeric(si["imonth"], errors="coerce"),
        )
        wd[wn] = (
            (yr + (mo.where(mo.between(1, 12), 7.5) - 0.5) / 12.0)
            .where(yr.between(2017, 2024))
            .to_numpy()
        )
    dt_w3 = ch_mod["t0_w3"].to_numpy(dtype=float)
    any_died = ch_mod["died_any"].eq(1).to_numpy()
    ddt_mid = ch_mod["death_date_mid"].to_numpy(dtype=float)
    bd_A = ch_mod["base_dm_A_contemp"].to_numpy(dtype=float)
    bh = ch_mod["base_heart_contemp"].to_numpy(dtype=float)
    bs = ch_mod["base_stroke_contemp"].to_numpy(dtype=float)
    dw = {4: w4_d["diabetes"], 5: w5_d["diabetes"], 6: w6_d["diabetes"]}
    hw = {4: w4_d["heart"], 5: w5_d["heart"], 6: w6_d["heart"]}
    sw = {4: w4_d["stroke"], 5: w5_d["stroke"], 6: w6_d["stroke"]}
    bcmm, st4, cmmw, _ = build_cmm_3state(bd_A, bh, bs, [4, 5, 6], dw, hw, sw)
    ck_cmm = compute_endpoint_clock(
        dt_w3, [4, 5, 6], wd, fbs, cmmw, bcmm, any_died, ddt_mid, True
    )
    ref_st = ch_mod["CritA_LiveOnly_cmm_status_mid"].to_numpy(dtype=float)
    ref_tm = ch_mod["CritA_LiveOnly_cmm_time_mid"].to_numpy(dtype=float)
    assert np.all(
        np.isclose(
            np.nan_to_num(ck_cmm["status_mid"], nan=-9), np.nan_to_num(ref_st, nan=-9)
        )
    ), "CHARLS Pre2B CMM status mismatch!"
    assert np.all(
        np.isclose(
            np.nan_to_num(ck_cmm["time_mid"], nan=-9),
            np.nan_to_num(ref_tm, nan=-9),
            atol=1e-09,
        )
    ), "CHARLS Pre2B CMM time mismatch!"
    alive_w = {
        4: w4_si["died"].eq(0).to_numpy()
        & (
            np.isfinite(wd[4])
            | np.isfinite(dw[4])
            | np.isfinite(hw[4])
            | np.isfinite(sw[4])
        ),
        5: w5_si["died"].eq(0).to_numpy()
        & (
            np.isfinite(wd[5])
            | np.isfinite(dw[5])
            | np.isfinite(hw[5])
            | np.isfinite(sw[5])
        ),
        6: w6_si["died"].eq(0).to_numpy()
        & (
            np.isfinite(wd[6])
            | np.isfinite(dw[6])
            | np.isfinite(hw[6])
            | np.isfinite(sw[6])
        ),
    }
    return {
        "df": ch_mod,
        "t0": dt_w3,
        "waves_all": [4, 5, 6],
        "waves_death": [4, 5, 6],
        "wd": wd,
        "fbs": fbs,
        "dw": dw,
        "hw": hw,
        "sw": sw,
        "cmmw": cmmw,
        "bd": bd_A,
        "bh": bh,
        "bs": bs,
        "bcmm": bcmm,
        "start4": st4,
        "died": any_died,
        "ddt": ddt_mid,
        "alive_w": alive_w,
    }


def reconstruct_approved_elsa_waves() -> dict:
    el_mod = pd.read_csv(
        REV / "pre2b/individual_records/elsa_p2b_modeling_path1_3281.csv",
        low_memory=False,
    ).set_index("idauniq")
    el_base = (
        pd.read_csv(
            REV / "pre2b/individual_records/elsa_pre2b_baseline.csv", low_memory=False
        )
        .set_index("idauniq")
        .reindex(el_mod.index)
    )
    idx_all = el_mod.index
    n = len(idx_all)
    assert n == 3281
    g3_cols = ["idauniq", "radyear"] + [
        f"r{w}{s}" for w in [4, 5, 6, 7, 8, 9] for s in ["iwstat", "iwindy", "iwindm"]
    ]
    g3 = (
        pd.read_stata(
            raw("h_elsa_g3.dta"),
            columns=list(dict.fromkeys(g3_cols)),
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(idx_all)
    )
    sub_raw = {
        s: {4: el_base[f"base_sub_{s}_contemp"].to_numpy().astype(float)}
        for s in ELSA_SUBTYPES
    }
    wave_files = {
        5: "wave_5_elsa_data_v4.dta",
        6: "wave_6_elsa_data_v2.dta",
        7: "wave_7_elsa_data.dta",
        8: "wave_8_elsa_data_eul_v2.dta",
        9: "wave_9_elsa_data_eul_v2.dta",
    }
    in_w = {4: np.ones(n, dtype=bool)}
    for w, fn in wave_files.items():
        with pd.read_stata(raw(fn), iterator=True) as reader:
            avail = set(reader.variable_labels())
        ot_sfx = "ot" if w <= 7 else "95"
        want = ["idauniq"] + [
            f"{p}{s}"
            for s in ["an", "mi", "hf", "hm", "ar", "st", "di"]
            for p in ("hedaw", "hedac", "hedan", "hedia", "hedim")
            if f"{p}{s}" in avail
        ]
        want += [
            c
            for c in (
                f"hedaw{ot_sfx}",
                f"hedac{ot_sfx}",
                f"hedan{ot_sfx}",
                "hedia95",
                "hedim85",
                "hedim86",
                "heacd",
                "HeACd",
            )
            if c in avail
        ]
        wdf = (
            pd.read_stata(
                raw(fn), columns=list(dict.fromkeys(want)), convert_categoricals=False
            )
            .drop_duplicates("idauniq")
            .set_index("idauniq")
        )
        in_w[w] = idx_all.isin(wdf.index)
        wdf = wdf.reindex(idx_all)
        heacd_col = (
            "heacd"
            if "heacd" in wdf.columns
            else "HeACd"
            if "HeACd" in wdf.columns
            else None
        )
        for s in ELSA_SUBTYPES:
            if s == "ot":
                ac_c, an_c = (f"hedac{ot_sfx}", f"hedan{ot_sfx}")
                w_den = wdf[ac_c].eq(2) & wdf[an_c].isin([1, 4])
                w_rem = wdf[ac_c].eq(2) & wdf[an_c].isin([2, 3])
                w_new = wdf["hedia95"].eq(1) & ~(
                    wdf["hedim86"].eq(1) & ~wdf["hedim85"].eq(1)
                )
                pos = (w_new | wdf[ac_c].eq(1) | w_rem).to_numpy()
                exp_neg = (
                    wdf["hedia95"].eq(0)
                    | wdf["hedia95"].eq(1)
                    & wdf["hedim86"].eq(1)
                    & ~wdf["hedim85"].eq(1)
                    | w_den
                ).to_numpy()
            else:
                ac_c, an_c, aw_c = (f"hedac{s}", f"hedan{s}", f"hedaw{s}")
                if ac_c in wdf.columns:
                    w_den = wdf[ac_c].eq(2) & wdf[an_c].isin([1, 4])
                    w_rem = wdf[ac_c].eq(2) & wdf[an_c].isin([2, 3])
                    w_conf = wdf[ac_c].eq(1)
                else:
                    w_den = wdf[an_c].isin([1, 4])
                    w_rem = wdf[an_c].isin([2, 3])
                    w_conf = wdf[aw_c].gt(0) & ~w_den
                w_new = (
                    wdf[f"hedia{s}"].eq(1)
                    | wdf[f"hedim{s}"].eq(1)
                    | (wdf[heacd_col].eq(1) if s == "di" and heacd_col else False)
                )
                pos = (w_new | w_conf | w_rem).to_numpy()
                exp_neg = (
                    wdf[f"hedia{s}"].eq(0)
                    | wdf[f"hedim{s}"].eq(0)
                    | w_den
                    | (wdf[heacd_col].eq(2) if s == "di" and heacd_col else False)
                ).to_numpy()
            sub_raw[s][w] = np.where(
                ~in_w[w], np.nan, np.where(pos, 1.0, np.where(exp_neg, 0.0, np.nan))
            )
    w10_map = {
        "an": ("heeveran", "henvran", "heothcv2"),
        "mi": ("heevermi", "henvrmi", "heothcv3"),
        "hf": ("heeverhf", "henvrhf", "heothcv4"),
        "hm": ("heeverhm", "henvrhm", "heothcv5"),
        "ar": ("heeverah", "henvrah", "heothcv6"),
        "ot": ("heeveroh", "henvroh", "heothcv9"),
        "st": ("heeverst", "henvrst", "heothcv7"),
        "di": ("heacd", "henvrdi", None),
    }
    w10 = (
        pd.read_stata(
            raw("wave_10_elsa_data_eul_v4.dta"),
            columns=list(
                dict.fromkeys(
                    ["idauniq", "iintdaty", "iintdatm"]
                    + [c for tr in w10_map.values() for c in tr if c]
                )
            ),
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
    )
    in_w[10] = idx_all.isin(w10.index)
    w10r = w10.reindex(idx_all)
    dm_indep_A = (
        el_base["med_diab_cat_p2b"].eq("1_Yes") | (el_base["hba1c_clean"] >= 6.5)
    ).to_numpy()
    rev_A, disp_A = ({}, {})
    for s, (ev_c, nvr_c, oth_c) in w10_map.items():
        nv = w10r[nvr_c].to_numpy()
        d_yes = (w10r[ev_c].eq(1) | (w10r[oth_c].eq(1) if oth_c else False)).to_numpy()
        not_oth = ~w10r[oth_c].eq(1) if oth_c else pd.Series(True, index=idx_all)
        d_no = (w10r[ev_c].eq(2) & not_oth).to_numpy()
        is_c1, is_d23, is_4, is_85 = (
            nv == 1,
            np.isin(nv, [2, 3]),
            nv == 4,
            np.isin(nv, [85, 86]),
        )
        sub_raw[s][10] = np.where(
            ~in_w[10],
            np.nan,
            np.where(
                d_yes | is_c1,
                1.0,
                np.where(d_no & ~(is_d23 | is_4 | is_85), 0.0, np.nan),
            ),
        )
        ind_A = dm_indep_A | d_yes if s == "di" else d_yes
        rev_A[s], disp_A[s] = (is_d23 & ~ind_A, (is_d23 | is_4 | is_85) & ~ind_A)
    fu_waves = [5, 6, 7, 8, 9, 10]
    fbs = {5: 2010.75, 6: 2012.75, 7: 2014.75, 8: 2016.75, 9: 2018.75, 10: 2022.25}
    wd = {}
    for w in [5, 6, 7, 8, 9]:
        yr, mo = (clean_neg(g3[f"r{w}iwindy"]), clean_neg(g3[f"r{w}iwindm"]))
        wd[w] = (
            (yr + (mo.where(mo.between(1, 12), 7.5) - 0.5) / 12.0)
            .where(yr.between(2009, 2022))
            .to_numpy()
        )
    yr10, mo10 = (clean_neg(w10r["iintdaty"]), clean_neg(w10r["iintdatm"]))
    wd[10] = (
        (yr10 + (mo10.where(mo10.between(1, 12), 7.5) - 0.5) / 12.0)
        .where(yr10.between(2020, 2024))
        .to_numpy()
    )
    dt_w4 = el_mod["t0_w4_later"].to_numpy(dtype=float)
    died_w56 = el_mod["died_w5_w6"].eq(1).to_numpy()
    d_ddt = el_mod["death_date_w5w6"].to_numpy(dtype=float)
    lp = (
        el_base["med_diab_cat_p2b"].eq("1_Yes") | (el_base["hba1c_clean"] >= 6.5)
    ).to_numpy()
    lu = el_base["hba1c_clean"].isna().to_numpy()
    rc = reconstruct_elsa_wave_by_wave_revocation(
        sub_raw, 4, fu_waves, rev_A, disp_A, "Retain_Prior", ELSA_HEART_SUBTYPES, lp, lu
    )
    assert np.all(
        rc["base"]["start4"] == el_mod["start4_CritA_Retain_Prior"].to_numpy()
    ), "ELSA start4 mismatch!"
    for ep in ["cmm", "cvd", "heart", "stroke", "diabetes"]:
        ck = compute_endpoint_clock(
            dt_w4,
            fu_waves,
            wd,
            fbs,
            rc["waves"][ep],
            rc["base"][ep],
            died_w56,
            d_ddt,
            False,
        )
        ref_st = el_mod[f"CritA_Retain_Prior_{ep}_status_mid"].to_numpy(dtype=float)
        ref_tm = el_mod[f"CritA_Retain_Prior_{ep}_time_mid"].to_numpy(dtype=float)
        assert np.all(
            np.isclose(
                np.nan_to_num(ck["status_mid"], nan=-9), np.nan_to_num(ref_st, nan=-9)
            )
        ), f"ELSA {ep} status mismatch!"
        assert np.all(
            np.isclose(
                np.nan_to_num(ck["time_mid"], nan=-9),
                np.nan_to_num(ref_tm, nan=-9),
                atol=1e-09,
            )
        ), f"ELSA {ep} time mismatch!"
    ck_w56_cmm = compute_endpoint_clock(
        dt_w4,
        [5, 6],
        wd,
        fbs,
        rc["waves"]["cmm"],
        rc["base"]["cmm"],
        died_w56,
        d_ddt,
        True,
    )
    assert np.all(
        np.isclose(
            np.nan_to_num(ck_w56_cmm["status_mid"], nan=-9),
            np.nan_to_num(
                el_mod["CritA_WinW5W6_CompDeath_cmm_status_mid"].to_numpy(dtype=float),
                nan=-9,
            ),
        )
    ), "ELSA W5-W6 CMM mismatch!"
    ck_w56_cvd = compute_endpoint_clock(
        dt_w4,
        [5, 6],
        wd,
        fbs,
        rc["waves"]["cvd"],
        rc["base"]["cvd"],
        died_w56,
        d_ddt,
        True,
    )
    save_el = pd.DataFrame(
        {
            "t0_w4_later": dt_w4,
            "died_w5_w6": died_w56.astype(int),
            "death_date_w5w6": d_ddt,
            "base_dm_A": rc["base"]["diabetes"],
            "base_heart": rc["base"]["heart"],
            "base_stroke": rc["base"]["stroke"],
            "base_cvd": rc["base"]["cvd"],
            "base_cmm": rc["base"]["cmm"],
            "start4": rc["base"]["start4"],
            "WinW5W6_CompDeath_cvd_status_mid": ck_w56_cvd["status_mid"],
            "WinW5W6_CompDeath_cvd_time_mid": ck_w56_cvd["time_mid"],
            "WinW5W6_CompDeath_cvd_first_w": ck_w56_cvd["first_w"],
            "WinW5W6_CompDeath_cvd_excl_reason": ck_w56_cvd["excl_reason"],
        },
        index=idx_all,
    )
    for w in fu_waves:
        save_el[f"dt_w{w}"] = wd[w]
        save_el[f"in_w{w}"] = in_w[w].astype(int)
        for ep in ["diabetes", "heart", "stroke", "cvd", "cmm"]:
            save_el[f"{ep}_w{w}"] = rc["waves"][ep][w]
    save_el.to_csv(
        PRIV / "elsa_approved_pre2b_retain_prior_waves_3281.csv", encoding="utf-8-sig"
    )
    alive_w = {
        w: in_w[w]
        & ~(
            died_w56
            & (w <= 6)
            & np.isfinite(d_ddt)
            & np.isfinite(wd[w])
            & (d_ddt < wd[w])
        )
        for w in fu_waves
    }
    alive_w[5] = in_w[5] | g3["r5iwstat"].eq(1).to_numpy()
    alive_w[6] = in_w[6] | g3["r6iwstat"].eq(1).to_numpy()
    return {
        "df": el_mod,
        "t0": dt_w4,
        "waves_all": fu_waves,
        "waves_death": [5, 6],
        "wd": wd,
        "fbs": fbs,
        "dw": rc["waves"]["diabetes"],
        "hw": rc["waves"]["heart"],
        "sw": rc["waves"]["stroke"],
        "cmmw": rc["waves"]["cmm"],
        "bd": rc["base"]["diabetes"],
        "bh": rc["base"]["heart"],
        "bs": rc["base"]["stroke"],
        "bcmm": rc["base"]["cmm"],
        "start4": rc["base"]["start4"],
        "died": died_w56,
        "ddt": d_ddt,
        "alive_w": alive_w,
    }


def trace_disease_pathways_0cmd(pack: dict, cohort: str) -> tuple[pd.DataFrame, dict]:
    df = pack["df"]
    if cohort == "CHARLS":
        m3_ok = (
            df["m3_cov_rawSkip_2med_ok"].eq(1).to_numpy()
            & df["cluster_unit_ok"].eq(1).to_numpy()
        )
        apply_cd = True
        p2b_cmm_st = df["CritA_LiveOnly_cmm_status_mid"].to_numpy(dtype=float)
        df["CritA_LiveOnly_cmm_time_mid"].to_numpy(dtype=float)
        df["CritA_LiveOnly_cmm_first_w"].to_numpy(dtype=float)
    else:
        m3_ok = (
            df["m3_cov_rawgate_2med_ok"].eq(1).to_numpy()
            & df["cluster_unit_ok"].eq(1).to_numpy()
        )
        apply_cd = False
        p2b_cmm_st = df["CritA_Retain_Prior_cmm_status_mid"].to_numpy(dtype=float)
        df["CritA_Retain_Prior_cmm_time_mid"].to_numpy(dtype=float)
        df["CritA_Retain_Prior_cmm_first_w"].to_numpy(dtype=float)
    mask0 = m3_ok & (pack["start4"] == "1_0CMD")
    idxs = np.where(mask0)[0]
    waves = pack["waves_all"]
    wd, fbs = (pack["wd"], pack["fbs"])
    dw, hw, sw, cmmw = (pack["dw"], pack["hw"], pack["sw"], pack["cmmw"])
    t0_all, died_all, ddt_all = (pack["t0"], pack["died"], pack["ddt"])
    recs = []
    for i in idxs:
        t0 = float(t0_all[i])
        died = bool(died_all[i]) if apply_cd else False
        dd = float(ddt_all[i]) if apply_cd and np.isfinite(ddt_all[i]) else np.nan
        dd_valid = died and np.isfinite(dd) and (dd > t0)
        cmm_w = 0
        cmm_last0_dt = t0
        cmm_ev_dt = np.nan
        for w in waves:
            st = float(cmmw[w][i])
            dt = float(wd[w][i]) if np.isfinite(wd[w][i]) else float(fbs[w])
            if st in (0.0, 1.0):
                pass
            if cmm_w == 0 and st == 1.0:
                cmm_w = w
                cmm_ev_dt = 0.5 * (cmm_last0_dt + dt)
            elif cmm_w == 0 and st == 0.0:
                cmm_last0_dt = dt
        cmm_preempted_by_death = dd_valid and cmm_w != 0 and (dd < cmm_ev_dt)
        if cmm_preempted_by_death:
            cmm_w = 0
            cmm_ev_dt = np.nan
        first_w = 0
        first_dt_vis = np.nan
        first_dt_mid = np.nan
        first_dis_list = []
        last_all0_dt = t0
        has_any_cmd_obs = False
        for w in waves:
            dv, hv, sv = (float(dw[w][i]), float(hw[w][i]), float(sw[w][i]))
            dt = float(wd[w][i]) if np.isfinite(wd[w][i]) else float(fbs[w])
            pos_list = []
            if dv == 1.0:
                pos_list.append("DM")
            if hv == 1.0:
                pos_list.append("Heart")
            if sv == 1.0:
                pos_list.append("Stroke")
            all0 = dv == 0.0 and hv == 0.0 and (sv == 0.0)
            if len(pos_list) >= 1 or all0:
                has_any_cmd_obs = True
            if first_w == 0 and len(pos_list) >= 1:
                first_w = w
                first_dis_list = pos_list
                first_dt_vis = dt
                first_dt_mid = 0.5 * (last_all0_dt + dt)
            elif first_w == 0 and all0:
                last_all0_dt = dt
        if dd_valid and first_w != 0 and (dd < first_dt_mid):
            first_w = 0
            first_dis_list = []
            first_dt_vis = np.nan
            first_dt_mid = np.nan
        if first_w != 0:
            t_t1 = first_dt_mid - t0
            if len(first_dis_list) >= 2:
                exit0 = "Simultaneous_CMM"
                sim_combo = "+".join(sorted(first_dis_list))
                first_single = ""
            else:
                exit0 = f"Single_{first_dis_list[0]}"
                sim_combo = ""
                first_single = first_dis_list[0]
            in_t1_rs = t_t1 > 0
        elif dd_valid:
            t_t1 = dd - t0
            exit0 = "CompDeath_NoCMD"
            sim_combo = ""
            first_single = ""
            in_t1_rs = t_t1 > 0
        elif has_any_cmd_obs and last_all0_dt > t0:
            t_t1 = last_all0_dt - t0
            exit0 = "Censored_0CMD"
            sim_combo = ""
            first_single = ""
            in_t1_rs = True
        else:
            t_t1 = np.nan
            exit0 = "No_Valid_AnyCMD_FU"
            sim_combo = ""
            first_single = ""
            in_t1_rs = False
        in_single_1st = first_w != 0 and len(first_dis_list) == 1
        t3_in_rs = False
        t3_ev = np.nan
        t3_dur_reset_vis = np.nan
        t3_dur_reset_mid = np.nan
        t3_entry_vis = np.nan
        t3_exit_vis = np.nan
        t3_excl = "Not_Single_1stCMD"
        if in_single_1st:
            post_cmm_last0_dt = first_dt_vis
            has_post_cmm_obs = False
            for w in waves:
                if w <= first_w:
                    continue
                st = float(cmmw[w][i])
                dt = float(wd[w][i]) if np.isfinite(wd[w][i]) else float(fbs[w])
                if st in (0.0, 1.0):
                    has_post_cmm_obs = True
                if st == 0.0 and (cmm_w == 0 or w < cmm_w):
                    post_cmm_last0_dt = dt
            if (
                cmm_w > first_w
                and np.isfinite(cmm_ev_dt)
                and (cmm_ev_dt > first_dt_vis)
            ):
                t3_in_rs = True
                t3_ev = 1
                t3_dur_reset_vis = cmm_ev_dt - first_dt_vis
                t3_dur_reset_mid = cmm_ev_dt - first_dt_mid
                t3_entry_vis = first_dt_vis - t0
                t3_exit_vis = cmm_ev_dt - t0
                t3_excl = "INCLUDED_CMM_EVENT"
            elif dd_valid and dd > first_dt_vis and (cmm_w == 0):
                t3_in_rs = True
                t3_ev = 0
                t3_dur_reset_vis = dd - first_dt_vis
                t3_dur_reset_mid = dd - first_dt_mid
                t3_entry_vis = first_dt_vis - t0
                t3_exit_vis = dd - t0
                t3_excl = "INCLUDED_COMP_DEATH"
            elif has_post_cmm_obs and post_cmm_last0_dt > first_dt_vis:
                t3_in_rs = True
                t3_ev = 0
                t3_dur_reset_vis = post_cmm_last0_dt - first_dt_vis
                t3_dur_reset_mid = post_cmm_last0_dt - first_dt_mid
                t3_entry_vis = first_dt_vis - t0
                t3_exit_vis = post_cmm_last0_dt - t0
                t3_excl = "INCLUDED_CENSORED_POST_W1"
            else:
                t3_excl = (
                    "EXCL_FINAL_WAVE_1STCMD"
                    if first_w == waves[-1]
                    else "EXCL_NO_POST_W1_CMM_FU"
                )
        recs.append(
            {
                "pos": i,
                "p2b_cmm_in_rs": int(np.isfinite(p2b_cmm_st[i])),
                "p2b_cmm_ev": int(p2b_cmm_st[i] == 1.0)
                if np.isfinite(p2b_cmm_st[i])
                else 0,
                "p2b_cmm_cd": int(p2b_cmm_st[i] == 2.0)
                if np.isfinite(p2b_cmm_st[i])
                else 0,
                "in_t1_rs": int(in_t1_rs),
                "exit0_type": exit0,
                "first_w": int(first_w),
                "first_single": first_single,
                "sim_combo": sim_combo,
                "t_t1": t_t1,
                "cmm_w": int(cmm_w),
                "in_single_1st": int(in_single_1st),
                "t3_in_rs": int(t3_in_rs),
                "t3_ev": t3_ev,
                "t3_dur_reset_vis": t3_dur_reset_vis,
                "t3_dur_reset_mid": t3_dur_reset_mid,
                "t3_entry_vis": t3_entry_vis,
                "t3_exit_vis": t3_exit_vis,
                "t3_excl": t3_excl,
            }
        )
    out_df = pd.DataFrame(recs).set_index("pos")
    n_p2b_cmm = int(out_df["p2b_cmm_ev"].sum())
    n_sim = int((out_df["exit0_type"] == "Simultaneous_CMM").sum())
    n_seq = int((out_df["t3_ev"] == 1).sum())
    assert n_sim + n_seq == n_p2b_cmm, (
        f"{cohort} 0CMD CMM reconciliation failed: sim({n_sim}) + seq({n_seq}) != Pre2B({n_p2b_cmm})!"
    )
    rec_meta = {
        "cohort": cohort,
        "total_0cmd_m3_before_fu": int(len(out_df)),
        "p2b_cmm_rs_n": int(out_df["p2b_cmm_in_rs"].sum()),
        "p2b_cmm_events": n_p2b_cmm,
        "t1_anycmd_rs_n": int(out_df["in_t1_rs"].sum()),
        "t1_single_1stcmd_events": int(out_df["in_single_1st"].sum()),
        "t1_simultaneous_cmm_events": n_sim,
        "t3_1stcmd_eligible_postw1_n": int(out_df["t3_in_rs"].sum()),
        "t3_1stcmd_to_cmm_events": n_seq,
        "reconcile_sim_plus_seq_eq_p2b": bool(n_sim + n_seq == n_p2b_cmm),
        "p2b_in_but_not_t1_rs": int(
            ((out_df["p2b_cmm_in_rs"] == 1) & (out_df["in_t1_rs"] == 0)).sum()
        ),
        "t1_in_but_not_p2b_rs": int(
            ((out_df["p2b_cmm_in_rs"] == 0) & (out_df["in_t1_rs"] == 1)).sum()
        ),
        "t3_excl_final_wave": int(
            (out_df["t3_excl"] == "EXCL_FINAL_WAVE_1STCMD").sum()
        ),
        "t3_excl_no_postw1_fu": int(
            (out_df["t3_excl"] == "EXCL_NO_POST_W1_CMM_FU").sum()
        ),
    }
    return (out_df, rec_meta)


def trace_death_pathways_strict_window(
    pack: dict, cohort: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = pack["df"]
    m3_ok = (
        df["m3_cov_rawSkip_2med_ok"].eq(1)
        if cohort == "CHARLS"
        else df["m3_cov_rawgate_2med_ok"].eq(1)
    ).to_numpy() & df["cluster_unit_ok"].eq(1).to_numpy()
    d_waves = list(pack["waves_death"])
    if cohort == "ELSA":
        assert d_waves == [5, 6], "ELSA death window MUST be strictly [5, 6]!"
    wd = {w: pack["wd"][w] for w in d_waves}
    fbs = {w: pack["fbs"][w] for w in d_waves}
    dw = {w: pack["dw"][w] for w in d_waves}
    hw = {w: pack["hw"][w] for w in d_waves}
    sw = {w: pack["sw"][w] for w in d_waves}
    cmmw = {w: pack["cmmw"][w] for w in d_waves}
    alive_w = {w: pack["alive_w"][w] for w in d_waves}
    t0_all, died_all, ddt_all = (pack["t0"], pack["died"], pack["ddt"])
    mask0 = m3_ok & (pack["start4"] == "1_0CMD")
    recs0 = []
    for i in np.where(mask0)[0]:
        t0 = float(t0_all[i])
        died = bool(died_all[i])
        dd = float(ddt_all[i]) if np.isfinite(ddt_all[i]) else np.nan
        dd_valid = died and np.isfinite(dd) and (dd > t0)
        first_w = 0
        first_dis = []
        first_dt_vis = np.nan
        first_dt_mid = np.nan
        last_all0_dt = t0
        last_alive_dt = t0
        cmm_w = 0
        cmm_ev_dt = np.nan
        cmm_last0_dt = t0
        for w in d_waves:
            dt = float(wd[w][i]) if np.isfinite(wd[w][i]) else float(fbs[w])
            if bool(alive_w[w][i]) and dt > t0:
                last_alive_dt = max(last_alive_dt, dt)
            dv, hv, sv = (float(dw[w][i]), float(hw[w][i]), float(sw[w][i]))
            pos = [
                nm for nm, v in [("DM", dv), ("Heart", hv), ("Stroke", sv)] if v == 1.0
            ]
            all0 = dv == 0.0 and hv == 0.0 and (sv == 0.0)
            if first_w == 0 and len(pos) >= 1:
                first_w = w
                first_dis = pos
                first_dt_vis = dt
                first_dt_mid = 0.5 * (last_all0_dt + dt)
            elif first_w == 0 and all0:
                last_all0_dt = dt
            cmv = float(cmmw[w][i])
            if cmm_w == 0 and cmv == 1.0:
                cmm_w = w
                cmm_ev_dt = 0.5 * (cmm_last0_dt + dt)
            elif cmm_w == 0 and cmv == 0.0:
                cmm_last0_dt = dt
        if dd_valid and first_w != 0 and (dd < first_dt_mid):
            first_w = 0
            first_dis = []
            first_dt_vis = np.nan
            first_dt_mid = np.nan
        if dd_valid and cmm_w != 0 and (dd < cmm_ev_dt):
            cmm_w = 0
            cmm_ev_dt = np.nan
        t2_in_rs = False
        t2_ev = np.nan
        t2_dur = np.nan
        if first_w != 0 and first_dt_mid > t0:
            t2_in_rs = True
            t2_ev = 0
            t2_dur = first_dt_mid - t0
        elif dd_valid:
            t2_in_rs = True
            t2_ev = 1
            t2_dur = dd - t0
        elif last_all0_dt > t0:
            t2_in_rs = True
            t2_ev = 0
            t2_dur = last_all0_dt - t0
        elif last_alive_dt > t0:
            t2_in_rs = True
            t2_ev = 0
            t2_dur = last_alive_dt - t0
        t4_in_rs = False
        t4_ev = np.nan
        t4_dur = np.nan
        t4_first_dis = ""
        if first_w != 0 and first_w < d_waves[-1] and (len(first_dis) == 1):
            t4_first_dis = first_dis[0]
            post_alive_dt = first_dt_vis
            for w in d_waves:
                if w <= first_w:
                    continue
                dt = float(wd[w][i]) if np.isfinite(wd[w][i]) else float(fbs[w])
                if bool(alive_w[w][i]) and dt > first_dt_vis:
                    post_alive_dt = max(post_alive_dt, dt)
            if (
                cmm_w > first_w
                and np.isfinite(cmm_ev_dt)
                and (cmm_ev_dt > first_dt_vis)
            ):
                t4_in_rs = True
                t4_ev = 0
                t4_dur = cmm_ev_dt - first_dt_vis
            elif dd_valid and dd > first_dt_vis:
                t4_in_rs = True
                t4_ev = 1
                t4_dur = dd - first_dt_vis
            elif post_alive_dt > first_dt_vis:
                t4_in_rs = True
                t4_ev = 0
                t4_dur = post_alive_dt - first_dt_vis
        recs0.append(
            {
                "pos": i,
                "t2_in_rs": int(t2_in_rs),
                "t2_ev": t2_ev,
                "t2_dur": t2_dur,
                "first_w_in_dwin": int(first_w),
                "t4_in_rs": int(t4_in_rs),
                "t4_ev": t4_ev,
                "t4_dur": t4_dur,
                "t4_first_dis": t4_first_dis,
            }
        )
    d0_df = pd.DataFrame(recs0).set_index("pos")
    mask_prev = m3_ok & (pack["start4"] == "5_Prevalent_CMM")
    recs_p = []
    for i in np.where(mask_prev)[0]:
        t0 = float(t0_all[i])
        died = bool(died_all[i])
        dd = float(ddt_all[i]) if np.isfinite(ddt_all[i]) else np.nan
        dd_valid = died and np.isfinite(dd) and (dd > t0)
        last_alive_dt = t0
        for w in d_waves:
            dt = float(wd[w][i]) if np.isfinite(wd[w][i]) else float(fbs[w])
            if bool(alive_w[w][i]) and dt > t0:
                last_alive_dt = max(last_alive_dt, dt)
        if dd_valid:
            recs_p.append({"pos": i, "t5_in_rs": 1, "t5_ev": 1, "t5_dur": dd - t0})
        elif last_alive_dt > t0:
            recs_p.append(
                {"pos": i, "t5_in_rs": 1, "t5_ev": 0, "t5_dur": last_alive_dt - t0}
            )
        else:
            recs_p.append({"pos": i, "t5_in_rs": 0, "t5_ev": np.nan, "t5_dur": np.nan})
    dp_df = pd.DataFrame(recs_p).set_index("pos")
    d_meta = {
        "cohort": cohort,
        "death_waves": f"W{d_waves[0]}-W{d_waves[-1]}",
        "t2_rs_n": int(d0_df["t2_in_rs"].sum()),
        "t2_deaths": int((d0_df["t2_ev"] == 1).sum()),
        "t4_rs_n": int(d0_df["t4_in_rs"].sum()),
        "t4_deaths": int((d0_df["t4_ev"] == 1).sum()),
        "t4_max_first_w": int(
            d0_df.loc[d0_df["t4_in_rs"] == 1, "first_w_in_dwin"].max()
        )
        if (d0_df["t4_in_rs"] == 1).any()
        else 0,
        "t5_prev_cmm_total_m3": int(len(dp_df)),
        "t5_rs_n": int(dp_df["t5_in_rs"].sum()),
        "t5_deaths": int((dp_df["t5_ev"] == 1).sum()),
    }
    if cohort == "ELSA":
        assert d_meta["t4_max_first_w"] in (0, 5), (
            f"ELSA T4 leaked post-W5 1st CMD: max_first_w={d_meta['t4_max_first_w']}!"
        )
    return (d0_df, dp_df, d_meta)


def fit_transition_cox_and_queue_r(
    cohort: str,
    trans_id: str,
    label: str,
    in_primary_p3b: bool,
    df_base: pd.DataFrame,
    t_col: str,
    e_col: str,
    extra_covs: list[str],
    entry_col: str | None,
    window_note: str,
    r_queue: list[dict],
) -> tuple[list[dict], dict]:
    d = df_base.dropna(subset=[t_col, e_col]).copy()
    if entry_col:
        d = d[d[t_col] > d[entry_col] + 1e-06].copy()
        py_tot = float((d[t_col] - d[entry_col]).sum())
    else:
        d = d[d[t_col] > 0].copy()
        py_tot = float(d[t_col].sum())
    if cohort == "CHARLS":
        covs_ms = [
            "age_use",
            "female",
            "edu_2",
            "edu_3",
            "rural_status",
            "marry_status",
            "smoke_cur",
            "drink_cur",
            "sbp_clean",
            "dyslip_harm_v2b",
            "egfr_clean",
            "med_htn_raw_strict",
            "med_lipid_raw_strict",
        ]
    else:
        covs_ms = [
            "age_use",
            "female",
            "edu_2",
            "edu_3",
            "marry_status",
            "smoke_cur",
            "drink_cur",
            "sbp_clean",
            "dyslip_new_harm",
            "med_htn_rawgate_strict",
            "med_lipid_rawgate_strict",
        ]
    n_d = int(len(d))
    ev_d = int(d[e_col].sum())
    ev_by_p = {p: int(d.loc[d["prof"] == p, e_col].sum()) for p in PROFILES}
    n_by_p = {p: int((d["prof"] == p).sum()) for p in PROFILES}
    py_by_p = {
        p: float(
            (
                d.loc[d["prof"] == p, t_col] - d.loc[d["prof"] == p, entry_col]
                if entry_col
                else d.loc[d["prof"] == p, t_col]
            ).sum()
        )
        for p in PROFILES
    }
    zero_ps = [p for p in PROFILES if ev_by_p[p] == 0]
    est_nonref = [p for p in ["P2", "P3", "P4"] if ev_by_p[p] > 0]
    cph, V, ok, note = (None, None, False, window_note)
    w_s, w_df, w_p = (np.nan, np.nan, np.nan)
    use_covs_final = []
    pen_used = 0.0
    if ev_d < 10 or ev_by_p["P1"] == 0 or len(est_nonref) == 0:
        note = f"UNESTIMABLE/SPARSE (N={n_d}, events={ev_d}, ev_by_P={ev_by_p}; {window_note})"
    else:
        fit_d = d[d["prof"].isin(["P1", *est_nonref])].copy()
        exp_c = [f"prof_{p}" for p in est_nonref]
        uc = [
            c
            for c in [*covs_ms, *extra_covs]
            if c in fit_d.columns and fit_d[c].nunique(dropna=True) > 1
        ]
        use_cols = [
            *exp_c,
            *uc,
            t_col,
            e_col,
            "cluster_id",
            *([entry_col] if entry_col else []),
        ]
        kw = {"duration_col": t_col, "event_col": e_col, "cluster_col": "cluster_id"}
        if entry_col:
            kw["entry_col"] = entry_col
        try:
            cph, V = fit_cox_and_robust_vcov(fit_d[use_cols], penalizer=0.0, **kw)
            ok = True
            use_covs_final = uc
        except Exception:
            ev_mask = fit_d[e_col] == 1
            clean_uc = [
                c
                for c in uc
                if not (
                    set(fit_d[c].dropna().unique()).issubset({0.0, 1.0})
                    and int(fit_d.loc[ev_mask, c].nunique(dropna=True)) < 2
                )
            ]
            dropped = sorted(set(uc) - set(clean_uc))
            try:
                cph, V = fit_cox_and_robust_vcov(
                    fit_d[
                        [
                            *exp_c,
                            *clean_uc,
                            t_col,
                            e_col,
                            "cluster_id",
                            *([entry_col] if entry_col else []),
                        ]
                    ],
                    penalizer=0.0,
                    **kw,
                )
                ok = True
                use_covs_final = clean_uc
                if dropped:
                    note += f" [Unpenalized; dropped separated binary nuisance covs={dropped}]"
            except Exception as exc2:
                note = f"UNESTIMABLE_UNPENALIZED ({exc2}; {window_note})"
        if ok and V is not None:
            w_s, w_df, w_p = wald_chunk(cph.params_, V, exp_c)
            if len(zero_ps) > 0:
                note += f" [Partial {w_df}-df; zero-event profiles {zero_ps} NE]"
            rfp = PRIV / f"_tmp_ms_r_{cohort}_{trans_id}.csv"
            fit_d[
                [
                    *exp_c,
                    *use_covs_final,
                    t_col,
                    e_col,
                    "cluster_id",
                    *([entry_col] if entry_col else []),
                ]
            ].to_csv(rfp, index=False)
            r_queue.append(
                {
                    "cohort": cohort,
                    "transition_id": trans_id,
                    "csv": rfp,
                    "exp_c": exp_c,
                    "cov_c": use_covs_final,
                    "t_col": t_col,
                    "e_col": e_col,
                    "entry_col": entry_col,
                }
            )
    ov = {
        "cohort": cohort,
        "transition_id": trans_id,
        "label": label,
        "in_primary_P3B_fdr": bool(in_primary_p3b),
        "n_at_risk": n_d,
        "events": ev_d,
        "py": py_tot,
        "wald_df": int(w_df) if ok else np.nan,
        "wald_chi2": float(w_s) if ok else np.nan,
        "p_raw": float(w_p) if ok else np.nan,
        "estimable": bool(ok),
        "penalizer": pen_used,
        "note": note,
    }
    rows = []
    for p in PROFILES:
        rt, rlo, rhi = poisson_rate_ci(ev_by_p[p], py_by_p[p])
        if p == "P1":
            hr, lo, hi, pp = (
                (1.0, 1.0, 1.0, np.nan) if ok else (np.nan, np.nan, np.nan, np.nan)
            )
        elif ok and p in est_nonref:
            cn = f"prof_{p}"
            b = float(cph.params_[cn])
            se = float(np.sqrt(V.loc[cn, cn]))
            hr, lo, hi = (
                float(np.exp(b)),
                float(np.exp(b - 1.96 * se)),
                float(np.exp(b + 1.96 * se)),
            )
            pp = float(2.0 * (1.0 - norm.cdf(abs(b / se))))
        else:
            hr, lo, hi, pp = (np.nan, np.nan, np.nan, np.nan)
        rows.append(
            {
                "cohort": cohort,
                "transition_id": trans_id,
                "label": label,
                "in_primary_P3B_fdr": bool(in_primary_p3b),
                "n_at_risk": n_d,
                "events_total": ev_d,
                "py_total": py_tot,
                "profile": p,
                "n_profile": n_by_p[p],
                "events_profile": ev_by_p[p],
                "py_profile": py_by_p[p],
                "rate_1000py": rt,
                "rate_ci_low": rlo,
                "rate_ci_high": rhi,
                "hr_vs_P1": hr,
                "ci_low": lo,
                "ci_high": hi,
                "p_pair": pp,
                "overall_df": w_df,
                "overall_wald_chi2": w_s,
                "overall_wald_p": w_p,
                "note": note,
            }
        )
    return (rows, ov)


def run_r_verify_multistate(r_queue: list[dict]) -> pd.DataFrame:
    r_script = PRIV / "_tmp_ms_verify.R"
    r_out = PRIV / "_tmp_ms_verify_out.csv"
    lines = ["library(survival)", "out <- list()"]
    for item in r_queue:
        fp_r = Path(item["csv"]).name
        rhs = " + ".join(item["exp_c"] + item["cov_c"])
        exp_r = ", ".join([f"'{e}'" for e in item["exp_c"]])
        surv_expr = (
            f"Surv({item['entry_col']}, {item['t_col']}, {item['e_col']})"
            if item["entry_col"]
            else f"Surv({item['t_col']}, {item['e_col']})"
        )
        lines.append(f"d <- read.csv('{fp_r}')")
        lines.append(
            f"fit <- coxph({surv_expr} ~ {rhs}, data=d, ties='efron', cluster=cluster_id, control=coxph.control(timefix=FALSE))"
        )
        lines.append(
            f"es <- c({exp_r}); b <- coef(fit)[es]; V <- vcov(fit)[es, es, drop=FALSE]"
        )
        lines.append(
            "st <- as.numeric(t(b) %*% solve(V) %*% b); pv <- pchisq(st, df=length(es), lower.tail=FALSE)"
        )
        lines.append(f"hrs <- paste(sprintf('%s=%.6f', es, exp(b)), collapse=';')")
        lines.append(
            f"out[[length(out)+1]] <- data.frame(cohort='{item['cohort']}', transition_id='{item['transition_id']}', r_n=nrow(d), r_events=sum(d[['{item['e_col']}']]), r_df=length(es), r_wald_chi2=st, r_wald_p=pv, r_hrs=hrs)"
        )
    lines.append(f"write.csv(do.call(rbind, out), '{r_out.name}', row.names=FALSE)")
    r_script.write_text("\n".join(lines), encoding="utf-8")
    res = subprocess.run(
        [str(RSCRIPT), "--vanilla", r_script.name],
        cwd=r_script.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        raise RuntimeError(f"R multistate verify failed: {res.stderr}")
    df_r = pd.read_csv(r_out)
    r_script.unlink(missing_ok=True)
    r_out.unlink(missing_ok=True)
    for item in r_queue:
        item["csv"].unlink(missing_ok=True)
    return df_r


def prep_covariates_copy(df_raw: pd.DataFrame, cohort: str) -> pd.DataFrame:
    d = df_raw.reset_index(drop=True).copy()
    if cohort == "CHARLS":
        d["prof"] = norm_prof(d["profile_p4"])
        d["age_use"] = d["age"].astype(float)
        d["cluster_id"] = d["communityID"].astype(str)
    else:
        d["prof"] = norm_prof(d["profile_m1_local_proj"])
        d["age_use"] = d["age_core_pref"].astype(float)
        d["cluster_id"] = d["hh4hhid"].astype(str)
    for p in ["P2", "P3", "P4"]:
        d[f"prof_{p}"] = (d["prof"] == p).astype(float)
    for v in [2, 3]:
        d[f"edu_{v}"] = (d["edu_cat"] == v).astype(float)
    return d


def main() -> None:
    ch_pack = reconstruct_approved_charls_waves()
    el_pack = reconstruct_approved_elsa_waves()
    rs_diff_rows = []
    pw_rows = []
    ms_hr_rows = []
    ms_ov_rows = []
    r_queue = []
    for cohort, pack in [("CHARLS", ch_pack), ("ELSA", el_pack)]:
        base_d = prep_covariates_copy(pack["df"], cohort)
        dis_df, dis_meta = trace_disease_pathways_0cmd(pack, cohort)
        d0_df, dp_df, d_meta = trace_death_pathways_strict_window(pack, cohort)
        comb0 = dis_df.join(d0_df, how="inner")
        rs_diff_rows.append(
            {
                "cohort": cohort,
                "death_coverage_window": d_meta["death_waves"],
                "total_0cmd_m3_before_fu": dis_meta["total_0cmd_m3_before_fu"],
                "p2b_cmm_0cmd_riskset_n": dis_meta["p2b_cmm_rs_n"],
                "p2b_cmm_0cmd_events": dis_meta["p2b_cmm_events"],
                "t1_anycmd_disease_riskset_n": dis_meta["t1_anycmd_rs_n"],
                "t1_in_p2b_but_not_anycmd": dis_meta["p2b_in_but_not_t1_rs"],
                "t1_in_anycmd_but_not_p2b": dis_meta["t1_in_but_not_p2b_rs"],
                "t2_death_window_riskset_n": d_meta["t2_rs_n"],
                "t2_in_death_rs_but_not_p2b_cmm": int(
                    ((comb0["t2_in_rs"] == 1) & (comb0["p2b_cmm_in_rs"] == 0)).sum()
                ),
                "t2_in_p2b_cmm_but_not_death_rs": int(
                    ((comb0["t2_in_rs"] == 0) & (comb0["p2b_cmm_in_rs"] == 1)).sum()
                ),
                "t1_single_1stcmd_n": dis_meta["t1_single_1stcmd_events"],
                "t1_sim_cmm_n": dis_meta["t1_simultaneous_cmm_events"],
                "t3_eligible_post_w1_n": dis_meta["t3_1stcmd_eligible_postw1_n"],
                "t3_excl_final_wave_n": dis_meta["t3_excl_final_wave"],
                "t3_excl_no_postw1_fu_n": dis_meta["t3_excl_no_postw1_fu"],
                "t3_1stcmd_to_cmm_events": dis_meta["t3_1stcmd_to_cmm_events"],
                "reconciled_sim_plus_t3_eq_p2b_cmm": dis_meta[
                    "reconcile_sim_plus_seq_eq_p2b"
                ],
                "t4_death_window_riskset_n": d_meta["t4_rs_n"],
                "t4_in_death_rs_but_not_t3": int(
                    ((comb0["t4_in_rs"] == 1) & (comb0["t3_in_rs"] == 0)).sum()
                ),
                "t4_in_t3_but_not_death_rs": int(
                    ((comb0["t4_in_rs"] == 0) & (comb0["t3_in_rs"] == 1)).sum()
                ),
                "t4_max_1stcmd_wave": d_meta["t4_max_first_w"],
                "t4_deaths": d_meta["t4_deaths"],
                "t5_prev_cmm_total_m3": d_meta["t5_prev_cmm_total_m3"],
                "t5_death_window_riskset_n": d_meta["t5_rs_n"],
                "t5_deaths": d_meta["t5_deaths"],
            }
        )
        t1_sub = comb0[comb0["in_t1_rs"] == 1]
        for k, v in t1_sub["exit0_type"].value_counts().items():
            pw_rows.append(
                {
                    "cohort": cohort,
                    "stage": "1_From_0CMD_Disease_RiskSet",
                    "pathway": k,
                    "n": int(v),
                    "pct": float(v / len(t1_sub) * 100.0),
                }
            )
        sim_sub = t1_sub[t1_sub["exit0_type"] == "Simultaneous_CMM"]
        for k, v in sim_sub["sim_combo"].value_counts().items():
            pw_rows.append(
                {
                    "cohort": cohort,
                    "stage": "2_Simultaneous_CMM_Combos",
                    "pathway": k,
                    "n": int(v),
                    "pct": float(v / len(sim_sub) * 100.0),
                }
            )
        for k, v in (
            comb0[comb0["in_single_1st"] == 1]["t3_excl"].value_counts().items()
        ):
            pw_rows.append(
                {
                    "cohort": cohort,
                    "stage": "3_Post_1stCMD_CMM_Attrition",
                    "pathway": k,
                    "n": int(v),
                    "pct": float(v / max(int(comb0["in_single_1st"].sum()), 1) * 100.0),
                }
            )
        pw_rows.append(
            {
                "cohort": cohort,
                "stage": f"4_Death_Window_{d_meta['death_waves']}",
                "pathway": "T2_0CMD_to_Death_NoCMD",
                "n": d_meta["t2_deaths"],
                "pct": float(d_meta["t2_deaths"] / max(d_meta["t2_rs_n"], 1) * 100.0),
            }
        )
        pw_rows.append(
            {
                "cohort": cohort,
                "stage": f"4_Death_Window_{d_meta['death_waves']}",
                "pathway": "T4_1stCMD_to_Death_NoCMM",
                "n": d_meta["t4_deaths"],
                "pct": float(d_meta["t4_deaths"] / max(d_meta["t4_rs_n"], 1) * 100.0),
            }
        )
        pw_rows.append(
            {
                "cohort": cohort,
                "stage": f"4_Death_Window_{d_meta['death_waves']}",
                "pathway": "T5_PrevalentCMM_to_Death",
                "n": d_meta["t5_deaths"],
                "pct": float(d_meta["t5_deaths"] / max(d_meta["t5_rs_n"], 1) * 100.0),
            }
        )
        m0 = base_d.loc[comb0.index].join(comb0)
        mp = base_d.loc[dp_df.index].join(dp_df)
        m0[
            [
                "prof",
                "p2b_cmm_in_rs",
                "p2b_cmm_ev",
                "in_t1_rs",
                "exit0_type",
                "first_w",
                "cmm_w",
                "t_t1",
                "t3_in_rs",
                "t3_ev",
                "t3_dur_reset_vis",
                "t2_in_rs",
                "t2_ev",
                "t2_dur",
                "t4_in_rs",
                "t4_ev",
                "t4_dur",
            ]
        ].to_csv(
            PRIV / f"s2_multistate_{cohort.lower()}_0cmd_reconciled.csv", index=False
        )
        m_t1 = m0[m0["in_t1_rs"] == 1].copy()
        m_t1["ev_t1"] = m_t1["exit0_type"].str.startswith("Single_").astype(int)
        rs, ov = fit_transition_cox_and_queue_r(
            cohort,
            "T1_0CMD_to_1stCMD_NonSim",
            "0 CMD -> Single 1st CMD (non-simultaneous)",
            True,
            m_t1,
            "t_t1",
            "ev_t1",
            [],
            None,
            f"Approved Pre2B waves ({('W4-W6' if cohort == 'CHARLS' else 'W5-W10')})",
            r_queue,
        )
        ms_hr_rows.extend(rs)
        ms_ov_rows.append(ov)
        m_t1["ev_sim"] = (m_t1["exit0_type"] == "Simultaneous_CMM").astype(int)
        rs, ov = fit_transition_cox_and_queue_r(
            cohort,
            "T1_Sim_0CMD_to_SimultaneousCMM",
            "0 CMD -> Simultaneous CMM (same wave, order unfabricated)",
            True,
            m_t1,
            "t_t1",
            "ev_sim",
            [],
            None,
            f"Approved Pre2B waves ({('W4-W6' if cohort == 'CHARLS' else 'W5-W10')})",
            r_queue,
        )
        ms_hr_rows.extend(rs)
        ms_ov_rows.append(ov)
        m_t2 = m0[m0["t2_in_rs"] == 1].copy()
        rs, ov = fit_transition_cox_and_queue_r(
            cohort,
            "T2_0CMD_to_Death_NoCMD",
            f"0 CMD -> Death without CMD ({d_meta['death_waves']})",
            True,
            m_t2,
            "t2_dur",
            "t2_ev",
            [],
            None,
            f"Strict death-covered window {d_meta['death_waves']} (zero future-wave borrowing)",
            r_queue,
        )
        ms_hr_rows.extend(rs)
        ms_ov_rows.append(ov)
        m_t3 = m0[m0["t3_in_rs"] == 1].copy()
        m_t3["first_ht"] = (m_t3["first_single"] == "Heart").astype(float)
        m_t3["first_st"] = (m_t3["first_single"] == "Stroke").astype(float)
        rs, ov = fit_transition_cox_and_queue_r(
            cohort,
            "T3_1stCMD_to_CMM_ClockReset",
            "Incident 1st CMD -> CMM (Clock-Reset from w1 visit, zero immortal time, adj 1st CMD type & entry time)",
            True,
            m_t3,
            "t3_dur_reset_vis",
            "t3_ev",
            ["first_ht", "first_st", "t3_entry_vis"],
            None,
            "Zero-immortal-time landmark at w1; requires post-w1 follow-up",
            r_queue,
        )
        ms_hr_rows.extend(rs)
        ms_ov_rows.append(ov)
        rs, ov = fit_transition_cox_and_queue_r(
            cohort,
            "T3_1stCMD_to_CMM_ClockForward",
            "Incident 1st CMD -> CMM (Clock-Forward Markov delayed-entry sensitivity)",
            False,
            m_t3,
            "t3_exit_vis",
            "t3_ev",
            ["first_ht", "first_st"],
            "t3_entry_vis",
            "Clock-forward delayed entry [dt_w1-t0, t_end-t0]",
            r_queue,
        )
        ms_hr_rows.extend(rs)
        ms_ov_rows.append(ov)
        m_t4 = m0[m0["t4_in_rs"] == 1].copy()
        m_t4["first_ht"] = (m_t4["t4_first_dis"] == "Heart").astype(float)
        m_t4["first_st"] = (m_t4["t4_first_dis"] == "Stroke").astype(float)
        rs, ov = fit_transition_cox_and_queue_r(
            cohort,
            "T4_1stCMD_to_Death_NoCMM",
            f"Incident 1st CMD -> Death without CMM ({d_meta['death_waves']})",
            True,
            m_t4,
            "t4_dur",
            "t4_ev",
            ["first_ht", "first_st"],
            None,
            f"Strict death-covered window {d_meta['death_waves']} (1st CMD strictly < final death wave; zero future-wave borrowing)",
            r_queue,
        )
        ms_hr_rows.extend(rs)
        ms_ov_rows.append(ov)
        m_t5 = mp[mp["t5_in_rs"] == 1].copy()
        rs, ov = fit_transition_cox_and_queue_r(
            cohort,
            "T5_PrevalentCMM_to_Death",
            f"Baseline Prevalent CMM -> Death ({d_meta['death_waves']}, separate cohort)",
            True,
            m_t5,
            "t5_dur",
            "t5_ev",
            [],
            None,
            f"Separate baseline prevalent CMM cohort; strict {d_meta['death_waves']} window",
            r_queue,
        )
        ms_hr_rows.extend(rs)
        ms_ov_rows.append(ov)
    r_ver_df = run_r_verify_multistate(r_queue)
    ov_df = pd.DataFrame(ms_ov_rows)
    ov_df["q_bh_p3b"] = np.nan
    m_b = (ov_df["in_primary_P3B_fdr"] == True) & (ov_df["estimable"] == True)
    ov_df.loc[m_b, "q_bh_p3b"] = bh_fdr(ov_df.loc[m_b, "p_raw"].tolist())
    ov_df["pass_bh_005"] = ov_df["q_bh_p3b"] < 0.05
    ov_df = ov_df.merge(r_ver_df, on=["cohort", "transition_id"], how="left")
    ov_df["abs_diff_r_p"] = (ov_df["p_raw"] - ov_df["r_wald_p"]).abs()
    q_map = {
        (r["cohort"], r["transition_id"]): r["q_bh_p3b"] for _, r in ov_df.iterrows()
    }
    hr_df = pd.DataFrame(ms_hr_rows)
    hr_df["q_bh_p3b"] = [
        q_map.get((r["cohort"], r["transition_id"]), np.nan)
        for _, r in hr_df.iterrows()
    ]
    pd.DataFrame(rs_diff_rows).to_csv(
        SUP / "multistate_riskset_differences.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(pw_rows).to_csv(
        SUP / "multistate_pathway_counts.csv", index=False, encoding="utf-8-sig"
    )
    hr_df.to_csv(
        SUP / "multistate_reconciled_hrs.csv", index=False, encoding="utf-8-sig"
    )
    ov_df.to_csv(
        SUP / "multistate_reconciled_bh_fdr_and_r_verify.csv",
        index=False,
        encoding="utf-8-sig",
    )


if __name__ == "__main__":
    main()
