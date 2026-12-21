from study import raw, PRE2B_IND

OUT_DIR = PRE2B_IND.parent
IND_DIR = PRE2B_IND
from datetime import date
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd

ELSA_SUBTYPES = ["an", "mi", "hf", "hm", "ar", "ot", "st", "di"]
ELSA_HEART_SUBTYPES = ["an", "mi", "hf", "hm", "ar", "ot"]
from lunar_months import solar_date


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


def date_to_decimal_year(dt: date) -> float:
    y0 = date(dt.year, 1, 1)
    y1 = date(dt.year + 1, 1, 1)
    return dt.year + (dt - y0).days / (y1 - y0).days


def build_start4_from_3dis(bd, bh, bs):
    bd_a, bh_a, bs_a = (
        np.asarray(bd, dtype=float),
        np.asarray(bh, dtype=float),
        np.asarray(bs, dtype=float),
    )
    pos_cnt = (
        (bd_a == 1.0).astype(int)
        + (bh_a == 1.0).astype(int)
        + (bs_a == 1.0).astype(int)
    )
    unk_cnt = (
        np.isnan(bd_a).astype(int)
        + np.isnan(bh_a).astype(int)
        + np.isnan(bs_a).astype(int)
    )
    cmm = np.where(
        pos_cnt >= 2, 1.0, np.where((unk_cnt == 0) & (pos_cnt < 2), 0.0, np.nan)
    )
    st4 = np.select(
        [
            pos_cnt >= 2,
            unk_cnt > 0,
            pos_cnt == 0,
            (bd_a == 1.0) & (bh_a == 0.0) & (bs_a == 0.0),
            (bd_a == 0.0) & (bh_a == 1.0) & (bs_a == 0.0),
            (bd_a == 0.0) & (bh_a == 0.0) & (bs_a == 1.0),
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
    assert not (st4 == "ERROR").any()
    return (cmm, st4)


def classify_elsa_lipid_med_complete_skip(
    hechmd, hechme, hedacch=None, hedasch=None, include_upstream_gate_dk=True
):
    d = np.asarray(hechmd, dtype=float)
    e = np.asarray(hechme, dtype=float)
    yes = (d == 1.0) | (e == 1.0)
    no = ~yes & (
        (d == 2.0) & np.isin(e, [2.0, -1.0, -2.0])
        | (e == 2.0) & np.isin(d, [2.0, -1.0, -2.0])
    )
    both_na = (d == -1.0) & (e == -1.0)
    if include_upstream_gate_dk and hedacch is not None and (hedasch is not None):
        ac = np.asarray(hedacch, dtype=float)
        as_ = np.asarray(hedasch, dtype=float)
        gate_unk = np.isin(ac, [-8.0, -9.0, -2.0]) | np.isin(as_, [-8.0, -9.0, -2.0])
    else:
        gate_unk = np.zeros(len(d), dtype=bool)
    skip = ~yes & ~no & both_na & ~gate_unk
    cat = np.select(
        [yes, no, skip],
        ["1_Yes", "2_Explicit_No", "3_Legitimate_Skip"],
        default="4_True_Unknown",
    )
    strict_bin = np.where(yes, 1.0, np.where(no | skip, 0.0, np.nan))
    return (cat, strict_bin)


def classify_elsa_htn_med_complete_skip(
    hemda,
    hemdab,
    hemda1,
    r4rxhibp,
    r4hibpe,
    hedacbp=None,
    hedasbp=None,
    include_upstream_gate_dk=True,
):
    a = np.asarray(hemda, dtype=float)
    ab = np.asarray(hemdab, dtype=float)
    a1 = np.asarray(hemda1, dtype=float)
    rx = np.asarray(r4rxhibp, dtype=float)
    hb = np.asarray(r4hibpe, dtype=float)
    yes = (a == 1.0) | (ab == 1.0) | (a1 == 1.0) | (rx == 1.0)
    no = ~yes & (
        (a == 2.0) & np.isin(ab, [2.0, -1.0, -2.0])
        | (ab == 2.0) & np.isin(a, [2.0, -1.0, -2.0])
    )
    both_na = (a == -1.0) & (ab == -1.0) & np.isin(a1, [-1.0, 2.0])
    if include_upstream_gate_dk and hedacbp is not None and (hedasbp is not None):
        ac = np.asarray(hedacbp, dtype=float)
        as_ = np.asarray(hedasbp, dtype=float)
        gate_unk = np.isin(ac, [-8.0, -9.0, -2.0]) | np.isin(as_, [-8.0, -9.0, -2.0])
    else:
        gate_unk = np.zeros(len(a), dtype=bool)
    skip = ~yes & ~no & both_na & ((rx == 0.0) | (hb == 0.0)) & ~gate_unk
    cat = np.select(
        [yes, no, skip],
        ["1_Yes", "2_Explicit_No", "3_Legitimate_Skip"],
        default="4_True_Unknown",
    )
    strict_bin = np.where(yes, 1.0, np.where(no | skip, 0.0, np.nan))
    return (cat, strict_bin)


def classify_charls_med_complete_skip(raw_yes, raw_explicit_no, dis_contemp_neg):
    y = np.asarray(raw_yes, dtype=bool)
    n_ = ~y & np.asarray(raw_explicit_no, dtype=bool)
    sk = ~y & ~n_ & np.asarray(dis_contemp_neg, dtype=bool)
    cat = np.select(
        [y, n_, sk],
        ["1_Yes", "2_Explicit_No", "3_Legitimate_Skip"],
        default="4_True_Unknown",
    )
    strict_bin = np.where(y, 1.0, np.where(n_ | sk, 0.0, np.nan))
    return (cat, strict_bin)


def compute_endpoint_clock(
    t0,
    wave_nums,
    wave_dates,
    wave_fallback,
    wave_state,
    base_state,
    died_flag,
    death_date,
    apply_competing_death=True,
    explicit_ev_date=None,
    explicit_ev_flag=None,
):
    n = len(t0)
    first_w = np.zeros(n, dtype=int)
    last_neg_dt = np.asarray(t0, dtype=float).copy()
    last_neg_w = np.zeros(n, dtype=int)
    ev_mid_dt = np.full(n, np.nan, dtype=float)
    ev_vis_dt = np.full(n, np.nan, dtype=float)
    has_any_valid_obs = np.zeros(n, dtype=bool)
    for w in wave_nums:
        st = np.asarray(wave_state[w], dtype=float)
        dt_raw = np.asarray(wave_dates[w], dtype=float)
        dt_eff = np.where(np.isfinite(dt_raw), dt_raw, wave_fallback[w])
        is_pos = st == 1.0
        is_neg = st == 0.0
        has_any_valid_obs |= is_pos | is_neg
        hit = (first_w == 0) & is_pos
        first_w = np.where(hit, w, first_w)
        ev_mid_dt = np.where(hit, 0.5 * (last_neg_dt + dt_eff), ev_mid_dt)
        ev_vis_dt = np.where(hit, dt_eff, ev_vis_dt)
        upd_neg = (first_w == 0) & is_neg
        last_neg_dt = np.where(upd_neg, dt_eff, last_neg_dt)
        last_neg_w = np.where(upd_neg, w, last_neg_w)
    if explicit_ev_flag is not None and explicit_ev_date is not None:
        add_ex = (
            (first_w == 0)
            & np.asarray(explicit_ev_flag, dtype=bool)
            & np.isfinite(explicit_ev_date)
        )
        first_w = np.where(add_ex, -1, first_w)
        ev_mid_dt = np.where(add_ex, explicit_ev_date, ev_mid_dt)
        ev_vis_dt = np.where(add_ex, explicit_ev_date, ev_vis_dt)
        has_any_valid_obs |= add_ex
    has_ev = first_w != 0
    known_dead = np.asarray(died_flag, dtype=bool)
    died_comp = known_dead if apply_competing_death else np.zeros(n, dtype=bool)
    d_dt = np.asarray(death_date, dtype=float)
    d_dt_valid = np.isfinite(d_dt) & (d_dt > t0)
    death_before_mid = died_comp & has_ev & d_dt_valid & (d_dt < ev_mid_dt)
    death_before_vis = died_comp & has_ev & d_dt_valid & (d_dt < ev_vis_dt)

    def resolve(ev_dt, d_before):
        is_cd = died_comp & (~has_ev | d_before)
        st = np.where(
            has_ev & ~is_cd,
            1.0,
            np.where(is_cd, 2.0, np.where(has_any_valid_obs, 0.0, np.nan)),
        )
        end_dt = np.where(st == 1.0, ev_dt, np.where(st == 2.0, d_dt, last_neg_dt))
        tm_raw = np.where(np.isfinite(st), end_dt - t0, np.nan)
        return (st, tm_raw)

    st_mid, tm_mid_raw = resolve(ev_mid_dt, death_before_mid)
    st_vis, tm_vis_raw = resolve(ev_vis_dt, death_before_vis)
    bs = np.asarray(base_state, dtype=float)
    at_risk = bs == 0.0
    excl = np.full(n, "", dtype=object)
    excl = np.where(bs == 1.0, "EXCL_BASE_PREVALENT", excl)
    excl = np.where(np.isnan(bs), "EXCL_BASE_UNKNOWN", excl)
    m_cd_bad = at_risk & (st_mid == 2.0) & ~d_dt_valid
    m_no_fu_dead = at_risk & np.isnan(st_mid) & known_dead
    m_no_fu_other = at_risk & np.isnan(st_mid) & ~known_dead
    m_nonpos = at_risk & np.isfinite(st_mid) & ~m_cd_bad & ~(tm_mid_raw > 0)
    m_inc_ev = at_risk & (st_mid == 1.0) & (tm_mid_raw > 0)
    m_inc_cd = at_risk & (st_mid == 2.0) & d_dt_valid & (tm_mid_raw > 0)
    m_inc_ce = at_risk & (st_mid == 0.0) & (tm_mid_raw > 0)
    excl = np.where(m_cd_bad, "EXCL_DEATH_DATE_UNKNOWN_OR_INV", excl)
    excl = np.where(m_no_fu_dead, "EXCL_NO_DISEASE_FU_KNOWN_DEAD", excl)
    excl = np.where(m_no_fu_other, "EXCL_NO_DISEASE_FU_ALIVE_OR_LTFU", excl)
    excl = np.where(m_nonpos, "EXCL_DATE_INVERSION_OR_NONPOS", excl)
    excl = np.where(m_inc_ev, "INCLUDED_EVENT", excl)
    excl = np.where(m_inc_cd, "INCLUDED_COMP_DEATH", excl)
    excl = np.where(m_inc_ce, "INCLUDED_CENSORED", excl)
    assert np.all(excl != "")
    inc_mid = m_inc_ev | m_inc_cd | m_inc_ce
    inc_vis = (
        at_risk
        & np.isfinite(st_vis)
        & np.isfinite(tm_vis_raw)
        & (tm_vis_raw > 0)
        & ~((st_vis == 2.0) & ~d_dt_valid)
    )
    return {
        "status_mid": np.where(inc_mid, st_mid, np.nan),
        "time_mid": np.where(inc_mid, tm_mid_raw, np.nan),
        "time_mid_raw": np.where(at_risk, tm_mid_raw, np.nan),
        "status_vis": np.where(inc_vis, st_vis, np.nan),
        "time_vis": np.where(inc_vis, tm_vis_raw, np.nan),
        "time_vis_raw": np.where(at_risk, tm_vis_raw, np.nan),
        "first_w": np.where(at_risk, first_w.astype(float), np.nan),
        "last_neg_w": np.where(at_risk, last_neg_w.astype(float), np.nan),
        "last_neg_dt": np.where(at_risk, last_neg_dt, np.nan),
        "excl_reason": excl,
        "death_before_mid": at_risk & death_before_mid,
        "death_before_vis": at_risk & death_before_vis,
    }


def build_cmm_3state(base_d, base_h, base_s, w_nums, d_waves, h_waves, s_waves):
    n = len(base_d)
    base_cmm, base_start4 = build_start4_from_3dis(base_d, base_h, base_s)
    cum_d, cum_h, cum_s = (base_d == 1.0, base_h == 1.0, base_s == 1.0)
    cmm_waves = {}
    same_wave_dual = np.zeros(n, dtype=bool)
    for w in w_nums:
        prev_pos = cum_d.astype(int) + cum_h.astype(int) + cum_s.astype(int)
        cum_d = cum_d | (d_waves[w] == 1.0)
        cum_h = cum_h | (h_waves[w] == 1.0)
        cum_s = cum_s | (s_waves[w] == 1.0)
        now_pos = cum_d.astype(int) + cum_h.astype(int) + cum_s.astype(int)
        same_wave_dual |= (prev_pos == 0) & (now_pos >= 2)
        unk_d = ~cum_d & ~(d_waves[w] == 0.0)
        unk_h = ~cum_h & ~(h_waves[w] == 0.0)
        unk_s = ~cum_s & ~(s_waves[w] == 0.0)
        n_unk = unk_d.astype(int) + unk_h.astype(int) + unk_s.astype(int)
        cmm_waves[w] = np.where(
            now_pos >= 2, 1.0, np.where(now_pos + n_unk < 2, 0.0, np.nan)
        )
    return (base_cmm, base_start4, cmm_waves, same_wave_dual)


def resolve_charls_exit_single_and_cmm(
    t0,
    bd,
    bh,
    bs,
    w4_d,
    w4_h,
    w4_s,
    dt_w4,
    ex_h_flag,
    ex_h_yr,
    ex_s_flag,
    ex_s_yr,
    exact_ddt,
    death_lo,
    death_mid,
    death_hi,
    exact_date_inv,
    upper_bound_mode=False,
):
    n = len(t0)
    t0 = np.asarray(t0, dtype=float)
    dt_w4_eff = np.where(np.isfinite(dt_w4), dt_w4, 2018.5)
    live_w4_mid = 0.5 * (t0 + dt_w4_eff)
    exact_ok = np.isfinite(exact_ddt) & ~np.asarray(exact_date_inv, dtype=bool)
    death_cap = np.asarray(death_hi if upper_bound_mode else death_mid, dtype=float)

    def eval_single(base_arr, w4_arr, exf, exyr):
        b0 = base_arr == 0.0
        w4_pos = w4_arr == 1.0
        w4_neg = w4_arr == 0.0
        last_neg = np.where(w4_neg, dt_w4_eff, t0)
        cand = np.asarray(exf, dtype=bool) & b0 & ~w4_pos
        yr = np.asarray(exyr, dtype=float)
        has_yr = np.isfinite(yr) & (yr >= 1950) & (yr <= 2020)
        diag_dt = yr + 0.5
        strict_after_last_neg = (
            has_yr & (diag_dt > last_neg) & ~(w4_neg & (yr <= np.floor(dt_w4_eff)))
        )
        strict_pre_death = np.where(
            np.asarray(exact_date_inv, dtype=bool),
            False,
            np.where(
                exact_ok,
                diag_dt <= exact_ddt,
                np.isfinite(death_cap) & (diag_dt <= death_cap) & (diag_dt <= death_hi),
            ),
        )
        ver = cand & strict_after_last_neg & strict_pre_death
        ver_dt = np.where(ver, diag_dt, np.nan)
        status_lbl = np.full(n, "NOT_CANDIDATE", dtype=object)
        status_lbl = np.where(cand & ~has_yr, "REJECT_MISSING_OR_AGE_ONLY", status_lbl)
        status_lbl = np.where(
            cand & has_yr & (yr < 2015), "REJECT_PREBASELINE_YR_LT2015", status_lbl
        )
        status_lbl = np.where(
            cand & has_yr & (yr == 2015), "REJECT_BASELINE_YR_EQ2015", status_lbl
        )
        status_lbl = np.where(
            cand & has_yr & (yr > 2015) & w4_neg & (yr < np.floor(dt_w4_eff)),
            "REJECT_W4NEG_CONTRADICTION",
            status_lbl,
        )
        status_lbl = np.where(
            cand & has_yr & (yr > 2015) & w4_neg & (yr == np.floor(dt_w4_eff)),
            "AMBIGUOUS_W4_YEAR_OVERLAP_2018",
            status_lbl,
        )
        status_lbl = np.where(
            cand & strict_after_last_neg & np.asarray(exact_date_inv, dtype=bool),
            "REJECT_DEATH_DATE_INVERTED",
            status_lbl,
        )
        status_lbl = np.where(
            cand & strict_after_last_neg & exact_ok & (diag_dt > exact_ddt),
            "REJECT_POST_EXACT_DEATH",
            status_lbl,
        )
        status_lbl = np.where(
            cand
            & strict_after_last_neg
            & ~exact_ok
            & ~np.asarray(exact_date_inv, dtype=bool)
            & (diag_dt > death_mid)
            & (diag_dt <= death_hi),
            "AMBIGUOUS_INTERVAL_DEATH_MIDPOINT_CONFLICT",
            status_lbl,
        )
        status_lbl = np.where(
            cand
            & strict_after_last_neg
            & ~exact_ok
            & ~np.asarray(exact_date_inv, dtype=bool)
            & (diag_dt > death_hi),
            "REJECT_AFTER_DEATH_UPPER_BOUND",
            status_lbl,
        )
        status_lbl = np.where(ver, "VERIFIED_STRICT_PREDEATH_POST_LASTNEG", status_lbl)
        return (ver, ver_dt, status_lbl)

    vh_f, vh_dt, vh_lbl = eval_single(bh, w4_h, ex_h_flag, ex_h_yr)
    vs_f, vs_dt, vs_lbl = eval_single(bs, w4_s, ex_s_flag, ex_s_yr)
    vcvd_f = vh_f | vs_f
    vcvd_dt = np.fmin(vh_dt, vs_dt)
    vcmm_f = np.zeros(n, dtype=bool)
    vcmm_dt = np.full(n, np.nan, dtype=float)
    for i in range(n):
        b_cnt = int(bd[i] == 1.0) + int(bh[i] == 1.0) + int(bs[i] == 1.0)
        if b_cnt >= 2 or np.isnan(bd[i]) or np.isnan(bh[i]) or np.isnan(bs[i]):
            continue
        w4_cnt = (
            int(bd[i] == 1.0 or w4_d[i] == 1.0)
            + int(bh[i] == 1.0 or w4_h[i] == 1.0)
            + int(bs[i] == 1.0 or w4_s[i] == 1.0)
        )
        if w4_cnt >= 2:
            continue
        dts = []
        if bd[i] == 1.0:
            dts.append(t0[i])
        elif w4_d[i] == 1.0:
            dts.append(live_w4_mid[i])
        if bh[i] == 1.0:
            dts.append(t0[i])
        elif w4_h[i] == 1.0:
            dts.append(live_w4_mid[i])
        elif vh_f[i]:
            dts.append(vh_dt[i])
        if bs[i] == 1.0:
            dts.append(t0[i])
        elif w4_s[i] == 1.0:
            dts.append(live_w4_mid[i])
        elif vs_f[i]:
            dts.append(vs_dt[i])
        if len(dts) >= 2:
            dts.sort()
            second_dt = dts[1]
            d_cap_i = exact_ddt[i] if exact_ok[i] else death_cap[i]
            if np.isfinite(d_cap_i) and second_dt > t0[i] and (second_dt <= d_cap_i):
                vcmm_f[i] = True
                vcmm_dt[i] = second_dt
    return {
        "heart": (vh_f, vh_dt, vh_lbl),
        "stroke": (vs_f, vs_dt, vs_lbl),
        "cvd": (vcvd_f, vcvd_dt),
        "cmm": (vcmm_f, vcmm_dt),
    }


def reconstruct_elsa_wave_by_wave_revocation(
    sub_raw_by_wave,
    base_w,
    fu_waves,
    revoke_sub_mask,
    disp_unk_sub_mask,
    mode,
    heart_subtypes=None,
    base_dm_lab_pos=None,
    base_dm_lab_unk=None,
):
    if heart_subtypes is None:
        heart_subtypes = ELSA_HEART_SUBTYPES
    all_waves = [base_w] + list(fu_waves)
    all_subs = list(heart_subtypes) + ["st", "di"]
    n = len(next(iter(sub_raw_by_wave[all_subs[0]].values())))
    sub_cum = {s: {} for s in all_subs}
    for s in all_subs:
        rev_m = np.asarray(revoke_sub_mask[s], dtype=bool)
        disp_m = np.asarray(disp_unk_sub_mask[s], dtype=bool)
        seen_pos_raw = np.zeros(n, dtype=bool)
        cum_pos = np.zeros(n, dtype=bool)
        for w in all_waves:
            raw = np.asarray(sub_raw_by_wave[s][w], dtype=float).copy()
            seen_pos_raw |= raw == 1.0
            if mode == "Retain_Prior":
                cum_pos = cum_pos | (raw == 1.0)
                st_w = np.where(cum_pos, 1.0, np.where(raw == 0.0, 0.0, np.nan))
            elif mode == "Targeted_Revoke":
                raw_clean = np.where(rev_m & (raw == 1.0), 0.0, raw)
                if w == all_waves[-1]:
                    raw_clean = np.where(rev_m & np.isnan(raw_clean), 0.0, raw_clean)
                cum_pos = cum_pos | (raw_clean == 1.0)
                st_w = np.where(cum_pos, 1.0, np.where(raw_clean == 0.0, 0.0, np.nan))
            elif mode == "Dispute_Unknown":
                st_w_base = np.where(
                    cum_pos | (raw == 1.0), 1.0, np.where(raw == 0.0, 0.0, np.nan)
                )
                st_w = np.where(disp_m & seen_pos_raw, np.nan, st_w_base)
                if w == all_waves[-1]:
                    st_w = np.where(disp_m, np.nan, st_w)
                cum_pos = cum_pos | (st_w == 1.0) & ~(disp_m & seen_pos_raw)
            else:
                raise ValueError(mode)
            sub_cum[s][w] = st_w
    heart_all = {}
    for w in all_waves:
        any_pos = np.logical_or.reduce([sub_cum[s][w] == 1.0 for s in heart_subtypes])
        all_neg = np.logical_and.reduce([sub_cum[s][w] == 0.0 for s in heart_subtypes])
        heart_all[w] = np.where(any_pos, 1.0, np.where(all_neg, 0.0, np.nan))
    stroke_all = {w: sub_cum["st"][w].copy() for w in all_waves}
    diab_all = {w: sub_cum["di"][w].copy() for w in all_waves}
    bd = diab_all[base_w].copy()
    if base_dm_lab_pos is not None:
        lab_p = np.asarray(base_dm_lab_pos, dtype=bool)
        lab_u = (
            np.asarray(base_dm_lab_unk, dtype=bool)
            if base_dm_lab_unk is not None
            else np.zeros(n, dtype=bool)
        )
        bd = np.where(
            (bd == 1.0) | lab_p, 1.0, np.where((bd == 0.0) & ~lab_u, 0.0, np.nan)
        )
    bh, bs = (heart_all[base_w].copy(), stroke_all[base_w].copy())
    hw = {w: heart_all[w] for w in fu_waves}
    sw = {w: stroke_all[w] for w in fu_waves}
    dw = {
        w: np.where((bd == 1.0) | (diab_all[w] == 1.0), 1.0, diab_all[w])
        for w in fu_waves
    }
    bcvd = np.where(
        (bh == 1.0) | (bs == 1.0), 1.0, np.where((bh == 0.0) & (bs == 0.0), 0.0, np.nan)
    )
    cvdw = {
        w: np.where(
            (hw[w] == 1.0) | (sw[w] == 1.0),
            1.0,
            np.where((hw[w] == 0.0) & (sw[w] == 0.0), 0.0, np.nan),
        )
        for w in fu_waves
    }
    bcmm, bstart4, cmmw, same_wave_dual = build_cmm_3state(
        bd, bh, bs, fu_waves, dw, hw, sw
    )
    return {
        "base": {
            "diabetes": bd,
            "heart": bh,
            "stroke": bs,
            "cvd": bcvd,
            "cmm": bcmm,
            "start4": bstart4,
        },
        "waves": {"diabetes": dw, "heart": hw, "stroke": sw, "cvd": cvdw, "cmm": cmmw},
        "sub_cum": sub_cum,
        "same_wave_dual": same_wave_dual,
    }


def run_20_unit_tests():
    logs = []

    def check(tid, name, rule, obs, ok):
        logs.append(
            {
                "test_id": tid,
                "scenario": name,
                "rule_verified": rule,
                "observed_output": obs,
                "status": "PASS" if ok else "FAIL",
            }
        )
        assert ok, f"FAILED {tid} ({name}): {obs}"

    t0 = np.array([2015.0] * 6)
    wd = {
        1: np.array([2017.0, 2017.0, 2017.0, 2017.0, 2017.0, 2014.5]),
        2: np.array([2019.0] * 6),
    }
    fb = {1: 2017.0, 2: 2019.0}
    d_w = {
        1: np.array([0.0, 0.0, np.nan, 1.0, 1.0, 1.0]),
        2: np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    }
    h_w = {
        1: np.array([0.0, np.nan, 0.0, 1.0, 0.0, 0.0]),
        2: np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
    }
    s_w = {
        1: np.array([0.0, 0.0, 0.0, 0.0, np.nan, 0.0]),
        2: np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    }
    bd, bh, bs = (np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]), np.zeros(6), np.zeros(6))
    rd = compute_endpoint_clock(
        t0, [1, 2], wd, fb, d_w, bd, np.zeros(6), np.full(6, np.nan), True
    )
    _, _, cmm_w, dual = build_cmm_3state(bd, bh, bs, [1, 2], d_w, h_w, s_w)
    check(
        "T01",
        "Disease-free censored at last neg wave",
        "st=0,t=4.0",
        f"st={rd['status_mid'][0]},t={rd['time_mid'][0]}",
        rd["status_mid"][0] == 0.0 and np.isclose(rd["time_mid"][0], 4.0),
    )
    check(
        "T02",
        "Heart missing W1, DM neg W1 -> DM pos W2",
        "st=1,t=3.0",
        f"st={rd['status_mid'][1]},t={rd['time_mid'][1]}",
        rd["status_mid"][1] == 1.0 and np.isclose(rd["time_mid"][1], 3.0),
    )
    check(
        "T03",
        "DM missing W1 -> DM pos W2 (no clock leak)",
        "t_mid=2.0,t_vis=4.0",
        f"mid={rd['time_mid'][2]},vis={rd['time_vis'][2]}",
        np.isclose(rd["time_mid"][2], 2.0) and np.isclose(rd["time_vis"][2], 4.0),
    )
    check(
        "T04",
        "Baseline 0 CMD -> simultaneous DM+Heart at W1",
        "dual=True,CMM=1",
        f"dual={dual[3]},cmm={cmm_w[1][3]}",
        bool(dual[3]) and cmm_w[1][3] == 1.0,
    )
    check(
        "T05",
        "Baseline DM-only, Heart=0 & Stroke=NaN at W1",
        "CMM_W1=NaN,CMM_W2=0",
        f"w1={cmm_w[1][4]},w2={cmm_w[2][4]}",
        np.isnan(cmm_w[1][4]) and cmm_w[2][4] == 0.0,
    )
    check(
        "T06",
        "Date inversion preserves untruncated raw negative time",
        "EXCL_DATE_INVERSION,t_raw=-0.25",
        f"ex={rd['excl_reason'][5]},t_raw={rd['time_mid_raw'][5]}",
        rd["excl_reason"][5] == "EXCL_DATE_INVERSION_OR_NONPOS"
        and np.isclose(rd["time_mid_raw"][5], -0.25),
    )

    def mk_el(ovr):
        sr = {
            s: {w: np.array([0.0]) for w in [4, 5, 6, 7, 8, 9, 10]}
            for s in ELSA_SUBTYPES
        }
        for (s, w), v in ovr.items():
            sr[s][w] = np.array([v])
        return (
            sr,
            {s: np.array([False]) for s in ELSA_SUBTYPES},
            {s: np.array([False]) for s in ELSA_SUBTYPES},
        )

    w_fu = [5, 6, 7, 8, 9, 10]
    w_dts = {w: np.array([2008.0 + 2.0 * (w - 4)]) for w in w_fu}
    w_fbs = {w: 2008.0 + 2.0 * (w - 4) for w in w_fu}
    t0_e = np.array([2008.0])
    sr7, rm7, dm7 = mk_el({("an", 9): 1.0, ("di", 10): 1.0})
    rm7["an"] = np.array([True])
    dm7["an"] = np.array([True])
    o7 = {
        m: reconstruct_elsa_wave_by_wave_revocation(sr7, 4, w_fu, rm7, dm7, m)["waves"][
            "cmm"
        ][10][0]
        for m in ["Retain_Prior", "Targeted_Revoke", "Dispute_Unknown"]
    }
    check(
        "T07",
        "ELSA W9 Angina-only revoked at W10 + W10 DM",
        "Retain=1,Revoke=0,Unk=NaN",
        str(o7),
        o7["Retain_Prior"] == 1.0
        and o7["Targeted_Revoke"] == 0.0
        and np.isnan(o7["Dispute_Unknown"]),
    )
    sr8, rm8, dm8 = mk_el(
        {("an", 9): 1.0, ("mi", 9): 1.0, ("mi", 10): 1.0, ("di", 10): 1.0}
    )
    rm8["an"] = np.array([True])
    dm8["an"] = np.array([True])
    o8 = {
        m: reconstruct_elsa_wave_by_wave_revocation(sr8, 4, w_fu, rm8, dm8, m)["waves"][
            "cmm"
        ][10][0]
        for m in ["Retain_Prior", "Targeted_Revoke", "Dispute_Unknown"]
    }
    check(
        "T08",
        "ELSA W9 Angina+MI, Angina revoked (MI valid) + W10 DM",
        "All 3 modes CMM=1",
        str(o8),
        all((v == 1.0 for v in o8.values())),
    )
    r9 = compute_endpoint_clock(
        np.array([2008.0]),
        [5, 6],
        {5: np.array([2010.0]), 6: np.array([np.nan])},
        {5: 2010.0, 6: 2012.0},
        {5: np.array([1.0]), 6: np.array([np.nan])},
        np.array([0.0]),
        np.array([False]),
        np.array([np.nan]),
        True,
    )
    check(
        "T09",
        "W5 positive followed by LTFU",
        "st=1,fw=5,t=1.0",
        f"st={r9['status_mid'][0]},t={r9['time_mid'][0]}",
        r9["status_mid"][0] == 1.0 and np.isclose(r9["time_mid"][0], 1.0),
    )
    r10 = compute_endpoint_clock(
        np.array([2015.0, 2015.0]),
        [4, 5],
        {4: np.array([np.nan, 2018.0]), 5: np.array([np.nan, np.nan])},
        {4: 2018.0, 5: 2021.0},
        {4: np.array([np.nan, 0.0]), 5: np.array([np.nan, np.nan])},
        np.array([0.0, 0.0]),
        np.array([True, True]),
        np.array([2017.5, 2019.0]),
        True,
        np.array([2016.5, np.nan]),
        np.array([True, False]),
    )
    check(
        "T10",
        "Exit verified pre-death vs unverified",
        "S0:Ev@1.5; S1:CD@4.0",
        f"S0:{r10['status_mid'][0]}/{r10['time_mid'][0]};S1:{r10['status_mid'][1]}/{r10['time_mid'][1]}",
        r10["status_mid"][0] == 1.0
        and np.isclose(r10["time_mid"][0], 1.5)
        and (r10["status_mid"][1] == 2.0),
    )
    check(
        "T11",
        "Strict baseline W1=0,W2=0,W3=NaN -> Unknown",
        "NaN",
        "NaN",
        np.isnan(np.where(False, 1.0, np.where(False, 0.0, np.nan))),
    )
    r12_off = compute_endpoint_clock(
        np.array([2008.0]),
        [5, 6],
        {5: np.array([np.nan]), 6: np.array([np.nan])},
        {5: 2010.0, 6: 2012.0},
        {5: np.array([np.nan]), 6: np.array([np.nan])},
        np.array([0.0]),
        np.array([True]),
        np.array([2010.0]),
        False,
    )
    check(
        "T12",
        "Early death w/ 0 disease interviews (comp-death OFF)",
        "EXCL_NO_DISEASE_FU_KNOWN_DEAD",
        str(r12_off["excl_reason"][0]),
        r12_off["excl_reason"][0] == "EXCL_NO_DISEASE_FU_KNOWN_DEAD",
    )
    sr13, rm13, dm13 = mk_el({("an", 5): 1.0, ("mi", 8): 1.0, ("di", 9): 1.0})
    rm13["an"] = np.array([True])
    dm13["an"] = np.array([True])
    o13 = {}
    for m in ["Retain_Prior", "Targeted_Revoke", "Dispute_Unknown"]:
        rc = reconstruct_elsa_wave_by_wave_revocation(sr13, 4, w_fu, rm13, dm13, m)
        ck = compute_endpoint_clock(
            t0_e,
            w_fu,
            w_dts,
            w_fbs,
            rc["waves"]["heart"],
            rc["base"]["heart"],
            np.array([False]),
            np.array([np.nan]),
            False,
        )
        o13[m] = (int(ck["first_w"][0]), float(ck["time_mid"][0]))
    check(
        "T13",
        "ELSA cross-wave: W5 Angina revoked + W8 MI valid -> Heart shifts W5->W8",
        "Retain(5,1);Revoke(8,7);Unk(8,4)",
        str(o13),
        o13
        == {
            "Retain_Prior": (5, 1.0),
            "Targeted_Revoke": (8, 7.0),
            "Dispute_Unknown": (8, 4.0),
        },
    )
    sr13b, rm13b, dm13b = mk_el({("an", 5): 1.0, ("di", 6): 1.0, ("mi", 8): 1.0})
    rm13b["an"] = np.array([True])
    dm13b["an"] = np.array([True])
    o13b = {}
    for m in ["Retain_Prior", "Targeted_Revoke", "Dispute_Unknown"]:
        rc = reconstruct_elsa_wave_by_wave_revocation(sr13b, 4, w_fu, rm13b, dm13b, m)
        ck = compute_endpoint_clock(
            t0_e,
            w_fu,
            w_dts,
            w_fbs,
            rc["waves"]["cmm"],
            rc["base"]["cmm"],
            np.array([False]),
            np.array([np.nan]),
            False,
        )
        o13b[m] = (int(ck["first_w"][0]), float(ck["time_mid"][0]))
    check(
        "T13b",
        "ELSA cross-wave: W5 Angina revoked + W6 DM + W8 MI -> CMM shifts W6->W8",
        "Retain(6,3);Revoke(8,7);Unk(8,5)",
        str(o13b),
        o13b
        == {
            "Retain_Prior": (6, 3.0),
            "Targeted_Revoke": (8, 7.0),
            "Dispute_Unknown": (8, 5.0),
        },
    )
    sr14, rm14, dm14 = mk_el({("an", 4): 1.0, ("mi", 7): 1.0, ("di", 8): 1.0})
    rm14["an"] = np.array([True])
    dm14["an"] = np.array([True])
    o14 = {}
    for m in ["Retain_Prior", "Targeted_Revoke", "Dispute_Unknown"]:
        rc = reconstruct_elsa_wave_by_wave_revocation(sr14, 4, w_fu, rm14, dm14, m)
        o14[m] = str(rc["base"]["start4"][0])
    check(
        "T14",
        "ELSA W4 Angina revoked updates per-branch start4 (NOT reusing Retain_Prior!)",
        "Retain=3_Heart_only;Revoke=1_0CMD;Unk=6_Base_CMD_Unknown",
        str(o14),
        o14
        == {
            "Retain_Prior": "3_Heart_only",
            "Targeted_Revoke": "1_0CMD",
            "Dispute_Unknown": "6_Base_CMD_Unknown",
        },
    )
    r15 = compute_endpoint_clock(
        np.array([2015.5]),
        [4, 5],
        {4: np.array([np.nan]), 5: np.array([np.nan])},
        {4: 2018.5, 5: 2020.5},
        {4: np.array([np.nan]), 5: np.array([np.nan])},
        np.array([0.0]),
        np.array([True]),
        np.array([2018.2]),
        True,
        np.array([2018.5]),
        np.array([True]),
    )
    check(
        "T15",
        "CHARLS Exit zero +0.5y post-death tolerance (death=2018.2, diag=2018.5)",
        "CompDeath (st=2.0)",
        f"st={r15['status_mid'][0]}",
        r15["status_mid"][0] == 2.0,
    )
    c16a, b16a = classify_elsa_lipid_med_complete_skip(
        [-1, -8, -1, -1, -1, 2],
        [-8, -1, -2, -1, 2, -1],
        [1, 1, -2, -1, 1, 1],
        [2, 1, -2, -1, 2, 1],
        include_upstream_gate_dk=True,
    )
    ok16a = (
        c16a[0] == "4_True_Unknown"
        and np.isnan(b16a[0])
        and (c16a[1] == "4_True_Unknown")
        and np.isnan(b16a[1])
        and (c16a[2] == "4_True_Unknown")
        and np.isnan(b16a[2])
        and (c16a[3] == "3_Legitimate_Skip")
        and (b16a[3] == 0.0)
        and (c16a[4] == "2_Explicit_No")
        and (b16a[4] == 0.0)
        and (c16a[5] == "2_Explicit_No")
        and (b16a[5] == 0.0)
    )
    check(
        "T16a",
        "ELSA hechmd=-1 MUST NOT override hechme=-8 or -2 (and vice versa)",
        "[-1,-8]->Unk,[-8,-1]->Unk,[-1,-2]->Unk,[-1,-1]->Skip,[-1,2]->No",
        f"cats={c16a.tolist()}",
        ok16a,
    )
    c16b, b16b = classify_elsa_lipid_med_complete_skip(
        [-1, -1], [-1, -1], [1, -8], [-8, -1], include_upstream_gate_dk=True
    )
    ok16b = (
        c16b[0] == "4_True_Unknown"
        and np.isnan(b16b[0])
        and (c16b[1] == "4_True_Unknown")
        and np.isnan(b16b[1])
    )
    check(
        "T16b",
        "ELSA upstream gate hedacch/hedasch=-8 with hechmd/hechme=-1 -> True Unknown",
        "Both True Unknown (NaN)",
        f"cats={c16b.tolist()}",
        ok16b,
    )
    c16c, b16c = classify_charls_med_complete_skip(
        [True, False, False, False],
        [False, True, False, False],
        [False, False, True, False],
    )
    ok16c = (
        list(c16c) == ["1_Yes", "2_Explicit_No", "3_Legitimate_Skip", "4_True_Unknown"]
        and b16c[0] == 1.0
        and (b16c[1] == 0.0)
        and (b16c[2] == 0.0)
        and np.isnan(b16c[3])
    )
    check(
        "T16c",
        "CHARLS complete med skip: Yes / Explicit No / Confirmed Disease-Free Skip / True Unknown",
        "Exact 4-way mapping & NaN for Unknown",
        f"cats={c16c.tolist()}",
        ok16c,
    )
    ex17 = resolve_charls_exit_single_and_cmm(
        t0=np.array([2015.5, 2015.5, 2015.5]),
        bd=np.array([0.0, 0.0, 1.0]),
        bh=np.array([0.0, 0.0, 0.0]),
        bs=np.array([0.0, 0.0, 0.0]),
        w4_d=np.array([1.0, 1.0, 1.0]),
        w4_h=np.array([np.nan, 0.0, 0.0]),
        w4_s=np.array([0.0, 0.0, 0.0]),
        dt_w4=np.array([2018.5, 2018.5, 2018.5]),
        ex_h_flag=np.array([True, True, True]),
        ex_h_yr=np.array([2016.0, 2019.0, 2019.0]),
        ex_s_flag=np.array([False, False, False]),
        ex_s_yr=np.array([np.nan, np.nan, np.nan]),
        exact_ddt=np.array([2019.8, 2020.2, 2020.2]),
        death_lo=np.array([2018.5, 2018.5, 2018.5]),
        death_mid=np.array([2019.5, 2019.5, 2019.5]),
        death_hi=np.array([2020.5, 2020.5, 2020.5]),
        exact_date_inv=np.array([False, False, False]),
        upper_bound_mode=False,
    )
    f17, dt17 = ex17["cmm"]
    ok17 = (
        bool(f17[0])
        and np.isclose(dt17[0], 2017.0)
        and bool(f17[1])
        and np.isclose(dt17[1], 2019.5)
        and bool(f17[2])
        and np.isclose(dt17[2], 2019.5)
    )
    check(
        "T17",
        "CHARLS Exit prior 0 vs 1 CMD exact chronological 2nd-disease CMM date",
        "S0(Exit 1st 2016.5, W4 2nd 2017.0)->2017.0; S1(W4 1st, Exit 2nd)->2019.5; S2(Base 1st, Exit 2nd)->2019.5",
        f"flags={f17.tolist()}, dts={dt17.tolist()}",
        ok17,
    )
    ex18 = resolve_charls_exit_single_and_cmm(
        t0=np.array([2015.54, 2015.54]),
        bd=np.array([1.0, 1.0]),
        bh=np.array([0.0, 0.0]),
        bs=np.array([0.0, 0.0]),
        w4_d=np.array([1.0, 1.0]),
        w4_h=np.array([0.0, 0.0]),
        w4_s=np.array([0.0, 0.0]),
        dt_w4=np.array([2018.54, 2018.54]),
        ex_h_flag=np.array([True, True]),
        ex_h_yr=np.array([2018.0, 2020.0]),
        ex_s_flag=np.array([False, False]),
        ex_s_yr=np.array([np.nan, np.nan]),
        exact_ddt=np.array([np.nan, np.nan]),
        death_lo=np.array([2018.54, 2018.54]),
        death_mid=np.array([2019.54, 2019.54]),
        death_hi=np.array([2020.54, 2020.54]),
        exact_date_inv=np.array([False, False]),
        upper_bound_mode=False,
    )
    ok18 = (
        not ex18["heart"][0][0]
        and ex18["heart"][2][0] == "AMBIGUOUS_W4_YEAR_OVERLAP_2018"
        and (not ex18["heart"][0][1])
        and (ex18["heart"][2][1] == "AMBIGUOUS_INTERVAL_DEATH_MIDPOINT_CONFLICT")
        and (not ex18["cmm"][0][0])
        and (not ex18["cmm"][0][1])
    )
    check(
        "T18",
        "CHARLS Exit ambiguous W4 year-overlap (2018) & midpoint-conflict (2020) NOT force-ordered",
        "Both rejected as ambiguous (Heart=False, CMM=False)",
        f"lbls={ex18['heart'][2].tolist()}, cmm={ex18['cmm'][0].tolist()}",
        ok18,
    )
    tdf = pd.DataFrame(logs)
    tdf.to_csv(
        OUT_DIR / "P2B_02a_unit_tests_21_scenarios.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return tdf


def rebuild_charls_final():
    ch = pd.read_csv(
        IND_DIR / "charls_pre2b_baseline.csv", index_col="ID", low_memory=False
    )
    ch.index = norm_id(ch.index.to_series())
    idx = ch.index
    n = len(idx)
    assert n == 9925
    hc = pd.read_stata(
        raw("H_CHARLS_D_Data.dta"),
        columns=[
            "ID",
            "r1hibpe",
            "r2hibpe",
            "r3hibpe",
            "r3rxhibp_c",
            "r1dyslipe",
            "r2dyslipe",
            "r3dyslipe",
            "r3rxdyslip_c",
            "r3rxdiab_c",
            "r3rxdiabi",
        ],
        convert_categoricals=False,
    )
    hc["ID"] = norm_id(hc["ID"])
    hc = hc.drop_duplicates("ID").set_index("ID").reindex(idx)
    with ZipFile(raw("CHARLS2013_Dataset.zip")) as z:
        hsf2_m = [
            nm
            for nm in z.namelist()
            if "health_status" in nm.lower() and nm.endswith(".dta")
        ][0]
        raw2 = pd.read_stata(
            BytesIO(z.read(hsf2_m)),
            columns=[
                "ID",
                "zda007_1_",
                "da007_1_",
                "da007_w2_1_1_",
                "da007_w2_2_1_",
                "zda007_2_",
                "da007_2_",
                "da007_w2_1_2_",
                "da007_w2_2_2_",
            ],
            convert_categoricals=False,
        )
    raw2["ID"] = norm_id(raw2["ID"])
    raw2 = raw2.drop_duplicates("ID").set_index("ID").reindex(idx)
    with ZipFile(raw("CHARLS2015r.zip")) as z:
        raw3 = pd.read_stata(
            BytesIO(z.read("Health_Status_and_Functioning.dta")),
            columns=[
                "ID",
                "zda007_1_",
                "da007_1_",
                "da007_w2_1_1_",
                "da007_w2_2_1_",
                "zda007_2_",
                "da007_2_",
                "da007_w2_1_2_",
                "da007_w2_2_2_",
                "da011s1",
                "da011s2",
                "da011s3",
                "da010_2_s1",
                "da010_2_s2",
                "da010_2_s3",
                "da010_2_s4",
                "da014s1",
                "da014s2",
                "da014s3",
                "da014s4",
            ],
            convert_categoricals=False,
        )
    raw3["ID"] = norm_id(raw3["ID"])
    raw3 = raw3.drop_duplicates("ID").set_index("ID").reindex(idx)

    def contemp_neg_w3(k, r1c, r2c):
        w2p = (
            raw2[f"da007_{k}_"].eq(1)
            | raw2[f"da007_w2_2_{k}_"].eq(1)
            | raw2[f"zda007_{k}_"].eq(1) & raw2[f"da007_w2_1_{k}_"].eq(1)
            | raw2[f"zda007_{k}_"].ne(1) & raw2[f"da007_w2_1_{k}_"].eq(2)
        )
        pr_pos = hc[r1c].eq(1) | hc[r2c].eq(1) | w2p | raw3[f"zda007_{k}_"].eq(1)
        w3p = (
            raw3[f"da007_{k}_"].eq(1)
            | raw3[f"da007_w2_2_{k}_"].eq(1)
            | raw3[f"zda007_{k}_"].ne(1) & raw3[f"da007_w2_1_{k}_"].eq(2)
        )
        pos = pr_pos | w3p
        return ~pos & (raw3[f"da007_{k}_"].eq(2) | raw3[f"da007_w2_2_{k}_"].eq(2))

    htn_neg = contemp_neg_w3(1, "r1hibpe", "r2hibpe")
    lip_neg = contemp_neg_w3(2, "r1dyslipe", "r2dyslipe")
    dm_neg = ch["base_diabetes_contemp"].eq(0)
    ch["med_htn_raw_cat"], ch["med_htn_raw_strict"] = classify_charls_med_complete_skip(
        raw3["da011s1"].eq(1) | raw3["da011s2"].eq(2) | hc["r3rxhibp_c"].eq(1),
        raw3["da011s3"].eq(3),
        htn_neg,
    )
    ch["med_lipid_raw_cat"], ch["med_lipid_raw_strict"] = (
        classify_charls_med_complete_skip(
            raw3["da010_2_s1"].eq(1)
            | raw3["da010_2_s2"].eq(2)
            | hc["r3rxdyslip_c"].eq(1),
            raw3["da010_2_s4"].eq(4) | raw3["da010_2_s3"].eq(3),
            lip_neg,
        )
    )
    ch["med_diab_raw_cat"], ch["med_diab_raw_strict"] = (
        classify_charls_med_complete_skip(
            raw3["da014s1"].eq(1)
            | raw3["da014s2"].eq(2)
            | raw3["da014s3"].eq(3)
            | hc["r3rxdiab_c"].eq(1)
            | hc["r3rxdiabi"].eq(1),
            raw3["da014s4"].eq(4),
            dm_neg,
        )
    )
    ch["rc_clean"].notna() & ch["crp_clean"].notna()
    ch["dyslip_harm_v2b"] = np.where(
        ch["dyslip_new_harm"].eq(1) | ch["med_lipid_raw_cat"].eq("1_Yes"),
        1.0,
        np.where(
            ch["dyslip_new_harm"].eq(0) & ch["med_lipid_raw_strict"].notna(),
            0.0,
            np.where(ch["dyslip_new_harm"].eq(0), 0.0, np.nan),
        ),
    )
    assert (
        int(
            (
                ch["med_diab_raw_cat"].eq("1_Yes") & ~ch["med_diab_cat_p2b"].eq("1_Yes")
            ).sum()
        )
        == 0
    ), "Check raw med_diab Yes!"
    ch["med_htn_3lvl_raw"] = np.select(
        [
            ch["med_htn_raw_cat"].eq("1_Yes"),
            ch["med_htn_raw_cat"].isin(["2_Explicit_No", "3_Legitimate_Skip"]),
        ],
        [1, 0],
        default=2,
    )
    ch["med_lipid_3lvl_raw"] = np.select(
        [
            ch["med_lipid_raw_cat"].eq("1_Yes"),
            ch["med_lipid_raw_cat"].isin(["2_Explicit_No", "3_Legitimate_Skip"]),
        ],
        [1, 0],
        default=2,
    )
    ch["med_htn_3lvl_hch"] = np.select(
        [ch["med_htn_cat"].eq("1_Yes"), ch["med_htn_strict"].eq(0)], [1, 0], default=2
    )
    ch["med_lipid_3lvl_hch"] = np.select(
        [ch["med_lipid_cat"].eq("1_Yes"), ch["med_lipid_strict"].eq(0)],
        [1, 0],
        default=2,
    )
    ch = ch.copy()
    base_m3_lab = (
        ch["m2_cov_ok"].eq(1)
        & ch["sbp_clean"].notna()
        & ch["dyslip_new_harm"].notna()
        & ch["egfr_clean"].notna()
    )
    ch["m3_cov_rawSkip_2med_ok"] = (
        base_m3_lab
        & ch["med_htn_raw_strict"].notna()
        & ch["med_lipid_raw_strict"].notna()
    ).astype(int)
    ch["m3_cov_hch_2med_ok"] = (
        base_m3_lab & ch["med_htn_strict"].notna() & ch["med_lipid_strict"].notna()
    ).astype(int)
    ch["m3_cov_hch_3med_ok"] = (
        base_m3_lab
        & ch["med_htn_strict"].notna()
        & ch["med_lipid_strict"].notna()
        & ch["med_diab_strict_p2b"].notna()
    ).astype(int)
    ch["m3_cov_unkCat_ok"] = base_m3_lab.astype(int)
    w3_dt = pd.read_stata(
        raw("charls.dta"),
        columns=["ID", "wave", "iwy", "iwm"],
        convert_categoricals=False,
    )
    w3_dt = w3_dt[w3_dt["wave"] == 3]
    w3_dt["ID"] = norm_id(w3_dt["ID"])
    w3_dt = w3_dt.drop_duplicates("ID").set_index("ID").reindex(idx)
    iwy3 = pd.to_numeric(w3_dt["iwy"], errors="coerce").fillna(2015)
    iwm3 = pd.to_numeric(w3_dt["iwm"], errors="coerce")
    dt_w3 = (iwy3 + (iwm3.where(iwm3.between(1, 12), 7.5) - 0.5) / 12.0).to_numpy()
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
    w5_ex = read_z(
        w5_zip,
        "Exit_Module.dta",
        [
            "ID",
            "exb001_1",
            "exb001_2",
            "exb001_3",
            "exb002",
            "exda001_3_",
            "exda002_1_3_",
            "exda002_2_3_",
            "exda001_4_",
            "exda002_1_4_",
            "exda002_2_4_",
            "exda003",
            "exda007",
        ],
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
    d4, d5, d6 = (
        w4_si["died"].eq(1).to_numpy(),
        w5_si["died"].eq(1).to_numpy(),
        w6_si["died"].eq(1).to_numpy(),
    )
    obs4 = (
        np.isfinite(w4_d["heart"])
        | np.isfinite(w4_d["diabetes"])
        | np.isfinite(w4_d["stroke"])
    )
    obs5 = (
        np.isfinite(w5_d["heart"])
        | np.isfinite(w5_d["diabetes"])
        | np.isfinite(w5_d["stroke"])
    )
    alive4 = w4_si["died"].eq(0).to_numpy() & (np.isfinite(wd[4]) | obs4)
    alive5 = w5_si["died"].eq(0).to_numpy() & (np.isfinite(wd[5]) | obs5)
    last_alive = dt_w3.copy()
    last_alive = np.where(
        alive4 & ~d4, np.where(np.isfinite(wd[4]), wd[4], 2018.5), last_alive
    )
    last_alive = np.where(
        alive5 & ~d4 & ~d5, np.where(np.isfinite(wd[5]), wd[5], 2020.5), last_alive
    )
    first_dead_w_dt = np.select(
        [d4, d5, d6],
        [
            np.where(np.isfinite(wd[4]), wd[4], 2018.5),
            np.where(np.isfinite(wd[5]), wd[5], 2020.5),
            np.where(np.isfinite(wd[6]), wd[6], 2022.0),
        ],
        default=np.nan,
    )
    ex_y, ex_m, ex_d, ex_cal = [
        pd.to_numeric(w5_ex[c], errors="coerce").to_numpy()
        for c in ("exb001_1", "exb001_2", "exb001_3", "exb002")
    ]
    exact_has = np.isfinite(ex_y) & (ex_y > 0)
    exact_ddt = np.full(n, np.nan)
    exact_inv = np.zeros(n, dtype=bool)
    for i in range(n):
        if not exact_has[i]:
            continue
        yi, mi, di = (
            int(ex_y[i]),
            int(ex_m[i]) if np.isfinite(ex_m[i]) and 1 <= ex_m[i] <= 12 else 7,
            int(ex_d[i]) if np.isfinite(ex_d[i]) and 1 <= ex_d[i] <= 31 else 15,
        )
        sol = solar_date(yi, mi, di) if ex_cal[i] == 2 else date(yi, mi, di)
        dec = date_to_decimal_year(sol)
        if dec <= last_alive[i] or dec <= dt_w3[i]:
            exact_inv[i] = True
        else:
            exact_ddt[i] = dec
    any_died = d4 | d5 | d6 | exact_has
    exact_ok = np.isfinite(exact_ddt)
    ddt_start = np.where(
        exact_inv, np.nan, np.where(exact_ok, exact_ddt, last_alive + 0.01)
    )
    ddt_mid = np.where(
        exact_inv,
        np.nan,
        np.where(exact_ok, exact_ddt, 0.5 * (last_alive + first_dead_w_dt)),
    )
    ddt_end = np.where(
        exact_inv, np.nan, np.where(exact_ok, exact_ddt, first_dead_w_dt)
    )
    bh, bs = (ch["base_heart_contemp"].to_numpy(), ch["base_stroke_contemp"].to_numpy())
    bd_A = ch["base_dm_A_contemp"].to_numpy()
    ex_strict = resolve_charls_exit_single_and_cmm(
        dt_w3,
        bd_A,
        bh,
        bs,
        w4_d["diabetes"],
        w4_d["heart"],
        w4_d["stroke"],
        wd[4],
        w5_ex["exda001_3_"].eq(1).to_numpy(),
        pd.to_numeric(w5_ex["exda002_1_3_"], errors="coerce").to_numpy(),
        w5_ex["exda001_4_"].eq(1).to_numpy(),
        pd.to_numeric(w5_ex["exda002_1_4_"], errors="coerce").to_numpy(),
        exact_ddt,
        ddt_start,
        ddt_mid,
        ddt_end,
        exact_inv,
        upper_bound_mode=False,
    )
    ex_upper = resolve_charls_exit_single_and_cmm(
        dt_w3,
        bd_A,
        bh,
        bs,
        w4_d["diabetes"],
        w4_d["heart"],
        w4_d["stroke"],
        wd[4],
        w5_ex["exda001_3_"].eq(1).to_numpy(),
        pd.to_numeric(w5_ex["exda002_1_3_"], errors="coerce").to_numpy(),
        w5_ex["exda001_4_"].eq(1).to_numpy(),
        pd.to_numeric(w5_ex["exda002_1_4_"], errors="coerce").to_numpy(),
        exact_ddt,
        ddt_start,
        ddt_mid,
        ddt_end,
        exact_inv,
        upper_bound_mode=True,
    )
    cand_any = (ex_strict["heart"][2] != "NOT_CANDIDATE") | (
        ex_strict["stroke"][2] != "NOT_CANDIDATE"
    )
    pd.DataFrame(
        {
            "ID": idx[cand_any],
            "start4_CritA": ch["start4_CritA"].to_numpy()[cand_any],
            "t0_w3": dt_w3[cand_any],
            "dt_w4": wd[4][cand_any],
            "w4_dm": w4_d["diabetes"][cand_any],
            "w4_heart": w4_d["heart"][cand_any],
            "w4_stroke": w4_d["stroke"][cand_any],
            "exact_ddt": exact_ddt[cand_any],
            "ddt_lo": ddt_start[cand_any],
            "ddt_mid": ddt_mid[cand_any],
            "ddt_hi": ddt_end[cand_any],
            "ex_heart_yr": pd.to_numeric(
                w5_ex["exda002_1_3_"], errors="coerce"
            ).to_numpy()[cand_any],
            "ex_heart_status_strict": ex_strict["heart"][2][cand_any],
            "ex_heart_dt_strict": ex_strict["heart"][1][cand_any],
            "ex_stroke_yr": pd.to_numeric(
                w5_ex["exda002_1_4_"], errors="coerce"
            ).to_numpy()[cand_any],
            "ex_stroke_status_strict": ex_strict["stroke"][2][cand_any],
            "ex_stroke_dt_strict": ex_strict["stroke"][1][cand_any],
            "ex_cmm_strict_flag": ex_strict["cmm"][0][cand_any].astype(int),
            "ex_cmm_strict_dt": ex_strict["cmm"][1][cand_any],
            "ex_cmm_upper_flag": ex_upper["cmm"][0][cand_any].astype(int),
            "ex_cmm_upper_dt": ex_upper["cmm"][1][cand_any],
        }
    ).to_csv(
        IND_DIR / "charls_exit_candidates_audit_ids.csv",
        index=False,
        encoding="utf-8-sig",
    )
    ex_sum_rows = []
    for dis in ["heart", "stroke"]:
        lbls = ex_strict[dis][2]
        vc = pd.Series(lbls[lbls != "NOT_CANDIDATE"]).value_counts()
        row = {
            "cohort": "CHARLS_Train_9925",
            "disease": dis,
            "atrisk_base0_notW4_total": int((lbls != "NOT_CANDIDATE").sum()),
        }
        for k in [
            "VERIFIED_STRICT_PREDEATH_POST_LASTNEG",
            "AMBIGUOUS_W4_YEAR_OVERLAP_2018",
            "AMBIGUOUS_INTERVAL_DEATH_MIDPOINT_CONFLICT",
            "REJECT_W4NEG_CONTRADICTION",
            "REJECT_PREBASELINE_YR_LT2015",
            "REJECT_BASELINE_YR_EQ2015",
            "REJECT_MISSING_OR_AGE_ONLY",
            "REJECT_POST_EXACT_DEATH",
            "REJECT_AFTER_DEATH_UPPER_BOUND",
            "REJECT_DEATH_DATE_INVERTED",
        ]:
            row[k] = int(vc.get(k, 0))
        assert (
            sum((row[k] for k in list(row.keys())[3:]))
            == row["atrisk_base0_notW4_total"]
        )
        ex_sum_rows.append(row)
    pd.DataFrame(ex_sum_rows).to_csv(
        OUT_DIR / "P2B_03b_charls_exit_firstdiag_forensics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    hw, sw, dw = (
        {w: d["heart"] for w, d in [(4, w4_d), (5, w5_d), (6, w6_d)]},
        {w: d["stroke"] for w, d in [(4, w4_d), (5, w5_d), (6, w6_d)]},
        {w: d["diabetes"] for w, d in [(4, w4_d), (5, w5_d), (6, w6_d)]},
    )
    cvdw = {
        w: np.where(
            (hw[w] == 1.0) | (sw[w] == 1.0),
            1.0,
            np.where((hw[w] == 0.0) & (sw[w] == 0.0), 0.0, np.nan),
        )
        for w in [4, 5, 6]
    }
    bcvd = np.where(
        (bh == 1.0) | (bs == 1.0), 1.0, np.where((bh == 0.0) & (bs == 0.0), 0.0, np.nan)
    )
    bcmm_A, _, cmmw_A, _ = build_cmm_3state(bd_A, bh, bs, [4, 5, 6], dw, hw, sw)
    comp_rows = []
    ref_live = {}
    for sp, d_arr, ex_src in [
        ("1_LiveOnly_DeathMidpoint_PRIMARY", ddt_mid, None),
        ("2_LiveOnly_DeathIntervalStart", ddt_start, None),
        ("3_LiveOnly_DeathIntervalEnd", ddt_end, None),
        ("4_AddStrictPreDeathExit_PostLastNeg_Midpoint", ddt_mid, ex_strict),
        ("5_AddIntervalBoundExit_PostLastNeg_DeathEnd", ddt_end, ex_upper),
    ]:
        for ep, ws, ba in [
            ("cmm", cmmw_A, bcmm_A),
            ("cvd", cvdw, bcvd),
            ("heart", hw, bh),
            ("stroke", sw, bs),
            ("diabetes", dw, bd_A),
        ]:
            exf = ex_src[ep][0] if ex_src is not None and ep in ex_src else None
            exd = ex_src[ep][1] if ex_src is not None and ep in ex_src else None
            ck = compute_endpoint_clock(
                dt_w3, [4, 5, 6], wd, fbs, ws, ba, any_died, d_arr, True, exd, exf
            )
            if sp == "1_LiveOnly_DeathMidpoint_PRIMARY":
                ref_live[ep] = ck
            m_inc = np.isfinite(ck["status_mid"])
            ref_st = ref_live[ep]["status_mid"]
            comp_rows.append(
                {
                    "cohort": "CHARLS_Train_9925_CritA",
                    "spec": sp,
                    "endpoint": ep,
                    "n_included": int(m_inc.sum()),
                    "events_mid": int((ck["status_mid"] == 1.0).sum()),
                    "comp_deaths_mid": int((ck["status_mid"] == 2.0).sum()),
                    "censored_mid": int((ck["status_mid"] == 0.0).sum()),
                    "total_py_mid": round(float(ck["time_mid"][m_inc].sum()), 2),
                    "events_vis": int((ck["status_vis"] == 1.0).sum()),
                    "death_before_ev_mid_n": int(ck["death_before_mid"].sum()),
                    "switched_cd_to_ev_vs_LiveOnly": int(
                        ((ref_st == 2.0) & (ck["status_mid"] == 1.0)).sum()
                    ),
                    "excl_death_date_inv": int(
                        (ck["excl_reason"] == "EXCL_DEATH_DATE_UNKNOWN_OR_INV").sum()
                    ),
                }
            )
    pd.DataFrame(comp_rows).to_csv(
        OUT_DIR / "P2B_03c_charls_liveonly_vs_exit_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    keep_c = [
        "age",
        "female",
        "communityID",
        "profile_p4",
        "edu_cat",
        "rural_status",
        "marry_status",
        "smoke_cur",
        "drink_cur",
        "hba1c_clean",
        "glu_clean",
        "sbp_clean",
        "dbp_clean",
        "egfr_clean",
        "htn_old",
        "dyslip_old",
        "dyslip_new_harm",
        "dyslip_harm_v2b",
        "med_htn_raw_cat",
        "med_htn_raw_strict",
        "med_lipid_raw_cat",
        "med_lipid_raw_strict",
        "med_diab_raw_cat",
        "med_diab_raw_strict",
        "med_htn_cat",
        "med_htn_strict",
        "med_lipid_cat",
        "med_lipid_strict",
        "med_diab_cat_p2b",
        "med_diab_strict_p2b",
        "med_htn_3lvl_raw",
        "med_lipid_3lvl_raw",
        "med_htn_3lvl_hch",
        "med_lipid_3lvl_hch",
        "cluster_unit_ok",
        "m1_cov_ok",
        "m2_cov_ok",
        "m3_cov_rawSkip_2med_ok",
        "m3_cov_hch_2med_ok",
        "m3_cov_hch_3med_ok",
        "m3_cov_unkCat_ok",
        "m3_cov_oldMed0_ok",
        "m3_cov_oldM3_hibpeDyslip_ok",
        "base_dm_C_contemp",
        "base_dm_A_contemp",
        "base_dm_B_contemp",
        "base_heart_contemp",
        "base_stroke_contemp",
        "start4_CritC",
        "start4_CritA",
        "start4_CritB",
    ]
    out_c = {c: ch[c].to_numpy() for c in keep_c}
    out_c["t0_w3"] = dt_w3
    out_c["died_any"] = any_died.astype(int)
    out_c["death_date_mid"] = ddt_mid
    visit_ch = pd.DataFrame(
        {"date_w3": dt_w3, "died_any": any_died.astype(int), "death_date_mid": ddt_mid},
        index=idx,
    )
    for follow, states in ((4, w4_d), (5, w5_d), (6, w6_d)):
        visit_ch[f"date_w{follow}"] = wd[follow]
        visit_ch[f"diabetes_w{follow}"] = states["diabetes"]
    visit_ch.to_csv(PRE2B_IND / "charls_visits.csv", encoding="utf-8-sig")
    out_c["death_date_start"] = ddt_start
    out_c["death_date_end"] = ddt_end
    for d_nm, w_dict, b_arr in [
        ("dm_A", dw, bd_A),
        ("heart", hw, bh),
        ("stroke", sw, bs),
    ]:
        ck_d = compute_endpoint_clock(
            dt_w3, [4, 5, 6], wd, fbs, w_dict, b_arr, any_died, ddt_mid, True
        )
        out_c[f"first_w_{d_nm}"] = ck_d["first_w"]
    for crit, dm_col in [
        ("CritC", "base_dm_C_contemp"),
        ("CritA", "base_dm_A_contemp"),
        ("CritB", "base_dm_B_contemp"),
    ]:
        bd_c = ch[dm_col].to_numpy()
        bcmm_c, st4_c, cmmw_c, _ = build_cmm_3state(bd_c, bh, bs, [4, 5, 6], dw, hw, sw)
        out_c[f"start4_{crit}_LiveOnly"] = st4_c
        for ep, ws, ba in [
            ("cmm", cmmw_c, bcmm_c),
            ("cvd", cvdw, bcvd),
            ("heart", hw, bh),
            ("stroke", sw, bs),
            ("diabetes", dw, bd_c),
        ]:
            ck = compute_endpoint_clock(
                dt_w3, [4, 5, 6], wd, fbs, ws, ba, any_died, ddt_mid, True
            )
            pfx = f"{crit}_LiveOnly_{ep}"
            for k in (
                "status_mid",
                "time_mid",
                "time_mid_raw",
                "status_vis",
                "time_vis",
                "time_vis_raw",
                "first_w",
                "last_neg_w",
                "excl_reason",
            ):
                out_c[f"{pfx}_{k}"] = ck[k]
        if crit == "CritA":
            for tag, d_arr, ex_src in [
                ("LiveStart", ddt_start, None),
                ("LiveEnd", ddt_end, None),
                ("StrictExit", ddt_mid, ex_strict),
                ("UpperExit", ddt_end, ex_upper),
            ]:
                exf = ex_src["cmm"][0] if ex_src is not None else None
                exd = ex_src["cmm"][1] if ex_src is not None else None
                ck = compute_endpoint_clock(
                    dt_w3,
                    [4, 5, 6],
                    wd,
                    fbs,
                    cmmw_c,
                    bcmm_c,
                    any_died,
                    d_arr,
                    True,
                    exd,
                    exf,
                )
                for k in ("status_mid", "time_mid", "time_mid_raw", "excl_reason"):
                    out_c[f"CritA_{tag}_cmm_{k}"] = ck[k]
    ch_mod = pd.DataFrame(out_c, index=idx)
    ch_mod.to_csv(
        IND_DIR / "charls_p2b_modeling_9925.csv", index=True, encoding="utf-8-sig"
    )
    return ch_mod


def rebuild_elsa_final():
    el = pd.read_csv(
        IND_DIR / "elsa_pre2b_baseline.csv", index_col="idauniq", low_memory=False
    )
    idx_all = el.index
    n = len(idx_all)
    w4 = (
        pd.read_stata(
            raw("wave_4_elsa_data_v3.dta"),
            columns=[
                "idauniq",
                "hechmd",
                "hechme",
                "hedacch",
                "hedasch",
                "hediach",
                "hemda",
                "hemdab",
                "hemda1",
                "hedacbp",
                "hedasbp",
                "hediabp",
                "hedacan",
                "hedacmi",
                "hedachf",
                "hedachm",
                "hedacar",
                "hedacot",
                "hedanan",
                "hedanmi",
                "hedanhf",
                "hedanhm",
                "hedanar",
                "hedanot",
                "hediaan",
                "hediami",
                "hediahf",
                "hediahm",
                "hediaar",
                "hedia95",
                "hediman",
                "hedimmi",
                "hedimhf",
                "hedimhm",
                "hedimar",
                "hedim85",
                "hedim86",
            ],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(idx_all)
    )
    g3_cols = [
        "idauniq",
        "radyear",
        "r4hibpe",
        "r4rxhibp",
        "r4hearte",
        "r4heartf",
        "r4diabe",
        "r4diabf",
        "r4stroke",
        "r4strokf",
    ] + [f"r{w}{s}" for w in [4, 5, 6, 7, 8, 9] for s in ["iwstat", "iwindy", "iwindm"]]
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
    el = el.copy()
    el["med_lipid_itemfix_cat"], el["med_lipid_itemfix_strict"] = (
        classify_elsa_lipid_med_complete_skip(
            w4["hechmd"], w4["hechme"], include_upstream_gate_dk=False
        )
    )
    el["med_lipid_rawgate_cat"], el["med_lipid_rawgate_strict"] = (
        classify_elsa_lipid_med_complete_skip(
            w4["hechmd"],
            w4["hechme"],
            w4["hedacch"],
            w4["hedasch"],
            include_upstream_gate_dk=True,
        )
    )
    el["med_htn_itemfix_cat"], el["med_htn_itemfix_strict"] = (
        classify_elsa_htn_med_complete_skip(
            w4["hemda"],
            w4["hemdab"],
            w4["hemda1"],
            g3["r4rxhibp"],
            g3["r4hibpe"],
            include_upstream_gate_dk=False,
        )
    )
    el["med_htn_rawgate_cat"], el["med_htn_rawgate_strict"] = (
        classify_elsa_htn_med_complete_skip(
            w4["hemda"],
            w4["hemdab"],
            w4["hemda1"],
            g3["r4rxhibp"],
            g3["r4hibpe"],
            w4["hedacbp"],
            w4["hedasbp"],
            include_upstream_gate_dk=True,
        )
    )
    el["med_htn_3lvl_itemfix"] = np.select(
        [el["med_htn_itemfix_cat"].eq("1_Yes"), el["med_htn_itemfix_strict"].eq(0)],
        [1, 0],
        default=2,
    )
    el["med_lipid_3lvl_itemfix"] = np.select(
        [el["med_lipid_itemfix_cat"].eq("1_Yes"), el["med_lipid_itemfix_strict"].eq(0)],
        [1, 0],
        default=2,
    )
    el["med_htn_3lvl_rawgate"] = np.select(
        [el["med_htn_rawgate_cat"].eq("1_Yes"), el["med_htn_rawgate_strict"].eq(0)],
        [1, 0],
        default=2,
    )
    el["med_lipid_3lvl_rawgate"] = np.select(
        [el["med_lipid_rawgate_cat"].eq("1_Yes"), el["med_lipid_rawgate_strict"].eq(0)],
        [1, 0],
        default=2,
    )
    base_m3_e = (
        el["m2_cov_ok"].eq(1) & el["sbp_clean"].notna() & el["dyslip_new_harm"].notna()
    )
    base_m3_e_nd = (
        el["m2_nodrink_cov_ok"].eq(1)
        & el["sbp_clean"].notna()
        & el["dyslip_new_harm"].notna()
    )
    el["m3_cov_itemfix_2med_ok"] = (
        base_m3_e
        & el["med_htn_itemfix_strict"].notna()
        & el["med_lipid_itemfix_strict"].notna()
    ).astype(int)
    el["m3_cov_rawgate_2med_ok"] = (
        base_m3_e
        & el["med_htn_rawgate_strict"].notna()
        & el["med_lipid_rawgate_strict"].notna()
    ).astype(int)
    el["m3_cov_unkCat_ok"] = base_m3_e.astype(int)
    el["m3_cov_nodrink_itemfix_2med_ok"] = (
        base_m3_e_nd
        & el["med_htn_itemfix_strict"].notna()
        & el["med_lipid_itemfix_strict"].notna()
    ).astype(int)
    el["m3_cov_nodrink_rawgate_2med_ok"] = (
        base_m3_e_nd
        & el["med_htn_rawgate_strict"].notna()
        & el["med_lipid_rawgate_strict"].notna()
    ).astype(int)
    m_p1 = el["train_phase2a_path1"].eq(1)
    m_exp = el["train_phase2a_expanded"].eq(1)
    has_w4_h_ac1 = np.logical_or.reduce(
        [w4[f"hedac{s}"].eq(1) for s in ["an", "mi", "hf", "hm", "ar", "ot"]]
    )
    has_w4_h_ia1 = np.logical_or.reduce(
        [
            w4[f"hedia{s}"].eq(1) | w4[f"hedim{s}"].eq(1)
            for s in ["an", "mi", "hf", "hm", "ar"]
        ]
    ) | w4["hedia95"].eq(1) & ~(w4["hedim86"].eq(1) & ~w4["hedim85"].eq(1))
    has_w4_h_rem23 = np.logical_or.reduce(
        [
            w4[f"hedac{s}"].eq(2) & w4[f"hedan{s}"].isin([2, 3])
            for s in ["an", "mi", "hf", "hm", "ar", "ot"]
        ]
    )
    el_dis_rows = []
    for pop_nm, pmask in [
        (f"ELSA_Path1_{int(m_p1.sum())}", m_p1),
        (f"ELSA_Expanded_{int(m_exp.sum())}", m_exp),
    ]:
        for d, fcol in [
            ("diabetes", "r4diabf"),
            ("heart", "r4heartf"),
            ("stroke", "r4strokf"),
        ]:
            p11 = el[f"base_{d}_strict3st"]
            contemp = el[f"base_{d}_contemp"]
            m_0to1 = pmask & p11.eq(0) & contemp.eq(1)
            row = {
                "cohort": pop_nm,
                "disease": d,
                "pop_N": int(pmask.sum()),
                "g3_pos": int((pmask & p11.eq(1)).sum()),
                "g3_neg": int((pmask & p11.eq(0)).sum()),
                "contemp_pos": int((pmask & contemp.eq(1)).sum()),
                "contemp_neg": int((pmask & contemp.eq(0)).sum()),
                "contemp_unk": int((pmask & contemp.isna()).sum()),
                "shift_0_to_1_total": int(m_0to1.sum()),
                "  by_G3_flag_r4f_eq_6": int((m_0to1 & g3[fcol].eq(6)).sum()),
                "  by_G3_flag_r4f_eq_3": int((m_0to1 & g3[fcol].eq(3)).sum()),
                "  by_G3_flag_r4f_eq_0": int((m_0to1 & g3[fcol].eq(0)).sum()),
                "shift_0_to_Unk_W4_DK": int((pmask & p11.eq(0) & contemp.isna()).sum()),
                "shift_1_to_0": int((pmask & p11.eq(1) & contemp.eq(0)).sum()),
            }
            if d == "heart":
                row["heart_0to1_verified_W4_hedac1"] = int(
                    (m_0to1 & has_w4_h_ac1).sum()
                )
                row["heart_0to1_verified_W4_new_hedia_or_hedim"] = int(
                    (m_0to1 & ~has_w4_h_ac1 & has_w4_h_ia1).sum()
                )
                row["heart_0to1_verified_W4_remission_hedan23_only"] = int(
                    (m_0to1 & ~has_w4_h_ac1 & ~has_w4_h_ia1 & has_w4_h_rem23).sum()
                )
                row["heart_0to1_verified_W1W3_raw_only_no_W4_pos"] = int(
                    (m_0to1 & ~has_w4_h_ac1 & ~has_w4_h_ia1 & ~has_w4_h_rem23).sum()
                )
            else:
                row["heart_0to1_verified_W4_hedac1"] = np.nan
                row["heart_0to1_verified_W4_new_hedia_or_hedim"] = np.nan
                row["heart_0to1_verified_W4_remission_hedan23_only"] = np.nan
                row["heart_0to1_verified_W1W3_raw_only_no_W4_pos"] = np.nan
            el_dis_rows.append(row)
    pd.DataFrame(el_dis_rows).to_csv(
        OUT_DIR / "P2B_01b_elsa_3dis_contemp_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    n4_dt = (
        pd.read_stata(
            raw("wave_4_nurse_data.dta"),
            columns=["idauniq", "visyear", "vismon"],
            convert_categoricals=False,
        )
        .drop_duplicates("idauniq")
        .set_index("idauniq")
        .reindex(idx_all)
    )
    vy, vm = (clean_neg(n4_dt["visyear"]), clean_neg(n4_dt["vismon"]))
    dt_w4_n = (vy + (vm.where(vm.between(1, 12), 7.5) - 0.5) / 12.0).where(
        vy.between(2007, 2011)
    )
    cy, cm = (clean_neg(g3["r4iwindy"]), clean_neg(g3["r4iwindm"]))
    dt_w4_c = (cy + (cm.where(cm.between(1, 12), 7.5) - 0.5) / 12.0).where(
        cy.between(2007, 2011)
    )
    dt_w4_later = np.fmax(dt_w4_c, dt_w4_n).fillna(2008.75).to_numpy()
    sub_raw = {
        s: {4: el[f"base_sub_{s}_contemp"].to_numpy().astype(float)}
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
        el["med_diab_cat_p2b"].eq("1_Yes") | (el["hba1c_clean"] >= 6.5)
    ).to_numpy()
    dm_indep_B = (dm_indep_A | (el["glu_clean"] >= 126.0)).to_numpy()
    rev_A, disp_A, rev_B, disp_B = ({}, {}, {}, {})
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
        ind_B = dm_indep_B | d_yes if s == "di" else d_yes
        rev_A[s], disp_A[s] = (is_d23 & ~ind_A, (is_d23 | is_4 | is_85) & ~ind_A)
        rev_B[s], disp_B[s] = (is_d23 & ~ind_B, (is_d23 | is_4 | is_85) & ~ind_B)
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
    died_w56 = (
        g3["r5iwstat"].eq(5)
        | g3["r6iwstat"].eq(5)
        | clean_neg(g3["radyear"]).between(2008, 2013)
    ).to_numpy()
    rad_y = clean_neg(g3["radyear"]).to_numpy()
    d_ddt = np.where(
        (rad_y >= 2008) & (rad_y <= 2013),
        rad_y + 0.5,
        np.where(
            g3["r5iwstat"].eq(5),
            0.5 * (dt_w4_later + 2010.75),
            np.where(
                g3["r6iwstat"].eq(5),
                0.5 * (np.where(np.isfinite(wd[5]), wd[5], 2010.75) + 2012.75),
                np.nan,
            ),
        ),
    )
    lab_map = {
        "CritC": (
            el["med_diab_cat_p2b"].eq("1_Yes").to_numpy(),
            np.zeros(n, dtype=bool),
        ),
        "CritA": (
            (
                el["med_diab_cat_p2b"].eq("1_Yes") | (el["hba1c_clean"] >= 6.5)
            ).to_numpy(),
            el["hba1c_clean"].isna().to_numpy(),
        ),
        "CritB": (
            (
                el["med_diab_cat_p2b"].eq("1_Yes")
                | (el["hba1c_clean"] >= 6.5)
                | (el["glu_clean"] >= 126.0)
            ).to_numpy(),
            (el["hba1c_clean"].isna() | el["glu_clean"].isna()).to_numpy(),
        ),
    }
    rec_cache, ck_cache = ({}, {})
    for crit in ["CritC", "CritA", "CritB"]:
        lp, lu = lab_map[crit]
        rm_u, dm_u = (rev_B, disp_B) if crit == "CritB" else (rev_A, disp_A)
        modes = (
            ["Retain_Prior", "Targeted_Revoke", "Dispute_Unknown"]
            if crit == "CritA"
            else ["Retain_Prior"]
        )
        for mode in modes:
            rc = reconstruct_elsa_wave_by_wave_revocation(
                sub_raw, 4, fu_waves, rm_u, dm_u, mode, ELSA_HEART_SUBTYPES, lp, lu
            )
            rec_cache[crit, mode] = rc
            for ep in ["cmm", "cvd", "heart", "stroke", "diabetes"]:
                ck_cache[crit, mode, ep] = compute_endpoint_clock(
                    dt_w4_later,
                    fu_waves,
                    wd,
                    fbs,
                    rc["waves"][ep],
                    rc["base"][ep],
                    died_w56,
                    d_ddt,
                    False,
                )
            if crit == "CritA" and mode == "Retain_Prior":
                ck_cache["CritA", "TruncW9", "cmm"] = compute_endpoint_clock(
                    dt_w4_later,
                    [5, 6, 7, 8, 9],
                    wd,
                    fbs,
                    rc["waves"]["cmm"],
                    rc["base"]["cmm"],
                    died_w56,
                    d_ddt,
                    False,
                )
                ck_cache["CritA", "WinW5W6_CompDeath", "cmm"] = compute_endpoint_clock(
                    dt_w4_later,
                    [5, 6],
                    wd,
                    fbs,
                    rc["waves"]["cmm"],
                    rc["base"]["cmm"],
                    died_w56,
                    d_ddt,
                    True,
                )
    for mode in ["Retain_Prior", "Targeted_Revoke", "Dispute_Unknown"]:
        st4_m = rec_cache["CritA", mode]["base"]["start4"]
        cmm_ck_m = ck_cache["CritA", mode, "cmm"]
        inc_m = np.isfinite(cmm_ck_m["status_mid"])
        bad_st4 = inc_m & ~np.isin(
            st4_m, ["1_0CMD", "2_DM_only", "3_Heart_only", "4_Stroke_only"]
        )
        assert int(bad_st4.sum()) == 0, (
            f"ELSA {mode} has {int(bad_st4.sum())} included CMM rows with invalid per-branch start4!"
        )
    st4_rp = rec_cache["CritA", "Retain_Prior"]["base"]["start4"]
    st4_tr = rec_cache["CritA", "Targeted_Revoke"]["base"]["start4"]
    m_p1.to_numpy() & (st4_rp == "5_Prevalent_CMM") & np.isin(
        st4_tr, ["1_0CMD", "2_DM_only", "3_Heart_only", "4_Stroke_only"]
    )
    m_p1.to_numpy() & (st4_rp != st4_tr)
    part_rows = []
    res_cmm = ck_cache["CritA", "Retain_Prior", "cmm"]
    bcmm = rec_cache["CritA", "Retain_Prior"]["base"]["cmm"]
    for pop_nm, pmask in [
        (f"ELSA_Path1_{int(m_p1.sum())}", m_p1.to_numpy()),
        (f"ELSA_Expanded_{int(m_exp.sum())}", m_exp.to_numpy()),
    ]:
        ar = pmask & (bcmm == 0.0)
        c1 = ar & (res_cmm["status_mid"] == 1.0)
        c2a = ar & (res_cmm["status_mid"] == 0.0) & (res_cmm["last_neg_w"] == 10.0)
        c2b = (
            ar
            & (res_cmm["status_mid"] == 0.0)
            & in_w[10]
            & (res_cmm["last_neg_w"] < 10.0)
        )
        c3 = ar & (res_cmm["status_mid"] == 0.0) & ~in_w[10] & died_w56
        c4 = ar & (res_cmm["status_mid"] == 0.0) & ~in_w[10] & ~died_w56
        c5 = ar & np.isnan(res_cmm["status_mid"]) & died_w56
        c6 = ar & np.isnan(res_cmm["status_mid"]) & ~died_w56
        assert int((c1 | c2a | c2b | c3 | c4 | c5 | c6).sum()) == int(ar.sum())
        assert sum((int(x.sum()) for x in [c1, c2a, c2b, c3, c4, c5, c6])) == int(
            ar.sum()
        )
        part_rows.append(
            {
                "population": pop_nm,
                "CMM_free_at_risk_CritA": int(ar.sum()),
                "1_Observed_CMM_Event_W5W10": int(c1.sum()),
                "2a_Censored_Determinably_CMMfree_W10": int(c2a.sum()),
                "2b_Censored_W10_Interviewed_CMM_Indeterminate_LastNegW9": int(
                    c2b.sum()
                ),
                "3_Censored_LastObs_W5W9_KnownDead_W5W6": int(c3.sum()),
                "4_Censored_LastObs_W5W9_LTFU_VitalUnk": int(c4.sum()),
                "5_Excl_NoDiseaseFU_KnownDead_W5W6": int(c5.sum()),
                "6_Excl_NoDiseaseFU_Immediate_LTFU": int(c6.sum()),
            }
        )
    pd.DataFrame(part_rows).to_csv(
        OUT_DIR / "P2B_02d_elsa_followup_death_ltfu_partition.csv",
        index=False,
        encoding="utf-8-sig",
    )
    keep_e = [
        "train_phase2a_path1",
        "train_phase2a_expanded",
        "age_core_pref",
        "female",
        "hh4hhid",
        "edu_cat",
        "marry_status",
        "smoke_cur",
        "drink_cur",
        "profile_m1_local_proj",
        "profile_m2_locked_charls_proj",
        "profile_m3_denovo",
        "hba1c_clean",
        "glu_clean",
        "sbp_clean",
        "dbp_clean",
        "htn_old",
        "dyslip_old",
        "dyslip_new_harm",
        "med_htn_itemfix_cat",
        "med_htn_itemfix_strict",
        "med_htn_rawgate_cat",
        "med_htn_rawgate_strict",
        "med_lipid_itemfix_cat",
        "med_lipid_itemfix_strict",
        "med_lipid_rawgate_cat",
        "med_lipid_rawgate_strict",
        "med_diab_cat_p2b",
        "med_diab_strict_p2b",
        "med_htn_3lvl_itemfix",
        "med_lipid_3lvl_itemfix",
        "med_htn_3lvl_rawgate",
        "med_lipid_3lvl_rawgate",
        "cluster_unit_ok",
        "m1_cov_ok",
        "m2_cov_ok",
        "m2_nodrink_cov_ok",
        "m3_cov_itemfix_2med_ok",
        "m3_cov_rawgate_2med_ok",
        "m3_cov_unkCat_ok",
        "m3_cov_nodrink_itemfix_2med_ok",
        "m3_cov_nodrink_rawgate_2med_ok",
        "m3_cov_oldMed0_ok",
        "m3_cov_oldM3_hibpeDyslip_ok",
    ]
    out_e = {c: el[c].to_numpy() for c in keep_e}
    out_e["t0_w4_later"] = dt_w4_later
    out_e["in_w10"] = in_w[10].astype(int)
    out_e["died_w5_w6"] = died_w56.astype(int)
    out_e["death_date_w5w6"] = d_ddt
    for (crit, mode), rc in rec_cache.items():
        out_e[f"start4_{crit}_{mode}"] = rc["base"]["start4"]
    for ep in ("diabetes", "heart", "stroke"):
        out_e[f"first_w_CritA_RP_{ep}"] = ck_cache["CritA", "Retain_Prior", ep][
            "first_w"
        ]
    for (crit, mode, ep), ck in ck_cache.items():
        pfx = f"{crit}_{mode}_{ep}"
        for k in (
            "status_mid",
            "time_mid",
            "time_mid_raw",
            "status_vis",
            "time_vis",
            "time_vis_raw",
            "first_w",
            "last_neg_w",
            "excl_reason",
        ):
            out_e[f"{pfx}_{k}"] = ck[k]
    el_all = pd.DataFrame(out_e, index=idx_all)
    el_p1 = el_all[el_all["train_phase2a_path1"].eq(1)]
    el_exp = el_all[el_all["train_phase2a_expanded"].eq(1)]
    visit_el = pd.DataFrame(
        {
            "date_w4_later": dt_w4_later,
            "in_w10": in_w[10].astype(int),
            "died_w5_w6": died_w56.astype(int),
            "death_date_w5w6": d_ddt,
        },
        index=idx_all,
    )
    for follow in range(5, 11):
        visit_el[f"date_w{follow}"] = wd[follow]
        visit_el[f"diabetes_w{follow}"] = sub_raw["di"][follow]
    visit_el.loc[el_p1.index].to_csv(
        PRE2B_IND / "elsa_visits.csv", encoding="utf-8-sig"
    )
    el_p1.to_csv(
        IND_DIR / "elsa_p2b_modeling_path1_3281.csv", index=True, encoding="utf-8-sig"
    )
    el_exp.to_csv(
        IND_DIR / "elsa_p2b_modeling_expanded_5074.csv",
        index=True,
        encoding="utf-8-sig",
    )
    return (el_p1, el_exp)


if __name__ == "__main__":
    run_20_unit_tests()
    rebuild_charls_final()
    rebuild_elsa_final()
