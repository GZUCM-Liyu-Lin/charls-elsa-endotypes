from art import *


def sgforest(co, y0, dy=15.4, ep="CMM", endx=512):
    groups = subgroup(co, ep)
    n = len(groups)
    for x, txt, col in [
        (4, "Subgroup", T),
        (110, "Events / N", L),
        (181, "HR vs P1", L),
        (272, "P2 vs P1", D[1]),
        (345, "P3 vs P1", D[2]),
        (418, "P4 vs P1", D[3]),
        (464, "P int", T),
        (498, "q", T),
    ]:
        text(x, y0 - 8, txt, 6.7, "left" if x == 4 else "center", col, True)
    g0 = None
    j = -1
    for i, ((g, st), d) in enumerate(groups):
        y = y0 + i * dy
        if g != g0:
            g0 = g
            j += 1
        if j % 2:
            rect(4, y, 508, dy, ALT)
    xx = axisx(133, y0, 96, n * dy, 0.22, 25, [0.25, 0.5, 1, 2, 4, 8, 16])
    for i, ((g, st), d) in enumerate(groups):
        y = y0 + (i + 0.5) * dy
        text(5, y, sglab(st), 6.8, "left", T, False, 82)
        r = d.iloc[0]
        mid(110, y, f"{num(r.events_stratum)}/{num(r.n_stratum)}", 6.65, T)
        if st.startswith("1_"):
            inter = oneint(co, ep, g)
            mid(464, y, fmtp(inter.p_int_raw), 6.65)
            mid(498, y, fmtp(inter.q_bh_p3c_primary), 6.65)
        for k in (1, 2, 3):
            row = one(d, profile=PRO[k])
            h, l, u = row.hr_vs_P1, row.ci_low, row.ci_high
            ci(
                xx,
                y + (k - 2) * dy * 0.273,
                h,
                max(0.22, l),
                min(25, u),
                C[k],
                "o",
                ms=3.02,
                cap=0,
            )
            if np.isfinite(l) and l < 0.22:
                arrow(
                    136,
                    y + (k - 2) * dy * 0.273,
                    132,
                    y + (k - 2) * dy * 0.273,
                    C[k],
                    0.62,
                    3.2,
                )
            if np.isfinite(u) and u > 25:
                arrow(
                    226,
                    y + (k - 2) * dy * 0.273,
                    230,
                    y + (k - 2) * dy * 0.273,
                    C[k],
                    0.62,
                    3.2,
                )
            mid(272 + (k - 1) * 73, y, hrf(h, l, u), 6.7, T, False, 70)
    return y0 + n * dy


def draw_curves(co, top):
    panel(4, top, "A", co + " · Individual measures and subsequent disease")
    line(354, top, 367, top, R, 1.05)
    text(371, top, "CMM", 6.7)
    line(404, top, 417, top, B1, 0.94, "--")
    text(421, top, "CVD", 6.7)
    end(511, top, "HR (95% CI)", 6.45, L)
    dat = addfile("spline_grid")
    summary = addfile("spline_summary")
    for k, lab in enumerate(LAB):
        x = 4 + 102.2 * k
        mid(x + 54, top + 16.4, lab, 7.3, T, True)
        a = axes(x + 17, top + 26, 80, 66)
        a.axhline(1, c="#777777", lw=0.52, ls="--")
        for j, ep in enumerate(["CMM", "CVD"]):
            d = sub(dat, cohort=co, endpoint=ep, axis=AX[k]).sort_values("z")
            assert len(d) == 202 and np.allclose(d.loc[d.z == 0, "hr"], 1)
            a.fill_between(
                d.z, d.lo, d.hi, color=[R, B1][j], alpha=[0.14, 0.08][j], linewidth=0
            )
            a.plot(
                d.z, d.hr, color=[R, B1][j], lw=[1, 0.85][j], ls=["-", (0, (3, 2))][j]
            )
        a.plot(0, 1, marker="o", ms=2.75, mec=L, mew=0.55, mfc="white")
        a.set_xlim(-2.6, 3.05)
        a.set_xticks([-2, 0, 2])
        a.set_ylim(0, 1.8 if co == "CHARLS" else 9 if k == 2 else 5.3)
        a.set_yticks(
            [0, 0.5, 1, 1.5]
            if co == "CHARLS"
            else [0, 1, 4, 8]
            if k == 2
            else [0, 1, 2, 3, 4, 5]
        )
        a.tick_params(labelsize=6.25)
        v = one(summary, cohort=co, endpoint="CMM", axis=AX[k])
        mid(x + 55, top + 109, "Nonlinear q " + fmtp(v.nonlin_q_bh20), 6.2, L)
    mid(
        259,
        top + 121,
        "Within-sex z-score, reference 0. Nonlinearity tests refer to CMM.",
        6.7,
        L,
    )
