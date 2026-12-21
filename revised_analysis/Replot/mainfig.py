from graphics import *
import json
from pathlib import Path

caption_values = json.loads(
    (Path(__file__).resolve().parents[0] / "labels.json").read_text(encoding="utf8")
)


def _draw_stage_badge(ax, x, y, num_str):
    circ = Circle((x, y), radius=1.9, facecolor="#2B3A4A", edgecolor="none", zorder=4)
    ax.add_patch(circ)
    ax.text(
        x,
        y + 0.08,
        num_str,
        ha="center",
        va="center",
        size=ps.TEXT_PT,
        weight="bold",
        color="white",
        zorder=5,
    )


def f1():
    cv = Canvas(183, 120)
    cv.panel_label(1.5, 1.8, "A")
    axA = cv.raw_ax(2.0, 1.5, 92.0, 63.0)
    axA.text(
        48.0,
        2.0,
        "Study design and five-axis profiling",
        ha="center",
        va="center",
        size=ps.TEXT_PT,
        weight="bold",
    )

    spine_x = 2.6
    axA.plot([spine_x, spine_x], [15.8, 57.6], color="#D0D5DC", lw=0.7, zorder=1)
    _draw_stage_badge(axA, spine_x, 15.8, "1")
    _draw_stage_badge(axA, spine_x, 39.2, "2")
    _draw_stage_badge(axA, spine_x, 57.6, "3")

    s1_x, s1_y, s1_w, s1_h = 6.2, 4.8, 85.0, 22.0
    ps.draw_rbox(
        axA,
        s1_x,
        s1_y,
        s1_w,
        s1_h,
        "",
        fc="#FAFBFC",
        ec="#D6DCE4",
        lw=0.5,
        rounding=0.9,
        zorder=1,
    )

    x_prior, x_land, x_fu = 33.5, 58.0, 82.0
    axA.text(
        x_prior,
        7.1,
        "Prior wave",
        ha="center",
        va="center",
        size=ps.TEXT_PT,
        color="#444444",
        zorder=3,
    )
    axA.text(
        x_land,
        7.1,
        "Baseline (5 axes)",
        ha="center",
        va="center",
        size=ps.TEXT_PT,
        weight="bold",
        color="#111111",
        zorder=3,
    )
    axA.text(
        x_fu,
        7.1,
        "Follow-up",
        ha="center",
        va="center",
        size=ps.TEXT_PT,
        color="#444444",
        zorder=3,
    )

    axA.plot([x_land, x_land], [9.2, 26.0], color="#D6DCE4", lw=0.6, ls="--", zorder=2)

    tracks = [
        {
            "y": 12.2,
            "name": "CHARLS",
            "sub": "(China)",
            "color": ps.COHORT_COLORS["CHARLS"],
            "dur1": "4 yr",
            "dur2": caption_values["ch_duration"],
            "w1": "W1 (2011)",
            "w2": caption_values["wave_ch"],
            "w3": "W4\u2013W6",
        },
        {
            "y": 21.0,
            "name": "ELSA",
            "sub": "(England)",
            "color": ps.COHORT_COLORS["ELSA"],
            "dur1": "4 yr",
            "dur2": caption_values["el_duration"],
            "w1": "W2 (04/05)",
            "w2": caption_values["wave_el"],
            "w3": "W5\u2013W10",
        },
    ]

    for tr in tracks:
        yy = tr["y"]
        col = tr["color"]
        axA.text(
            8.0,
            yy - 1.1,
            tr["name"],
            ha="left",
            va="center",
            size=ps.TEXT_PT,
            weight="bold",
            color=col,
            zorder=3,
        )
        axA.text(
            8.0,
            yy + 1.8,
            tr["sub"],
            ha="left",
            va="center",
            size=ps.TEXT_PT,
            color=col,
            zorder=3,
        )

        ps.draw_arrow_mm(
            axA, x_prior, yy, x_fu + 4.8, yy, color=col, lw=1.1, ms=5.5, zorder=3
        )

        c_prior = Circle(
            (x_prior, yy),
            radius=1.25,
            facecolor="white",
            edgecolor=col,
            linewidth=1.0,
            zorder=4,
        )
        c_land = Circle(
            (x_land, yy),
            radius=1.75,
            facecolor=col,
            edgecolor="white",
            linewidth=0.75,
            zorder=5,
        )
        axA.add_patch(c_prior)
        axA.add_patch(c_land)

        for mx, dur in ((0.5 * (x_prior + x_land), tr["dur1"]), (71.5, tr["dur2"])):
            axA.text(
                mx,
                yy,
                dur,
                ha="center",
                va="center",
                size=ps.TEXT_PT,
                color=col,
                bbox=dict(facecolor="#FAFBFC", edgecolor="none", pad=0.6),
                zorder=6,
            )

        axA.text(
            x_prior,
            yy + 3.5,
            tr["w1"],
            ha="center",
            va="center",
            size=ps.TEXT_PT,
            color="#333333",
            zorder=3,
        )
        axA.text(
            x_land,
            yy + 3.5,
            tr["w2"],
            ha="center",
            va="center",
            size=ps.TEXT_PT,
            weight="bold",
            color="#111111",
            zorder=3,
        )
        axA.text(
            x_fu,
            yy + 3.5,
            tr["w3"],
            ha="center",
            va="center",
            size=ps.TEXT_PT,
            color="#333333",
            zorder=3,
        )

    ps.draw_arrow_mm(axA, 48.7, 27.0, 48.7, 29.5, color="#333333", lw=0.6, ms=4.8)

    ax_w = 16.2
    ax_gap = 1.0
    axis_accent = ["#3B6EA5", "#2A9D8F", "#E09128", "#C84B31", "#5C6B73"]
    card_centers = []
    for idx, key in enumerate(ps.AXIS_ORDER):
        bx = s1_x + idx * (ax_w + ax_gap)
        card_centers.append(bx + ax_w / 2.0)
        ps.draw_rbox(
            axA,
            bx,
            29.7,
            ax_w,
            7.1,
            "",
            fc="#FFFFFF",
            ec="#CFD5DE",
            lw=0.5,
            rounding=0.5,
            zorder=2,
        )

        axA.add_patch(
            Rectangle(
                (bx + 0.15, 29.7),
                ax_w - 0.3,
                1.1,
                facecolor=axis_accent[idx],
                edgecolor="none",
                zorder=3,
            )
        )
        axA.text(
            bx + ax_w / 2.0,
            32.4,
            LAB[idx],
            ha="center",
            va="center",
            size=ps.TEXT_PT,
            weight="bold",
            color="#111111",
            zorder=4,
        )
        axA.text(
            bx + ax_w / 2.0,
            35.1,
            ["Glycation", "Lipids + CRP", "Age + BP", "Adiposity", "Relative grip"][
                idx
            ],
            ha="center",
            va="center",
            size=ps.TEXT_PT,
            color="#444444",
            zorder=4,
        )

    y_br = 37.8
    for cx_card in card_centers:
        axA.plot([cx_card, cx_card], [36.9, y_br], color="#8C95A2", lw=0.5, zorder=2)
    axA.plot(
        [card_centers[0], card_centers[-1]],
        [y_br, y_br],
        color="#8C95A2",
        lw=0.55,
        zorder=2,
    )
    ps.draw_arrow_mm(
        axA, 48.7, y_br, 48.7, 42.1, color="#333333", lw=0.6, ms=4.8, zorder=2
    )
    axA.text(
        48.7,
        39.5,
        "Within-sex standardization and K-means (K = 4)",
        ha="center",
        va="center",
        size=ps.TEXT_PT,
        weight="bold",
        color="#222222",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.7),
        zorder=4,
    )

    ew = 20.4
    egap = (s1_w - 4 * ew) / 3.0
    endo_bg = {1: "#EDF3F8", 2: "#EAF5F3", 3: "#FDF6EB", 4: "#FBEFEE"}
    endo_sub = {
        1: "Lower burden",
        2: "Lipid–adiposity",
        3: "Age–pressure",
        4: "Combined",
    }
    for ei in (1, 2, 3, 4):
        ex = s1_x + (ei - 1) * (ew + egap)
        col = ps.ENDOTYPE_COLORS[ei]
        ps.draw_rbox(
            axA,
            ex,
            42.3,
            ew,
            6.7,
            "",
            fc=endo_bg[ei],
            ec=col,
            lw=0.55,
            rounding=0.6,
            zorder=2,
        )
        axA.add_patch(
            Rectangle((ex, 42.3), 2.3, 6.7, facecolor=col, edgecolor="none", zorder=3)
        )
        tx = ex + 2.3 + (ew - 2.3) / 2.0
        axA.text(
            tx,
            44.3,
            f"P{ei}",
            ha="center",
            va="center",
            size=ps.TEXT_PT,
            weight="bold",
            color=col,
            zorder=4,
        )
        axA.text(
            tx,
            47.2,
            endo_sub[ei],
            ha="center",
            va="center",
            size=6.45,
            color="#222222",
            zorder=4,
        )

    ow = 27.4
    ogap = (s1_w - 3 * ow) / 2.0
    out_centers = [s1_x + idx * (ow + ogap) + ow / 2.0 for idx in range(3)]
    y_fork = 50.8
    axA.plot([48.7, 48.7], [49.1, y_fork], color="#555555", lw=0.55, zorder=2)
    axA.plot(
        [out_centers[0], out_centers[-1]],
        [y_fork, y_fork],
        color="#555555",
        lw=0.55,
        zorder=2,
    )
    for ocx in out_centers:
        ps.draw_arrow_mm(
            axA, ocx, y_fork, ocx, 52.8, color="#444444", lw=0.55, ms=4.5, zorder=2
        )

    outcomes_meta = [
        ("Baseline profiles", "CMM and CVD"),
        ("Disease progression", "Four-year changes"),
        ("Five-fold CV", "C-index, calibration"),
    ]
    for idx, (line1, line2) in enumerate(outcomes_meta):
        ox = s1_x + idx * (ow + ogap)
        ps.draw_rbox(
            axA,
            ox,
            53.0,
            ow,
            9.2,
            "",
            fc="#F6F7F9",
            ec="#7C8694",
            lw=0.5,
            rounding=0.7,
            zorder=2,
        )
        axA.text(
            ox + ow / 2.0,
            55.8,
            line1,
            ha="center",
            va="center",
            size=ps.TEXT_PT,
            weight="bold",
            color="#111111",
            zorder=3,
        )
        axA.text(
            ox + ow / 2.0,
            59.3,
            line2,
            ha="center",
            va="center",
            size=ps.TEXT_PT,
            color="#333333",
            zorder=3,
        )

    cv.panel_label(95.5, 1.8, "B")
    a = cv.raw_ax(96, 1.5, 86, 63)
    blocks = [
        (
            [
                caption_values["ch_age"],
                caption_values["ch_free"],
                caption_values["ch_draw"],
                caption_values["ch_assay"],
                caption_values["ch_total"],
            ],
            [
                caption_values["ch_ex1"],
                caption_values["ch_ex2"],
                caption_values["ch_ex3"],
                caption_values["ch_ex4"],
            ],
            caption_values["ch_losses"],
        ),
        (
            [
                caption_values["el_age"],
                caption_values["el_fast"],
                caption_values["el_assay"],
                caption_values["el_exam"],
                caption_values["el_total"],
            ],
            [
                caption_values["el_ex1"],
                caption_values["el_ex2"],
                caption_values["el_ex3"],
                caption_values["el_ex4"],
            ],
            caption_values["el_losses"],
        ),
    ]
    for i, (names, diffs, drops) in enumerate(blocks):
        x = 0.65 + 43.2 * i
        col = C[i]
        fill = ["#E4EFF7", "#E0F3F0"][i]
        msg(
            a,
            x + 20.35,
            1.95,
            ["CHARLS (W3)", "ELSA (W4 nurse visit)"][i],
            7,
            col,
            True,
        )
        for j, s in enumerate(names):
            y = 4.8 + 9 * j
            draw_rbox(
                a,
                x,
                y,
                40.7,
                5.25,
                "",
                fc=fill if j == 4 else "white",
                ec=col if j == 4 else "#777777",
                lw=0.65 if j == 4 else 0.46,
                rounding=0.62,
            )
            msg(a, x + 20.35, y + 2.65, s, 6.85, INK, j == 4)
            draw_arrow_mm(a, x + 8.0, y + 5.3, x + 8.0, y + 8.92, col, 0.6, 4.3)
            if j < 4:
                msg(a, x + 9.65, y + 7.08, "−" + diffs[j], 6.44, GRAY, False, "left")
        draw_rbox(
            a, x, 49.8, 40.7, 12.7, "", fc="#F7F8FA", ec=col, lw=0.53, rounding=0.65
        )
        msg(a, x + 20.35, 51.82, f"CMM or unknown  −{drops[0]}", 6.35)
        msg(a, x + 20.35, 54.58, f"No time −{drops[1]}    Covariates −{drops[2]}", 6.35)
        msg(
            a,
            x + 20.35,
            57.68,
            f"CMM model  {int(model(CO[i], 'cmm').n):,}",
            6.75,
            col,
            True,
        )
        msg(
            a,
            x + 20.35,
            60.69,
            f"Separate CVD model  {int(model(CO[i], 'cvd').n):,}",
            6.35,
        )
    for x, l in [(1.5, "C"), (51.5, "D"), (106.5, "E")]:
        cv.panel_label(x, 67.5, l)
    for k, co in enumerate(CO):
        v = corr(co)
        a = cv.ax([14.5, 53.5][k], 73.5, 34.5, 34.5)
        cm = ps.DIVERGING_CMAP.copy()
        cm.set_bad("#F1F2F4")
        im = a.pcolormesh(
            np.arange(6) - 0.5,
            np.arange(6) - 0.5,
            np.ma.masked_array(v, mask=np.eye(5)),
            cmap=cm,
            vmin=-0.6,
            vmax=0.6,
            edgecolors="white",
            linewidth=0.5,
        )
        a.set_xlim(-0.5, 4.5)
        a.set_ylim(4.5, -0.5)
        for i, j in itertools.product(range(5), repeat=2):
            t = v[i, j]
            msg(
                a,
                j,
                i,
                "—" if i == j else ps.fmt_minus(f"{t:.2f}"),
                6.9,
                "#555555" if i == j else "white" if abs(t) > 0.38 else INK,
            )
        a.set_xticks(range(5), LAB, rotation=42, ha="right")
        a.set_yticks([] if k else range(5), [] if k else LAB)
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.5)
        a.tick_params(pad=1.7, labelsize=6.8, length=1.8, width=0.5)
        a.set_title(
            [caption_values["ch_label"], caption_values["el_label"]][k],
            weight="bold",
            pad=3.0,
        )
    cb = cv.fig.colorbar(
        im, cax=cv.ax(90.5, 73.5, 2.3, 34.5), ticks=[-0.6, -0.3, 0, 0.3, 0.6]
    )
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.7, pad=1.55, labelsize=6.7)
    cb.set_label("Spearman r", labelpad=2.4)
    a = cv.ax(119.5, 73.5, 60.5, 34.5)
    x, y = [corr(co)[np.triu_indices(5, 1)] for co in CO]
    a.axhline(0, color="#CCC", lw=0.45)
    a.axvline(0, color="#CCC", lw=0.45)
    a.plot([-0.6, 0.6], [-0.6, 0.6], ls="--", lw=0.55, color="#777")
    a.scatter(x, y, s=22, color=BLUE, edgecolors="white", linewidths=0.55, zorder=4)
    for i, t, tx, ty, ha in [
        (5, "log-RCII–WHtR", 0.14, 0.49, "right"),
        (7, "ePWV–WHtR", -0.12, 0.33, "right"),
        (9, "WHtR–HGS/BMI", -0.56, -0.04, "left"),
        (6, "log-RCII–HGS/BMI", -0.15, -0.49, "center"),
    ]:
        a.annotate(
            t,
            (x[i], y[i]),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=6.72,
            color="#222",
            arrowprops=dict(arrowstyle="-", lw=0.45, color="#777", shrinkB=2.3),
        )
    a.text(
        0.966,
        0.095,
        "10 axis pairs\nLine of equality",
        ha="right",
        va="bottom",
        transform=a.transAxes,
        fontsize=6.6,
        color=GRAY,
    )
    a.set(
        xlim=(-0.6, 0.6),
        ylim=(-0.6, 0.6),
        xticks=[-0.6, -0.3, 0, 0.3, 0.6],
        yticks=[-0.6, -0.3, 0, 0.3, 0.6],
    )
    styled(
        a,
        "Spearman r (CHARLS W3)",
        "Spearman r (ELSA W4)",
        "Cross-cohort axis correlations",
    )
    export(cv, "Figure1")


def f2():
    cv = Canvas(183, 144)
    bg = cv.raw_ax(0, 0, 183, 144)
    for x, y, l in [
        (1.5, 1.8, "A"),
        (61.5, 1.8, "B"),
        (122.5, 1.8, "C"),
        (1.5, 59, "D"),
        (100.5, 59, "E"),
    ]:
        cv.panel_label(x, y, l)
    k = table("stability")
    for j, (col, v, label, marker) in enumerate(
        [
            (BLUE, k.boot_ari_median, "Bootstrap ARI", "o"),
            (GREEN, k.silhouette, "Silhouette", "s"),
        ]
    ):
        a = cv.ax(13.5, 8 + 25 * j, 44, 19)
        a.axvline(4, color=RED, ls="--", lw=0.52)
        if not j:
            a.fill_between(
                k.k, k.boot_ari_q25, k.boot_ari_q75, color=BLUE, lw=0, alpha=0.17
            )
        a.plot(k.k, v, lw=0.94, c=col, marker=marker, ms=3.1, mec="white", mew=0.45)
        mark(a, 4, float(v.iloc[2]), RED, marker, 4.15)
        a.set(
            xlim=(1.7, 6.3),
            xticks=range(2, 7),
            ylim=(0.145, 0.235) if j else (0.5, 1.025),
            yticks=[0.16, 0.19, 0.22] if j else [0.55, 0.75, 0.95],
        )
        if j == 0:
            a.tick_params(labelbottom=False)
            a.text(
                4.16,
                0.73,
                caption_values["k4"],
                color=RED,
                weight="bold",
                fontsize=6.9,
                va="center",
                linespacing=1.08,
            )
        styled(
            a,
            "Number of clusters (K)" if j else None,
            label,
            None if j else "Cluster stability and separation",
        )
    a = cv.ax(72, 8, 47, 44)
    pc(a)
    styled(
        a,
        caption_values["pc_1_var"],
        caption_values["pc_2_var"],
        caption_values["pca_n"],
    )
    d = table("centers")
    sets = [d.iloc[4 * i : 4 * i + 4] for i in range(3)]
    a = cv.ax(137.5, 8, 43, 19)
    for i, df in enumerate(sets):
        left = 0
        for j, v in enumerate(df.pct):
            a.barh(
                2 - i, v, left=left, height=0.58, color=C[j], edgecolor="white", lw=0.67
            )
            msg(a, left + v / 2, 2 - i, f"{v:.1f}%", 6.39, "white", True)
            left += v
    a.set(xlim=(0, 100), ylim=(-0.52, 2.52), xticks=[0, 25, 50, 75, 100])
    a.set_yticks([2, 1, 0], ["CHARLS", "ELSA proj.", "ELSA refit"])
    styled(a, title="Profile prevalence (%)")
    a.tick_params(labelsize=6.6)
    a = cv.ax(137.5, 33, 43, 19)
    for i, df in enumerate(sets):
        col = [BLUE, GREEN, "#666666"][i]
        a.plot(
            np.arange(1, 5),
            df.female_pct,
            marker=["o", "D", "^"][i],
            lw=0.83,
            ls=["-", "--", ":"][i],
            c=col,
            mfc="white" if i else BLUE,
            mec=col if i else "white",
            mew=0.54,
            ms=3.2,
            label=["CHARLS", "Proj.", "Refit"][i],
        )
    a.axhline(50, color="#8F8F8F", ls="--", lw=0.5)
    a.set(ylim=(43, 65), yticks=[45, 50, 55, 60], xlim=(0.55, 4.45))
    a.set_xticks([1, 2, 3, 4], P)
    styled(a, "Physiological profiles", "Female (%)")
    a.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.49, 1.105),
        fontsize=6.43,
        handlelength=1.1,
        handletextpad=0.27,
        columnspacing=0.65,
        borderaxespad=0,
    )
    ax = cv.ax(17.5, 66.5, 79, 62.5)
    z = ["z_" + v for v in AX]
    mat = sets[0][z].to_numpy()
    for j in (1, 3):
        ax.axhspan(4 - j - 0.47, 4 - j + 0.47, color=ZEBRA, lw=0)
    ax.axvline(0, ls="--", color="#777777", lw=0.58)
    for i in range(4):
        for j, v in enumerate(mat[i]):
            yy = 4 - j + 0.3 - 0.2 * i
            ax.plot([0, v], [yy, yy], color=C[i], lw=1.0 if i == 3 else 0.83)
            mark(ax, v, yy, C[i], ms=3.65)
            msg(
                ax,
                v + 0.047 if v >= 0 else v - 0.047,
                yy,
                signed(v),
                6.9,
                C[i],
                False,
                "left" if v >= 0 else "right",
            )
    ax.set(xlim=(-1.36, 1.54), ylim=(-0.5, 4.5), xticks=[-1, -0.5, 0, 0.5, 1])
    ax.set_yticks(
        range(4, -1, -1),
        [
            "HGI\n(Glycation)",
            "log-RCII\n(Lipids, CRP)",
            "ePWV\n(Age, BP)",
            "WHtR\n(Adiposity)",
            "HGS/BMI\n(Strength)",
        ],
    )
    styled(ax, "Within-sex standardized centroid (z-score)")
    ax.tick_params(axis="y", labelsize=6.75)
    for i, (x, label) in enumerate(
        zip(
            [11.7, 33.1, 55.8, 77.5],
            ["P1 Lower burden", "P2 Lipid–adiposity", "P3 Age–pressure", "P4 Combined"],
        )
    ):
        ln(bg, x, 62.2, x + 2.7, 62.2, C[i], 1)
        mark(bg, x + 1.35, 62.2, C[i], ms=3.2)
        msg(bg, x + 3.15, 62.2, label, 6.13, INK, False, "left")
    msg(bg, 137.9, 60.65, caption_values["agree_main"], 7, INK, True)
    msg(bg, 161.6, 64.2, "Cosine", 6.95, INK, True)
    a = cv.ax(112, 66.5, 42.2, 62.5)
    m = np.full((15, 5), np.nan)
    for i in range(4):
        for j in range(3):
            m[4 * i + j, :] = sets[j][z].iloc[i].to_numpy()
    cm = ps.DIVERGING_CMAP.copy()
    cm.set_bad("white")
    im = a.pcolormesh(
        np.arange(6) - 0.5,
        np.arange(16) - 0.5,
        m,
        cmap=cm,
        vmin=-1.3,
        vmax=1.3,
        edgecolors="white",
        linewidth=0.56,
    )
    a.set_xlim(-0.5, 4.5)
    a.set_ylim(14.5, -0.5)
    for sp in a.spines.values():
        sp.set_visible(False)
    for i in range(4):
        y0 = 66.5 + 62.5 * 4 * i / 15
        a.add_patch(
            Rectangle(
                (-0.5, 4 * i - 0.5),
                5,
                3,
                fc="none",
                ec="#333",
                lw=0.48,
                zorder=4,
                clip_on=False,
            )
        )
        shade(bg, 104.6, y0 + 0.2, 1.2, 12.1, C[i])
        msg(bg, 103.8, y0 + 6.25, P[i], 7, C[i], True, "right")
        v = table("similarity").iloc[i]
        msg(bg, 155.75, y0 + 4.6, f"{v.m3_vs_charls_cosine:.3f}", 7, INK, True, "left")
        msg(
            bg,
            155.75,
            y0 + 7.85,
            f"(r = {v.m3_vs_charls_pearson_r:.2f})",
            6.7,
            GRAY,
            False,
            "left",
        )
    a.set_yticks([x for x in range(15) if x % 4 < 3], ["CH", "EP", "ER"] * 4)
    a.set_xticks(range(5), LAB, ha="right", rotation=42)
    a.tick_params(labelsize=6.7, pad=1.6, length=1.75, width=0.5)
    cb = cv.fig.colorbar(
        im, cax=cv.ax(170, 66.5, 2.2, 62.5), ticks=[-1.3, -0.65, 0, 0.65, 1.3]
    )
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6.45, length=1.5, pad=1.5)
    cb.set_label("Mean z-score", fontsize=6.8, labelpad=1.7)
    msg(
        bg,
        149.1,
        141.48,
        "CH  CHARLS    EP  ELSA projected    ER  ELSA refitted",
        6.55,
        GRAY,
    )
    export(cv, "Figure2")


def profile_key(a, xx, y, i, sz=6.85, short=False):
    ln(a, xx, y, xx + 4.3, y, C[i], 1)
    mark(a, xx + 2.15, y, C[i], ms=3.25)
    msg(a, xx + 5.05, y, P[i] + ("" if short else "  " + PT[i]), sz, INK, False, "left")


def model_key(a, x, y, wide=27.5):
    mark(a, x, y, "#323232", "s", 3.85)
    msg(a, x + 2.3, y, "M3 HR (95% CI)", 6.85, INK, False, "left")
    mark(a, x + wide, y, "#323232", "o", 3.3, True)
    msg(a, x + wide + 2.3, y, "M1 HR (95% CI)", 6.85, INK, False, "left")


def f3():
    cv = Canvas(183, 160)
    a = cv.raw_ax(0, 0, 183, 160)
    for i, x in enumerate([4, 32.5, 62.5, 92.5]):
        profile_key(a, x, 3.35, i)
    shade(a, 137, 2.26, 5.4, 2.15, "#E1E6EC")
    msg(a, 144, 3.35, "Pointwise 95% CI", 6.85, GRAY, False, "left")
    for i, (x, l, t) in enumerate(
        zip(
            [14.9, 73.5, 132.1],
            "ABC",
            ["CHARLS CMM", "CHARLS death before CMM", "ELSA CMM"],
        )
    ):
        cv.panel_label([1.5, 65, 123.6][i], 6.8, l)
        aa = cv.ax(x, 13, 46.2, 32.6)
        if i < 2:
            kind = ["CMM_Incident", "Competing_Death"][i]
            cif(aa, kind)
            styled(
                aa,
                "Follow-up (years)",
                "Cumulative incidence (%)" if i == 0 else None,
                t,
            )
            aa.text(
                0.04,
                0.94,
                "6 years",
                size=6.85,
                va="top",
                ha="left",
                transform=aa.transAxes,
            )
            aa.text(
                0.04,
                0.835,
                [caption_values["six_year_p4"], caption_values["death_p3"]][i],
                size=6.9,
                color=[RED, AMBER][i],
                weight="bold",
                va="top",
                ha="left",
                transform=aa.transAxes,
            )
            msg(
                a,
                x - 1.2,
                53.7,
                "At risk" if not i else "At risk",
                6.65,
                INK,
                True,
                "right",
            )
            for j, p in enumerate(P):
                d = sub("incidence", event_type=kind, profile=p).sort_values("time_yr")
                y = 56.52 + j * 2.73
                msg(a, x - 2.8, y, p, 6.7, C[j], True, "right")
                for it in d.itertuples():
                    msg(
                        a,
                        x + 46.2 * (it.time_yr - 1.9) / 4.21,
                        y,
                        f"{int(it.n_at_risk_t):,}",
                        6.53,
                    )
        else:
            rates(aa)
            styled(aa, "Baseline profile", "Cases per 1,000 person-years", t)
            aa.text(
                0.035,
                0.93,
                "Through wave 10",
                size=6.85,
                va="top",
                ha="left",
                transform=aa.transAxes,
            )
            for v, xx in zip(
                ["Profile", "Events", "N", "Person-years"], [129.6, 143.1, 156.6, 171.4]
            ):
                msg(a, xx, 53.7, v, 6.6, INK, True)
            for j, r in enumerate(sub("primary", cohort="ELSA").itertuples()):
                y = 56.52 + j * 2.73
                for k, (v, xx) in enumerate(
                    zip(
                        [r.profile, f"{r.events:,}", f"{r.n:,}", f"{r.py:,.1f}"],
                        [129.6, 143.1, 156.6, 171.4],
                    )
                ):
                    msg(a, xx, y, v, 6.55, C[j] if k == 0 else INK, k == 0)
    cv.panel_label(1.5, 68.4, "D")
    msg(
        a,
        11.5,
        70.6,
        "Adjusted hazard ratios by profile (reference P1)",
        7,
        INK,
        True,
        "left",
    )
    model_key(a, 122.4, 70.6, 30.3)
    for j, (co, x0) in enumerate(zip(CO, [25.9, 104.2])):
        msg(
            a,
            x0 + 36.2,
            74.64,
            [co + " (China)", co + " (England)"][j],
            7.15,
            C[j],
            True,
        )
        msg(a, x0 + 16.6, 79, "Hazard ratio", 6.84, INK, True)
        msg(a, x0 + 48.3, 79, "M3 HR (95% CI)", 6.84, INK, True)
        msg(a, x0 + 69.7, 79, "M1 HR", 6.84, INK, True)
    msg(a, 2.4, 79, "Outcome", 6.85, INK, True, "left")
    msg(a, 21.0, 79, "Group", 6.85, INK, True)
    y0 = 81
    h = 11.73
    for j in [1, 3, 5]:
        shade(a, 2, y0 + j * h, 179, h)
    ln(a, 2, y0, 181, y0)
    ln(a, 2, y0 + 6 * h, 181, y0 + 6 * h)
    xfs = [
        axis(a, 26.5, y0, 32.7, 6 * h, 0.65, 7, [0.75, 1, 2, 4], sz=6.7),
        axis(a, 104.5, y0, 33.4, h * 6, 0.23, 18, [0.25, 0.5, 1, 2, 4, 8, 16], sz=6.65),
    ]
    for i, (ep, lab) in enumerate(
        zip(
            ["cmm", "cvd", "heart", "stroke", "diabetes", "mortality"],
            ["CMM", "CVD", "Heart\ndisease", "Stroke", "Diabetes", "All-cause\ndeath"],
        )
    ):
        msg(a, 2.5, y0 + (i + 0.5) * h, lab, 6.9, INK, True, "left")
        for k, pr in enumerate(P[1:], 1):
            y = y0 + i * h + (k - 0.5) * h / 3
            msg(a, 21, y, pr, 6.9, C[k], True)
            for j, co in enumerate(CO):
                r1 = hr(model(co, ep, 1), pr)
                r3 = hr(model(co, ep), pr)
                fx = xfs[j]
                whisk(a, fx, y - 0.78, *r3, C[k], "s", 3.3)
                whisk(a, fx, y + 0.78, *r1, C[k], "o", 2.95, True)
                msg(a, [74.2, 152.5][j], y, fmt(*r3), 6.8, INK, i == 0)
                msg(a, [95.6, 173.9][j], y, f"{r1[0]:.2f}", 6.8, GRAY)
    for x in [42.8, 121.2]:
        msg(a, x, 157.4, "Hazard ratio (log scale)", 6.85)
    export(cv, "Figure3")


def ribbons(a, x, y, w, h, q):
    bar, gap = 3.1, 1.62
    prop = (h - 3 * gap) / q.sum()
    left = q.sum(axis=1)
    right = q.sum(axis=0)
    l = y + np.cumsum(np.r_[0, left[:-1]]) * prop + np.arange(4) * gap
    r = y + np.cumsum(np.r_[0, right[:-1]]) * prop + np.arange(4) * gap
    for i in range(4):
        shade(a, x - bar, l[i], bar, prop * left[i], C[i], 4)
        shade(a, x + w, r[i], bar, prop * right[i], C[i], 4)
        msg(
            a,
            x - bar - 0.85,
            l[i] + left[i] * prop / 2,
            f"P{i + 1} {left[i] / q.sum():.0%}",
            6.55,
            INK,
            False,
            "right",
        )
        msg(
            a,
            x + w + bar + 0.85,
            r[i] + right[i] * prop / 2,
            f"P{i + 1} {right[i] / q.sum():.0%}",
            6.55,
            INK,
            False,
            "left",
        )
    for i, j in itertools.product(range(4), repeat=2):
        h0 = q[i, j] * prop
        if not h0:
            continue
        v = l[i]
        u = r[j]
        w1 = x + w * 0.44
        w2 = x + w * 0.56
        points = [
            (x, v),
            (w1, v),
            (w2, u),
            (x + w, u),
            (x + w, u + h0),
            (w2, u + h0),
            (w1, v + h0),
            (x, v + h0),
            (x, v),
        ]
        a.add_patch(
            PathPatch(
                MPath(points, [1, 4, 4, 4, 2, 4, 4, 4, 79]),
                fc=C[i],
                alpha=0.38,
                ec="none",
                zorder=2,
            )
        )
        l[i] += h0
        r[j] += h0


def f4():
    cv = Canvas(183, 152)
    a = cv.raw_ax(0, 0, 183, 152)
    for x, y, k in [
        (1.5, 1.8, "A"),
        (96.5, 1.8, "B"),
        (1.5, 75.2, "C"),
        (1.5, 138, "D"),
    ]:
        cv.panel_label(x, y, k)
    msg(a, 49, 3.6, "Disease progression from no CMD (Model 3)", 7, INK, True)
    msg(a, 140, 3.6, "Four-year profile transitions", 7, INK, True)
    for x, w, t, ec, fc in [
        (5, 22, "No CMD", BLUE, "#ECF3FA"),
        (37, 22, "First CMD", AMBER, "#FFF7ED"),
        (70, 22, "CMM", RED, "#FCEFED"),
    ]:
        draw_rbox(
            a, x, 10.5, w, 6.9, t, ec=ec, fc=fc, weight="bold", lw=0.65, rounding=0.68
        )
    draw_arrow_mm(a, 27, 14, 36.9, 14, lw=0.65)
    draw_arrow_mm(a, 59, 14, 69.9, 14, lw=0.65)
    ln(a, 16, 10.4, 16, 7.5)
    ln(a, 16, 7.5, 81, 7.5)
    draw_arrow_mm(a, 81, 7.5, 81, 10.4)
    shade(a, 33.3, 6.07, 30, 2.98, "white", 5)
    msg(a, 48.2, 7.56, "2   Multiple at one visit", 6.36, INK, True)
    msg(a, 32, 12.4, "1", 6.6, INK, True)
    msg(a, 64, 12.4, "3", 6.6, INK, True)
    draw_rbox(
        a, 32, 21.7, 32, 6.15, "All-cause death", fc="#F1F2F4", ec=GRAY, weight="bold"
    )
    draw_arrow_mm(a, 16, 17.5, 31.9, 24.5, lw=0.65)
    draw_arrow_mm(a, 48, 17.5, 48, 21.65, lw=0.65)
    msg(a, 21, 22.1, "4", 6.8, GRAY, True)
    msg(a, 50.3, 19.4, "5", 6.8, GRAY, True)
    msg(a, 80.7, 24.5, "ELSA mortality\nW5–W6 only", 6.45, GRAY)
    for x, j in [(6, 1), (35.7, 2), (63.7, 3)]:
        profile_key(a, x, 31.35, j, 6.36)
    top = 37.1
    dy = 6.13
    for i, lab in enumerate(
        [
            "1   No CMD → first CMD",
            "2   No CMD → CMM",
            "3   First CMD → CMM",
            "4   No CMD → death",
            "5   First CMD → death",
        ]
    ):
        if i % 2:
            shade(a, 2, top + i * dy, 92.5, dy)
        msg(a, 2.3, top + dy * (i + 0.5), lab, 6.48, INK, False, "left")
    for j, co in enumerate(CO):
        x = 31.5 + j * 32.7
        msg(a, x + 14.7, 34.95, co, 7, C[j], True)
        fx = axis(a, x, top, 29.3, dy * 5, 0.115, 11, [0.2, 0.5, 1, 2, 5], sz=6.48)
        for i, key in enumerate(["1", "S", "3", "2", "4"]):
            d = sub("progression", cohort=co, pathway=key)
            y = top + dy * (i + 0.5)
            if d.hr_vs_P1.isna().all():
                msg(a, x + 14.95, y, "NE (sparse)", 6.55, GRAY)
                continue
            for k, pr in enumerate(P[1:], 1):
                r = one(d, profile=pr)
                whisk(
                    a,
                    fx,
                    y + (k - 2) * 1.61,
                    r.hr_vs_P1,
                    r.ci_low,
                    r.ci_high,
                    C[k],
                    ms=2.9,
                )
        msg(a, x + 14.7, 73.1, "HR vs P1 (95% CI)", 6.53)
    for j, co in enumerate(CO):
        x = 111.6 + j * 42.8
        mat = pairs(co)
        msg(
            a,
            x + 7.25,
            9.2,
            f"{co} {['W1→W3', 'W2→W4'][j]} (n = {mat.sum():,})",
            6.95,
            INK,
            True,
        )
        ribbons(a, x, 12.45, 14.4, 51.4, mat)
        msg(a, x - 1.55, 66.82, ["W1", "W2"][j], 6.85, GRAY)
        msg(a, x + 15.95, 66.82, ["W3", "W4"][j], 6.85, GRAY)
        msg(
            a,
            x + 7.25,
            71.75,
            f"{100 * np.trace(mat) / mat.sum():.1f}% in the same profile",
            6.68,
            GRAY,
        )
    msg(
        a,
        9,
        77.35,
        "Four-year transitions and subsequent CMM or CVD (reference P1 at both visits)",
        6.94,
        INK,
        True,
        "left",
    )
    model_key(a, 123.5, 77.35, 30.4)
    for xx, t, al in [
        (2.5, "Cohort / outcome", "left"),
        (33, "Transition group", "left"),
        (69, "Events/N", "center"),
        (103.8, "Adjusted HR", "center"),
        (146.6, "M3 HR (95% CI)", "center"),
        (174, "Joint q", "center"),
    ]:
        msg(a, xx, 82, t, 6.87, INK, True, al)
    top = 84.5
    dy = 11.45
    for j in [1, 3]:
        shade(a, 2, top + dy * j, 179, dy)
    ln(a, 2, top, 181, top)
    ln(a, 2, top + dy * 4, 181, top + dy * 4)
    fx = axis(
        a, 79.5, top, 48.5, dy * 4, 0.055, 8, [0.1, 0.25, 0.5, 1, 2, 4, 8], sz=6.52
    )
    labels = ["Into P1", "Out of P1", "Outside P1 twice"]
    for j, (co, ep) in enumerate(itertools.product(CO, ["CMM", "CVD"])):
        d = sub("transition", cohort=co, endpoint=ep)
        x1 = sub(d, model_tier="Model1").sort_values("transition_group")
        x3 = sub(d, model_tier="Model3").sort_values("transition_group")
        y = top + dy * j
        msg(a, 2.5, y + 4.06, co + " — " + ep, 6.9, C[j // 2], True, "left")
        msg(
            a,
            2.5,
            y + 7.73,
            f"P1 → P1  {x3.events_group.iloc[0]}/{x3.n_group.iloc[0]}",
            6.28,
            GRAY,
            False,
            "left",
        )
        msg(a, 174, y + dy / 2, prob(x3.q_bh_p3a.iloc[1]), 6.9)
        for k in range(3):
            yi = y + dy * (k + 0.5) / 3
            r = x3.iloc[k + 1]
            s = x1.iloc[k + 1]
            msg(a, 33, yi, labels[k], 6.8, C[k + 1], False, "left")
            msg(a, 69, yi, f"{int(r.events_group):,}/{int(r.n_group):,}", 6.72)
            whisk(a, fx, yi - 0.76, r.hr, r.ci_low, r.ci_high, C[k + 1], "s", 3.25)
            whisk(
                a, fx, yi + 0.76, s.hr, s.ci_low, s.ci_high, C[k + 1], "o", 2.93, True
            )
            msg(a, 146.6, yi, fmt(r.hr, r.ci_low, r.ci_high), 6.86)
    msg(a, 103.75, 136.15, "Hazard ratio (log scale)", 6.75)
    msg(
        a,
        9,
        140,
        "Earlier profile adjusted for current profile and clinical factors",
        7,
        INK,
        True,
        "left",
    )
    for j, (co, ep) in enumerate(itertools.product(CO, ["CMM", "CVD"])):
        r = one("joint", cohort=co, endpoint=ep)
        msg(a, 2.5 + 45.5 * j, 146.6, co + " " + ep, 6.77, C[j // 2], True, "left")
        msg(
            a,
            24 + 45.5 * j,
            146.6,
            "P = " + prob(r.prior_added_wald_p),
            6.85,
            INK,
            False,
            "left",
        )
    export(cv, "Figure4")


def f5():
    cv = Canvas(183, 166)
    a = cv.raw_ax(0, 0, 183, 166)
    cv.panel_label(1.5, 1.8, "A")
    msg(
        a,
        10,
        3.4,
        "Restricted cubic splines for the five standardized measures in CHARLS (Model 3)",
        6.97,
        INK,
        True,
        "left",
    )
    for j, (x, col, t) in enumerate(
        [(118, RED, "CMM (95% CI)"), (151, BLUE, "CVD (95% CI)")]
    ):
        shade(a, x, 2.15, 5.3, 2.5, ["#F9E5E2", "#E9EFF6"][j])
        ln(a, x, 3.4, x + 5.3, 3.4, col, 0.94, "--" if j else "-")
        msg(a, x + 6.35, 3.4, t, 6.72, INK, False, "left")
    for i, k in enumerate(AX):
        ax = cv.ax(13.6 + 34 * i, 8.25, 30.05, 27.45)
        d = sub("hist", axis=k)
        ax.bar(
            (d.left + d.right) / 2,
            0.43 * d.n / d.n.max(),
            width=0.225,
            color="#E4E7ED",
            edgecolor="white",
            lw=0.26,
            zorder=0,
        )
        for j, (ep, c) in enumerate([("CMM", RED), ("CVD", BLUE)]):
            f = sub("curves", axis=k, endpoint=ep).sort_values("z")
            ax.fill_between(
                f.z, f.lo, f.hi, alpha=[0.145, 0.075][j], color=c, linewidth=0, zorder=1
            )
            ax.plot(
                f.z,
                f.hr,
                c=c,
                lw=0.9 if not j else 0.8,
                ls="-" if not j else "--",
                zorder=4,
            )
        ax.axhline(1, color="#7A7A7A", lw=0.45, ls="--", zorder=2)
        mark(ax, 0, 1, RED, "o", 3.08, True)
        ax.set(
            xlim=(-2.93, 2.95),
            ylim=(0, 2.42),
            xticks=[-2, 0, 2],
            yticks=[0.5, 1, 1.5, 2],
        )
        styled(ax, LAB[i] + " (z)", "Adjusted HR (95% CI)" if i == 0 else None, sz=6.9)
        if i:
            ax.tick_params(labelleft=False)
        val = one("curve_tests", axis=k)
        ax.text(
            0.045,
            0.964,
            "CMM q "
            + prob(val.overall_q_bh20)
            + "\nNonlinear q "
            + prob(val.nonlin_q_bh20),
            fontsize=6.25,
            transform=ax.transAxes,
            ha="left",
            va="top",
            linespacing=1.1,
        )
    cv.panel_label(1.5, 44, "B")
    msg(
        a,
        9.2,
        45.75,
        "CHARLS CMM associations within clinical subgroups (Model 3, reference P1)",
        6.98,
        INK,
        True,
        "left",
    )
    for j in range(1, 4):
        profile_key(a, 112 + j * 16.8, 45.75, j, 6.95, True)
    for x, t in [
        (2.3, "Subgroup / stratum"),
        (43.8, "Events/N"),
        (72.5, "HR (95% CI)"),
        (103, "P2 vs P1"),
        (129, "P3 vs P1"),
        (155, "P4 vs P1"),
        (171.2, "P int"),
        (179, "q"),
    ]:
        msg(a, x, 50.04, t, 6.58, INK, True, "left" if x < 3 else "center")
    groups = list(table("subgroups").groupby(["subgroup", "stratum"], sort=False))
    assert len(groups) == 17
    top = 52.35
    dy = 3.87
    n = len(groups)
    for i, ((g, st), d) in enumerate(groups):
        if g in ("Sex", "Education", "Baseline_Start4"):
            shade(a, 2, top + i * dy, 179.7, dy)
    ln(a, 2, top, 181.7, top)
    ln(a, 2, top + dy * n, 181.7, top + dy * n)
    fx = axis(
        a, 53.7, top, 36.05, dy * n, 0.22, 24, [0.25, 0.5, 1, 2, 4, 8, 16], sz=6.42
    )
    for i, ((g, st), d) in enumerate(groups):
        y = top + (i + 0.5) * dy
        r = d.iloc[0]
        msg(a, 2.35, y, r.label, 6.6, INK, False, "left")
        msg(a, 43.8, y, f"{r.events_stratum:,}/{r.n_stratum:,}", 6.44)
        for j in range(1, 4):
            row = one(d, profile=P[j])
            hr0 = (row.hr_vs_P1, row.ci_low, row.ci_high)
            whisk(a, fx, y + (j - 2) * 1.16, *hr0, C[j], ms=2.62)
            msg(a, 103 + (j - 1) * 26, y, fmt(*hr0), 6.3)
        if st.startswith("1_"):
            rr = one("interactions", cohort="CHARLS", subgroup=g)
            ct = sum(k[0][0] == g for k in groups)
            yy = y + (ct - 1) * dy / 2
            msg(a, 171.2, yy, prob(rr.p_int_raw), 6.34)
            msg(a, 179, yy, prob(rr.q_bh_p3c_primary), 6.34)
    msg(a, 71.73, top + dy * n + 5.76, "Adjusted HR vs P1 (log scale)", 6.65)
    cv.panel_label(1.5, 125.4, "C")
    msg(
        a,
        9.1,
        127.2,
        "CMM among adults free of all three conditions at baseline (sensitivity analysis)",
        6.95,
        INK,
        True,
        "left",
    )
    msg(a, 148.35, 127.2, "Interaction tests in the full samples", 6.87, INK, True)
    for x, s, ha in [
        (2.4, "Cohort", "left"),
        (24.4, "Events/N", "center"),
        (40.5, "Group", "center"),
        (66, "HR vs P1", "center"),
        (100, "HR (95% CI)", "center"),
        (117, "Baseline states", "left"),
        (146.8, "df", "center"),
        (158, "P int", "center"),
        (174, "Main q", "center"),
    ]:
        msg(a, x, 131.95, s, 6.72, INK, True, ha)
    top = 134.4
    dy = 4.055
    bot = top + dy * 6
    shade(a, 2, top + dy * 3, 179.6, dy * 3)
    ln(a, 2, top, 181.6, top)
    ln(a, 2, bot, 181.6, bot)
    fx = axis(a, 48, top, 36, dy * 6, 0.4, 8, [0.5, 1, 2, 4, 8], sz=6.57)
    ln(a, 114.9, top, 114.9, bot, "#C4C8CB", 0.45)
    for k, co in enumerate(CO):
        d = sub("no_condition", cohort=co)
        v = d.iloc[0]
        y = top + dy * (3 * k + 1.5)
        msg(a, 2.4, y, co, 6.8, C[k], True, "left")
        msg(a, 24.4, y, f"{v.events_stratum:,}/{v.n_stratum:,}", 6.65)
        for j in range(1, 4):
            yi = y + dy * (j - 2)
            r = one(d, profile=P[j])
            vals = (r.hr_vs_P1, r.ci_low, r.ci_high)
            msg(a, 40.5, yi, P[j], 6.72, C[j], True)
            whisk(a, fx, yi, *vals, C[j], "s", 3.5)
            msg(a, 100, yi, fmt(*vals), 6.78)
        for j, st in enumerate(("Baseline_Start4", "Baseline_CMD_0vs1_Nested")):
            yi = y - 2.38 + j * 4.76
            r = one("interactions", cohort=co, subgroup=st)
            msg(
                a, 117, yi, ["Four states", "Zero vs one*"][j], 6.68, INK, False, "left"
            )
            msg(a, 146.8, yi, str(int(r.wald_df)), 6.72)
            msg(a, 158, yi, prob(r.p_int_raw, 4), 6.64)
            msg(a, 174, yi, "—" if j else prob(r.q_bh_p3c_primary, 4), 6.64)
    msg(a, 117, 162.65, "* Exploratory comparison", 6.46, GRAY, False, "left")
    msg(a, 66, 164.38, "Hazard ratio (log scale)", 6.62)
    export(cv, "Figure5")


def f6():
    cv = Canvas(183, 152)
    a = cv.raw_ax(0, 0, 183, 152)
    legs = [
        "Clinical M3",
        "M3 + profiles",
        "M3 + five measures",
        "M3 + HbA1c, glucose and BMI",
    ]
    for j, x in enumerate([8, 42, 80, 127]):
        ln(a, x, 3.35, x + 5.65, 3.35, MC[j], 0.92, "--" if j == 0 else "-")
        mark(a, x + 2.85, 3.35, MC[j], ["o", "s", "D", "^"][j], 3.38, j == 0)
        msg(a, x + 6.85, 3.35, legs[j], 6.95, INK, j == 1, "left")
    for x, y, k in [
        (1.5, 6.7, "A"),
        (60.5, 6.7, "B"),
        (121.1, 6.7, "C"),
        (1.5, 64.7, "D"),
        (85.9, 64.7, "E"),
    ]:
        cv.panel_label(x, y, k)
    msg(a, 30.3, 11.06, "Five-fold cross-validated C-index", 7, INK, True)
    for i in [1, 3]:
        shade(a, 2, 13 + i * 8.32, 56.1, 8.32)
    fx = axis(
        a,
        17.5,
        13,
        39.2,
        33.28,
        0.56,
        0.85,
        [0.6, 0.65, 0.7, 0.75, 0.8, 0.85],
        None,
        False,
        6.35,
        False,
        2,
    )
    ln(a, 17.5, 13, 17.5, 46.28, "black", 0.6)
    for j, (co, ep) in enumerate(itertools.product(CO, ["CMM", "CVD"])):
        yy = 13 + (j + 0.5) * 8.32
        msg(a, 15.74, yy, co + "\n" + ep, 6.6, INK, False, "right")
        for k, m in enumerate(M):
            r = one("discrimination", cohort=co, endpoint=ep, model=m)
            whisk(
                a,
                fx,
                yy + (k - 1.5) * 1.85,
                r.c_index,
                r.c_ci_low,
                r.c_ci_high,
                MC[k],
                ["o", "s", "D", "^"][k],
                3.12,
                k == 0,
            )
    msg(a, 37, 52.25, "C-index (95% CI)", 6.95)
    msg(a, 3.1, 56.65, "CMM events by calibration horizon", 6.59, INK, True, "left")
    for j, co in enumerate(CO):
        r = one("calibration", cohort=co, model=M[0])
        msg(
            a,
            3.3 + j * 27.45,
            60.55,
            f"{co}   {int(r.events_by_t):,}/{int(r.n):,}",
            6.53,
            C[j],
            True,
            "left",
        )
        ax = cv.ax(72.5 + 60.6 * j, 13, 46.2, 33.28)
        cal(ax, co)
        styled(
            ax,
            "Predicted risk (%)",
            "Observed risk (%)",
            co + "  " + ["6-year", "4-year"][j] + " CMM calibration",
            sz=6.94,
        )
        x = 64 + j * 60.6
        for k, (label, col, n) in enumerate(
            [
                ("Slope", "cal_slope", 3),
                ("O/E", "oe_ratio", 3),
                ("Brier score", "ipcw_brier", 5),
            ]
        ):
            y = 55.84 + 3.12 * k
            b = one("calibration", cohort=co, model=M[0])
            f = one("calibration", cohort=co, model=M[1])
            msg(a, x, y, label, 6.53, INK, False, "left")
            msg(a, x + 26.1, y, f"{b[col]:.{n}f}", 6.58, GRAY)
            msg(a, x + 36, y, "→", 6.65, GRAY)
            msg(a, x + 46.4, y, f"{f[col]:.{n}f}", 6.58, "#AD660A", True)
    msg(
        a,
        43.4,
        66.75,
        "Change in discrimination relative to clinical Model 3",
        6.93,
        INK,
        True,
    )
    msg(
        a, 135.7, 66.75, "CMM sensitivity analyses (P4 vs P1, Model 3)", 6.98, INK, True
    )
    top = 74.6
    bot = 142.8
    hd = bot - top
    for x, t, ha in [
        (2, "Sample", "left"),
        (32.25, "Change in C-index", "center"),
        (66.0, "ΔC (95% CI)", "center"),
        (87, "Cohort and analysis", "left"),
        (131, "HR vs P1", "center"),
        (154.1, "HR (95% CI)", "center"),
        (174.5, "Events/N", "center"),
    ]:
        msg(a, x, 71.95, t, 6.48, INK, True, ha)
    for i in [1, 3]:
        shade(a, 1.95, top + i * hd / 4, 81.8, hd / 4)
    for y in (top, bot):
        ln(a, 2, y, 83.75, y)
    ln(a, 16.28, top, 16.28, bot, "black", 0.58)
    fx = axis(
        a,
        16.28,
        top,
        31.76,
        hd,
        -0.014,
        0.033,
        [-0.01, 0, 0.01, 0.02, 0.03],
        0,
        False,
        6.38,
        False,
        2,
    )
    for j, (co, ep) in enumerate(itertools.product(CO, ["CMM", "CVD"])):
        y = top + (j + 0.5) * hd / 4
        msg(a, 14.77, y, co + "\n" + ep, 6.47, INK, False, "right")
        for k, m in enumerate(M[1:], 1):
            r = one("discrimination", cohort=co, endpoint=ep, model=m)
            v = (r.delta_c_vs_M3, r.delta_c_vs_M3_ci_low, r.delta_c_vs_M3_ci_high)
            yi = y + 4.63 * (k - 2)
            whisk(a, fx, yi, *v, MC[k], ["o", "s", "D", "^"][k], 3.72)
            msg(
                a,
                66.1,
                yi,
                f"{signed(v[0], 4)} ({signed(v[1], 4)}, {signed(v[2], 4)})",
                6.1,
                INK,
                k == 1,
            )
    msg(a, 32.2, 149.2, "Paired change in Harrell’s C-index", 6.75)
    shade(a, 86.75, top + hd / 2, 94.5, hd / 2)
    ln(a, 86.75, top, 181.25, top)
    ln(a, 86.75, bot, 181.25, bot)
    fx = axis(
        a, 118.65, top, 23.45, hd, 0.21, 5.6, [0.25, 0.5, 1, 2, 4], 1, True, 6.47, True
    )
    d = table("sensitivity")
    for i, r in enumerate(d.itertuples()):
        y = top + (i + 0.5) * hd / len(d)
        key = i % 8 == 0
        j = i // 8
        s = r.cohort + "  " + r.spec if key else r.spec
        msg(a, 87.1, y, s, 6.62, C[j] if key else INK, key, "left")
        v = (r.P4_hr, r.P4_lo, r.P4_hi)
        whisk(a, fx, y, *v, C[j], "s", 3.72)
        msg(a, 154.35, y, fmt(*v), 6.27, INK, key)
        msg(a, 174.9, y, f"{r.events:,}/{r.n:,}", 6.3, INK, key)
    msg(a, 130.5, 149.2, "Hazard ratio (log scale)", 6.8)
    export(cv, "Figure6")
