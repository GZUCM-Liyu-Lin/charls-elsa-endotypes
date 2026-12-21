from graphics import *
import json
from pathlib import Path

caption_values = json.loads(
    (Path(__file__).resolve().parents[0] / "labels.json").read_text(encoding="utf8")
)

from matplotlib.patches import Ellipse, FancyArrowPatch

P1_HDR_FC = "#FCE6C8"

P1_EC = "#D4943A"

P1_BADGE_FC = "#F4B942"


P2_HDR_FC = "#DCEAF7"

P2_EC = "#5D90BE"

P2_SOFT_FC = "#EEF5FC"


P3_HDR_FC = "#D7EFE2"

P3_EC = "#559E78"

P3_SOFT_FC = "#F4FBF7"


AXIS_PILL_COLORS = {
    "HGI": "#3B6EA5",
    "RCII": "#2A9D8F",
    "ePWV": "#E09128",
    "WHtR": "#C84B31",
    "HGS/BMI": "#6B5B95",
}


def draw_person_group(ax, cx, cy, color="#3B6EA5", scale=1.0):

    offsets = [
        (-2.3 * scale, 0.5 * scale, 0.82),
        (2.3 * scale, 0.5 * scale, 0.82),
        (0.0, 0.0, 1.0),
    ]

    for dx, dy, s in offsets:
        x = cx + dx

        y = cy + dy

        head_r = 1.05 * scale * s

        ax.add_patch(
            Circle(
                (x, y - 1.3 * scale * s),
                head_r,
                facecolor=color,
                edgecolor="white",
                lw=0.35,
                zorder=5,
            )
        )

        body = FancyBboxPatch(
            (x - 1.45 * scale * s, y - 0.1 * scale * s),
            2.9 * scale * s,
            2.6 * scale * s,
            boxstyle=f"round,pad=0,rounding_size={0.9 * scale * s}",
            facecolor=color,
            edgecolor="white",
            lw=0.35,
            zorder=4,
        )

        ax.add_patch(body)


def draw_chevron(
    ax,
    x,
    y,
    w,
    h,
    tip=2.2,
    fc="#FCE6C8",
    ec="#D4943A",
    lw=0.55,
    text="",
    text_kw=None,
    first=False,
):

    if first:
        pts = [
            (x, y),
            (x + w - tip, y),
            (x + w, y + h / 2),
            (x + w - tip, y + h),
            (x, y + h),
        ]

    else:
        pts = [
            (x, y),
            (x + w - tip, y),
            (x + w, y + h / 2),
            (x + w - tip, y + h),
            (x, y + h),
            (x + tip, y + h / 2),
        ]

    ax.add_patch(
        Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    )

    if text:
        cx = x + w / 2.0 + (0.4 if not first else -0.3)

        kw = text_kw or {}

        ax.text(cx, y + h / 2.0, text, ha="center", va="center", zorder=4, **kw)


def draw_curly_brace_vertical(
    ax, x_left, x_tip, y_top, y_bot, color="#2C3E50", lw=0.95
):

    ym = 0.5 * (y_top + y_bot)

    xm = 0.5 * (x_left + x_tip)

    t = np.linspace(0, np.pi / 2, 20)

    ys = np.array([y_top, y_top + 1.2, ym - 1.8, ym, ym + 1.8, y_bot - 1.2, y_bot])

    xs = np.array([x_left, xm, xm, x_tip, xm, xm, x_left])

    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=5)


def draw_star(ax, cx, cy, r_out=1.7, r_in=0.72, fc="#F4B942", ec="#B87A14"):

    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, 11)[:-1]

    radii = np.array([r_out if i % 2 == 0 else r_in for i in range(10)])

    pts = np.column_stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)])

    ax.add_patch(
        Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=0.45, zorder=7)
    )


def main():

    ps.init_style()

    W_MM, H_MM = 240.0, 210.0

    cv = ps.Canvas(W_MM, H_MM)

    bg = cv.raw_ax(0, 0, W_MM, H_MM)

    bg.add_patch(
        Rectangle((0, 0), W_MM, H_MM, facecolor="white", edgecolor="none", zorder=0)
    )

    bg.add_patch(
        Rectangle(
            (4, 13),
            232,
            81,
            facecolor="white",
            edgecolor=P1_EC,
            linewidth=1.0,
            zorder=1,
        )
    )

    bg.add_patch(
        Rectangle(
            (4, 4),
            232,
            9,
            facecolor=P1_HDR_FC,
            edgecolor=P1_EC,
            linewidth=1.0,
            zorder=2,
        )
    )

    bg.text(
        120,
        8.5,
        "Part 1: Study Cohorts and Five-Axis Physiological Profiles",
        size=10.5,
        weight="bold",
        color="#1A1A1A",
        ha="center",
        va="center",
        zorder=3,
    )

    bg.plot([122, 122], [13, 94], color=P1_EC, lw=0.85, zorder=2)

    bg.add_patch(
        Rectangle(
            (4, 97),
            232,
            9,
            facecolor=P2_HDR_FC,
            edgecolor=P2_EC,
            linewidth=1.0,
            zorder=2,
        )
    )

    bg.text(
        120,
        101.5,
        "Part 2: Cardiometabolic Multimorbidity, Four-Year Transitions, and Prediction",
        size=10.5,
        weight="bold",
        color="#1A1A1A",
        ha="center",
        va="center",
        zorder=3,
    )

    l_poly = [(4, 106), (236, 106), (236, 206), (101, 206), (101, 161), (4, 161)]

    bg.add_patch(
        Polygon(
            l_poly,
            closed=True,
            facecolor="white",
            edgecolor=P2_EC,
            linewidth=1.0,
            zorder=1,
        )
    )

    bg.add_patch(
        Rectangle(
            (4, 173),
            94,
            33,
            facecolor="white",
            edgecolor=P3_EC,
            linewidth=1.0,
            zorder=1,
        )
    )

    bg.add_patch(
        Rectangle(
            (4, 164),
            94,
            9,
            facecolor=P3_HDR_FC,
            edgecolor=P3_EC,
            linewidth=1.0,
            zorder=2,
        )
    )

    bg.text(
        51,
        168.5,
        "Part 3: Conclusions",
        size=10.5,
        weight="bold",
        color="#1A1A1A",
        ha="center",
        va="center",
        zorder=3,
    )

    bg.add_patch(
        Circle(
            (113.5, 20.0),
            4.8,
            facecolor=P1_BADGE_FC,
            edgecolor="#B87A14",
            lw=0.7,
            zorder=4,
        )
    )

    bg.text(
        113.5,
        20.0,
        "Step 1",
        size=7.5,
        weight="bold",
        color="#1A1A1A",
        ha="center",
        va="center",
        zorder=5,
    )

    draw_person_group(bg, 11.5, 18.0, color=ps.COHORT_COLORS["CHARLS"], scale=1.05)

    bg.text(
        17.5,
        16.5,
        "Cross-National Prospective Cohorts",
        size=8.0,
        weight="bold",
        color="#1F4E79",
        ha="left",
        va="center",
        zorder=3,
    )

    bg.text(
        17.5,
        20.2,
        "CHARLS (China, 2011–2023) & ELSA (England, 2004–2023)",
        size=6.2,
        color="#444444",
        ha="left",
        va="center",
        zorder=3,
    )

    bg.add_patch(
        Rectangle(
            (9.7, 25.0),
            2.6,
            51.0,
            facecolor="#E8EFF7",
            edgecolor=P2_EC,
            lw=0.45,
            zorder=2,
        )
    )

    bg.add_patch(
        Polygon(
            [(7.8, 75.5), (14.2, 75.5), (11.0, 80.5)],
            closed=True,
            facecolor=ps.COHORT_COLORS["ELSA"],
            edgecolor="none",
            zorder=3,
        )
    )

    draw_person_group(bg, 11.0, 85.8, color=ps.COHORT_COLORS["ELSA"], scale=0.88)

    ps.draw_rbox(
        bg,
        17.5,
        23.5,
        42.0,
        9.2,
        "",
        fc="#EDF4FB",
        ec=ps.COHORT_COLORS["CHARLS"],
        lw=0.65,
        rounding=1.0,
    )

    bg.text(
        38.5,
        26.2,
        "CHARLS Wave 3 (2015)",
        size=6.6,
        weight="bold",
        color="#1F4E79",
        ha="center",
        va="center",
        zorder=4,
    )

    bg.text(
        38.5,
        30.2,
        caption_values["ch_adults"],
        size=6.2,
        color="#222222",
        ha="center",
        va="center",
        zorder=4,
    )

    ps.draw_rbox(
        bg,
        63.0,
        23.5,
        42.0,
        9.2,
        "",
        fc="#EBF7F5",
        ec=ps.COHORT_COLORS["ELSA"],
        lw=0.65,
        rounding=1.0,
    )

    bg.text(
        84.0,
        26.2,
        "ELSA Wave 4 (2008/09)",
        size=6.6,
        weight="bold",
        color="#196F65",
        ha="center",
        va="center",
        zorder=4,
    )

    bg.text(
        84.0,
        30.2,
        caption_values["el_adults"],
        size=6.2,
        color="#222222",
        ha="center",
        va="center",
        zorder=4,
    )

    ps.draw_arrow_mm(
        bg, 38.5, 32.8, 38.5, 52.0, color="#555555", lw=0.6, ms=4.5, zorder=2
    )

    ps.draw_arrow_mm(
        bg, 84.0, 32.8, 84.0, 52.0, color="#555555", lw=0.6, ms=4.5, zorder=2
    )

    excl = FancyBboxPatch(
        (20.0, 35.8),
        96.5,
        13.6,
        boxstyle="round,pad=0,rounding_size=1.2",
        facecolor="#FFFDF7",
        edgecolor="#B8935A",
        linewidth=0.6,
        linestyle="--",
        zorder=4,
    )

    bg.add_patch(excl)

    bg.text(
        22.2,
        38.2,
        "Exclusions before profiling (CHARLS / ELSA)",
        size=6.1,
        weight="bold",
        color="#7A4F11",
        ha="left",
        va="center",
        zorder=5,
    )

    bg.text(
        22.2,
        41.7,
        caption_values["exclusions"],
        size=6.0,
        color="#333333",
        ha="left",
        va="center",
        zorder=5,
    )

    bg.text(
        22.2,
        45.0,
        caption_values["cancer"],
        size=6.0,
        color="#333333",
        ha="left",
        va="center",
        zorder=5,
    )

    bg.text(
        22.2,
        48.0,
        "Profiles were derived before applying outcome-specific exclusions.",
        size=5.9,
        style="italic",
        color="#666666",
        ha="left",
        va="center",
        zorder=5,
    )

    ps.draw_rbox(
        bg,
        17.5,
        52.2,
        43.0,
        9.8,
        "",
        fc="#EDF4FB",
        ec=ps.COHORT_COLORS["CHARLS"],
        lw=0.7,
        rounding=1.0,
    )

    bg.text(
        39.0,
        55.0,
        caption_values["ch_profiles"],
        size=6.6,
        weight="bold",
        color="#1F4E79",
        ha="center",
        va="center",
        zorder=4,
    )

    bg.text(
        39.0,
        59.2,
        caption_values["ch_paired"],
        size=5.8,
        color="#222222",
        ha="center",
        va="center",
        zorder=4,
    )

    ps.draw_rbox(
        bg,
        63.0,
        52.2,
        43.0,
        9.8,
        "",
        fc="#EBF7F5",
        ec=ps.COHORT_COLORS["ELSA"],
        lw=0.7,
        rounding=1.0,
    )

    bg.text(
        84.5,
        55.0,
        caption_values["el_profiles"],
        size=6.6,
        weight="bold",
        color="#196F65",
        ha="center",
        va="center",
        zorder=4,
    )

    bg.text(
        84.5,
        59.2,
        caption_values["el_paired"],
        size=5.8,
        color="#222222",
        ha="center",
        va="center",
        zorder=4,
    )

    chev_specs = [
        (17.5, 24.5, "#FCEAD2", "#D4943A", "W1 / W2", "Earlier visit", True),
        (40.5, 26.5, "#F9D6A5", "#D4943A", "4-year interval", "Paired visits", False),
        (65.5, 25.0, "#DDEBF7", "#5D90BE", "W3 / W4", "Study baseline", False),
        (89.0, 29.5, "#CFE7E2", "#2A9D8F", "Through 2023", "W4–W6 / W5–W10", False),
    ]

    for cx, cw, cfc, cec, t1, t2, is_first in chev_specs:
        draw_chevron(
            bg,
            cx,
            64.5,
            cw,
            10.5,
            tip=2.0,
            fc=cfc,
            ec=cec,
            lw=0.55,
            text=f"{t1}\n{t2}",
            text_kw={
                "size": 5.6,
                "weight": "bold",
                "color": "#1A1A1A",
                "linespacing": 1.18,
            },
            first=is_first,
        )

    ps.draw_rbox(
        bg,
        17.5,
        78.2,
        101.0,
        12.8,
        "",
        fc="#F9FAFC",
        ec="#B8C4D0",
        lw=0.55,
        rounding=1.0,
    )

    bg.text(
        19.5,
        82.0,
        caption_values["ch_median"],
        size=6.2,
        weight="bold",
        color=ps.COHORT_COLORS["CHARLS"],
        ha="left",
        va="center",
        zorder=4,
    )

    bg.text(
        53.0,
        82.0,
        caption_values["ch_events"],
        size=6.1,
        color="#222222",
        ha="left",
        va="center",
        zorder=4,
    )

    bg.text(
        19.5,
        87.3,
        caption_values["el_median"],
        size=6.2,
        weight="bold",
        color=ps.COHORT_COLORS["ELSA"],
        ha="left",
        va="center",
        zorder=4,
    )

    bg.text(
        53.0,
        87.3,
        caption_values["el_events"],
        size=6.1,
        color="#222222",
        ha="left",
        va="center",
        zorder=4,
    )

    bg.add_patch(
        Circle(
            (228.5, 20.0),
            4.8,
            facecolor=P1_BADGE_FC,
            edgecolor="#B87A14",
            lw=0.7,
            zorder=4,
        )
    )

    bg.text(
        228.5,
        20.0,
        "Step 2",
        size=7.5,
        weight="bold",
        color="#1A1A1A",
        ha="center",
        va="center",
        zorder=5,
    )

    axes_specs = [
        ("HGI", "Glycation", AXIS_PILL_COLORS["HGI"]),
        ("log-RCII", "Lipids and CRP", AXIS_PILL_COLORS["RCII"]),
        ("ePWV", "Age and BP", AXIS_PILL_COLORS["ePWV"]),
        ("WHtR", "Adiposity", AXIS_PILL_COLORS["WHtR"]),
        ("HGS/BMI", "Relative grip", AXIS_PILL_COLORS["HGS/BMI"]),
    ]

    pill_y0 = 17.5

    pill_h = 10.0

    pill_gap = 4.5

    for idx_ax, (aname, asub, acol) in enumerate(axes_specs):
        py = pill_y0 + idx_ax * (pill_h + pill_gap)

        ps.draw_rbox(
            bg, 125.0, py, 23.0, pill_h, "", fc=acol, ec="none", lw=0, rounding=1.5
        )

        bg.text(
            136.5,
            py + 3.4,
            aname,
            size=6.9,
            weight="bold",
            color="white",
            ha="center",
            va="center",
            zorder=4,
        )

        bg.text(
            136.5,
            py + 7.2,
            asub,
            size=5.6,
            color="#F4F6F8",
            ha="center",
            va="center",
            zorder=4,
        )

        if idx_ax < 4:
            cy_plus = py + pill_h + pill_gap / 2.0

            bg.add_patch(
                Circle(
                    (136.5, cy_plus),
                    1.65,
                    facecolor="#1F2D3D",
                    edgecolor="white",
                    lw=0.35,
                    zorder=4,
                )
            )

            bg.text(
                136.5,
                cy_plus + 0.05,
                "+",
                size=7.2,
                weight="bold",
                color="white",
                ha="center",
                va="center",
                zorder=5,
            )

    ax_pca = cv.ax(158.8, 20.0, 38.2, 27.5)

    pc(ax_pca, True)

    ax_pca.set_xticks([-3, 0, 3])

    ax_pca.set_yticks([-3, 0, 3])

    ax_pca.set_xlabel(caption_values["pc_1"], size=5.8, labelpad=1.2)

    ax_pca.set_ylabel(caption_values["pc_2"], size=5.8, labelpad=1.2)

    ax_pca.set_title(caption_values["kmeans"], size=6.0, weight="bold", pad=2.0)

    ps.style_l_axis(ax_pca)

    ax_pca.tick_params(labelsize=5.5, length=1.8, pad=1.2)

    ax_pca.set_xticklabels([ps.fmt_minus(str(v)) for v in [-3, 0, 3]])

    ax_pca.set_yticklabels([ps.fmt_minus(str(v)) for v in [-3, 0, 3]])

    mat = corr("CHARLS")

    ax_hm = cv.ax(158.8, 57.2, 34.5, 27.2)

    ax_hm.imshow(
        np.ma.masked_array(mat, mask=np.eye(5, dtype=bool)),
        cmap=ps.DIVERGING_CMAP,
        vmin=-0.6,
        vmax=0.6,
        aspect="equal",
    )

    ax_hm.set_facecolor("#F1F2F4")

    short_ax = LAB

    ax_hm.set_xticks(range(5))

    ax_hm.set_yticks(range(5))

    ax_hm.set_xticklabels(short_ax, size=5.1, rotation=34, ha="right")

    ax_hm.set_yticklabels(short_ax, size=5.2)

    ax_hm.tick_params(length=0, pad=1.2)

    for sp in ax_hm.spines.values():
        sp.set_visible(True)

        sp.set_linewidth(0.45)

        sp.set_color("#888888")

    for r_i in range(5):
        for c_j in range(5):
            if r_i == c_j:
                ax_hm.text(
                    c_j, r_i, "—", ha="center", va="center", size=5.2, color="#666666"
                )

            else:
                v = mat[r_i, c_j]

                tc = "white" if abs(v) >= 0.42 else "#111111"

                ax_hm.text(
                    c_j,
                    r_i,
                    ps.fmt_minus(f"{v:.2f}"),
                    ha="center",
                    va="center",
                    size=4.8,
                    color=tc,
                )

    ax_hm.set_title("CHARLS Spearman correlations", size=6.0, weight="bold", pad=2.0)

    draw_curly_brace_vertical(bg, 200.0, 204.5, 26.0, 82.0, color="#2C3E50", lw=0.9)

    e_cards = [
        (1, "P1  Lower burden", caption_values["share_1"], "High relative grip"),
        (2, "P2  Lipid–adiposity", caption_values["share_2"], "High log-RCII"),
        (3, "P3  Age–pressure", caption_values["share_3"], "Highest ePWV"),
        (4, "P4  Combined burden", caption_values["share_4"], "Low relative grip"),
    ]

    for idx_e, (ei, ename, epct, edesc) in enumerate(e_cards):
        ey = 28.0 + idx_e * 13.5

        col = ps.ENDOTYPE_COLORS[ei]

        ps.draw_rbox(
            bg, 206.0, ey, 28.0, 11.2, "", fc="#FFFFFF", ec=col, lw=0.85, rounding=1.2
        )

        bg.add_patch(
            Rectangle((206.0, ey), 2.4, 11.2, facecolor=col, edgecolor="none", zorder=4)
        )

        bg.text(
            209.6,
            ey + 3.4,
            f"{ename}",
            size=5.65,
            weight="bold",
            color=col,
            ha="left",
            va="center",
            zorder=5,
        )

        bg.text(
            209.6,
            ey + 7.7,
            f"{epct} · {edesc}",
            size=5.0,
            color="#333333",
            ha="left",
            va="center",
            zorder=5,
        )

    bg.text(
        220.0,
        86.8,
        caption_values["agree_short"],
        size=5.4,
        weight="bold",
        color=ps.COHORT_COLORS["ELSA"],
        ha="center",
        va="center",
        linespacing=1.18,
        zorder=4,
    )

    left_pills = [
        ("P1  Lower burden", ps.ENDOTYPE_COLORS[1], "white"),
        ("P2  Lipid–adiposity", ps.ENDOTYPE_COLORS[2], "white"),
        ("P3  Age–pressure", ps.ENDOTYPE_COLORS[3], "white"),
        ("P4  Combined burden", ps.ENDOTYPE_COLORS[4], "white"),
        ("Clinical model", "#7F8C8D", "white"),
    ]

    for idx_p, (plabel, pfc, ptc) in enumerate(left_pills):
        py = 109.5 + idx_p * 9.8

        ps.draw_rbox(bg, 6.5, py, 27.5, 7.6, "", fc=pfc, ec="none", lw=0, rounding=1.4)

        msg(bg, 20.25, py + 3.8, plabel, 6.18 if idx_p == 3 else 6.58, ptc, True)

    draw_curly_brace_vertical(bg, 35.0, 38.8, 113.0, 154.0, color="#2C3E50", lw=0.85)

    bg.add_patch(
        Circle(
            (39.5, 133.5),
            3.3,
            facecolor="white",
            edgecolor="#1F4E79",
            lw=0.85,
            zorder=5,
        )
    )

    bg.text(
        39.5,
        133.5,
        "→",
        size=9,
        weight="bold",
        color="#C84B31",
        ha="center",
        va="center",
        zorder=6,
    )

    ps.draw_rbox(
        bg, 45.0, 109.5, 53.5, 13.8, "", fc=P2_SOFT_FC, ec=P2_EC, lw=0.65, rounding=1.2
    )

    bg.text(
        71.75,
        112.8,
        "CMM after the second assessment",
        size=5.9,
        weight="bold",
        color="#1A3A5C",
        ha="center",
        va="center",
        zorder=4,
    )

    bg.text(
        71.75,
        116.5,
        "Adjusted for current profile and clinical factors",
        size=5.9,
        color="#222222",
        ha="center",
        va="center",
        zorder=4,
    )

    bg.text(
        71.75,
        120.2,
        caption_values["joint"],
        size=5.9,
        color="#222222",
        ha="center",
        va="center",
        zorder=4,
    )

    ps.draw_rbox(
        bg,
        51.0,
        126.5,
        41.5,
        8.2,
        "",
        fc="#FDF0ED",
        ec=ps.ENDOTYPE_COLORS[4],
        lw=0.95,
        rounding=1.4,
    )

    bg.text(
        69.5,
        130.6,
        "P4 vs P1 · Adjusted HR",
        size=6.7,
        weight="bold",
        color=ps.ENDOTYPE_COLORS[4],
        ha="center",
        va="center",
        zorder=5,
    )

    draw_star(bg, 89.2, 130.6, r_out=1.8, r_in=0.75)

    out_cards = []

    for i, (ep, lab, color) in enumerate(
        [
            ("cmm", "CMM", C[3]),
            ("cvd", "CVD*", "#6B5B95"),
            ("diabetes", "Diabetes*", C[0]),
        ]
    ):
        s = "\n".join(
            f"{abbr}  {model(co, ep).P4_hr:.2f}" for abbr, co in zip(["CH", "EL"], CO)
        )

        out_cards.append((45 + 18.2 * i, lab, s, color))

    msg(bg, 71.75, 158.8, "* Secondary outcomes     CH  CHARLS     EL  ELSA", 5.4, GRAY)

    for ox, otit, oval, ocol in out_cards:
        cx_card = ox + 8.55

        ps.draw_arrow_mm(
            bg, 71.75, 134.8, cx_card, 141.0, color="#444444", lw=0.55, ms=4.0, zorder=3
        )

        ps.draw_rbox(
            bg, ox, 141.5, 17.1, 15.0, "", fc="#FFFFFF", ec=ocol, lw=0.7, rounding=1.0
        )

        bg.text(
            cx_card,
            145.0,
            otit,
            size=5.8,
            weight="bold",
            color=ocol,
            ha="center",
            va="center",
            zorder=5,
        )

        bg.text(
            cx_card,
            151.3,
            oval,
            size=5.4,
            color="#222222",
            ha="center",
            va="center",
            linespacing=1.18,
            zorder=5,
        )

    ps.draw_arrow_mm(
        bg, 99.5, 133.5, 107.2, 133.5, color="#1A1A1A", lw=1.25, ms=6.2, zorder=5
    )

    ax_c1 = cv.ax(118.5, 113.5, 49, 34)

    cif(ax_c1, "CMM_Incident", True)

    styled(ax_c1, "Follow-up (years)", "Cumulative incidence (%)", sz=5.8)

    ax_c1.set_title(caption_values["ch_panel"], size=6.5, weight="bold", pad=2.5)

    ax_c1.text(
        0.04,
        0.94,
        "Unadjusted at 6 years, P4 vs P1",
        transform=ax_c1.transAxes,
        va="top",
        size=5.6,
    )

    ax_c1.text(
        0.04,
        0.82,
        caption_values["six_year"],
        transform=ax_c1.transAxes,
        va="top",
        size=6,
        weight="bold",
        color=RED,
    )

    ax_c1.legend(
        loc="upper left",
        bbox_to_anchor=(0.005, 0.713),
        frameon=False,
        ncol=2,
        fontsize=5.25,
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.3,
        labelspacing=0.2,
        borderpad=0.16,
    )

    ax_c2 = cv.ax(182, 113.5, 49, 34)

    rates(ax_c2, True)

    styled(ax_c2, "Baseline profile", "Cases per 1,000 person-years", sz=5.8)

    ax_c2.set_title(caption_values["el_panel"], size=6.5, weight="bold", pad=2.5)

    ax_c2.text(
        0.035,
        0.94,
        "Observed rates",
        transform=ax_c2.transAxes,
        ha="left",
        va="top",
        size=5.7,
    )

    ax_c2.text(
        0.035,
        0.82,
        "Through wave 10",
        transform=ax_c2.transAxes,
        ha="left",
        va="top",
        size=5.7,
        weight="bold",
        color=GREEN,
    )

    forest_rows = []

    for ep, lab in [("cmm", "CMM"), ("cvd", "CVD*"), ("diabetes", "Diabetes*")]:
        for j, co in enumerate(CO):
            forest_rows.append((co + " " + lab, *hr(model(co, ep), "P4"), C[j]))

    ax_f = cv.ax(128.0, 163.5, 25.0, 32.0)

    ys = np.arange(len(forest_rows))[::-1]

    for i_row, (rlab, est, lo, hi, rcol) in enumerate(forest_rows):
        yval = ys[i_row]

        if i_row % 2 == 1:
            ax_f.axhspan(yval - 0.48, yval + 0.48, facecolor=ps.BG_ZEBRA, zorder=0)

        ax_f.plot([lo, hi], [yval, yval], color=rcol, lw=1.0, zorder=3)

        ax_f.scatter(
            [est],
            [yval],
            s=14,
            marker="s",
            color=rcol,
            edgecolors="white",
            linewidths=0.35,
            zorder=4,
        )

        ax_f.text(
            -0.06,
            yval,
            rlab,
            transform=ax_f.get_yaxis_transform(),
            ha="right",
            va="center",
            size=5.3,
            color="#1A1A1A",
            clip_on=False,
        )

        ax_f.text(
            1.06,
            yval,
            ps.fmt_hr(est, lo, hi),
            transform=ax_f.get_yaxis_transform(),
            ha="left",
            va="center",
            size=5.2,
            color="#222222",
            clip_on=False,
        )

    ax_f.axvline(1.0, color="#666666", lw=0.6, ls="--", zorder=1)

    ax_f.set_xscale("log")

    ax_f.set_xlim(0.65, 12)

    ax_f.set_ylim(-0.6, len(forest_rows) - 0.4)

    ax_f.set_xticks([1, 2, 4, 8])

    ax_f.set_xticklabels(["1", "2", "4", "8"], size=5.4)

    ax_f.set_yticks([])

    ax_f.set_xlabel("Model 3 HR (95% CI)", size=5.6, labelpad=1.2)

    ax_f.set_title("Adjusted associations (P4 vs P1)", size=6.1, weight="bold", pad=2.5)

    ps.style_l_axis(ax_f, hide_y=True)

    ax_f.tick_params(labelsize=5.4, length=1.8, pad=1.2)

    ac = cv.ax(186.5, 163.5, 44.5, 32)

    cal(ac, "CHARLS", True)

    styled(ac, "Predicted risk (%)", "Observed risk (%)", sz=5.8)

    ac.set_title(
        "CHARLS 6-year CMM calibration (5-fold CV)", size=6.2, weight="bold", pad=2.5
    )

    ac.legend(
        loc="lower right",
        frameon=False,
        fontsize=5.15,
        handlelength=1.2,
        handletextpad=0.45,
        labelspacing=0.35,
        borderaxespad=0.3,
    )

    ac.text(
        0.04,
        0.94,
        "Change in C-index",
        transform=ac.transAxes,
        ha="left",
        va="top",
        size=5.7,
        weight="bold",
    )

    ac.text(
        0.04,
        0.82,
        caption_values["c_index"],
        transform=ac.transAxes,
        ha="left",
        va="top",
        size=5.55,
        color="#363636",
        linespacing=1.25,
    )

    bg.text(
        7.5,
        177.2,
        "Profiles",
        size=7.1,
        weight="bold",
        color="#1E6B47",
        ha="left",
        va="top",
        zorder=4,
    )

    bg.text(
        25.5,
        177.2,
        "P4 combined central adiposity and metabolic burden\nwith low relative grip strength in both cohorts.",
        size=6.45,
        color="#222222",
        ha="left",
        va="top",
        linespacing=1.28,
        zorder=4,
    )

    bg.text(
        7.5,
        187.8,
        "CMM",
        size=7.1,
        weight="bold",
        color=ps.ENDOTYPE_COLORS[4],
        ha="left",
        va="top",
        zorder=4,
    )

    bg.text(
        25.5,
        187.8,
        caption_values["adj"],
        size=6.45,
        color="#222222",
        ha="left",
        va="top",
        linespacing=1.28,
        zorder=4,
    )

    bg.text(
        7.5,
        198.4,
        "Assessment",
        size=7.1,
        weight="bold",
        color=ps.COHORT_COLORS["CHARLS"],
        ha="left",
        va="top",
        zorder=4,
    )

    bg.text(
        25.5,
        198.4,
        "P3 and P4 differed in waist size at similar mean grip.\nProfiles added little to individual risk discrimination.",
        size=6.45,
        color="#222222",
        ha="left",
        va="top",
        linespacing=1.28,
        zorder=4,
    )

    export(cv, "Graphical_Abstract")


if __name__ == "__main__":
    main()
