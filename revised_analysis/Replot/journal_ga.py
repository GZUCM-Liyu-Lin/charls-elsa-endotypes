from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle
from PIL import Image

HOME = Path(__file__).resolve().parent
OUT = HOME.parent / "journal"
OUT.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "svg.hashsalt": "five-axes",
        "svg.fonttype": "none",
    }
)
labels = json.loads((HOME / "labels.json").read_text(encoding="utf8"))
primary = pd.read_csv(HOME / "values/primary.csv")
state = pd.read_csv(HOME / "supplement/values/state_standardization.csv")
wt = pd.read_csv(HOME / "supplement/values/same_sample_weights.csv")
weighted = wt.loc[wt.method.eq("original")].set_index("cohort", verify_integrity=True).hr
assert set(weighted.index) == {"CHARLS", "ELSA"}
cent = pd.read_csv(HOME / "values/centers.csv")
fig = plt.figure(figsize=(9.200001, 3), dpi=100, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 920), ylim=(300, 0))
ax.axis("off")
blue, green, red, ink = "#366da5", "#10776d", "#bb412a", "#162937"


def box(x, y, w, h, fc, ec="none", r=0):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=" + str(r),
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.0,
        )
    )


def label(x, y, s, sz=9, col=ink, bold=False, align="left"):
    return ax.text(
        x,
        y,
        s,
        fontsize=sz,
        color=col,
        fontweight="bold" if bold else "normal",
        ha=align,
        va="center",
        linespacing=1.19,
    )


label(
    460,
    17,
    "Five-axis profiles and first observed cardiometabolic multimorbidity (CMM)",
    13,
    ink,
    True,
    "center",
)
for i, (x, w, title, face, edge) in enumerate(
    [
        (5, 256, "Study cohorts", "#FCE6C8", "#D4943A"),
        (270, 363, "P4 vs P1 and CMM", "#DCEAF7", "#5A91BA"),
        (642, 273, "Clinical interpretation", "#D7EFE2", "#559E78"),
    ],
    1,
):
    box(x, 36, w, 257, "white", edge, 5)
    box(x + 1, 37, w - 2, 31, face, "none", 4)
    ax.add_patch(Circle((x + 18, 52.5), 10.3, color=edge))
    label(x + 18, 53, str(i), 9, "white", True, "center")
    label(x + 36, 53, title, 10.8, ink, True)
for j, (co, col) in enumerate([("CHARLS", blue), ("ELSA", green)]):
    g = cent[cent.cohort_method.str.startswith("CHARLS" if j == 0 else "ELSA_M1")]
    assert len(g) == 4
    label(20, 85 + 22 * j, co + "  ·  " + ["China", "England"][j], 9.6, col, True)
    label(245, 85 + 22 * j, f"{g.n.sum():,}", 10.1, col, True, "right")
label(20, 133, "Five baseline measures", 9.3, ink, True)
for i, (k, c, s) in enumerate(
    [
        ("HGI", blue, "Glycation"),
        ("log-RCII", green, "Lipids and inflammation"),
        ("ePWV", "#B56813", "Age and blood pressure"),
        ("WHtR", red, "Central adiposity"),
        ("HGS/BMI", "#6D569E", "Relative grip strength"),
    ]
):
    yy = 155 + 24.3 * i
    box(18, yy - 9, 69, 19, c, r=3)
    label(52.5, yy + 0.4, k, 8.4, "white", True, "center")
    label(95, yy, s, 8.9)
label(132, 277, "Four profiles per cohort", 9, ink, True, "center")
label(284, 85, "CMM events / N", 8.6, ink, True)
label(618, 85, "Adjusted HR (95% CI)", 8.6, ink, True, "right")
xp = lambda v: 428 + 37 * np.log2(v)
ax.plot([xp(1), xp(1)], [95, 150], ls="--", color="#878787", lw=0.85)
for j, (co, col) in enumerate([("CHARLS", blue), ("ELSA", green)]):
    g = primary[primary.cohort == co]
    r = g[g.profile == "P4"].iloc[0]
    y = 108 + j * 31
    label(284, y, co, 9.1, col, True)
    label(348, y, f"{g.events.sum():,}/{g.n.sum():,}", 8.9)
    ax.plot([xp(r.ci_lo), xp(r.ci_hi)], [y, y], color=col, lw=1.35, marker="|", ms=5)
    ax.scatter(
        [xp(r.hr)],
        [y],
        s=32,
        c=col,
        marker=["o", "s"][j],
        edgecolors="white",
        lw=0.6,
        zorder=4,
    )
    label(619, y, f"{r.hr:.2f} ({r.ci_lo:.2f}–{r.ci_hi:.2f})", 8.95, ink, True, "right")
for v in [1, 2, 4]:
    label(xp(v), 159, str(v), 7.7, "#52606b", False, "center")
label(284, 181, "CHARLS  ·  Six-year CMM incidence", 9.5, ink, True)
for j, (grp, col) in enumerate([("P1", blue), ("P4", red)]):
    r = state[state.profile == grp].iloc[0]
    y = 205 + j * 25
    label(284, y, grp, 9.5, col, True)
    box(316, y - 7, 230, 14, "#ecf1f5", r=2)
    box(316, y - 7, 230 * r.crude / 20, 14, col, r=2)
    label(612, y, f"{r.crude:.2f}%", 9.9, col, True, "right")
label(
    451,
    250,
    "Unadjusted, with death as a competing event",
    8.3,
    "#48535E",
    False,
    "center",
)
label(
    451,
    276,
    "Models distinguished four baseline disease states.",
    9,
    ink,
    False,
    "center",
)
label(656, 85, "P4  ·  Combined burden", 10.1, red, True)
label(
    656,
    121,
    "Central adiposity, higher glycation and\nlipid–inflammatory burden occurred\nwith low relative grip strength.",
    9.25,
)
label(656, 159, "P1  ·  Lower burden", 9.8, blue, True)
label(
    656,
    187,
    f"With blood-sample weights, HRs were\n{weighted['CHARLS']:.2f} in CHARLS and {weighted['ELSA']:.2f} in ELSA.",
    9.1,
)
box(652, 216, 253, 67, "#edf6f1", r=4)
label(665, 231, "Four-year profile history", 9.5, green, True)
label(
    665,
    259,
    "The earlier profile added little beyond\nthe current profile and clinical factors.",
    8.85,
)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
boxes = [a.get_window_extent(renderer) for a in ax.texts]
assert all(2 <= b.x0 and b.x1 <= 918 and 1 <= b.y0 and b.y1 <= 298 for b in boxes)
for i, b in enumerate(boxes):
    for j, u in enumerate(boxes[:i]):
        if (
            min(b.x1, u.x1) > max(b.x0, u.x0) + 1
            and min(b.y1, u.y1) > max(b.y0, u.y0) + 1
        ):
            raise ValueError((ax.texts[i].get_text(), ax.texts[j].get_text()))
fig.savefig(OUT / "Graphical_Abstract_920x300.png", dpi=100)
fig.savefig(OUT / "Graphical_Abstract_920x300.svg")
plt.close(fig)
with Image.open(OUT / "Graphical_Abstract_920x300.png") as im:
    assert im.size == (920, 300)
