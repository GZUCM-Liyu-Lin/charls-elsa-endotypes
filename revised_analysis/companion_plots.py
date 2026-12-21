from results import PLOTS, PUB, tab, sub, one, base, CO, pm, cent
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

dest = PUB / "companion"
dest.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "cohort",
    }
)
dark = "#19394b"
muted = "#4B606D"
teal = "#156F6B"
navy = "#42607D"
pal = ["#3B6EA5", "#2A9D8F", "#E09128", "#C84B31"]


def panel(width, w, h):
    f = plt.figure(figsize=(width / 72, width * h / w / 72))
    a = f.add_axes([0, 0, 1, 1])
    a.set(xlim=(0, w), ylim=(h, 0))
    a.axis("off")
    return f, a


def label(a, x, y, s, size=8.1, col=dark, weight=False, just="left"):
    return a.text(
        x,
        y,
        s,
        fontsize=size,
        color=col,
        fontweight="bold" if weight else "normal",
        ha=just,
        va="center",
    )


def save(f, key):
    for suffix in ("png", "pdf"):
        f.savefig(dest / (key + "." + suffix), dpi=480, facecolor="white")
    plt.close(f)


def signed(x):
    return f"{x:+.4f}".replace("-", "−")


def discrimination():
    f, a = panel(476.2, 850, 183)
    xs = lambda v: 264 + 6550 * v
    label(a, 1, 12, "Outcome and cohort", 7.8, muted, True)
    label(a, 250, 12, "ΔC", 7.9, muted, True, "center")
    label(a, 482, 12, "Clinical model → + profiles", 7.4, muted, True, "center")
    label(a, 607, 12, "ΔC (95% CI)", 7.8, muted, True)
    for k in (-0.01, 0, 0.01, 0.02):
        x = xs(k)
        a.plot(
            [x, x],
            [27, 157],
            color="#77949E" if k == 0 else "#DFE8EB",
            lw=0.5,
            ls="--" if k == 0 else "-",
        )
        label(
            a,
            x,
            171,
            "0" if k == 0 else f"{k:.2f}".replace("-", "−"),
            7.3,
            muted,
            False,
            "center",
        )
    for i, ep in enumerate(["CMM", "CVD"]):
        col = [teal, navy][i]
        for j, co in enumerate(CO):
            g = pm(co, ep)
            b = pm(co, ep, "M3_Clinical_Base")
            y = 43 + (2 * i + j) * 31.5
            label(a, 1, y, ep + " · " + co, 8.3, col, True)
            m, l, u = g.delta_c_vs_M3, g.delta_c_vs_M3_ci_low, g.delta_c_vs_M3_ci_high
            a.plot([xs(l), xs(u)], [y, y], marker="|", markersize=4.5, lw=1, c=col)
            a.scatter(xs(m), y, s=17, c=col, zorder=5)
            label(
                a,
                482,
                y,
                f"{b.c_index:.4f} → {g.c_index:.4f}",
                8.1,
                dark,
                False,
                "center",
            )
            label(a, 607, y, f"{signed(m)} ({signed(l)}, {signed(u)})", 8.1)
    save(f, "discrimination")


def retention():
    f, a = panel(416.6, 850, 117)
    for j, co in enumerate(CO):
        r = one(
            "cR13_02b",
            cohort=co,
            orig_5axis_profile="P3",
            mode="CHARLS*" if j == 0 else "ELSA_M1*",
        )
        v = r.to_noEPWV_C3_n / r.orig_n
        y = 28 + j * 58
        label(a, 1, y, co, 10.4, dark, True)
        a.add_patch(Rectangle((146, y - 21), 525, 42, facecolor="#DCE8ED"))
        a.add_patch(Rectangle((146, y - 21), v * 525, 42, facecolor=teal))
        label(a, 146 + v * 262.5, y, f"C3   {v:.1%}", 10.4, "white", True, "center")
        label(
            a,
            146 + (v + 1) * 262.5,
            y,
            f"Other {1 - v:.1%}",
            10.0,
            dark,
            False,
            "center",
        )
        label(
            a,
            843,
            y,
            f"{r.to_noEPWV_C3_n:,} / {r.orig_n:,}",
            10.1,
            dark,
            False,
            "right",
        )
    save(f, "retention")


def thresholds():
    f, a = panel(456.4, 850, 118)
    for j, co in enumerate(CO):
        x = 27 + 413 * j
        label(a, x, 17, co, 9.5, dark, True)
        for i, p in enumerate(["P1", "P4"]):
            y = 54 + i * 37
            z = sub("cR16_02", cohort=co, denominator="2_*", profile=p)
            numerator = int(one(z, glycemic_tier="4_*").n)
            n = int(base(co, "diabetes").n_by_P1_P4.split("/")[i * 3])
            assert n == z.loc[~z.glycemic_tier.str.startswith("2_"), "n"].sum()
            v = numerator / n
            label(a, x, y, p, 9.5, dark)
            a.add_patch(Rectangle((x + 38, y - 11), 205, 22, facecolor="#E6EFF2"))
            a.add_patch(
                Rectangle((x + 38, y - 11), 205 * v / 0.155, 22, facecolor=pal[i * 3])
            )
            label(a, x + 252, y, f"{v:.1%}", 9.5, dark, True)
            label(a, x + 391, y, f"{numerator:,}/{n:,}", 8.5, muted, False, "right")
    save(f, "near_threshold")


def ellipse():
    f = plt.figure(figsize=(399.5 / 72, 274.2 / 72))
    a = f.add_axes([0.093, 0.118, 0.84, 0.84])
    d = pd.read_csv(PLOTS / "values/dispersion.csv")
    v = pd.read_csv(PLOTS / "values/variance.csv")
    a.set_xlim(-3.35, 3.4)
    a.set_ylim(-2.45, 2.25)
    a.set_axisbelow(True)
    a.grid(color="#E3EBEE", lw=0.58)
    a.axvline(0, color="#9DB8C4", lw=0.7)
    a.axhline(0, color="#9DB8C4", lw=0.7)
    for j, k in enumerate(["P1", "P2", "P3", "P4"]):
        row = one(cent(), profile=k)
        q = d[d.profile == k]
        x, y = q.iloc[0][["mx", "my"]]
        a.fill(q.pc1, q.pc2, color=pal[j], alpha=0.12, lw=0)
        a.plot(q.pc1, q.pc2, color=pal[j], lw=1.55)
        a.scatter(x, y, color=pal[j], s=43, edgecolor="white", linewidth=0.9, zorder=5)
        label(a, x, y + 0.24, k, 11.4, pal[j], True, "center")
        label(a, x, y - 0.24, f"n = {row.n:,}", 8.6, dark, False, "center")
    a.spines[["right", "top"]].set_visible(False)
    a.spines[["left", "bottom"]].set_color("#8EA6B4")
    a.tick_params(axis="both", labelsize=8.6, colors=muted, length=0, pad=4)
    for i, setter in enumerate((a.set_xlabel, a.set_ylabel)):
        setter(
            f"PC{i + 1} ({v.iloc[i].explained_var_pct:.2f}%)",
            size=9.1,
            color=dark,
            weight="bold",
        )
    save(f, "profile_dispersion")


if __name__ == "__main__":
    discrimination()
    retention()
    thresholds()
    ellipse()
