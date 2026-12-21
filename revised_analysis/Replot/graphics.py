from pathlib import Path
from functools import lru_cache
import sys
import itertools
import numpy as np
import pandas as pd
import plot_style as ps
from plot_style import Canvas, plt, mpl, Image, draw_arrow_mm, draw_rbox, style_l_axis
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch, Polygon, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox

HERE = Path(__file__).resolve().parent
V = HERE / "values"
OUT = HERE.parent / "finalfigs"
PREV = HERE.parent / "preview"
CO = ["CHARLS", "ELSA"]
P = ["P1", "P2", "P3", "P4"]
C = list(ps.ENDOTYPE_COLORS.values())
BLUE, GREEN, AMBER, RED = C
ZEBRA = "#F5F6F8"
INK = "#191919"
GRAY = "#4D4D4D"
M = [
    "M3_Clinical_Base",
    "M3_plus_Profiles",
    "M3_plus_5Axes_Cont",
    "M3_plus_Conv_HbA1c_FPG_BMI",
]
MC = [GRAY, AMBER, RED, GREEN]
AX = ["hgi", "rcii", "epwv", "whtr", "hgs_bmi"]
LAB = ["HGI", "log-RCII", "ePWV", "WHtR", "HGS/BMI"]
PT = ["Lower burden", "Lipid–adiposity", "Age–pressure", "Combined burden"]


@lru_cache(None)
def table(s):
    return pd.read_csv(V / (s + ".csv"), float_precision="round_trip")


def sub(s, **kw):
    d = table(s) if isinstance(s, str) else s
    for k, v in kw.items():
        d = d[d[k] == v]
    return d


def one(s, **kw):
    d = sub(s, **kw)
    assert len(d) == 1, (s, kw, len(d))
    return d.iloc[0]


def model(co, ep, k=3):
    return one(
        "models",
        cohort=co,
        endpoint=ep,
        model_spec="Model3_Primary" if k == 3 else "Model1",
    )


def hr(d, p):
    return tuple(d[f"{p}_{x}"] for x in ("hr", "lo", "hi"))


def fmt(h, l, u):
    return f"{h:.2f} ({l:.2f}–{u:.2f})" if np.isfinite(h + l + u) else "NE"


def signed(x, prec=2):
    return f"{x:+.{prec}f}".replace("-", "−")


def prob(x, prec=3):
    return "NE" if pd.isna(x) else "<0.001" if x < 0.001 else f"{x:.{prec}f}"


def corr(co):
    d = table("axes")
    d = d[d.cohort.str.startswith(co)]
    v = np.eye(5)
    for r in d.itertuples():
        i = AX.index(r.axis_1)
        j = AX.index(r.axis_2)
        v[i, j] = v[j, i] = r.spearman_r
    assert len(d) == 10
    return v


def pairs(co):
    return (
        sub("paired", cohort=co)
        .pivot(index="prior_profile", columns="current_profile", values="n_paired_all")
        .loc[P, P]
        .to_numpy(int)
    )


def msg(a, x, y, t, sz=7, col=INK, b=False, ha="center", **kw):
    return a.text(
        x,
        y,
        t,
        fontsize=sz,
        color=col,
        weight="bold" if b else "normal",
        va="center",
        ha=ha,
        linespacing=1.12,
        zorder=8,
        **kw,
    )


def ln(a, x, y, u, v, col="#262626", lw=0.55, ls="-", z=2):
    a.plot([x, u], [y, v], c=col, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")


def shade(a, x, y, w, h, c=ZEBRA, z=0):
    a.add_patch(Rectangle((x, y), w, h, color=c, lw=0, zorder=z))


def mark(a, x, y, col, shape="o", ms=3.4, open=False, z=5):
    a.plot(
        x,
        y,
        shape,
        ms=ms,
        mec=col if open else "white",
        mfc="white" if open else col,
        mew=0.6 if open else 0.35,
        zorder=z,
        clip_on=False,
    )


def whisk(a, to_x, y, h, l, u, col, sh="o", ms=3.3, open=False):
    if not np.isfinite(h + l + u):
        return
    ln(a, to_x(l), y, to_x(u), y, col, 0.8, z=4)
    mark(a, to_x(h), y, col, sh, ms, open, 6)


def axis(a, x, y, w, h, vmin, vmax, tks, ref=1, log=True, sz=7, grid=False, dec=None):
    fn = np.log if log else lambda z: z

    def fx(v):
        return x + w * (fn(v) - fn(vmin)) / (fn(vmax) - fn(vmin))

    if ref is not None:
        ln(a, fx(ref), y, fx(ref), y + h, "#717171", 0.6, "--")
    ln(a, x, y + h, x + w, y + h, "black", 0.6)
    for v in tks:
        xx = fx(v)
        if grid and v != ref:
            ln(a, xx, y, xx, y + h, "#DEDEDE", 0.4, ":")
        ln(a, xx, y + h, xx, y + h + 0.75, "black", 0.55)
        s = f"{v:g}" if dec is None else f"{v:.{dec}f}"
        msg(a, xx, y + h + 2.55, s.replace("-", "−"), sz)
    return fx


def styled(a, xlabel=None, ylabel=None, title=None, sz=7, hide_y=False):
    style_l_axis(a, hide_y)
    a.tick_params(labelsize=sz, pad=1.8 if sz > 6 else 1.2)
    if xlabel:
        a.set_xlabel(xlabel, fontsize=sz, labelpad=1.9)
    if ylabel:
        a.set_ylabel(ylabel, fontsize=sz, labelpad=1.9)
    if title:
        a.set_title(title, fontsize=sz, fontweight="bold", pad=3)
    return a


def pc(a, mini=False):
    ext = (-5.2, 5.0, -4.5, 4.3)
    arr = plt.imread(V / ("cloud_mini.png" if mini else "cloud_full.png"))
    a.imshow(
        arr, extent=ext, aspect="auto", origin="upper", interpolation="none", zorder=1
    )
    d = table("dispersion")
    for i, p in enumerate(P):
        q = sub(d, profile=p)
        x = q.mx.iloc[0]
        y = q.my.iloc[0]
        a.plot(
            q.pc1, q.pc2, c="white", lw=1.42, ls=(0, (2.4, 1.9)), zorder=3, alpha=0.82
        )
        a.plot(q.pc1, q.pc2, c=C[i], lw=0.85, ls=(0, (4, 3.2)), zorder=4)
        mark(a, x, y, C[i], "o" if mini else "D", 4.1 if mini else 5.3)
        if not mini:
            dx, dy = [(0, -12), (3, 12), (-6, -12), (-10, 9)][i]
            a.annotate(
                p,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7,
                weight="bold",
                ha="center",
                va="center",
                color=C[i],
                bbox=dict(
                    boxstyle="round,pad=.18", fc="white", ec=C[i], alpha=0.93, lw=0.6
                ),
                zorder=9,
            )
    a.set(
        xlim=ext[:2],
        ylim=ext[2:],
        xticks=[-3, 0, 3] if mini else [-4, -2, 0, 2, 4],
        yticks=[-3, 0, 3],
    )
    return a


def cif(a, kind, small=False):
    for i, p in enumerate(P):
        d = sub("incidence", profile=p, event_type=kind).sort_values("time_yr")
        assert len(d) == 5
        a.fill_between(
            d.time_yr, d.ci_lo_pct, d.ci_hi_pct, color=C[i], alpha=0.115, lw=0
        )
        a.plot(
            d.time_yr,
            d.cif_pct,
            color=C[i],
            lw=0.95,
            marker="o",
            ms=2.6 if small else 3.15,
            mec="white",
            mew=0.38,
            label=p,
        )
    a.set(
        xlim=(1.9, 6.11),
        ylim=(0, 24 if small else 25),
        xticks=[2, 3, 4, 5, 6],
        yticks=[0, 5, 10, 15, 20] if small else [0, 5, 10, 15, 20, 25],
    )


def rates(a, small=False):
    q = sub("primary", cohort="ELSA")
    a.bar(P, q.rate_1000py, color=C, width=0.62, zorder=2)
    a.set(ylim=(0, 22), yticks=[0, 5, 10, 15, 20])
    for i, v in enumerate(q.rate_1000py):
        a.text(
            i,
            v + 0.55,
            f"{v:.2f}",
            fontsize=5.5 if small else 7,
            color=C[i],
            weight="bold",
            ha="center",
            va="bottom",
        )


def cal(a, co, small=False):
    lim = 44 if co == "CHARLS" else 10
    a.plot([0, lim], [0, lim], c="#777777", lw=0.65, ls="--")
    for j in (0, 1):
        d = sub("bins", cohort=co, model=M[j]).sort_values("risk_bin")
        assert len(d) == (10 if co == "CHARLS" else 5)
        a.plot(
            100 * d.mean_pred_cif,
            100 * d.obs_ipcw_cif,
            c=MC[j],
            lw=0.9,
            ls="-" if j else "--",
            marker=["o", "s"][j],
            mfc=MC[j] if j else "white",
            mec=MC[j],
            mew=0.45,
            ms=2.5 if small else 3.1,
            label=["Clinical M3", "M3 + profiles"][j],
        )
    ticks = [0, 10, 20, 30, 40] if co == "CHARLS" else [0, 2, 4, 6, 8, 10]
    a.set(xlim=(0, lim), ylim=(0, lim), xticks=ticks, yticks=ticks)


def export(cv, name):
    fig = cv.fig
    PREV.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = []
    for obj in fig.findobj(match=Text):
        if not obj.get_visible() or not obj.get_text().strip():
            continue
        if obj.axes is not None and not obj.axes.axison and obj not in obj.axes.texts:
            continue
        box = obj.get_window_extent(r)
        if box.width < 1 or box.height < 1:
            continue
        angle = np.deg2rad(obj.get_rotation())
        u = np.array([np.cos(angle), np.sin(angle)])
        v = np.array([-u[1], u[0]])
        if not angle:
            extent = np.array([box.width, box.height])
        else:
            layout = obj._get_layout(r)[1]
            extent = np.array(
                [max(z[1][0] for z in layout), sum(z[1][1] for z in layout)]
            )
        pts = np.array([box.x0 + box.width / 2, box.y0 + box.height / 2]) + np.array(
            [[-0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [0.5, -0.5]]
        ) @ np.array([u * extent[0], v * extent[1]])
        boxes.append((obj.get_text(), box, pts, u, v))
    flags = []
    for s, b, *_ in boxes:
        if (
            min(b.x0, b.y0) < -0.35
            or b.x1 > fig.bbox.width + 0.35
            or b.y1 > fig.bbox.height + 0.35
        ):
            flags.append("edge " + s)
    for (s, b, pp, u, v), (t, d, qq, m, n) in itertools.combinations(boxes, 2):
        overlap = Bbox.intersection(b, d)
        if overlap is not None and overlap.width > 1.6 and overlap.height > 1.5:

            def common(z):
                a = pp @ z
                h = qq @ z
                return min(a.max(), h.max()) - max(a.min(), h.min())

            if min(map(common, (u, v, m, n))) > 1.6:
                flags.append(f"{s} // {t} {overlap.width:.1f}x{overlap.height:.1f}")
    (PREV / (name + ".log")).write_text("\n".join(flags), encoding="utf8")
    print(name, "text checks", len(boxes), "flags", len(flags), flags[:8], flush=True)
    fig.savefig(
        PREV / (name + ".png"),
        dpi=162 if name == "Graphical_Abstract" else 178,
        facecolor="white",
    )
    if "--full" in sys.argv:
        for ext in ("pdf", "svg"):
            fig.savefig(
                OUT / (name + "." + ext),
                dpi=600,
                facecolor="white",
                metadata={"Title": name, "Creator": "CHARLS and ELSA figures"},
            )
        fig.savefig(OUT / (name + ".png"), dpi=360, facecolor="white")
        fig.savefig(
            OUT / (name + ".tif"),
            dpi=600,
            facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"},
        )
        with Image.open(OUT / (name + ".tif")) as im:
            rgb = im.convert("RGB")
        rgb.save(OUT / (name + ".tif"), dpi=(600, 600), compression="tiff_lzw")
    plt.close(fig)


ps.init_style()
