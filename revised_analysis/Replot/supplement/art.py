from data import *
import matplotlib

matplotlib.rcParams["svg.hashsalt"] = "five-axis"
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches, colors, font_manager
from matplotlib.path import Path as MP
from matplotlib.backends.backend_agg import RendererAgg
from PIL import Image
import itertools

mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 7,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2.3,
        "ytick.major.pad": 2.3,
        "axes.labelpad": 3,
        "axes.unicode_minus": True,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "savefig.facecolor": "white",
    }
)
C = ["#3B6EA5", "#2A9D8F", "#E09128", "#C84B31"]
D = ["#30639C", "#158477", "#AE670B", "#BB422B"]
B1, B2, O, R = C
T = "#171717"
L = "#343434"
LINE = "#9B9B9B"
GRID = "#E4E7EC"
ALT = "#F5F6F8"
SE = ["o", "s", "^", "D"]


def blend(c, a=0.1):
    return tuple((1 - a) + a * x for x in colors.to_rgb(c))


def dv(x, lim=1.2):
    return blend("#315F91" if x < 0 else "#BA493D", 0.97 * min(1, abs(float(x) / lim)))


def txtcolor(c):
    return (
        "white"
        if np.dot(np.array(colors.to_rgb(c)), [0.299, 0.587, 0.114]) < 0.58
        else T
    )


def fmtp(v, d=3):
    return "NE" if pd.isna(v) else "<0.001" if v < 0.001 else f"{v:.{d}f}"


def sig(x, d=2):
    return ("+" if x >= 0 else "−") + f"{abs(x):.{d}f}"


def num(v):
    return f"{int(v):,}"


def labelhr(h, l, u):
    return hrf(float(h), float(l), float(u))


def init(name, height, w=516):
    global f, ax, H, W, figid, notes, txts
    figid = name
    H = height
    W = w
    notes = []
    txts = []
    f = plt.figure(figsize=(W / 72, H / 72), dpi=144, facecolor="white")
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")


def text(x, y, s, size=7, al="left", co=T, b=False, maxw=None, rot=0, **kw):
    s = str(s)
    size = float(size)
    if maxw:
        prop = font_manager.FontProperties(
            family="Arial", size=size, weight="bold" if b else "normal"
        )
        rend = f.canvas.get_renderer()
        aw = (
            max(
                rend.get_text_width_height_descent(ln, prop, False)[0]
                for ln in s.split("\n")
            )
            / 2
        )
        if aw > maxw:
            size = max(5.8, size * maxw / aw - 0.03)
            if aw * size / prop.get_size_in_points() > maxw + 1:
                notes.append(f"Wide {s} at {x},{y}")
    o = ax.text(
        x,
        y,
        s,
        color=co,
        fontsize=size,
        fontweight="bold" if b else "normal",
        va="center",
        ha=al,
        linespacing=1.16,
        rotation=rot,
        zorder=6,
        **kw,
    )
    txts.append(o)
    return o


def mid(x, y, s, size=7, co=T, b=False, maxw=None, **kw):
    return text(x, y, s, size, "center", co, b, maxw, **kw)


def end(x, y, s, size=7, co=T, b=False, maxw=None, **kw):
    return text(x, y, s, size, "right", co, b, maxw, **kw)


def line(x, y, u, v, c=LINE, lw=0.5, ls="-", z=1):
    ax.plot([x, u], [y, v], color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")


def rect(x, y, w, h, face="white", edge="none", lw=0.5, rounding=0, z=0):
    p = (
        patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=" + str(rounding),
            linewidth=lw,
            edgecolor=edge,
            facecolor=face,
            zorder=z,
        )
        if rounding
        else patches.Rectangle(
            (x, y), w, h, linewidth=lw, edgecolor=edge, facecolor=face, zorder=z
        )
    )
    ax.add_patch(p)


def arrow(x, y, u, v, c=L, lw=0.65, head=4.8):
    ax.add_patch(
        patches.FancyArrowPatch(
            (x, y),
            (u, v),
            arrowstyle="-|>,head_length=0.76,head_width=0.45",
            mutation_scale=head,
            linewidth=lw,
            color=c,
            shrinkA=0,
            shrinkB=0,
            zorder=2,
        )
    )


def dot(x, y, c, ms=3.9, shape="o", hollow=False, edge=None):
    ax.plot(
        x,
        y,
        marker=shape,
        mfc="white" if hollow else c,
        mec=edge or c,
        mew=0.68 if hollow else 0.38,
        ms=ms,
        linestyle="none",
        zorder=4,
    )


def panel(x, y, k, s, width=500):
    text(x, y, k, 7.6, "left", "#111111", True)
    text(x + 13, y, s, 7.2, "left", T, True, width - 13)


def axes(x, y, w, h):
    a = f.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    a.tick_params(labelsize=6.55, colors=T, direction="out")
    for v in a.spines.values():
        v.set_color(T)
    return a


def key(x, y, i, label=None, s=7):
    dot(x, y, C[i], 4.1, SE[i])
    text(x + 5, y, label or PRO[i], s, "left", D[i], True)


def legend(x, y, gap=26):
    for i in range(4):
        key(x + i * gap, y, i)


def smallbox(x, y, w, h, s, c=B1, b=False, sz=7):
    rect(
        x,
        y,
        w,
        h,
        blend(c, 0.092 if b else 0.033),
        blend(c, 0.73 if b else 0.51),
        0.56,
        1.65,
    )
    mid(x + w / 2, y + h / 2, s, sz, c if b else T, b, w - 5)


def axisx(
    x,
    y,
    w,
    h,
    low=0.5,
    high=5,
    ticks=(0.5, 1, 2, 4),
    ref=1,
    log=True,
    labels=None,
    fs=6.4,
):
    fn = (lambda v: np.log(v)) if log else (lambda v: v)
    xx = lambda n: x + w * (fn(n) - fn(low)) / (fn(high) - fn(low))
    for j, v in enumerate(ticks):
        u = xx(v)
        if v == ref:
            line(u, y, u, y + h, "#777777", 0.6, "--", 1)
        line(u, y + h, u, y + h + 2, L, 0.5)
        mid(u, y + h + 7, labels[j] if labels else f"{v:g}".replace("-", "−"), fs, L)
    line(x, y + h, x + w, y + h, L, 0.5)
    return xx


def ci(xfun, y, h, l, u, c, shape="o", ms=3.8, cap=1.6, hollow=False):
    if not np.isfinite(h + l + u):
        return
    v = xfun(l)
    w = xfun(u)
    line(v, y, w, y, c, 0.81, z=3)
    line(v, y - cap, v, y + cap, c, 0.65, z=3)
    line(w, y - cap, w, y + cap, c, 0.65, z=3)
    dot(xfun(h), y, c, ms, shape, hollow)


def heat(
    x,
    y,
    w,
    h,
    M,
    rows,
    cols,
    lim=1.3,
    diag=False,
    plus=False,
    fs=6.7,
    rl=49,
    cmap=None,
    nfmt=".2f",
):
    p, q = M.shape
    dx, dy = w / q, h / p
    for j, k in enumerate(cols):
        mid(x + (j + 0.5) * dx, y - 6, k, fs, T, True, dx - 1)
    for i, r in enumerate(rows):
        end(x - 4, y + (i + 0.5) * dy, r, fs, T, False, rl)
        for j, v in enumerate(M[i]):
            m = diag and i == j
            col = ALT if m else dv(v, lim) if cmap is None else cmap(v)
            rect(x + j * dx, y + i * dy, dx, dy, col, "white", 0.65)
            lab = "—" if m else sig(v) if plus else format(v, nfmt).replace("-", "−")
            mid(
                x + (j + 0.5) * dx,
                y + (i + 0.5) * dy,
                lab,
                fs,
                txtcolor(col),
                False,
                dx - 1.7,
            )


def save():
    f.canvas.draw()
    r = f.canvas.get_renderer()
    boxes = []
    for o in txts:
        bbox = o.get_window_extent(r)
        a, b, c, d = bbox.extents / 2
        if a < 0 or b < 0 or c > W or d > H:
            notes.append("Edge " + o.get_text())
        if o.get_fontsize() < 5.75:
            notes.append("size " + o.get_text())
        boxes.append((a, b, c, d, o.get_text()))
    for (a, b, c, d, l), (e, g, h, i, m) in itertools.combinations(boxes, 2):
        if min(c, h) - max(a, e) > 0.6 and min(d, i) - max(b, g) > 1.15:
            notes.append("Text overlap " + l[:38] + " / " + m[:38])
    dest = PUB
    dest.mkdir(exist_ok=True, parents=True)
    TMP.mkdir(exist_ok=True, parents=True)
    f.savefig(TMP / (figid + ".png"), dpi=165)
    if "--full" in sys.argv:
        f.savefig(
            dest / (figid + ".pdf"),
            dpi=600,
            metadata={"Creator": "Scientific figures", "Title": figid},
        )
        f.savefig(
            dest / (figid + ".svg"),
            dpi=600,
            metadata={"Creator": "Scientific figures", "Title": figid},
        )
        f.savefig(dest / (figid + ".png"), dpi=360)
        f.savefig(
            dest / (figid + ".tif"), dpi=600, pil_kwargs={"compression": "tiff_lzw"}
        )
        with Image.open(dest / (figid + ".tif")) as im:
            rgb = im.convert("RGB")
        rgb.save(dest / (figid + ".tif"), dpi=(600, 600), compression="tiff_lzw")
    (TMP / (figid + ".qa")).write_text("\n".join(notes), encoding="utf8")
    print(figid, "ok" if not notes else notes[:8], flush=True)
    plt.close(f)


def alluvial(x, y, w, h, M, co, side=31, bar=7, gap=5):
    M = M.astype(float)
    left = M.sum(1)
    right = M.sum(0)
    scale = (h - 3 * gap) / M.sum()
    ul = np.cumsum(np.r_[0, left[:-1]]) * scale + np.arange(4) * gap + y
    ur = np.cumsum(np.r_[0, right[:-1]]) * scale + np.arange(4) * gap + y
    a = x + side
    b = x + w - side
    for i in range(4):
        rect(a - bar, ul[i], bar, left[i] * scale, C[i], z=2)
        rect(b, ur[i], bar, right[i] * scale, C[i], z=2)
        end(
            a - bar - 3,
            ul[i] + left[i] * scale / 2,
            f"P{i + 1} {left[i] / M.sum():.0%}",
            6.6,
            D[i],
            True,
        )
        text(
            b + bar + 3,
            ur[i] + right[i] * scale / 2,
            f"P{i + 1} {right[i] / M.sum():.0%}",
            6.6,
            "left",
            D[i],
            True,
        )
    pl = ul.copy()
    pr = ur.copy()
    for i in range(4):
        for j in range(4):
            if M[i, j] == 0:
                continue
            dy = M[i, j] * scale
            v = pl[i]
            u = pr[j]
            t = 0.48 * (b - a)
            verts = [
                (a, v),
                (a + t, v),
                (b - t, u),
                (b, u),
                (b, u + dy),
                (b - t, u + dy),
                (a + t, v + dy),
                (a, v + dy),
                (a, v),
            ]
            path = MP(verts, [MP.MOVETO, 4, 4, 4, 2, 4, 4, 4, 79])
            ax.add_patch(
                patches.PathPatch(
                    path, facecolor=C[i], edgecolor="none", alpha=0.38, zorder=1
                )
            )
            pl[i] += dy
            pr[j] += dy
