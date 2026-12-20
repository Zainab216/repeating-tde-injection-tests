"""Step 5. Paper figures from the v4 run (PNG at 300 dpi and PDF) in 04_Results/figures:
  Fig02 detection efficiency against false-alarm rate, all seven finders
  Fig03 recovered fraction against peak ratio and against delay, at 0.01 false flares per TDE-year
  Fig04 where the injected flares fall (covered, gap, after the data end) against delay
  Fig05 ATLAS light curves of AT2022czy (second flare in 2024) and AT2018mli (catalogue-name pitfall)
Colours: the validated categorical reference palette, first slots in fixed order (key finders first), and every
finder also has its own marker, so the figures still work in black-and-white print and for colour-blind readers."""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
PROC, RES = ROOT / "03_Processed", ROOT / "04_Results"
OUT = RES / "figures"
OUT.mkdir(exist_ok=True)
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK2, GRIDC, GREY = "#0b0b0b", "#52514e", "#e4e3df", "#b9b8b3"
ORDER = ["M1", "M3b", "M4b", "M4a", "M2a", "M2b", "M3a"]  # colour slots follow this order
LABEL = {"M1": "M1 threshold", "M2a": "M2a Bayesian Blocks", "M2b": "M2b Bayesian Blocks + HOP",
         "M3a": "M3a template scan", "M3b": "M3b template + peak check", "M4a": "M4a autoencoder",
         "M4b": "M4b neural-network classifier"}
COLOR = dict(zip(ORDER, SLOT))
MARK = dict(zip(ORDER, ["o", "s", "X", "P", "D", "^", "v"]))
FAR_REF = 0.01
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 9, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def year(mjd):
    return 2000 + (np.asarray(mjd, float) - 51544.5) / 365.25


def wilson(k, n, z=1.0):
    """68% Wilson interval of a fraction, in per cent."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h) * 100, (c + h) * 100


far = read(RES / "step3_far_curves.csv")
inj = read(RES / "injections_v4.csv")
cov = np.array([x["status"] == "covered" for x in inj])
ratio = np.array([float(x["ratio"]) for x in inj])
delay = np.array([float(x["delay_d"]) for x in inj]) / 365.25


def threshold(v, target=FAR_REF):
    for r in far:  # rows are in increasing threshold order, as 04_fair_comparison.py wrote them
        if r["method"] == v and float(r["far_per_tde_yr"]) <= target:
            return float(r["threshold"])
    return None


def recovered(v, thr):
    if v == "M1":
        return np.array([x[f"M1_k{int(thr)}"] == "1" for x in inj])
    si = np.array([float(x[f"{v}_inj"]) for x in inj])
    so = np.array([float(x[f"{v}_orig"]) for x in inj])
    return (si >= thr) & (so < thr)


# ------------------------------------------------------------------ Fig02 efficiency against false-alarm rate
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for v in ORDER:
    rows = [r for r in far if r["method"] == v and float(r["far_per_tde_yr"]) > 0]
    x = np.array([float(r["far_per_tde_yr"]) for r in rows])
    y = np.array([float(r["recovered_covered"]) for r in rows]) * 100
    o = np.argsort(x, kind="stable")
    x, y = x[o], np.maximum.accumulate(y[o])  # best recovery reachable at this false-alarm rate or below
    ax.step(x, y, where="post", color=COLOR[v], lw=1.6 if v in ORDER[:4] else 1.1, label=LABEL[v], zorder=3)
    ax.plot(x, y, ls="none", marker=MARK[v], ms=4, color=COLOR[v], markevery=max(1, len(x) // 6), zorder=4)
ax.axvline(FAR_REF, color=INK2, lw=0.8, ls=":", zorder=2)
ax.text(FAR_REF * 1.06, 3, "0.01 per TDE-year\n(about 6 false repeats\nin this sample)", color=INK2, fontsize=7.5)
ax.set_xscale("log")
ax.set_xlim(7e-4, 0.2)
ax.set_ylim(0, 70)
ax.set_xlabel("false flares per TDE per year (measured before each TDE)")
ax.set_ylabel("injected flares recovered (%)\n(only flares with data)")
ax.grid(axis="y", color=GRIDC, lw=0.6, zorder=0)
handles = [plt.Line2D([], [], color=COLOR[v], marker=MARK[v], ms=4, lw=1.6) for v in ORDER]
ax.legend(handles, [LABEL[v] for v in ORDER], loc="upper left", fontsize=7.5, ncol=2)
save(fig, "Fig02_efficiency_vs_false_alarms")

# ------------------------------------------------------------------ Fig03 recovery against ratio and delay
KEY = ORDER[:4]
ends = {}  # last point of each line in panel a, for direct labels that do not collide
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
rb = np.geomspace(0.03, 3, 9)
db = np.array([0.27, 1, 2, 3, 4, 6, 10])
for ax, xs, bins, logx, xlabel in ((axes[0], ratio, rb, True, "peak of injected flare / peak of main flare"),
                                   (axes[1], delay, db, False, "delay after the main peak (years)")):
    centers = np.sqrt(bins[:-1] * bins[1:]) if logx else 0.5 * (bins[:-1] + bins[1:])
    for v in KEY:
        r = recovered(v, threshold(v))
        frac, lo, hi = [], [], []
        for a, b in zip(bins[:-1], bins[1:]):
            s = cov & (xs >= a) & (xs < b)
            n, k = int(s.sum()), int(r[s].sum())
            frac.append(100 * k / n if n else np.nan)
            ci = wilson(k, n)
            lo.append(ci[0])
            hi.append(ci[1])
        frac, lo, hi = map(np.array, (frac, lo, hi))
        ax.errorbar(centers, frac, yerr=[frac - lo, hi - frac], color=COLOR[v], marker=MARK[v], ms=4, lw=1.6,
                    elinewidth=0.8, capsize=0, label=LABEL[v], zorder=3)
        if ax is axes[0]:
            ends[v] = (centers[-1], frac[-1])
    if logx:
        ax.set_xscale("log")
        ax.set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", color=GRIDC, lw=0.6, zorder=0)
    ax.set_ylim(0, 100)
ys = {}
for v in sorted(ends, key=lambda q: ends[q][1]):  # spread the labels at least 6 points apart, bottom up
    y = ends[v][1]
    if ys:
        y = max(y, max(ys.values()) + 6)
    ys[v] = y
for v, (x, y0) in ends.items():
    axes[0].annotate(v, (x, y0), xytext=(x * 1.12, ys[v]), textcoords="data", fontsize=7.5, color=INK,
                     va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5) if abs(ys[v] - y0) > 1 else None)
axes[0].set_ylabel("recovered (%)")
axes[0].set_title("a) by brightness of the repeat flare", loc="left", color=INK)
axes[1].set_title("b) by time after the main flare", loc="left", color=INK)
axes[1].legend(loc="upper right", fontsize=7.2)
fig.text(0.01, -0.04, "Thresholds give at most 0.01 false flares per TDE-year for every finder; only flares with at "
         "least 3 nights of ATLAS data count; bars are 68% intervals.", fontsize=7, color=INK2)
save(fig, "Fig03_recovery_vs_ratio_and_delay")

# ------------------------------------------------------------------ Fig04 where the injected flares fall
status = np.array([x["status"] for x in inj])
fig, ax = plt.subplots(figsize=(5.6, 2.6))
labels, left = [], None
cats = [("covered", "at least 3 nights of data", SLOT[0]), ("gap", "in a gap of the data", SLOT[1]),
        ("after_end", "after the last ATLAS night", GREY)]
bins = [(0.27, 1), (1, 2), (2, 4), (4, 6), (6, 10)]
ylab = [f"{a:g} to {b:g} yr" for a, b in bins]
shares = np.array([[np.mean(status[(delay >= a) & (delay < b)] == c) * 100 for c, _, _ in cats] for a, b in bins])
left = np.zeros(len(bins))
for j, (c, lab, col) in enumerate(cats):
    ax.barh(ylab, shares[:, j], left=left, color=col, edgecolor="white", lw=1.5, height=0.62, label=lab)
    for i, val in enumerate(shares[:, j]):
        if val >= 8:
            ax.text(left[i] + val / 2, i, f"{val:.0f}%", ha="center", va="center", fontsize=7.2,
                    color="white" if c == "covered" else INK)
    left += shares[:, j]
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("injected flares (%)")
ax.set_ylabel("delay after the main peak")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=7.2)
save(fig, "Fig04_where_injected_flares_fall")

# ------------------------------------------------------------------ Fig05 two light curves
tg = {r["name"]: r for r in read(PROC / "targets.csv")}
BAND = {"c": ("ATLAS c (cyan)", SLOT[0]), "o": ("ATLAS o (orange)", SLOT[1])}


def binned(m, f, e, width=20.0):
    edges = np.arange(m.min(), m.max() + width, width)
    k = np.digitize(m, edges)
    w = 1 / e ** 2
    sw, swf, cnt = np.bincount(k, w), np.bincount(k, w * f), np.bincount(k)
    idx = np.where(cnt >= 2)[0]
    return edges[idx - 1] + width / 2, swf[idx] / sw[idx], 1 / np.sqrt(sw[idx])


fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.4))
notes = {  # (MJD, text, text side of the line, height as a fraction of the top of the axis)
    "AT2022czy": [(59649.4, "TDE (2022)", "right", 0.55),
                  (60475.0, "second flare (2024),\nseen by all four ATLAS units", "left", 0.93)],
    "AT2018mli": [(58217.25, "2018: one ZTF point,\nwhich gave the TNS name", "left", 0.93),
                  (60307.5, "Dec 2023: spectrum\nshows a TDE\n(StarDestroyers,\nTNS report)", "left", 0.93)],
}
for ax, name, title in ((axes[0], "AT2022czy", "a) AT2022czy: a candidate second flare 2.3 years after the TDE"),
                        (axes[1], "AT2018mli", "b) AT2018mli: one TDE (2023) that only looks like a repeat")):
    r = tg[name]
    rows = read(PROC / "ATLAS_nightly" / f"{name}.csv")
    m = np.array([float(x["mjd"]) for x in rows])
    f = np.array([float(x["flux_uJy"]) for x in rows])
    e = np.array([float(x["err_uJy"]) for x in rows]) * float(r["err_scale"])
    band = np.array([x["filter"] for x in rows])
    for b in ("c", "o"):
        s = band == b
        x, y, dy = binned(m[s], f[s], e[s])
        ax.errorbar(year(x), y, yerr=dy, fmt="o", ms=3, color=BAND[b][1], elinewidth=0.7, capsize=0,
                    label=BAND[b][0], zorder=3)
    ax.axhline(0, color=INK2, lw=0.7, zorder=1)
    ymax = ax.get_ylim()[1]
    for t, txt, side, yf in notes[name]:
        ax.axvline(year(t), color=INK2, lw=0.8, ls="--", zorder=2)
        ax.text(year(t) + (0.12 if side == "left" else -0.08), ymax * yf, txt, fontsize=7.2, color=INK2,
                ha="left" if side == "left" else "right", va="top")
    ax.set_title(title, loc="left", color=INK)
    ax.set_ylabel("flux (\u00b5Jy), 20-day bins")
    ax.grid(axis="y", color=GRIDC, lw=0.6, zorder=0)
axes[1].set_xlabel("year")
axes[0].legend(loc="upper left", fontsize=7.2)
fig.tight_layout()
save(fig, "Fig05_AT2022czy_and_AT2018mli")


# ------------------------------------------------------------------ Fig01 the three published repeaters
def lc_panel(ax, name, title, marks):
    r = tg[name]
    rows = read(PROC / "ATLAS_nightly" / f"{name}.csv")
    m = np.array([float(x["mjd"]) for x in rows])
    f = np.array([float(x["flux_uJy"]) for x in rows])
    e = np.array([float(x["err_uJy"]) for x in rows]) * float(r["err_scale"])
    band = np.array([x["filter"] for x in rows])
    for b in ("c", "o"):
        s = band == b
        x, y, dy = binned(m[s], f[s], e[s])
        ax.errorbar(year(x), y, yerr=dy, fmt="o", ms=3, color=BAND[b][1], elinewidth=0.7, capsize=0,
                    label=BAND[b][0], zorder=3)
    ax.axhline(0, color=INK2, lw=0.7, zorder=1)
    ymax = ax.get_ylim()[1]
    peak = float(r["peak_mjd"])
    for dt, txt, side, yf in marks:
        t = peak + dt
        ax.axvline(year(t), color=INK2, lw=0.8, ls="--", zorder=2)
        ax.text(year(t) + (0.12 if side == "left" else -0.08), ymax * yf, txt, fontsize=7.2, color=INK2,
                ha="left" if side == "left" else "right", va="top")
    ax.set_title(title, loc="left", color=INK)
    ax.set_ylabel("flux (µJy)")
    ax.grid(axis="y", color=GRIDC, lw=0.6, zorder=0)


fig, axes = plt.subplots(3, 1, figsize=(7.0, 7.2))
lc_panel(axes[0], "AT2018fyk", "a) AT2018fyk", [(0, "main flare (2018)", "right", 0.93),
                                                (1387, "rebrightening (2022),\nfound by our search", "left", 0.93)])
lc_panel(axes[1], "AT2020vdq", "b) AT2020vdq", [(0, "main flare (2020),\nfaint in ATLAS", "right", 0.93),
                                                (951, "second flare (2023)", "left", 0.93)])
lc_panel(axes[2], "AT2022dbl", "c) AT2022dbl", [(0, "main flare (2022)", "right", 0.93),
                                                (714, "second flare (2024)", "left", 0.93)])
axes[2].set_xlabel("year")
axes[1].legend(loc="upper left", fontsize=7.2)  # panel b has empty space there; in panel a it hid a label
fig.text(0.01, -0.01, "ATLAS forced photometry in 20-day bins; dashed lines mark the main flare and the published "
         "repeat flare found by our search.", fontsize=7, color=INK2)
fig.tight_layout()
save(fig, "Fig01_published_repeaters")

# ------------------------------------------------------------------ Fig06 CRTS look-back: flares years before the TDE
PHOT = ROOT / "01_Data" / "TDECat_github" / "Section_2_Photometry" / "Optical_and_Infrared"
CRTS_COL = SLOT[2]


def crts_excess(name):
    """CRTS(CL) nightly flux minus the median, as in 08_crts_lookback.py (all nights, for display)."""
    with (PHOT / f"target_{name}_photometry.csv").open(encoding="utf-8", errors="replace") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter=";") if r.get("Filter") == "CRTS(CL)"]
    m, mag, dm = [], [], []
    for r in rows:
        try:
            a, b, c = float(r["MJD"]), float(r["Magnitude"]), float(r["Error"])
        except (TypeError, ValueError):
            continue
        if 0 < c < 0.5:
            m.append(a)
            mag.append(b)
            dm.append(c)
    m, mag, dm = map(np.array, (m, mag, dm))
    f = 10 ** (-0.4 * (mag - 23.9))
    e = 0.4 * np.log(10) * f * dm
    return m, f - np.median(f), e


fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.2))
for ax, name, title, marks in (
        (axes[0], "AT2024pvu", "a) AT2024pvu: a flare in CRTS about 18 years before the TDE",
         [(-17.91 * 365.25, "earlier flare (2006), CRTS", "left", 0.93), (0, "TDE (2024), ATLAS", "right", 0.93)]),
        (axes[1], "AT2019azh", "b) AT2019azh: a CRTS flare 13.5 years before (6 sigma), just below our threshold",
         [(-13.49 * 365.25, "earlier flare (2005), CRTS", "left", 0.93), (0, "TDE (2019)", "right", 0.93)])):
    r = tg[name]
    m, x, e = crts_excess(name)
    xb, yb, eb = binned(m, x, e, width=30.0)
    ax.errorbar(year(xb), yb, yerr=eb, fmt="D", ms=3, color=CRTS_COL, elinewidth=0.7, capsize=0,
                label="CRTS, 30-day bins (host subtracted)", zorder=3)
    rows = read(PROC / "ATLAS_nightly" / f"{name}.csv")
    ma = np.array([float(q["mjd"]) for q in rows])
    fa = np.array([float(q["flux_uJy"]) for q in rows])
    ea = np.array([float(q["err_uJy"]) for q in rows]) * float(r["err_scale"])
    band = np.array([q["filter"] for q in rows])
    for b in ("c", "o"):
        s = band == b
        xa, ya, dya = binned(ma[s], fa[s], ea[s])
        ax.errorbar(year(xa), ya, yerr=dya, fmt="o", ms=3, color=BAND[b][1], elinewidth=0.7, capsize=0,
                    label=BAND[b][0] + ", 20-day bins", zorder=3)
    ax.axhline(0, color=INK2, lw=0.7, zorder=1)
    ymax = ax.get_ylim()[1]
    peak = float(r["peak_mjd"])
    for dt, txt, side, yf in marks:
        ax.axvline(year(peak + dt), color=INK2, lw=0.8, ls="--", zorder=2)
        ax.text(year(peak + dt) + (0.15 if side == "left" else -0.15), ymax * yf, txt, fontsize=7.2, color=INK2,
                ha="left" if side == "left" else "right", va="top")
    ax.set_title(title, loc="left", color=INK)
    ax.set_ylabel("flux excess (µJy)")
    ax.grid(axis="y", color=GRIDC, lw=0.6, zorder=0)
axes[1].set_xlabel("year")
axes[1].legend(loc="upper center", fontsize=7.2, ncol=3, bbox_to_anchor=(0.5, -0.22))
fig.tight_layout()
save(fig, "Fig06_CRTS_lookback")
