"""Step 19. Supplementary Fig. S2 (added 20 Dec 2026; Fig. S1 until the injection examples of step 21 came first): ATLAS light curves of the flagged TDEs of Table 4 that have no
figure in the paper (AT2020afhd, AT2024mvz, AT2018iih, AT2019qiz) and of AT2026dta (Section 4.6), so that the vetting
described in the text can be checked by eye. 20-day bins of the c and o nights, the main peak (dashed) and the two
changes of the ATLAS reference images (dotted, MJD 58417 and 58882). The y axis of AT2019qiz is cut so that the low
excesses and dips can be seen; its main flare is off the scale.
Output: 04_Results/figures/FigS2_vetting_light_curves.png and .pdf"""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
PROC, OUT = ROOT / "03_Processed", ROOT / "04_Results" / "figures"
INK, INK2, GRIDC = "#0b0b0b", "#52514e", "#e4e3df"
BAND = {"c": ("ATLAS c (cyan)", "#2a78d6"), "o": ("ATLAS o (orange)", "#eb6834")}
REF_CHANGES = (58417.0, 58882.0)
PANELS = [("AT2020afhd", None), ("AT2024mvz", None), ("AT2018iih", None), ("AT2019qiz", (-150.0, 250.0)),
          ("AT2026dta", None)]
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 9, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def year(mjd):
    return 2000 + (np.asarray(mjd, float) - 51544.5) / 365.25


def binned(m, f, e, width=20.0):
    edges = np.arange(m.min(), m.max() + width, width)
    k = np.digitize(m, edges)
    w = 1 / e ** 2
    sw, swf, cnt = np.bincount(k, w), np.bincount(k, w * f), np.bincount(k)
    idx = np.where(cnt >= 2)[0]
    return edges[idx - 1] + width / 2, swf[idx] / sw[idx], 1 / np.sqrt(sw[idx])


tg = {r["name"]: r for r in read(PROC / "targets.csv")}
fig, axes = plt.subplots(len(PANELS), 1, figsize=(7.0, 9.8), sharex=True)
for i, (ax, (name, ylim)) in enumerate(zip(axes, PANELS)):
    r = tg[name]
    rows = read(PROC / "ATLAS_nightly" / f"{name}.csv")
    m = np.array([float(x["mjd"]) for x in rows])
    f = np.array([float(x["flux_uJy"]) for x in rows])
    e = np.array([float(x["err_uJy"]) for x in rows]) * float(r["err_scale"])
    band = np.array([x["filter"] for x in rows])
    for b in ("c", "o"):
        s = band == b
        x, y, dy = binned(m[s], f[s], e[s])
        ax.errorbar(year(x), y, yerr=dy, fmt="o", ms=2.6, color=BAND[b][1], elinewidth=0.6, capsize=0,
                    label=BAND[b][0], zorder=3)
    ax.axhline(0, color=INK2, lw=0.7, zorder=1)
    if ylim:
        ax.set_ylim(*ylim)
    peak = float(r["peak_mjd"])
    ax.axvline(year(peak), color=INK2, lw=0.8, ls="--", zorder=2)
    if ylim:
        ax.text(year(peak) + 0.08, ylim[1] * 0.97, "main flare off the scale", fontsize=7, color=INK2, va="top")
    for t in REF_CHANGES:
        ax.axvline(year(t), color=INK2, lw=0.8, ls=":", zorder=2)
    ax.set_title(f"{chr(97 + i)}) {name}", loc="left", color=INK)
    ax.set_ylabel("flux (\u00b5Jy)")
    ax.grid(axis="y", color=GRIDC, lw=0.6, zorder=0)
axes[-1].set_xlabel("year")
axes[0].legend(loc="upper left", fontsize=7.2)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FigS2_vetting_light_curves.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved", OUT / "FigS2_vetting_light_curves.png")
