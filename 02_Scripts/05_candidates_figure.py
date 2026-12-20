"""Step 4a. Look at the repeat candidates by eye: 20-day binned ATLAS light curves with the flares the finders
report in the ORIGINAL data, at the thresholds for FAR 0.01 per TDE-year (from 04_Results/step3_summary.txt).
Output: 04_Results/Fig02_candidates.png and a printed list of the flares."""
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
PROC, RES = ROOT / "03_Processed", ROOT / "04_Results"
NAMES = ["AT2018mli", "AT2020afhd", "AT2022czy", "AT2026dta", "AT2018iih", "AT2024mvz"]
THR = {"M1_k4": 4.0, "M2a": 10.82, "M2b": 10.82, "M3a": 83.64, "M3b": 48.23}  # FAR 0.01 thresholds
ROWS = ["M1_k4", "M2a", "M2b", "M3a", "M3b"]
COL = {"c": "#2a78d6", "o": "#eb6834"}  # categorical slots 1 and 2
INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
BIN = 20.0


def year(mjd):
    return 2000 + (np.asarray(mjd, float) - 51544.5) / 365.25


def binned(m, f, e):
    edges = np.arange(m.min(), m.max() + BIN, BIN)
    k = np.digitize(m, edges)
    w = 1 / e ** 2
    sw, swf, cnt = np.bincount(k, w), np.bincount(k, w * f), np.bincount(k)
    idx = np.where(cnt >= 2)[0]
    return edges[idx - 1] + BIN / 2, swf[idx] / sw[idx], 1 / np.sqrt(sw[idx])


with (PROC / "targets.csv").open(encoding="utf-8") as fh:
    tg = {r["name"]: r for r in csv.DictReader(fh)}
with (RES / "original_events_v3.csv").open(encoding="utf-8") as fh:
    ev = [r for r in csv.DictReader(fh) if r["name"] in NAMES and r["method"] in THR
          and float(r["score"]) >= THR[r["method"]]]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2})
fig, axes = plt.subplots(3, 2, figsize=(13, 10.5), facecolor=SURF)
for i, (ax, n) in enumerate(zip(axes.flat, NAMES)):
    r = tg[n]
    peak, fpk, scale = float(r["peak_mjd"]), float(r["peak_flux_uJy"]), float(r["err_scale"])
    with (PROC / "ATLAS_nightly" / f"{n}.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    m = np.array([float(x["mjd"]) for x in rows])
    f = np.array([float(x["flux_uJy"]) for x in rows])
    e = np.array([float(x["err_uJy"]) for x in rows]) * scale
    band = np.array([x["filter"] for x in rows])
    ax.set_facecolor(SURF)
    out_vals, errs = [], []
    for b in ("c", "o"):
        s = band == b
        if s.sum() < 5:
            continue
        x, y, dy = binned(m[s], f[s], e[s])
        ax.errorbar(year(x), y, yerr=dy, fmt="o", ms=3.5, color=COL[b], elinewidth=0.8, capsize=0,
                    label=f"ATLAS {b} band, {BIN:.0f}-day bins" if i == 0 else None, zorder=3)
        far_from_peak = (x < peak - 60) | (x > peak + 150)
        out_vals += list(y[far_from_peak])
        errs += list(dy)
    med = float(np.median(errs))
    lo = min(min(out_vals) - 2 * med, -3 * med)
    hi = max(max(out_vals), 0) * 1.25 + 3 * med
    top = hi + (hi - lo) * 0.55  # room for the flare rows
    ax.set_ylim(lo, top)
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax.axvline(year(peak), color=INK2, lw=1, ls="--", zorder=2)
    ax.axvline(year(peak - 200), color=INK2, lw=0.8, ls=":", zorder=2)
    if fpk > hi:
        ax.annotate(f"main peak {fpk:.0f} uJy (off scale)", (year(peak), hi), xytext=(4, -10),
                    textcoords="offset points", color=INK2, fontsize=8)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for j, meth in enumerate(ROWS):
        yy = 0.95 - j * 0.065
        ax.text(0.005, yy, meth.replace("_k4", ""), transform=ax.transAxes, fontsize=7.5, color=INK2, va="center")
        ts = [float(x["t_event"]) for x in ev if x["name"] == n and x["method"] == meth]
        if ts:
            ax.plot(year(ts), [yy] * len(ts), "v", ms=6, color=INK, transform=tr, zorder=4)
    z = r["z"]
    ax.set_title(f"{n}   z = {z},  main peak {fpk:.0f} uJy at {year(peak):.2f}", color=INK, fontsize=10,
                 loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if i % 2 == 0:
        ax.set_ylabel("flux (uJy)")
    if i >= 4:
        ax.set_xlabel("year")
fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
fig.text(0.5, 0.005, "triangles = flares reported by each finder (thresholds for 0.01 false flares per TDE-year); "
         "dashed = main peak; dotted = start of the pre-TDE test window (200 d before)", ha="center",
         color=INK2, fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 1))
out = RES / "Fig02_candidates.png"
fig.savefig(out, dpi=130, facecolor=SURF)
print(f"saved {out}")
for n in NAMES:
    print(f"\n{n}:")
    for meth in ROWS:
        xs = [x for x in ev if x["name"] == n and x["method"] == meth]
        print(f"  {meth:6s} " + "; ".join(f"{float(x['days_from_peak']):+.0f} d ({year(float(x['t_event'])):.2f}, "
                                          f"score {float(x['score']):.1f})" for x in xs))
