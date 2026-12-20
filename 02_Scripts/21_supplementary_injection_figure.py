"""Step 21. Supplementary Fig. S1 (added 20 Dec 2026): how one injection test works, shown with three real injections
of the main run (injections_v4.csv) in one TDE: (b) a covered repeat that M3b recovers at 0.01 false flares per
TDE-year, (c) a covered but faint repeat that it misses, (d) a repeat that peaks after the last ATLAS night. Panel (a)
is the whole light curve with the three injected peaks marked. Nothing is recomputed: the flare is rebuilt from the
stored draws with the formula of Eq. (1) (flare() of 03_injection_scores.py), and the outcome is the stored score
against the stored threshold, with the recovery rule of Section 3.4 (score >= threshold in the injected light curve
and below it in the original one, within W = max(60 d, 2 tau)).
The TDE is chosen automatically: not in Table 4 and not a published repeater, main flare detected, and the most
covered injections among the TDEs that have all three cases.
Output: 04_Results/figures/FigS1_injection_examples.png and .pdf"""
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
PROC, RES = ROOT / "03_Processed", ROOT / "04_Results"
OUT = RES / "figures"
INK, INK2, GRIDC, WIN = "#0b0b0b", "#52514e", "#e4e3df", "#dcdad4"
BAND = {"c": ("ATLAS c (cyan)", "#2a78d6"), "o": ("ATLAS o (orange)", "#eb6834")}
SKIP = {"AT2018fyk", "AT2020vdq", "AT2022dbl", "AT2022czy", "AT2020afhd", "AT2018mli", "AT2024mvz", "AT2018iih",
        "AT2019qiz", "AT2026dta", "AT2024pvu", "AT2019azh"}
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 9, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def year(mjd):
    return 2000 + (np.asarray(mjd, float) - 51544.5) / 365.25


def flare(t, tp, sr, td):  # Eq. (1), as in 03_injection_scores.py
    x = t - tp
    return np.where(x < 0, np.exp(-0.5 * (np.minimum(x, 0) / sr) ** 2), np.exp(-np.maximum(x, 0) / td))


def binned(m, f, e, width=20.0):
    edges = np.arange(m.min(), m.max() + width, width)
    k = np.digitize(m, edges)
    w = 1 / e ** 2
    sw, swf, cnt = np.bincount(k, w), np.bincount(k, w * f), np.bincount(k)
    idx = np.where(cnt >= 2)[0]
    return edges[idx - 1] + width / 2, swf[idx] / sw[idx], 1 / np.sqrt(sw[idx])


N = json.loads((RES / "paper_numbers.json").read_text(encoding="utf-8"))
THR = float(N["thr_M3b_001"])
tg = {r["name"]: r for r in read(PROC / "targets.csv")}
inj = read(RES / "injections_v4.csv")


def found(x):
    return float(x["M3b_inj"]) >= THR and float(x["M3b_orig"]) < THR


by = {}
for x in inj:
    by.setdefault(x["name"], []).append(x)
# a clean example: no feature in the original light curve that scores even half the M3b threshold after the first year
busy = {e["name"] for e in read(RES / "original_events_v4.csv")
        if e["method"] == "M3b" and float(e["days_from_peak"]) > 365 and float(e["score"]) >= 0.5 * THR}
best = None
for name, xs in by.items():
    if name in SKIP or name in busy:
        continue
    cov = [x for x in xs if x["status"] == "covered" and float(x["M3b_orig"]) == 0]
    a = [x for x in cov if found(x) and 0.25 <= float(x["ratio"]) <= 0.6 and float(x["delay_d"]) > 365
         and int(x["nights_on_flare"]) >= 8]
    b = [x for x in cov if not found(x) and 0.05 <= float(x["ratio"]) <= 0.1 and float(x["delay_d"]) > 365
         and int(x["nights_on_flare"]) >= 8]
    c = [x for x in xs if x["status"] == "after_end" and float(x["ratio"]) >= 0.25]
    if a and b and c and (best is None or len(cov) > best[1]):
        best = (name, len(cov), a, b, c)
name, ncov, A, B, C = best
pick = [max(A, key=lambda x: int(x["nights_on_flare"])), max(B, key=lambda x: int(x["nights_on_flare"])),
        min(C, key=lambda x: float(x["delay_d"]))]
r = tg[name]
peak, sc = float(r["peak_mjd"]), float(r["err_scale"])
rows = read(PROC / "ATLAS_nightly" / f"{name}.csv")
m = np.array([float(x["mjd"]) for x in rows])
f = np.array([float(x["flux_uJy"]) for x in rows])
e = np.array([float(x["err_uJy"]) for x in rows]) * sc
band = np.array([x["filter"] for x in rows])
last = m.max()
print(f"TDE {name}: {ncov} covered injections of {len(by[name])}; main peak MJD {peak:.1f}; last night MJD {last:.1f}; "
      f"M3b threshold {THR:.2f}")

fig = plt.figure(figsize=(7.0, 8.6))
gs = fig.add_gridspec(4, 1, height_ratios=[1.15, 1, 1, 1], hspace=0.62)
ax0 = fig.add_subplot(gs[0])
for bnd in ("c", "o"):
    s = band == bnd
    xb, yb, eb = binned(m[s], f[s], e[s])
    ax0.errorbar(year(xb), yb, yerr=eb, fmt="o", ms=2.4, color=BAND[bnd][1], elinewidth=0.6, capsize=0,
                 label=BAND[bnd][0], zorder=3)
ax0.axhline(0, color=INK2, lw=0.7, zorder=1)
ax0.axvline(year(peak), color=INK2, lw=0.8, ls="--", zorder=2)
ax0.axvline(year(last), color=INK2, lw=0.8, ls=":", zorder=2)
top = ax0.get_ylim()[1]
for lab, x in zip("bcd", pick):
    tp = peak + float(x["delay_d"])
    ax0.annotate(lab, (year(tp), 0), xytext=(year(tp), top * 0.55), ha="center", fontsize=8.5, color=INK,
                 arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
ax0.set_title(f"a) {name}: whole ATLAS light curve and the three injected peaks", loc="left", color=INK)
ax0.set_ylabel("flux (\u00b5Jy)")
ax0.set_xlabel("year")
ax0.grid(axis="y", color=GRIDC, lw=0.6, zorder=0)
ax0.legend(loc="upper left", fontsize=7.2)
ylo, yhi = ax0.get_ylim()
ax0.set_ylim(ylo, yhi + 0.3 * (yhi - ylo))  # headroom so that the legend sits above every data point

titles = ["b) covered repeat, recovered by M3b", "c) covered but faint repeat, missed by M3b",
          "d) repeat that peaks after the last ATLAS night"]
for i, (x, ttl) in enumerate(zip(pick, titles)):
    ax = fig.add_subplot(gs[i + 1])
    tp, amp = peak + float(x["delay_d"]), float(x["amp_uJy"])
    sr, td = float(x["rise_d"]), float(x["decline_d"])
    w = max(60.0, 2 * td)
    lo, hi = (tp - 250, tp + max(350, 4 * td)) if i < 2 else (last - 400, tp + max(250, 3 * td))
    s = (m > lo) & (m < hi)
    fi = f + amp * flare(m, tp, sr, td)
    ax.axvspan(year(tp - w), year(tp + w), color=WIN, lw=0, zorder=0)
    for bnd in ("c", "o"):
        sb = s & (band == bnd)
        ax.errorbar(year(m[sb]), fi[sb], yerr=e[sb], fmt="o", ms=2.0, color=BAND[bnd][1], elinewidth=0.5,
                    capsize=0, alpha=0.85, zorder=3)
    tt = np.linspace(lo, hi, 800)
    ax.plot(year(tt), amp * flare(tt, tp, sr, td), color=INK, lw=1.1, zorder=4)
    ax.axhline(0, color=INK2, lw=0.7, zorder=1)
    # y range from the bulk of the nights and the injected peak; a few nights with large errors fall outside
    sig = float(np.median(e[s]))
    y0, y1 = min(np.percentile(fi[s], 2), -3 * sig), max(np.percentile(fi[s], 98), 1.25 * amp)
    ax.set_ylim(y0 - 0.1 * (y1 - y0), y1 + 0.55 * (y1 - y0))
    print(f"   y range {ax.get_ylim()[0]:.0f} to {ax.get_ylim()[1]:.0f} uJy; nights outside it: "
          f"{int(np.sum(s & ((fi < ax.get_ylim()[0]) | (fi > ax.get_ylim()[1]))))} of {int(s.sum())}")
    if i == 2:
        ax.axvline(year(last), color=INK2, lw=0.8, ls=":", zorder=2)
        ax.text(year(last) + 0.02, 0.5, "last ATLAS night", transform=ax.get_xaxis_transform(), fontsize=7,
                color=INK2, rotation=90, va="center")
    sco = float(x["M3b_inj"])
    note = (f"R = {float(x['ratio']):.2f}, A = {amp:.0f} \u00b5Jy, {int(x['nights_on_flare'])} nights on the flare\n"
            + (f"M3b score {sco:.0f} \u2265 threshold {THR:.1f}: recovered" if i == 0 else
               f"M3b score {sco:.0f} < threshold {THR:.1f}: missed" if i == 1 else
               "no nights on the flare: cannot be recovered"))
    ax.text(0.01, 0.96, note, transform=ax.transAxes, fontsize=7.2, color=INK, va="top")
    ax.set_xlim(year(lo), year(hi))
    ax.set_title(ttl, loc="left", color=INK)
    ax.set_ylabel("flux (\u00b5Jy)")
    ax.grid(axis="y", color=GRIDC, lw=0.6, zorder=0)
    print(f"{ttl[:2]} delay {float(x['delay_d']):.0f} d, R {float(x['ratio']):.3f}, A {amp:.1f} uJy, rise {sr} d, "
          f"decline {td} d, W {w:.0f} d, nights {x['nights_on_flare']}, status {x['status']}, M3b {sco:.1f} "
          f"(orig {float(x['M3b_orig']):.1f}), M1 at k=4: {x['M1_k4']}")
fig.axes[-1].set_xlabel("year")
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FigS1_injection_examples.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
# the caption in make_supplementary.py takes the TDE and the peak ratios from here, so it cannot go stale
(RES / "figS1_injection_examples.json").write_text(json.dumps(
    {"name": name, "thr_M3b_001": THR, "panels": [{k: x[k] for k in ("delay_d", "ratio", "amp_uJy", "status",
                                                                       "M3b_inj", "M3b_orig")} for x in pick]},
    indent=1), encoding="utf-8")
print("saved", OUT / "FigS1_injection_examples.png")
