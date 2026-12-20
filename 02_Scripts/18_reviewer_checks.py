"""Step 18. Checks added after a referee-style reading of the manuscript (20 Dec 2026). Runs in about a minute.
  A  Discrete thresholds. The thresholds lie on grids, so the finders reach different numbers of false flares at a
     target FAR. (i) M3b held to fewer false flares than any other finder at FAR 0.01; (ii) thresholds placed exactly
     at the allowed number of false flares (every finder except M1, whose k is an integer).
  B  Post-peak false flags. Flags in the original light curves more than 1 yr after the main peak at FAR 0.01 that
     are not one of the real flares of Table 4, against the number the pre-TDE calibration predicts.
  C  Photon noise. Nightly errors on the nights of the main peak against those of the baseline nights.
  D  CRTS. Recovery of covered flares 5 to 19 yr before the TDE for M1 and M3b, with one decimal.
  E  Software versions used for the paper.
Outputs: 04_Results/reviewer_checks.json and reviewer_checks.txt (merged by paper_numbers.py with the prefix rv_)."""
import csv
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
PROC, RES = ROOT / "03_Processed", ROOT / "04_Results"
K1 = (3, 4, 5, 6, 7, 8, 10, 15)
GRID = np.unique(np.round(np.r_[np.arange(0.5, 10, 0.5), np.geomspace(10, 5000, 80)], 2))
GRID_M4B = np.round(np.arange(0.25, 12.01, 0.25), 2)
METHODS = ("M1", "M2a", "M2b", "M3a", "M3b", "M4a", "M4b")
TARGETS = {"003": 0.03, "001": 0.01, "0003": 0.003}
PRE_GAP, POST_START = 200.0, 100.0
# epochs (days after the main ATLAS peak) of the real flares in Table 4; a flag inside one of them is a real flare
REAL = {"AT2018fyk": (1187, 1587), "AT2020vdq": (755, 1155), "AT2022czy": (626, 1026), "AT2022dbl": (516, 916),
        "AT2020afhd": (1100, 1500), "AT2018mli": (1800, 2200)}
OUT, lines = {}, []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


inj = read(RES / "injections_v4.csv")
orig = read(RES / "original_events_v4.csv")
win = read(RES / "tde_windows_v4.csv")
pre_yr = sum(max(0.0, float(w["peak_mjd"]) - PRE_GAP - float(w["first_mjd"])) for w in win) / 365.25
post_yr = sum(max(0.0, float(w["last_mjd"]) - float(w["peak_mjd"]) - POST_START) for w in win) / 365.25
cov = np.array([x["status"] == "covered" for x in inj])
pre = {}
for o in orig:
    if float(o["days_from_peak"]) < -PRE_GAP:
        pre.setdefault(o["method"], []).append(float(o["score"]))
pre = {k: np.array(v) for k, v in pre.items()}
si = {v: np.array([float(x[f"{v}_inj"]) for x in inj]) for v in METHODS if v != "M1"}
so = {v: np.array([float(x[f"{v}_orig"]) for x in inj]) for v in METHODS if v != "M1"}


def nfalse(v, thr):
    if v == "M1":
        return len(pre.get(f"M1_k{int(thr)}", []))
    return int((pre.get(v, np.array([])) >= thr).sum())


def rec_cov(v, thr):
    if v == "M1":
        return float(np.mean([x[f"M1_k{int(thr)}"] == "1" for x, c in zip(inj, cov) if c])) * 100
    return float(((si[v] >= thr) & (so[v] < thr))[cov].mean()) * 100


def matched(v, target):
    for thr in (K1 if v == "M1" else (GRID_M4B if v == "M4b" else GRID)):
        if nfalse(v, thr) / pre_yr <= target:
            return thr
    return None


say(f"STEP 18: referee-style checks. Pre-TDE data {pre_yr:.1f} TDE-years, post-peak search {post_yr:.1f} TDE-years.")
# ------------------------------------------------------------------ A. discrete thresholds
say("\nA. Thresholds on grids (as in the paper) and placed exactly at the allowed number of false flares:")
thr001 = {v: matched(v, 0.01) for v in METHODS}
nf001 = {v: nfalse(v, thr001[v]) for v in METHODS}
cap = min(nf001[v] for v in METHODS if v != "M3b")
best = None
for thr in GRID:
    if nfalse("M3b", thr) < cap:
        best = thr
        break
OUT.update(m3b_cap_thr=float(best), m3b_cap_nfalse=nfalse("M3b", best), m3b_cap_rec=round(rec_cov("M3b", best), 1),
           others_min_nfalse_001=cap)
say(f"  (i) other finders reach at least {cap} false flares at FAR 0.01; M3b held below that (threshold {best:g}, "
    f"{nfalse('M3b', best)} false flares) recovers {rec_cov('M3b', best):.1f}% of the covered flares")
for v in METHODS:
    if v == "M1":
        continue
    sc = np.sort(pre[v])[::-1]
    parts = []
    for tag, t in TARGETS.items():
        nmax = int(np.floor(t * pre_yr + 1e-9))
        thr = float(np.nextafter(sc[nmax], np.inf)) if nmax < len(sc) else 0.0
        OUT[f"exact_{v}_{tag}"] = round(rec_cov(v, thr), 1)
        OUT[f"exact_{v}_{tag}_nfalse"] = nfalse(v, thr)
        OUT[f"exact_{v}_{tag}_thr"] = round(thr, 3)
        parts.append(f"FAR {t:g}: {nfalse(v, thr)} false, {rec_cov(v, thr):.1f}% (grid: "
                     f"{nfalse(v, matched(v, t))} false, {rec_cov(v, matched(v, t)):.1f}%)")
    say(f"  (ii) {v}: " + "; ".join(parts))

# ------------------------------------------------------------------ B. post-peak false flags after vetting
say(f"\nB. Flags more than 1 yr after the main peak at FAR 0.01; real flares = {', '.join(REAL)} (Table 4):")
OUT["post_expected"] = round(0.01 * post_yr, 1)
for v in METHODS:
    key = f"M1_k{int(thr001[v])}" if v == "M1" else v
    ev = [(o["name"], float(o["days_from_peak"])) for o in orig if o["method"] == key
          and float(o["days_from_peak"]) > 365 and (v == "M1" or float(o["score"]) >= thr001[v])]
    real = [(n, d) for n, d in ev if n in REAL and REAL[n][0] <= d <= REAL[n][1]]
    false = [(n, d) for n, d in ev if (n, d) not in real]
    OUT[f"post_total_{v}"], OUT[f"post_real_{v}"], OUT[f"post_false_{v}"] = len(ev), len(real), len(false)
    say(f"  {v}: {len(ev)} flags, {len(real)} on real flares, {len(false)} not: "
        + ", ".join(f"{n} {d:.0f}" for n, d in sorted(false)))
say(f"  expected from the pre-TDE calibration: {OUT['post_expected']} per finder")

# ------------------------------------------------------------------ C. photon noise of the source
tg = {r["name"]: r for r in read(PROC / "targets.csv")}
rat, snr = [], []
for w in win:
    if w["main_ok"] != "1":
        continue
    r = tg[w["name"]]
    pk = float(r["peak_mjd"])
    rows = read(PROC / "ATLAS_nightly" / f"{w['name']}.csv")
    m = np.array([float(x["mjd"]) for x in rows])
    e = np.array([float(x["err_uJy"]) for x in rows])
    near = (m > pk - 15) & (m < pk + 30)
    base = (m < pk - 100) | (m > pk + 365)
    if near.sum() >= 3 and base.sum() >= 20:
        rat.append(np.median(e[near]) / np.median(e[base]))
        snr.append(float(r["peak_flux_uJy"]) / np.median(e[base]))
rat = np.array(rat)
OUT.update(pn_n=len(rat), pn_med=round(float(np.median(rat)), 2), pn_lo=round(float(np.percentile(rat, 16)), 2),
           pn_hi=round(float(np.percentile(rat, 84)), 2), pk_snr_med=round(float(np.median(snr)), 1))
say(f"\nC. Photon noise: in {len(rat)} TDEs the nightly errors from 15 d before to 30 d after the main peak are a median "
    f"{OUT['pn_med']} times those of the baseline nights (16 to 84%: {OUT['pn_lo']} to {OUT['pn_hi']}); the main "
    f"peak is a median {OUT['pk_snr_med']} times the baseline nightly error")

# ------------------------------------------------------------------ D. CRTS recovery of covered flares
ci = read(RES / "crts_injections.csv")
cs = (RES / "crts_summary.txt").read_text(encoding="utf-8")
block = cs.split("At most 0.01 false")[1].split("\n\n")[0]
cthr = {v: float(re.search(rf"^\s+{v}\s+([\d.]+)", block, re.M)[1]) for v in ("M1", "M3b")}
cst = np.array([x["status"] for x in ci])
cdel = np.array([float(x["delay_yr"]) for x in ci])
crec = {"M1": np.array([x[f"M1_k{int(cthr['M1'])}"] == "1" for x in ci]),
        "M3b": np.array([float(x["M3b_inj"]) >= cthr["M3b"] and float(x["M3b_orig"]) < cthr["M3b"] for x in ci])}
for v in ("M1", "M3b"):
    OUT[f"crts_cov519_{v}"] = round(float(crec[v][(cst == "covered") & (cdel >= 5)].mean()) * 100, 1)
    OUT[f"crts_cov_all_{v}"] = round(float(crec[v][cst == "covered"].mean()) * 100, 1)
say(f"\nD. CRTS at FAR 0.01 (M1 k = {cthr['M1']:g}, M3b {cthr['M3b']:g}): covered flares recovered 5 to 19 yr before: "
    f"M1 {OUT['crts_cov519_M1']}%, M3b {OUT['crts_cov519_M3b']}%; 1 to 19 yr: M1 {OUT['crts_cov_all_M1']}%, "
    f"M3b {OUT['crts_cov_all_M3b']}%")

# ------------------------------------------------------------------ E. software versions
import astropy, matplotlib, scipy, sklearn  # noqa: E401,E402
OUT.update(ver_python=platform.python_version(), ver_numpy=np.__version__, ver_scipy=scipy.__version__,
           ver_astropy=astropy.__version__, ver_sklearn=sklearn.__version__, ver_matplotlib=matplotlib.__version__)
say("\nE. Versions: " + ", ".join(f"{k[4:]} {v}" for k, v in OUT.items() if k.startswith("ver_")))

(RES / "reviewer_checks.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
(RES / "reviewer_checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
