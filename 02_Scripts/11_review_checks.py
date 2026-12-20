"""Step 10. Checks a referee of a methods journal would ask for (mock referee report, Part 2 of
REVIEW_RISK_CHECK_2026-12-01.md). Reads the v4 tables and the processed ATLAS curves; runs in about a minute.
  C3  Are the differences between the finders real? A bootstrap over TDEs (1000 resamples) re-derives every
      threshold at the same false-alarm rate from the resampled pre-TDE data and recomputes the recovery, which
      gives 68 % intervals for each finder and for each difference. A paired test is added, because all finders
      see the same injected flares (exact binomial test on the flares only one of the two finders recovers).
  B3  The repeat fraction f under a second prior: repeats like the published ones, 1 to 4 yr after the main
      flare and at least 0.3 of its peak.
  E1  The 2024 flare of AT2022czy: colour (ATLAS c - o), peak apparent and absolute magnitude, rise time and
      width, compared with the 2022 TDE itself (flat Lambda-CDM, H0 = 67.66, Omega_m = 0.3097, as Planck 2018).
Outputs: 04_Results/review_checks.json and review_checks.txt"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
PROC, RES = ROOT / "03_Processed", ROOT / "04_Results"
K1 = (3, 4, 5, 6, 7, 8, 10, 15)
GRID = np.unique(np.round(np.r_[np.arange(0.5, 10, 0.5), np.geomspace(10, 5000, 80)], 2))
GRID_M4B = np.round(np.arange(0.25, 12.01, 0.25), 2)
METHODS = ("M1", "M2a", "M2b", "M3a", "M3b", "M4a", "M4b")
PAIRS = (("M3b", "M4b"), ("M3b", "M1"), ("M4b", "M1"), ("M3b", "M3a"), ("M4b", "M4a"), ("M2a", "M1"))
N_BOOT, PRE_GAP = 1000, 200.0
OUT, lines = {}, []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------ C3 bootstrap over TDEs
win = read(RES / "tde_windows_v4.csv")
names = [w["name"] for w in win]
idx = {n: i for i, n in enumerate(names)}
n_t = len(names)
pre_yr = np.array([max(0.0, float(w["peak_mjd"]) - PRE_GAP - float(w["first_mjd"])) / 365.25 for w in win])
inj = read(RES / "injections_v4.csv")
tde_of = np.array([idx[x["name"]] for x in inj])
cov = np.array([x["status"] == "covered" for x in inj])
n_cov = np.bincount(tde_of[cov], minlength=n_t).astype(float)
pre = {}
for o in read(RES / "original_events_v4.csv"):
    if float(o["days_from_peak"]) < -PRE_GAP:
        pre.setdefault(o["method"], []).append((idx[o["name"]], float(o["score"])))

C, R, T = {}, {}, {}  # false flares per TDE and threshold; recovered covered flares per TDE and threshold
for v in METHODS:
    if v == "M1":
        T[v] = np.array(K1, float)
        C[v] = np.zeros((n_t, len(K1)))
        R[v] = np.zeros((n_t, len(K1)))
        for j, k in enumerate(K1):
            for t, s in pre.get(f"M1_k{k}", []):
                C[v][t, j] += 1
            rec = np.array([x[f"M1_k{k}"] == "1" for x in inj])
            R[v][:, j] = np.bincount(tde_of[cov & rec], minlength=n_t)
        continue
    T[v] = GRID_M4B if v == "M4b" else GRID
    si = np.array([float(x[f"{v}_inj"]) for x in inj])
    so = np.array([float(x[f"{v}_orig"]) for x in inj])
    tt = np.array([t for t, s in pre.get(v, [])], int)
    ss = np.array([s for t, s in pre.get(v, [])])
    C[v] = np.zeros((n_t, len(T[v])))
    R[v] = np.zeros((n_t, len(T[v])))
    for j, thr in enumerate(T[v]):
        if len(tt):
            C[v][:, j] = np.bincount(tt[ss >= thr], minlength=n_t)
        R[v][:, j] = np.bincount(tde_of[cov & (si >= thr) & (so < thr)], minlength=n_t)


def recovery(w, v, target):
    far = (w @ C[v]) / max(w @ pre_yr, 1e-9)
    ok = np.where(far <= target)[0]
    j = ok[0] if len(ok) else len(T[v]) - 1
    return (w @ R[v][:, j]) / (w @ n_cov) * 100, T[v][j]


rng = np.random.default_rng(2028)
boots = [np.bincount(rng.integers(0, n_t, n_t), minlength=n_t).astype(float) for _ in range(N_BOOT)]
ones = np.ones(n_t)
say("STEP 10: checks a referee would ask for")
say(f"\nC3. Bootstrap over the {n_t} TDEs ({N_BOOT} resamples; thresholds re-derived each time). Recovered % of "
    "injected flares with data, 68 % interval:")
for target, tag in ((0.01, "001"), (0.003, "0003")):
    say(f"  false-alarm rate {target:g} per TDE-yr:")
    full = {v: recovery(ones, v, target)[0] for v in METHODS}
    bs = {v: np.array([recovery(w, v, target)[0] for w in boots]) for v in METHODS}
    for v in METHODS:
        lo, hi = np.percentile(bs[v], [16, 84])
        OUT[f"boot_{v}_{tag}"], OUT[f"boot_{v}_{tag}_lo"], OUT[f"boot_{v}_{tag}_hi"] = (round(full[v], 1),
                                                                                       round(lo, 1), round(hi, 1))
        say(f"    {v:4s} {full[v]:5.1f}  ({lo:5.1f} to {hi:5.1f})")
    for a, b in PAIRS:
        d = bs[a] - bs[b]
        lo, hi = np.percentile(d, [16, 84])
        pos = float(np.mean(d > 0)) * 100
        key = f"diff_{a}_{b}_{tag}"
        OUT[key], OUT[key + "_lo"], OUT[key + "_hi"], OUT[key + "_ppos"] = (round(full[a] - full[b], 1),
                                                                           round(lo, 1), round(hi, 1), round(pos))
        say(f"    {a} - {b}: {full[a] - full[b]:+5.1f} points (68 %: {lo:+5.1f} to {hi:+5.1f}); {a} ahead in {pos:.0f} % "
            "of the resamples")

say("\n  Paired test on the same injected flares (thresholds of the full sample, FAR 0.01):")
for a, b in PAIRS:
    ra = np.zeros(len(inj), bool)
    rb = np.zeros(len(inj), bool)
    for v, arr in ((a, ra), (b, rb)):
        thr = recovery(ones, v, 0.01)[1]
        if v == "M1":
            arr[:] = [x[f"M1_k{int(thr)}"] == "1" for x in inj]
        else:
            arr[:] = [float(x[f"{v}_inj"]) >= thr and float(x[f"{v}_orig"]) < thr for x in inj]
    n_a, n_b = int(np.sum(cov & ra & ~rb)), int(np.sum(cov & ~ra & rb))
    p = binomtest(n_a, n_a + n_b, 0.5).pvalue if n_a + n_b else 1.0
    OUT[f"paired_{a}_{b}_only_a"], OUT[f"paired_{a}_{b}_only_b"], OUT[f"paired_{a}_{b}_p"] = n_a, n_b, float(f"{p:.2g}")
    say(f"    {a} vs {b}: only {a} {n_a}, only {b} {n_b}, p = {p:.2g}")

# ------------------------------------------------------------------ B3 repeat fraction under a second prior
thr = recovery(ones, "M3b", 0.01)[1]
r = np.array([float(x["M3b_inj"]) >= thr and float(x["M3b_orig"]) < thr for x in inj])
delay = np.array([float(x["delay_d"]) for x in inj]) / 365.25
ratio = np.array([float(x["ratio"]) for x in inj])
n_inj_tde = sum(w["main_ok"] == "1" for w in win)
a = 1 - 0.6827
lo3, hi3 = 0.5 * chi2.ppf(a / 2, 6), 0.5 * chi2.ppf(1 - a / 2, 8)
say("\nB3. Repeat fraction f (M3b at FAR 0.01) under two priors; k counts the vetted repeaters inside each prior:")
tg = {x["name"]: x for x in read(PROC / "targets.csv")}
orig_all = read(RES / "original_events_v4.csv")
rep = {}
for nm in ("AT2018fyk", "AT2022dbl", "AT2022czy"):  # the vetted repeaters (Section 4.5 of the paper)
    dd = max(float(o["days_from_peak"]) for o in orig_all if o["name"] == nm and o["method"] == "M3b"
             and float(o["score"]) >= thr and float(o["days_from_peak"]) > 365)
    pk, fp = float(tg[nm]["peak_mjd"]), float(tg[nm]["peak_flux_uJy"])
    lcr = read(PROC / "ATLAS_nightly" / f"{nm}.csv")
    mm = np.array([float(x["mjd"]) for x in lcr])
    ff = np.array([float(x["flux_uJy"]) for x in lcr])
    oo = np.argsort(mm)
    mm, ff = mm[oo], ff[oo]
    sel = np.where(np.abs(mm - (pk + dd)) < 60)[0]
    rr = max(float(np.median(ff[max(i - 1, 0):i + 2])) for i in sel) / fp  # three-night running median, as the peak
    rep[nm] = (dd / 365.25, rr)
    OUT[f"R_{nm}"], OUT[f"delay_yr_{nm}"] = round(rr, 2), round(dd / 365.25, 2)
    say(f"  {nm}: repeat {dd:.0f} d after the main peak, peak ratio R = {rr:.2f}")
for lab, s, key, inside in (("broad prior (100 d to 10 yr, 0.03 to 3 of the peak)", np.ones(len(inj), bool),
                             "f_broad", lambda d, q: 0.27 <= d < 10),
                            ("published-like prior (1 to 4 yr, at least 0.3 of the peak)",
                             (delay >= 1) & (delay < 4) & (ratio >= 0.3), "f_lit",
                             lambda d, q: 1 <= d < 4 and q >= 0.3)):
    k = sum(bool(inside(*rep[nm])) for nm in rep)
    lo_k, hi_k = 0.5 * chi2.ppf(a / 2, 2 * k), 0.5 * chi2.ppf(1 - a / 2, 2 * k + 2)
    p = r[s].mean()
    f, flo, fhi = k / (n_inj_tde * p) * 100, lo_k / (n_inj_tde * p) * 100, hi_k / (n_inj_tde * p) * 100
    OUT[key], OUT[key + "_lo"], OUT[key + "_hi"], OUT[key + "_P"] = round(f), round(flo), round(fhi), round(p * 100, 1)
    OUT[key + "_k"] = k
    say(f"  {lab}: k = {k}, P = {p * 100:.1f} %, f = {f:.0f} % (68 %: {flo:.0f} to {fhi:.0f} %)")


# ------------------------------------------------------------------ E1 AT2022czy flare properties
def lum_dist_mpc(z, h0=67.66, om=0.3097):
    zz = np.linspace(0, z, 2001)
    ez = np.sqrt(om * (1 + zz) ** 3 + (1 - om))
    return (1 + z) * 299792.458 / h0 * np.trapezoid(1 / ez, zz)


tg = {x["name"]: x for x in read(PROC / "targets.csv")}
z = float(tg["AT2022czy"]["z"])
scale = float(tg["AT2022czy"]["err_scale"])
rows = read(PROC / "ATLAS_nightly" / "AT2022czy.csv")
m = np.array([float(x["mjd"]) for x in rows])
f = np.array([float(x["flux_uJy"]) for x in rows])
e = np.array([float(x["err_uJy"]) for x in rows]) * scale
band = np.array([x["filter"] for x in rows])
dm = 5 * np.log10(lum_dist_mpc(z) * 1e6 / 10)
kcorr = 2.5 * np.log10(1 + z)


def flare_props(lo, hi, width=10.0):
    res = {}
    binned = {}
    for b in ("o", "c"):
        s = (band == b) & (m >= lo) & (m < hi)
        edges = np.arange(lo, hi + width, width)
        k = np.digitize(m[s], edges)
        w = 1 / e[s] ** 2
        sw, swf = np.bincount(k, w), np.bincount(k, w * f[s])
        good = np.where(sw > 0)[0]
        binned[b] = (edges[good - 1] + width / 2, swf[good] / sw[good], 1 / np.sqrt(sw[good]))
    t, y, dy = binned["o"]
    j = int(np.argmax(y))
    res["t_peak"], res["f_peak_o"] = float(t[j]), float(y[j])
    res["m_peak_o"] = 23.9 - 2.5 * np.log10(y[j])
    res["M_peak_o"] = res["m_peak_o"] - dm + kcorr
    det = np.where(y / dy > 3)[0]
    res["rise_d"] = float(t[j] - t[det[0]]) if len(det) else None
    half = np.where(y >= y[j] / 2)[0]
    res["fwhm_d"] = float(t[half[-1]] - t[half[0]] + 10.0)
    tc, yc, dyc = binned["c"]
    col = []
    for tt_, yy, dd in zip(tc, yc, dyc):
        q = np.argmin(np.abs(t - tt_))
        if abs(t[q] - tt_) <= 10 and yy / dd > 3 and y[q] / dy[q] > 3:
            col.append(-2.5 * np.log10(yy / y[q]))
    res["c_minus_o"] = float(np.median(col)) if col else None
    res["n_colour"] = len(col)
    return res


say(f"\nE1. AT2022czy (z = {z}, distance modulus {dm:.2f}; absolute magnitude includes 2.5 log(1+z)):")
for lab, lo, hi, key in (("2022 TDE (main flare)", 59600, 59800, "czy_main"),
                         ("2024 flare", 60380, 60620, "czy_2024")):
    p = flare_props(lo, hi)
    for kk, vv in p.items():
        OUT[f"{key}_{kk}"] = None if vv is None else round(vv, 2)
    say(f"  {lab}: peak o {p['f_peak_o']:.0f} uJy = {p['m_peak_o']:.2f} mag, M_o = {p['M_peak_o']:.2f}; rise "
        f"{p['rise_d']} d; width at half maximum about {p['fwhm_d']:.0f} d; median c - o = "
        f"{p['c_minus_o'] if p['c_minus_o'] is None else round(p['c_minus_o'], 2)} mag ({p['n_colour']} bins)")
say("  For comparison: type Ia supernovae peak near M = -19.3; a supernova cannot be excluded without a spectrum.")

(RES / "review_checks.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
(RES / "review_checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\nsaved {RES / 'review_checks.txt'}")
