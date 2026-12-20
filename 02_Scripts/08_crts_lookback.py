"""Step 7. CRTS look-back (2005 to 2016): earlier flares 1 to 19 years BEFORE each TDE.
A repeating TDE may be caught at its SECOND flare; its first flare then happened years earlier. CRTS covers 2005 to
2016, before most TDEs in the sample, so it probes long intervals (5 to 19 yr), the gap named in arXiv:2601.12691
(which searched 16 ZTF TDEs with CRTS).
Data: CRTS(CL) magnitudes from TDECat (BHTOM), host light included. Per TDE: magnitudes to flux (uJy, zero point
23.9), nightly weighted means (CRTS takes about 4 exposures per night), excess = flux - median, errors scaled up by
the robust scatter when it exceeds 1. Only nights more than 1 yr before the main peak are used.
Finders: M1 (threshold, 3 to 10 sigma) and M3b (template scan + peak check), copied from step 3.
False alarms: there is no clean pre-TDE window here, so the false-alarm rate is measured on the SIGN-FLIPPED excess:
any flare found in -excess is false by construction (this catches noise and symmetric systematics only).
Injections: 40 per TDE, 1 to 19 yr before the main peak (uniform), peak 0.03 to 3 times the ATLAS main peak
(log-uniform), same flare shapes as step 2; only TDEs whose main flare ATLAS detects (main_ok in step 3).
Outputs: 04_Results/crts_injections.csv, crts_events.csv, crts_summary.txt"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
PHOT = ROOT / "01_Data" / "TDECat_github" / "Section_2_Photometry" / "Optical_and_Infrared"
PROC, RES = ROOT / "03_Processed", ROOT / "04_Results"
N_INJ, SEED = 40, 2027
SHAPES = [(10.0, 30.0), (15.0, 60.0), (25.0, 120.0)]
K1 = (3, 4, 5, 6, 7, 8, 10)
M3B_PEAK_SIG = 3.0
GAP_BEFORE, MIN_NIGHTS = 365.0, 30
GRID = np.unique(np.round(np.r_[np.arange(0.5, 10, 0.5), np.geomspace(10, 5000, 80)], 2))
TARGETS = (0.03, 0.01, 0.003)
RATIO_BINS = (0.03, 0.1, 0.3, 1, 3)
DELAY_BINS = (1, 2, 5, 10, 19)
rng = np.random.default_rng(SEED)
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def read(p, **kw):
    with p.open(encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh, **kw))


def flare(t, tp, sr, td):
    x = t - tp
    return np.where(x < 0, np.exp(-0.5 * (np.minimum(x, 0) / sr) ** 2), np.exp(-np.maximum(x, 0) / td))


def events_m1(m, f, e, k):
    ev, cur = [], []
    for j in np.where(f / e > k)[0]:
        if cur and m[j] - m[cur[-1]] > 60:
            if len(cur) >= 3:
                ev.append(m[cur[int(np.argmax(f[cur]))]])
            cur = []
        cur.append(j)
    if len(cur) >= 3:
        ev.append(m[cur[int(np.argmax(f[cur]))]])
    return np.array(ev)


def events_m3b(m, f, e, step=5.0):
    """M3b of step 3: local maxima of Delta BIC, merged, with the 3 sigma peak check."""
    w = 1 / e ** 2
    tps = np.arange(m.min() - 30, m.max() + 5, step)
    best = np.full(len(tps), -np.inf)
    shp = np.zeros(len(tps), dtype=int)
    pen = 3 * np.log(len(m))
    for q, (sr, td) in enumerate(SHAPES):
        for i in range(0, len(tps), 200):
            g = flare(m[None, :], tps[i:i + 200, None], sr, td)
            num = g @ (w * f)
            den = (g * g) @ w
            d = np.where(num > 0, num ** 2 / np.maximum(den, 1e-30), 0.0) - pen
            cur = best[i:i + 200]
            up = d > cur
            best[i:i + 200] = np.where(up, d, cur)
            shp[i:i + 200] = np.where(up, q, shp[i:i + 200])
    prev = np.r_[-np.inf, best[:-1]]
    nxt = np.r_[best[1:], -np.inf]
    cand = np.where((best >= prev) & (best > nxt) & (best > 0))[0]
    if len(cand) == 0:
        return []
    sr_c = np.array([SHAPES[q][0] for q in shp[cand]])
    td_c = np.array([SHAPES[q][1] for q in shp[cand]])
    lo = np.searchsorted(m, tps[cand] - sr_c, side="left")
    hi = np.searchsorted(m, tps[cand] + np.maximum(td_c / 2, 10.0), side="right")
    cw = np.r_[0.0, np.cumsum(w)]
    cwf = np.r_[0.0, np.cumsum(w * f)]
    swin = cw[hi] - cw[lo]
    speak = np.where(swin > 0, (cwf[hi] - cwf[lo]) / np.sqrt(np.where(swin > 0, swin, 1.0)), 0.0)
    idx = cand[speak >= M3B_PEAK_SIG]
    keep = []
    for j in idx[np.argsort(-best[idx], kind="stable")]:
        if all(abs(tps[j] - tps[q]) >= max(100.0, 2 * SHAPES[shp[q]][1], 2 * SHAPES[shp[j]][1]) for q in keep):
            keep.append(j)
    return [(tps[j], best[j]) for j in keep]


def crts(name):
    """CRTS nightly fluxes (MJD, uJy, error) of one TDE from TDECat, or None."""
    p = PHOT / f"target_{name}_photometry.csv"
    if not p.exists():
        return None
    m, mag, dm = [], [], []
    for r in read(p, delimiter=";"):
        if r.get("Filter") != "CRTS(CL)":
            continue
        try:
            a, b, c = float(r["MJD"]), float(r["Magnitude"]), float(r["Error"])
        except (TypeError, ValueError):
            continue
        if np.isfinite(a) and np.isfinite(b) and 0 < c < 0.5:
            m.append(a)
            mag.append(b)
            dm.append(c)
    if len(m) < 10:
        return None
    m, mag, dm = map(np.array, (m, mag, dm))
    f = 10 ** (-0.4 * (mag - 23.9))
    e = 0.4 * np.log(10) * f * dm
    u, inv = np.unique(np.floor(m).astype(int), return_inverse=True)
    w = 1 / e ** 2
    sw = np.bincount(inv, w)
    return np.bincount(inv, w * m) / sw, np.bincount(inv, w * f) / sw, 1 / np.sqrt(sw)


def recovered(ev_inj, ev_orig, tinj, w):
    if not np.any(np.abs(ev_inj - tinj) <= w):
        return 0
    return 0 if np.any(np.abs(ev_orig - tinj) <= w) else 1


def best_near(evs, t0, w):
    return max([s for t, s in evs if abs(t - t0) <= w], default=0.0)


tg = {r["name"]: r for r in read(PROC / "targets.csv")}
ok = {w["name"]: w["main_ok"] == "1" for w in read(RES / "tde_windows_v4.csv")}
t0 = time.time()
inj, ev_rows, used, years = [], [], [], 0.0
for name, r in tg.items():
    peak, fpk = float(r["peak_mjd"]), float(r["peak_flux_uJy"])
    if not (np.isfinite(peak) and np.isfinite(fpk) and fpk > 0) or name not in ok:
        continue
    d = crts(name)
    if d is None:
        continue
    mn, fn, en = d
    sel = mn < peak - GAP_BEFORE
    if sel.sum() < MIN_NIGHTS:
        continue
    o = np.argsort(mn[sel])
    m = mn[sel][o] + np.arange(sel.sum()) * 1e-7
    x = fn[sel][o] - np.median(fn[sel])
    e = en[sel][o]
    z = x / e
    scale = max(1.0, 1.4826 * float(np.median(np.abs(z - np.median(z)))))
    e = e * scale
    used.append(name)
    years += (m.max() - m.min()) / 365.25
    o1 = {k: events_m1(m, x, e, k) for k in K1}
    o3 = events_m3b(m, x, e)
    for sign, tag in ((1, "orig"), (-1, "flip")):
        e1 = o1 if sign == 1 else {k: events_m1(m, -x, e, k) for k in K1}
        e3 = o3 if sign == 1 else events_m3b(m, -x, e)
        for k, ev in e1.items():
            ev_rows += [dict(name=name, curve=tag, method=f"M1_k{k}", t_event=round(float(t), 1),
                             years_before=round((peak - t) / 365.25, 2), score=k) for t in ev]
        ev_rows += [dict(name=name, curve=tag, method="M3b", t_event=round(float(t), 1),
                         years_before=round((peak - t) / 365.25, 2), score=round(float(s), 3)) for t, s in e3]
    if not ok[name]:
        continue
    for _ in range(N_INJ):
        delay = rng.uniform(GAP_BEFORE, 19 * 365.25)
        ratio = float(np.exp(rng.uniform(np.log(0.03), np.log(3))))
        sr = float(np.exp(rng.uniform(np.log(5), np.log(30))))
        td = float(np.exp(rng.uniform(np.log(15), np.log(120))))
        tinj, amp = peak - delay, ratio * fpk
        nights = int(np.sum((m > tinj - 2 * sr) & (m < tinj + 2 * td)))
        outside = tinj + 2 * td < m.min() or tinj - 2 * sr > m.max()
        status = "covered" if nights >= 3 else ("outside" if outside else "gap")
        row = dict(name=name, delay_yr=round(delay / 365.25, 3), ratio=round(ratio, 4), amp_uJy=round(amp, 2),
                   rise_d=round(sr, 1), decline_d=round(td, 1), nights_on_flare=nights, status=status)
        xi = x + amp * flare(m, tinj, sr, td)
        w = max(60.0, 2 * td)
        for k in K1:
            row[f"M1_k{k}"] = recovered(events_m1(m, xi, e, k), o1[k], tinj, w)
        row["M3b_inj"] = round(float(best_near(events_m3b(m, xi, e), tinj, w)), 4)
        row["M3b_orig"] = round(float(best_near(o3, tinj, w)), 4)
        inj.append(row)

for fname, rows in (("crts_injections.csv", inj), ("crts_events.csv", ev_rows)):
    with (RES / fname).open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

# ------------------------------------------------------------------ summary
flip = {}
for r in ev_rows:
    if r["curve"] == "flip":
        flip.setdefault(r["method"], []).append(float(r["score"]))


def far(v, thr):
    sc = flip.get(f"M1_k{thr:g}" if v == "M1" else v, [])
    n = len(sc) if v == "M1" else sum(s >= thr for s in sc)
    return n / years, n


def rec(v, thr):
    if v == "M1":
        return np.array([x[f"M1_k{thr:g}"] == 1 for x in inj])
    return np.array([x["M3b_inj"] >= thr and x["M3b_orig"] < thr for x in inj])


def matched(v, target):
    for thr in (K1 if v == "M1" else GRID):
        if far(v, thr)[0] <= target:
            return thr
    return None


status = np.array([x["status"] for x in inj])
cov = status == "covered"
ratio = np.array([x["ratio"] for x in inj])
delay = np.array([x["delay_yr"] for x in inj])


def pct(a):
    return f"{a.mean() * 100:4.0f}" if len(a) else "   -"


say("STEP 7: CRTS look-back, flares 1 to 19 yr BEFORE each TDE (2005 to 2016 data)")
say(f"{len(used)} TDEs with at least {MIN_NIGHTS} CRTS nights more than 1 yr before the main peak; "
    f"{years:.0f} TDE-years of CRTS data; {len(inj)} injected earlier flares in {sum(ok[n] for n in used)} TDEs "
    f"({time.time() - t0:.0f} s).")
say("False-alarm rate (FAR) = flares found in the SIGN-FLIPPED light curves, per TDE-year of CRTS data.\n")
say("Where the injected earlier flares fell (% of injections):")
say("  years before TDE   covered   gap   outside CRTS")
for a, b in zip(DELAY_BINS[:-1], DELAY_BINS[1:]):
    s = (delay >= a) & (delay < b)
    say(f"  {a:>2g} to {b:<2g}           " + "".join(f"{np.mean(status[s] == q) * 100:7.0f}"
                                                  for q in ("covered", "gap", "outside")))
say("  all                " + "".join(f"{np.mean(status == q) * 100:7.0f}" for q in ("covered", "gap", "outside")))
for target in TARGETS:
    say(f"\nAt most {target:g} false flares per TDE-year (sign-flip test):")
    say("  find  thresh   FAR/yr false  rec%cov rec%all | by ratio .03 .1 .3 1 | by years before 1 2 5 10")
    for v in ("M1", "M3b"):
        thr = matched(v, target)
        if thr is None:
            say(f"  {v:4s} no threshold reaches this FAR")
            continue
        r = rec(v, thr)
        fr, n = far(v, thr)
        br = "".join(pct(r[cov & (ratio >= a) & (ratio < b)]) for a, b in zip(RATIO_BINS[:-1], RATIO_BINS[1:]))
        bd = "".join(pct(r[cov & (delay >= a) & (delay < b)]) for a, b in zip(DELAY_BINS[:-1], DELAY_BINS[1:]))
        say(f"  {v:4s} {thr:>7g} {fr:8.4f} {n:5d}   {pct(r[cov])}    {pct(r)}   |{br}  |{bd}")

say("\nEarlier-flare CANDIDATES in the real CRTS data, at the thresholds for FAR 0.01 (to be checked by eye):")
for v in ("M1", "M3b"):
    thr = matched(v, 0.01)
    if thr is None:
        continue
    key = f"M1_k{thr:g}" if v == "M1" else v
    c = [r for r in ev_rows if r["curve"] == "orig" and r["method"] == key and (v == "M1" or r["score"] >= thr)]
    say(f"  {v} (threshold {thr:g}): {len(c)} flares in {len({r['name'] for r in c})} TDEs: " +
        "; ".join(f"{r['name']} {r['years_before']} yr before" for r in sorted(c, key=lambda q: q["name"])))

v, thr = "M3b", matched("M3b", 0.01)
if thr is not None:
    r = rec(v, thr)
    n_t = sum(ok[n] for n in used)
    for lab, s in (("5 to 19 yr before, all brightnesses", delay >= 5),
                   ("5 to 19 yr before, at least 0.3 of the main peak", (delay >= 5) & (ratio >= 0.3))):
        p = r[s].mean()
        say(f"\n{v}, earlier flares {lab}: found {p * 100:.1f} % of all injections ({r[s & cov].mean() * 100:.1f} % "
            f"of those with data). If none is confirmed, fewer than {2.303 / (n_t * p) * 100:.0f} % of these "
            f"{n_t} TDEs had such a flare (90 % upper limit, 2.3 events).")
(RES / "crts_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"saved {RES / 'crts_summary.txt'}")
