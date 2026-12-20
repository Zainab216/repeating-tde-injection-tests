"""Step 2. Injection and recovery of synthetic second flares in the real ATLAS light curves.
For every TDE with a measured main peak, N_INJ synthetic TDE-like flares (Gaussian rise, exponential decline)
are added one at a time to the cleaned nightly light curve (o and c together), 100 d to 10 yr after the main
peak, with peak flux 0.03 to 3 times the main peak. Three search methods run on the original and on every
injected light curve:
  M1 threshold finder: at least 3 points above 5 sigma; points closer than 60 d belong to one flare
  M2 Bayesian Blocks (astropy, measures fitness, p0 = 0.01): a flare is a block at least 5 sigma above zero
     and higher than both neighbouring blocks
  M3 Bayesian model comparison: a flare template is scanned in time; Delta BIC = Delta chi2 - 3 ln N of
     "baseline + flare" against "baseline only"; flares are maxima with Delta BIC > 10, 100 d apart
An injected flare counts as recovered when the method finds a flare within W = max(60 d, 2 decline times)
of the injected peak and the original light curve has no flare there.
Outputs: 04_Results/injections.csv, 04_Results/original_events.csv"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from astropy.stats import bayesian_blocks

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
PROC, RES = ROOT / "03_Processed", ROOT / "04_Results"
N_INJ, SEED = 40, 2026
SHAPES = [(10.0, 30.0), (15.0, 60.0), (25.0, 120.0)]  # M3 templates: (rise sigma, decline time) in days
KNOWN = ["AT2018fyk", "AT2020vdq", "AT2022dbl"]
rng = np.random.default_rng(SEED)


def flare(t, tp, sr, td):
    x = t - tp
    return np.where(x < 0, np.exp(-0.5 * (np.minimum(x, 0) / sr) ** 2), np.exp(-np.maximum(x, 0) / td))


def load(name, scale):
    rows = list(csv.DictReader((PROC / "ATLAS_nightly" / f"{name}.csv").open(encoding="utf-8")))
    m = np.array([float(r["mjd"]) for r in rows])
    f = np.array([float(r["flux_uJy"]) for r in rows])
    e = np.array([float(r["err_uJy"]) for r in rows]) * scale
    o = np.argsort(m)
    return m[o] + np.arange(len(m)) * 1e-7, f[o], e[o]  # tiny shift keeps times unique for Bayesian Blocks


def events_m1(m, f, e):
    ev, cur = [], []
    for k in np.where(f / e > 5)[0]:
        if cur and m[k] - m[cur[-1]] > 60:
            if len(cur) >= 3:
                ev.append(m[cur[int(np.argmax(f[cur]))]])
            cur = []
        cur.append(k)
    if len(cur) >= 3:
        ev.append(m[cur[int(np.argmax(f[cur]))]])
    return np.array(ev)


def events_m2(m, f, e):
    edges = bayesian_blocks(m, f, e, fitness="measures", p0=0.01)
    nb = len(edges) - 1
    k = np.clip(np.searchsorted(edges, m, side="right") - 1, 0, nb - 1)
    w = 1 / e ** 2
    sw = np.bincount(k, w, nb)
    has = sw > 0
    lev = np.where(has, np.bincount(k, w * f, nb) / np.where(has, sw, 1), -np.inf)
    sig = np.where(has, lev * np.sqrt(np.where(has, sw, 1)), 0)
    ev = []
    for b in range(nb):
        if not has[b] or sig[b] < 5:
            continue
        left = lev[b - 1] if b > 0 else -np.inf
        right = lev[b + 1] if b < nb - 1 else -np.inf
        if lev[b] > left and lev[b] > right:
            s = k == b
            ev.append(m[s][int(np.argmax(f[s]))])
    return np.array(ev)


def events_m3(m, f, e, thr=10.0, step=5.0):
    w = 1 / e ** 2
    tps = np.arange(m.min() - 30, m.max() + 5, step)
    best = np.full(len(tps), -np.inf)
    pen = 3 * np.log(len(m))
    for sr, td in SHAPES:
        for i in range(0, len(tps), 200):
            g = flare(m[None, :], tps[i:i + 200, None], sr, td)
            num = g @ (w * f)
            den = (g * g) @ w
            dchi = np.where(num > 0, num ** 2 / np.maximum(den, 1e-30), 0.0)
            best[i:i + 200] = np.maximum(best[i:i + 200], dchi - pen)
    ev = []
    while True:
        j = int(np.argmax(best))
        if best[j] <= thr:
            break
        ev.append(tps[j])
        best[np.abs(tps - tps[j]) < 100] = -np.inf
    return np.array(ev)


METHODS = {"M1": events_m1, "M2": events_m2, "M3": events_m3}


def recovered(ev_inj, ev_orig, tinj, w):
    if not np.any(np.abs(ev_inj - tinj) <= w):
        return 0
    return 0 if np.any(np.abs(ev_orig - tinj) <= w) else 1


targets = list(csv.DictReader((PROC / "targets.csv").open(encoding="utf-8")))
inj, orig_rows, t0, done = [], [], time.time(), 0
for r in targets:
    peak, fpk, scale = float(r["peak_mjd"]), float(r["peak_flux_uJy"]), float(r["err_scale"])
    if not (np.isfinite(peak) and np.isfinite(fpk) and fpk > 0):
        continue
    m, f, e = load(r["name"], scale)
    if len(m) < 50:
        continue
    orig = {k: fn(m, f, e) for k, fn in METHODS.items()}
    for k, ev in orig.items():
        for t in ev:
            orig_rows.append(dict(name=r["name"], source=r["source"], method=k, t_event=f"{t:.1f}",
                                  days_from_peak=f"{t - peak:.1f}"))
    for _ in range(N_INJ):
        delay = rng.uniform(100, 3650)
        ratio = float(np.exp(rng.uniform(np.log(0.03), np.log(3))))
        sr = float(np.exp(rng.uniform(np.log(5), np.log(30))))
        td = float(np.exp(rng.uniform(np.log(15), np.log(120))))
        tinj, amp = peak + delay, ratio * fpk
        fi = f + amp * flare(m, tinj, sr, td)
        w = max(60.0, 2 * td)
        row = dict(name=r["name"], source=r["source"], delay_d=round(delay, 1), ratio=round(ratio, 4),
                   amp_uJy=round(amp, 2), rise_d=round(sr, 1), decline_d=round(td, 1),
                   nights_on_flare=int(np.sum((m > tinj - 2 * sr) & (m < tinj + 2 * td))))
        for k, fn in METHODS.items():
            row[k] = recovered(fn(m, fi, e), orig[k], tinj, w)
        inj.append(row)
    done += 1
    if done % 25 == 0:
        print(f"{done} TDEs done ({time.time() - t0:.0f} s)", flush=True)

for path, rows in ((RES / "injections.csv", inj), (RES / "original_events.csv", orig_rows)):
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

# ------------------------------------------------------------------ summary
ratio = np.array([x["ratio"] for x in inj])
delay = np.array([x["delay_d"] for x in inj]) / 365.25
obs = np.array([x["nights_on_flare"] >= 3 for x in inj])
rec = {k: np.array([x[k] for x in inj]) for k in METHODS}
print(f"\n{done} TDEs, {len(inj)} injected flares; {obs.mean() * 100:.0f} % have >= 3 nights of data on the flare "
      f"({time.time() - t0:.0f} s)")
print("overall recovered (all / with data on the flare): " + ", ".join(
    f"{k} {rec[k].mean() * 100:.0f} % / {rec[k][obs].mean() * 100:.0f} %" for k in METHODS))
for label, x, bins in (("peak ratio to the main flare", ratio, [0.03, 0.1, 0.3, 1, 3]),
                       ("delay after the main peak (yr)", delay, [0.27, 1, 2, 4, 6, 10])):
    print(f"\nrecovered fraction vs {label} (only injections with data on the flare)")
    print("   bin              N     M1    M2    M3")
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = obs & (x >= lo) & (x < hi)
        print(f"   {lo:>5g} to {hi:<5g} {s.sum():6d}  " + "  ".join(f"{rec[k][s].mean():.2f}" for k in METHODS))
print("\nflares found in the ORIGINAL light curves more than 1 yr from the main peak (candidates or false alarms):")
for k in METHODS:
    ev = [x for x in orig_rows if x["method"] == k and abs(float(x["days_from_peak"])) > 365]
    print(f"   {k}: {len(ev)} flares in {len({x['name'] for x in ev})} TDEs")
print("\npublished repeating TDEs, flares found (days from main peak):")
for n in KNOWN:
    print(f"   {n}: " + "; ".join(f"{k} " + ", ".join(x["days_from_peak"].split(".")[0] for x in orig_rows
                                                       if x["name"] == n and x["method"] == k) for k in METHODS))
