"""Step 3b. Fair comparison of the repeat-flare finders at equal false-alarm rate (runs in seconds).

Reads the step 3 tables. False-alarm rate (FAR) of a finder = flares it reports in the ORIGINAL light curves more
than 200 d BEFORE the main peak, where no flare of this TDE is expected, per year of pre-TDE data. For each target
FAR, every finder gets the lowest threshold that keeps its FAR at or below the target, and the recovered fraction
of the injected flares is computed at that threshold.
Usage: python -I 04_fair_comparison.py [results folder] [tag]    (default 04_Results, v4; v3 = before the AI)
Outputs: step3_summary.txt, step3_far_curves.csv"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "04_Results"
TAG = sys.argv[2] if len(sys.argv) > 2 else "v4"
PRE_GAP, POST_START = 200.0, 100.0
K1 = (3, 4, 5, 6, 7, 8, 10, 15)
GRID = np.unique(np.round(np.r_[np.arange(0.5, 10, 0.5), np.geomspace(10, 5000, 80)], 2))
GRID_M4B = np.round(np.arange(0.25, 12.01, 0.25), 2)  # M4b score = -log10(1 - p), at most 12
TARGETS = (0.03, 0.01, 0.003)
STEP2 = {"M1": 5, "M2a": 5, "M2b": 5, "M3a": 10, "M3b": 10}
RATIO_BINS = (0.03, 0.1, 0.3, 1, 3)
DELAY_BINS = (0.27, 1, 2, 4, 6, 10)
KNOWN = ("AT2018fyk", "AT2020vdq", "AT2022dbl")
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def read(path):
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


inj = read(RES / f"injections_{TAG}.csv")
orig = read(RES / f"original_events_{TAG}.csv")
win = read(RES / f"tde_windows_{TAG}.csv")
SCORED = tuple(v for v in ("M2a", "M2b", "M3a", "M3b", "M4a", "M4b") if f"{v}_inj" in inj[0])
ALL = ("M1",) + SCORED
GRIDS = {v: (GRID_M4B if v == "M4b" else GRID) for v in SCORED}
pre_yr = max(1e-9, sum(max(0.0, float(w["peak_mjd"]) - PRE_GAP - float(w["first_mjd"])) for w in win) / 365.25)
post_yr = sum(max(0.0, float(w["last_mjd"]) - float(w["peak_mjd"]) - POST_START) for w in win) / 365.25
pre = {}
for o in orig:
    if float(o["days_from_peak"]) < -PRE_GAP:
        pre.setdefault(o["method"], []).append((float(o["score"]), o["name"]))

status = np.array([x["status"] for x in inj])
cov = status == "covered"
ratio = np.array([float(x["ratio"]) for x in inj])
delay = np.array([float(x["delay_d"]) for x in inj]) / 365.25
m1 = {k: np.array([x[f"M1_k{k}"] == "1" for x in inj]) for k in K1}
s_inj = {v: np.array([float(x[f"{v}_inj"]) for x in inj]) for v in SCORED}
s_org = {v: np.array([float(x[f"{v}_orig"]) for x in inj]) for v in SCORED}


def key(v, thr):
    return f"M1_k{thr:g}" if v == "M1" else v


def false_flares(v, thr):
    return [(s, n) for s, n in pre.get(key(v, thr), []) if v == "M1" or s >= thr]


def far(v, thr):
    return len(false_flares(v, thr)) / pre_yr


def rec(v, thr):
    return m1[thr] if v == "M1" else (s_inj[v] >= thr) & (s_org[v] < thr)


def matched(v, target):
    for thr in (K1 if v == "M1" else GRIDS[v]):
        if far(v, thr) <= target:
            return thr
    return None


def pct(a):
    return f"{a.mean() * 100:4.0f}" if len(a) else "   -"


def report(v, thr):
    r = rec(v, thr)
    by_r = "".join(pct(r[cov & (ratio >= lo) & (ratio < hi)]) for lo, hi in zip(RATIO_BINS[:-1], RATIO_BINS[1:]))
    by_d = "".join(pct(r[cov & (delay >= lo) & (delay < hi)]) for lo, hi in zip(DELAY_BINS[:-1], DELAY_BINS[1:]))
    say(f"  {v:4s} {thr:>7g} {far(v, thr):8.4f} {len(false_flares(v, thr)):5d}  {pct(r[cov])} {pct(r)}   "
        f"{by_r}   {by_d}")


def header():
    say("  find   thresh  FAR/yr  false  rec% rec%   recovered % by peak ratio   recovered % by delay (yr)")
    say("                                 cov  all   .03  .1  .3   1 (to 3)   .27   1   2   4   6 (to 10)")


say(f"STEP 3: fair comparison of the finders. {len(win)} TDEs, {len(inj)} injected flares.")
say(f"Pre-TDE data (more than {PRE_GAP:g} d before the main peak): {pre_yr:.0f} TDE-years. "
    f"Post-peak search span: {post_yr:.0f} TDE-years.")
say("FAR/yr = false flares per TDE per year, counted in the pre-TDE data; false = their number;")
say("rec% cov = recovered among injections with >= 3 nights of data on the flare; rec% all = among all injections.")
no_inj = [w["name"] for w in win if w.get("main_ok", "1") == "0"]
if no_inj:
    say(f"No injections for {len(no_inj)} TDEs whose main flare ATLAS does not detect: " + ", ".join(no_inj))

def shares(sel):
    if not sel.any():
        return "       -" * 3
    return "".join(f"{np.mean(status[sel] == q) * 100:8.0f}" for q in ("covered", "gap", "after_end"))


say("\nWhere the injected flares fell (% of injections):")
say("  delay (yr)    covered   gap  after_end")
for lo, hi in zip(DELAY_BINS[:-1], DELAY_BINS[1:]):
    say(f"  {lo:>4g} to {hi:<4g}  " + shares((delay >= lo) & (delay < hi)))
say("  all           " + shares(np.ones(len(status), bool)))

say("\nA. Step 2 settings (M1 5 sigma, M2 score 5, M3 Delta BIC 10): their false-alarm rates differ a lot")
header()
for v in ALL:
    if v in STEP2:
        report(v, STEP2[v])

for target in TARGETS:
    say(f"\nB. Equal false-alarm rate: at most {target:g} false flares per TDE-year "
        f"(about {target * post_yr:.0f} false repeats expected in the post-peak search)")
    header()
    for v in ALL:
        thr = matched(v, target)
        if thr is None:
            say(f"  {v:4s}  no threshold reaches this false-alarm rate")
        else:
            report(v, thr)

T_REF = 0.01
say(f"\nC. Flares in the ORIGINAL light curves more than 1 yr after the main peak, at the thresholds for FAR {T_REF:g}")
say("   (repeat candidates or false alarms that the pre-TDE test does not catch, such as long tails):")
for v in ALL:
    thr = matched(v, T_REF)
    if thr is None:
        continue
    ev = [o for o in orig if o["method"] == key(v, thr) and float(o["days_from_peak"]) > 365
          and (v == "M1" or float(o["score"]) >= thr)]
    names = sorted({o["name"] for o in ev})
    say(f"  {v} (threshold {thr:g}): {len(ev)} flares in {len(names)} TDEs: " + ", ".join(names))
say("published repeating TDEs at these thresholds (days from the main peak):")
for n in KNOWN:
    parts = []
    for v in ALL:
        thr = matched(v, T_REF)
        if thr is None:
            continue
        ds = [o["days_from_peak"].split(".")[0] for o in orig if o["name"] == n and o["method"] == key(v, thr)
              and (v == "M1" or float(o["score"]) >= thr)]
        parts.append(f"{v} " + (", ".join(ds) if ds else "none"))
    say(f"  {n}: " + "; ".join(parts))

say("\nD. TDEs that give the pre-TDE false flares at the step 2 settings (check their main peak):")
for v in [x for x in ALL if x in STEP2]:
    ff = false_flares(v, STEP2[v])
    cnt = {}
    for s, n in ff:
        cnt[n] = cnt.get(n, 0) + 1
    top = sorted(cnt.items(), key=lambda x: -x[1])[:25]
    say(f"  {v}: {len(ff)} false flares in {len(cnt)} TDEs: " + ", ".join(f"{n} ({c})" for n, c in top))

p2 = ROOT / "04_Results" / "injections.csv"
if p2.exists():
    s2 = {(x["name"], x["delay_d"], x["ratio"]): x for x in read(p2)}
    pairs = [(x, s2[(x["name"], x["delay_d"], x["ratio"])]) for x in inj if (x["name"], x["delay_d"], x["ratio"]) in s2]
    if pairs:
        a1 = np.mean([(x["M1_k5"] == "1") == (y["M1"] == "1") for x, y in pairs]) * 100
        a2 = np.mean([(float(x["M2a_inj"]) >= 5 and float(x["M2a_orig"]) < 5) == (y["M2"] == "1") for x, y in pairs]) * 100
        say(f"\nE. Check against step 2 ({len(pairs)} identical injections): M1 at 5 sigma agrees {a1:.1f} %, "
            f"M2a at score 5 agrees {a2:.1f} %")

rows = []
for v in ALL:
    for thr in (K1 if v == "M1" else GRIDS[v]):
        r = rec(v, thr)
        rows.append(dict(method=v, threshold=float(thr), far_per_tde_yr=round(far(v, thr), 5),
                         n_false=len(false_flares(v, thr)),
                         recovered_covered=round(float(r[cov].mean()), 4) if cov.any() else "",
                         recovered_all=round(float(r.mean()), 4)))
with (RES / "step3_far_curves.csv").open("w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
(RES / "step3_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
say(f"\nsaved: {RES / 'step3_summary.txt'} and {RES / 'step3_far_curves.csv'}")
