"""Step 8. Does the shape of the injected flares change the result?
The main run (v4) injects flares with an exponential decline. The robustness run (v4pl), made with
    python -I 03_injection_scores.py --shape powerlaw --use 10 --tag v4pl
re-injects the FIRST 10 of the same 40 draws per TDE (same delay, brightness, rise and decline time) with a
power-law decline (1 + dt/t0)^-p, alternating p = 5/3 (full disruption) and p = 9/4 (partial disruption).
The AI finders stay trained on exponential flares, so this also tests whether they generalise. The thresholds are
those of the main run at equal false-alarm rate: the original light curves, and so the false alarms, are the same.
Each power-law injection is compared with its exponential twin (paired test; exact binomial test on the pairs where
only one of the two was recovered).
Output: 04_Results/shape_robustness.txt"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.stdout.reconfigure(encoding="utf-8")
RES = Path(r"E:\Repeating_TDE_Injection_Tests\04_Results")
METHODS = ("M1", "M2a", "M2b", "M3a", "M3b", "M4a", "M4b")
LAWS = ("t^-1.67", "t^-2.25")
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


far = read(RES / "step3_far_curves.csv")


def threshold(v, target):
    for r in far:  # rows are in increasing threshold order
        if r["method"] == v and float(r["far_per_tde_yr"]) <= target:
            return float(r["threshold"])
    return None


def rec(x, v, thr):
    if v == "M1":
        return x[f"M1_k{int(thr)}"] == "1"
    return float(x[f"{v}_inj"]) >= thr and float(x[f"{v}_orig"]) < thr


exp = {(x["name"], x["delay_d"], x["ratio"]): x for x in read(RES / "injections_v4.csv")}
pl = read(RES / "injections_v4pl.csv")
pairs = [(exp[k], x) for x in pl if (k := (x["name"], x["delay_d"], x["ratio"])) in exp]
cov = [(a, b) for a, b in pairs if b["status"] == "covered"]
law = np.array([b["decline_law"] for _, b in cov])
q = np.array([float(b["ratio"]) for _, b in cov])
say("STEP 8: does the shape of the injected flare change the result?")
say(f"{len(pl)} power-law injections, {len(pairs)} paired with their exponential twin, {len(cov)} of them with data "
    f"on the flare (only these are compared): {np.sum(law == LAWS[0])} with t^-5/3, {np.sum(law == LAWS[1])} with "
    "t^-9/4.")
for target in (0.01, 0.003):
    say(f"\nThresholds for {target:g} false flares per TDE-year (from the main run). Recovered % of flares with data:")
    say("  finder  exponential  power law   t^-5/3  t^-9/4   change   only exp / only power law   p")
    for v in METHODS:
        thr = threshold(v, target)
        if thr is None:
            continue
        a = np.array([rec(x, v, thr) for x, _ in cov])
        b = np.array([rec(y, v, thr) for _, y in cov])
        n_a, n_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
        p = binomtest(n_a, n_a + n_b, 0.5).pvalue if n_a + n_b else 1.0
        by = "  ".join(f"{b[law == L].mean() * 100:6.1f}" for L in LAWS)
        say(f"  {v:5s}  {a.mean() * 100:10.1f}  {b.mean() * 100:9.1f}   {by}   {(b.mean() - a.mean()) * 100:+6.1f}"
            f"   {n_a:9d} / {n_b:<9d}        {p:.2g}")
say("\nBy brightness, thresholds for 0.01 (faint = below 0.3 of the main peak):")
for v in ("M1", "M3b", "M4b", "M4a"):
    thr = threshold(v, 0.01)
    a = np.array([rec(x, v, thr) for x, _ in cov])
    b = np.array([rec(y, v, thr) for _, y in cov])
    say(f"  {v:5s} faint: exponential {a[q < 0.3].mean() * 100:5.1f}  power law {b[q < 0.3].mean() * 100:5.1f}   "
        f"bright: exponential {a[q >= 0.3].mean() * 100:5.1f}  power law {b[q >= 0.3].mean() * 100:5.1f}")
(RES / "shape_robustness.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\nsaved {RES / 'shape_robustness.txt'}")
