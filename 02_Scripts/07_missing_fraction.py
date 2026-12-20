"""Step 6. How many repeating TDEs are we missing? (reads the v4 tables; runs in seconds)
For the injected population (one repeat flare per TDE, delay uniform in 100 d to 10 yr, peak ratio log-uniform in
0.03 to 3), the detection probability P of a finder is the recovered fraction among ALL injections, at the
threshold that gives 0.01 false flares per TDE-year. The misses are split by reason: the repeat comes after the
last ATLAS night, it falls in a data gap, or it has data but is not found (too faint or blended with the main
flare). With k vetted repeaters among the N TDEs that received injections, the fraction of TDEs that repeat is
f = k / (N P), with a 68 % Poisson interval on k (Gehrels 1986 style, from the chi-square distribution).
Output: 04_Results/step6_missing.txt"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

sys.stdout.reconfigure(encoding="utf-8")
RES = Path(r"E:\Repeating_TDE_Injection_Tests\04_Results")
FAR_T = 0.01
VETTED = ["AT2018fyk", "AT2022dbl", "AT2022czy"]  # repeat flares found by the search and confirmed by checks
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


far = read(RES / "step3_far_curves.csv")
inj = read(RES / "injections_v4.csv")
win = read(RES / "tde_windows_v4.csv")
status = np.array([x["status"] for x in inj])
ratio = np.array([float(x["ratio"]) for x in inj])
delay = np.array([float(x["delay_d"]) for x in inj]) / 365.25
n_tde = sum(w["main_ok"] == "1" for w in win)
ok_names = {w["name"] for w in win if w["main_ok"] == "1"}


def threshold(v, target=FAR_T):
    for r in far:
        if r["method"] == v and float(r["far_per_tde_yr"]) <= target:
            return float(r["threshold"])
    return None


def recovered(v, thr):
    if v == "M1":
        return np.array([x[f"M1_k{int(thr)}"] == "1" for x in inj])
    si = np.array([float(x[f"{v}_inj"]) for x in inj])
    so = np.array([float(x[f"{v}_orig"]) for x in inj])
    return (si >= thr) & (so < thr)


def poisson68(k):
    a = 1 - 0.6827
    lo = 0.5 * chi2.ppf(a / 2, 2 * k) if k > 0 else 0.0
    return lo, 0.5 * chi2.ppf(1 - a / 2, 2 * k + 2)


say("STEP 6: how many repeating TDEs are we missing?")
say(f"{n_tde} TDEs with injections, {len(inj)} injected repeat flares; thresholds for {FAR_T:g} false flares per "
    "TDE-year.")
say("Injected population: one repeat per TDE, delay 100 d to 10 yr (uniform), peak 0.03 to 3 times the main peak "
    "(log-uniform).\n")
say("Fate of the injected repeat flares (% of all):")
say("  finder  found   data but missed   in a gap   after the last ATLAS night")
for v in ("M3b", "M4b", "M1"):
    rec = recovered(v, threshold(v))
    cov = status == "covered"
    say(f"  {v:5s}  {rec.mean() * 100:5.1f}   {(cov & ~rec).mean() * 100:14.1f}   "
        f"{((status == 'gap') & ~rec).mean() * 100:8.1f}   {((status == 'after_end') & ~rec).mean() * 100:10.1f}")

v = "M3b"
rec = recovered(v, threshold(v))
p_all = rec.mean()
cov = status == "covered"
say(f"\nBest finder {v}: P = {p_all * 100:.1f} % of all repeats; {rec[cov].mean() * 100:.1f} % of those with data; "
    f"{rec[status != 'after_end'].mean() * 100:.1f} % of those that happened before the last ATLAS night.")
missed_cov = cov & ~rec
say(f"Repeats with data but missed by {v}: {missed_cov.sum()}; of these, {np.mean(ratio[missed_cov] < 0.3) * 100:.0f} % "
    f"are fainter than 0.3 of the main peak and {np.mean(delay[missed_cov] < 1) * 100:.0f} % come within 1 yr of it.")
lit = (delay >= 1) & (delay < 4) & (ratio >= 0.3)
say(f"Repeats like the published ones (1 to 4 yr later, at least 0.3 of the main peak): P = {rec[lit].mean() * 100:.1f} "
    f"% of all, {rec[lit & cov].mean() * 100:.1f} % of those with data.")

say(f"\nVetted repeaters among the {n_tde} TDEs: " + ", ".join(f"{n} ({'in' if n in ok_names else 'NOT in'} the set)"
                                                         for n in VETTED))
for k, label in ((sum(n in ok_names for n in VETTED), "all vetted"), (2, "without the new candidate AT2022czy")):
    lo, hi = poisson68(k)
    f, flo, fhi = k / (n_tde * p_all), lo / (n_tde * p_all), hi / (n_tde * p_all)
    say(f"  k = {k} ({label}): f = {f * 100:.0f} % of TDEs repeat (68 %: {flo * 100:.0f} to {fhi * 100:.0f} %); "
        f"about {1 / p_all - 1:.1f} repeats missed for every one found; expected repeaters in the sample "
        f"{f * n_tde:.0f}")
say("\nCaveat: f depends on the assumed delay and brightness distribution of the repeats. If most repeats are fainter "
    "than 0.3 of the main peak, f is higher; if they all come 1 to 4 yr later and are bright, f is lower.")
(RES / "step6_missing.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\nsaved {RES / 'step6_missing.txt'}")
