"""Step 7b. Long-interval (5 to 19 yr) repeat fraction from the CRTS look-back (reads crts_injections.csv and
crts_events.csv from 08_crts_lookback.py). AT2024pvu's earlier flare (published by Yao et al. 2026, A&A 709, A209,
arXiv:2601.12691) is the one vetted detection (k = 1) at the FAR 0.01 thresholds (M1 7 sigma, M3b 472).
Prints the CRTS events of AT2019azh and AT2024pvu, and f = k / (N P) with a 68 % Poisson interval.
Usage: python -I 08b_crts_long_interval.py > 04_Results/crts_long_interval.txt"""
import csv, sys
import numpy as np
from scipy.stats import chi2
sys.stdout.reconfigure(encoding="utf-8")
R = r"E:\Repeating_TDE_Injection_Tests\04_Results"
ev = list(csv.DictReader(open(R + r"\crts_events.csv", encoding="utf-8")))
print("AT2019azh CRTS events (real curve):")
for r in ev:
    if r["name"] == "AT2019azh" and r["curve"] == "orig":
        print("  ", r["method"], r["years_before"], "yr before, score", r["score"])
print("AT2024pvu CRTS events (real curve):")
for r in ev:
    if r["name"] == "AT2024pvu" and r["curve"] == "orig":
        print("  ", r["method"], r["years_before"], "yr before, score", r["score"])
inj = list(csv.DictReader(open(R + r"\crts_injections.csv", encoding="utf-8")))
d = np.array([float(x["delay_yr"]) for x in inj]); q = np.array([float(x["ratio"]) for x in inj])
st = np.array([x["status"] for x in inj]); n_t = len({x["name"] for x in inj})
print(f"\n{n_t} TDEs with CRTS injections")
lo68, hi68 = 0.5 * chi2.ppf(0.15865, 2), 0.5 * chi2.ppf(0.84135, 4)
for lab, rec in (("M1 k=7", np.array([x["M1_k7"] == "1" for x in inj])),
                 ("M3b 472", np.array([float(x["M3b_inj"]) >= 472.11 and float(x["M3b_orig"]) < 472.11 for x in inj]))):
    for sl, s in (("5-19 yr, all ratios", d >= 5), ("5-19 yr, ratio>=0.3", (d >= 5) & (q >= 0.3)), ("5-19 yr, ratio>=1", (d >= 5) & (q >= 1))):
        p = rec[s].mean()
        print(f"{lab:8s} {sl:22s} P(all)={p*100:5.1f}%  P(with data)={rec[s & (st=='covered')].mean()*100:5.1f}%  "
              f"k=1 -> f={1/(n_t*p)*100:4.0f}% (68%: {lo68/(n_t*p)*100:.0f} to {hi68/(n_t*p)*100:.0f}%)")

