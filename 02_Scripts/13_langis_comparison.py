"""Step 13 (15 Dec 2026). Two checks asked by the paper outline.
A. The repeating-flare sample of TDECat (Langis et al. 2026, A&A 707, A171, Table 2: 11 TDEs with more than one flare
   and the time between the peaks). For each: is it in our sample, does ATLAS detect its main flare, and do our
   finders report the other flare at FAR 0.01 and 0.03? ATLAS events (original_events_v4.csv) count when they lie
   within max(60 d, 15 % of the separation) of the main peak +/- the separation and at least 30 d from the main peak.
   Flares from before the ATLAS data are looked up in the CRTS look-back (crts_events.csv, real curves), within
   max(0.5 yr, 15 %) of the separation.
B. The repeat fraction for delays of 1 to 10 yr only. Real candidates were vetted only more than 1 yr after the main
   peak, so k and the completeness P should use the same delay range.
Outputs: 04_Results/langis_comparison.txt and langis_comparison.json (read by paper_numbers.py, prefix lc_)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
RES = ROOT / "04_Results"
METHODS = ("M1", "M2a", "M2b", "M3a", "M3b", "M4a", "M4b")
# Langis et al. (2026), Table 2: name and time between the flare peaks in days (AT2022exr: first to second flare)
LANGIS = [("AT2024pvu", 6535), ("AT2022exr", 110), ("AT2022dbl", 695), ("AT2022agi", 3760), ("AT2021uvz", 55),
          ("AT2021mhg", 710), ("AT2020vdq", 995), ("AT2020acka", 300), ("AT2019azh", 5295), ("AT2019ehz", 300),
          ("AT2018fyk", 1350)]
VETTED = ("AT2018fyk", "AT2022dbl", "AT2022czy")
lines, J = [], {}


def say(s=""):
    print(s)
    lines.append(s)


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


far = read(RES / "step3_far_curves.csv")
win = {w["name"]: w for w in read(RES / "tde_windows_v4.csv")}
events = read(RES / "original_events_v4.csv")
crts = [e for e in read(RES / "crts_events.csv") if e["curve"] == "orig"]
pn = json.loads((RES / "paper_numbers.json").read_text(encoding="utf-8"))


def threshold(v, target):
    for r in far:
        if r["method"] == v and float(r["far_per_tde_yr"]) <= target:
            return float(r["threshold"])
    return None


THR = {t: {v: threshold(v, t) for v in METHODS} for t in (0.01, 0.03)}
CRTS_THR = {"M1": pn["crts_thr_M1"], "M3b": pn["crts_thr_M3b"]}


def atlas_hits(name, sep, target):
    tol = max(60.0, 0.15 * sep)
    found = {}
    for e in events:
        if e["name"] != name:
            continue
        d = float(e["days_from_peak"])
        if abs(d) < 30 or min(abs(d - sep), abs(d + sep)) > tol:
            continue
        m = e["method"]
        v = "M1" if m.startswith("M1_k") else m
        thr = THR[target][v]
        ok = (m == f"M1_k{int(thr)}") if v == "M1" else float(e["score"]) >= thr
        if ok:
            found.setdefault(v, round(d))
    return found


def best_scores(name, sep):
    """Largest score of each finder near the expected time, as a fraction of its FAR 0.01 threshold."""
    tol = max(60.0, 0.15 * sep)
    out = {}
    for e in events:
        d = float(e["days_from_peak"])
        if e["name"] != name or abs(d) < 30 or min(abs(d - sep), abs(d + sep)) > tol:
            continue
        v = "M1" if e["method"].startswith("M1_k") else e["method"]
        s = float(e["score"]) / THR[0.01][v]
        out[v] = max(out.get(v, 0.0), s)
    return {k: round(x, 2) for k, x in out.items()}


def crts_hits(name, sep):
    yr, tol = sep / 365.25, max(0.5, 0.15 * sep / 365.25)
    best = {}
    for e in crts:
        if e["name"] == name and abs(float(e["years_before"]) - yr) <= tol:
            v = "M1" if e["method"].startswith("M1_k") else e["method"]
            best[v] = max(best.get(v, 0.0), float(e["score"]))
    return best


say("A. TDECat repeating-flare sample (Langis et al. 2026, Table 2) against our finders")
say(f"   FAR 0.01 thresholds: " + ", ".join(f"{v} {THR[0.01][v]:g}" for v in METHODS))
say(f"   CRTS FAR 0.01 thresholds: M1 k = {CRTS_THR['M1']:g}, M3b {CRTS_THR['M3b']:g}\n")
rows = []
for name, sep in LANGIS:
    w = win.get(name)
    row = dict(name=name, sep_d=sep, in_sample=w is not None, main_ok=bool(w and w["main_ok"] == "1"))
    if w is None:
        row["note"] = "not in our ATLAS sample"
    else:
        pk, first, last = float(w["peak_mjd"]), float(w["first_mjd"]), float(w["last_mjd"])
        after_in = pk + sep <= last
        before_in = pk - sep >= first
        row["where"] = "ATLAS" if (after_in or before_in) else "before ATLAS"
        if sep < 100:
            row["class"] = "double peak (< 100 d)"
        elif sep < 365:
            row["class"] = "100 d to 1 yr"
        elif after_in or before_in:
            row["class"] = "1 to 10 yr, in ATLAS"
        else:
            row["class"] = "> ATLAS span (CRTS era)"
        if after_in or before_in:
            row["found_001"] = atlas_hits(name, sep, 0.01)
            row["found_003"] = atlas_hits(name, sep, 0.03)
            row["score_over_thr_001"] = best_scores(name, sep)
        else:
            c = crts_hits(name, sep)
            row["crts_best"] = c
            row["crts_found_001"] = [v for v in ("M1", "M3b") if v in c and c[v] >= CRTS_THR[v]]
    rows.append(row)
    say(f"  {name}: separation {sep} d; " + "; ".join(f"{k} {v}" for k, v in row.items()
                                                         if k not in ("name", "sep_d")))

atlas_1to10 = [r for r in rows if r.get("class") == "1 to 10 yr, in ATLAS"]
J["n_langis"] = len(LANGIS)
J["n_langis_in_sample"] = sum(r["in_sample"] for r in rows)
J["n_langis_1to10_atlas"] = len(atlas_1to10)
J["langis_1to10_names"] = ", ".join(r["name"] for r in atlas_1to10)
for v in METHODS:
    J[f"n_langis_1to10_found_{v}_001"] = sum(v in r["found_001"] for r in atlas_1to10)
J["n_langis_short"] = sum(r.get("class") in ("double peak (< 100 d)", "100 d to 1 yr") for r in rows)
J["langis_short_names"] = ", ".join(r["name"] for r in rows if r.get("class") in ("double peak (< 100 d)",
                                                                                   "100 d to 1 yr"))
J["n_langis_crts"] = sum(r.get("class") == "> ATLAS span (CRTS era)" for r in rows)
J["langis_crts_names"] = ", ".join(r["name"] for r in rows if r.get("class") == "> ATLAS span (CRTS era)")
J["langis_crts_found_names"] = ", ".join(r["name"] for r in rows if r.get("crts_found_001"))
for r in rows:
    if "found_001" in r:
        J[f"found001_{r['name']}"] = ",".join(r["found_001"]) or "none"
        J[f"found003_{r['name']}"] = ",".join(r["found_003"]) or "none"
    if "crts_best" in r:
        J[f"crts_best_{r['name']}"] = ", ".join(f"{k} {v:g}" for k, v in r["crts_best"].items()) or "none"
say(f"\n  Separations of 1 to 10 yr inside the ATLAS data: {J['n_langis_1to10_atlas']} ({J['langis_1to10_names']}); "
    "recovered at FAR 0.01: " + ", ".join(f"{v} {J[f'n_langis_1to10_found_{v}_001']}" for v in METHODS))
say(f"  Shorter than 1 yr (outside our vetting window): {J['langis_short_names']}")
say(f"  Earlier than the ATLAS data (CRTS era): {J['langis_crts_names']}; above the CRTS FAR 0.01 threshold: "
    f"{J['langis_crts_found_names'] or 'none'}")

# ---------------------------------------------------------------- B. repeat fraction for delays of 1 to 10 yr
inj = read(RES / "injections_v4.csv")
delay = np.array([float(x["delay_d"]) for x in inj]) / 365.25
status = np.array([x["status"] for x in inj])
thr = THR[0.01]["M3b"]
rec = (np.array([float(x["M3b_inj"]) for x in inj]) >= thr) & (np.array([float(x["M3b_orig"]) for x in inj]) < thr)
n_tde = sum(w["main_ok"] == "1" for w in win.values())
k = sum(n in win and win[n]["main_ok"] == "1" for n in VETTED)
sel = delay >= 1
P = rec[sel].mean()
a = 1 - 0.6827
lo, hi = 0.5 * chi2.ppf(a / 2, 2 * k), 0.5 * chi2.ppf(1 - a / 2, 2 * k + 2)
J.update(P_ge1=round(P * 100, 1), Pcov_ge1=round(rec[sel & (status == "covered")].mean() * 100, 1),
         pct_after_end_ge1=round((status[sel] == "after_end").mean() * 100, 1),
         f_ge1=round(k / (n_tde * P) * 100), f_ge1_lo=round(lo / (n_tde * P) * 100),
         f_ge1_hi=round(hi / (n_tde * P) * 100), missed_per_found_ge1=round(1 / P - 1, 1),
         n_rep_expected_ge1=round(k / P), n_inj_ge1=int(sel.sum()), k_vetted=k, n_tde_inj=n_tde)
lo2, hi2 = 0.5 * chi2.ppf(a / 2, 4), 0.5 * chi2.ppf(1 - a / 2, 6)  # k = 2, without the new candidate AT2022czy
J.update(f_ge1_k2=round(2 / (n_tde * P) * 100), f_ge1_k2_lo=round(lo2 / (n_tde * P) * 100),
         f_ge1_k2_hi=round(hi2 / (n_tde * P) * 100))
say(f"\nB. Delays of 1 to 10 yr only ({J['n_inj_ge1']} of {len(inj)} injections): M3b at FAR 0.01 finds "
    f"{J['P_ge1']} % of all and {J['Pcov_ge1']} % of those with data; {J['pct_after_end_ge1']} % fall after the last "
    f"ATLAS night. With k = {k} vetted repeaters in {n_tde} TDEs: f = {J['f_ge1']} % (68 %: {J['f_ge1_lo']} to "
    f"{J['f_ge1_hi']} %), {J['missed_per_found_ge1']} missed per one found, {J['n_rep_expected_ge1']} expected.")
(RES / "langis_comparison.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
(RES / "langis_comparison.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
print(f"\nsaved {RES / 'langis_comparison.txt'} and .json")
