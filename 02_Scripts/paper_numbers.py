"""Every number for the paper, computed from the result files (nothing typed by hand).
Run after all analysis steps. Writes 04_Results/paper_numbers.json (key -> value) and paper_numbers.txt (readable),
and checks the CLAIMS the text makes (each must print TRUE). In the manuscript every number is written as {key}
and filled from the JSON, so no number can drift from the results.
Usage: python -I 02_Scripts\\paper_numbers.py"""
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
RES = ROOT / "04_Results"
N = {}  # all numbers
METHODS = ("M1", "M2a", "M2b", "M3a", "M3b", "M4a", "M4b")
FARS = {"003": 0.03, "001": 0.01, "0003": 0.003}


def read(p, **kw):
    with p.open(encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh, **kw))


def r1(x):
    return round(float(x), 1)


def poisson68(k):
    a = 1 - 0.6827
    return (0.5 * chi2.ppf(a / 2, 2 * k) if k > 0 else 0.0), 0.5 * chi2.ppf(1 - a / 2, 2 * k + 2)


# ------------------------------------------------------------------ A. data and step 1
s1 = (RES / "step1_console.txt").read_text(encoding="utf-8", errors="replace")
m = re.search(r"TDEs with ATLAS data: (\d+) of (\d+)\s+\(TDECat (\d+), TNS (\d+)\)", s1)
N.update(n_tde_atlas=int(m[1]), n_tde_all=int(m[2]), n_tdecat=int(m[3]), n_tns=int(m[4]))
m = re.search(r"exposures: (\d+) raw, (\d+) kept \(([\d.]+) %\)", s1)
N.update(n_exp_raw=int(m[1]), n_exp_kept=int(m[2]), pct_exp_kept=float(m[3]))
m = re.search(r"median nights per TDE: o (\d+), c (\d+)", s1)
N.update(med_nights_o=int(m[1]), med_nights_c=int(m[2]))
m = re.search(r"main peak found: (\d+) of (\d+)", s1)
N.update(n_main_peak=int(m[1]))
m = re.search(r"median years of data before / after the main peak: ([\d.]+) / ([\d.]+)", s1)
N.update(med_yr_before=float(m[1]), med_yr_after=float(m[2]))
m = re.search(r"error scale from the baseline: median ([\d.]+)", s1)
N.update(err_scale_med=float(m[1]))

# ------------------------------------------------------------------ B. step 3 (v4)
win = read(RES / "tde_windows_v4.csv")
inj = read(RES / "injections_v4.csv")
orig = read(RES / "original_events_v4.csv")
far = read(RES / "step3_far_curves.csv")
N.update(n_tde_usable=len(win), n_tde_inj=sum(w["main_ok"] == "1" for w in win),
         n_tde_no_main=sum(w["main_ok"] == "0" for w in win), n_inj=len(inj), n_inj_per_tde=40,
         pre_gap_d=200, post_start_d=100)
N["pre_tde_yr"] = round(sum(max(0.0, float(w["peak_mjd"]) - 200 - float(w["first_mjd"])) for w in win) / 365.25)
N["post_tde_yr"] = round(sum(max(0.0, float(w["last_mjd"]) - float(w["peak_mjd"]) - 100) for w in win) / 365.25)
status = np.array([x["status"] for x in inj])
cov = status == "covered"
ratio = np.array([float(x["ratio"]) for x in inj])
delay = np.array([float(x["delay_d"]) for x in inj]) / 365.25
for st in ("covered", "gap", "after_end"):
    N[f"pct_{st}"] = r1(np.mean(status == st) * 100)
for lo, hi, key in ((0.27, 1, "lt1"), (6, 10, "6to10")):
    s = (delay >= lo) & (delay < hi)
    N[f"pct_covered_{key}"] = r1(np.mean(status[s] == "covered") * 100)
    N[f"pct_after_end_{key}"] = r1(np.mean(status[s] == "after_end") * 100)


def thr_at(v, target):
    for r in far:
        if r["method"] == v and float(r["far_per_tde_yr"]) <= target:
            return float(r["threshold"]), float(r["far_per_tde_yr"]), int(r["n_false"])
    return None


def rec(v, thr, rows=inj):
    if v == "M1":
        return np.array([x[f"M1_k{int(thr)}"] == "1" for x in rows])
    return np.array([float(x[f"{v}_inj"]) >= thr and float(x[f"{v}_orig"]) < thr for x in rows])


REC = {}
for v in METHODS:
    for tag, target in FARS.items():
        thr, fr, nf = thr_at(v, target)
        r = rec(v, thr)
        REC[(v, tag)] = (thr, r)
        N[f"thr_{v}_{tag}"] = thr
        N[f"far_{v}_{tag}"] = round(fr, 4)
        N[f"nfalse_{v}_{tag}"] = nf
        N[f"rec_{v}_{tag}"] = r1(r[cov].mean() * 100)
        N[f"recall_{v}_{tag}"] = r1(r.mean() * 100)
for v, thr in (("M1", 5), ("M2a", 5), ("M2b", 5), ("M3a", 10), ("M3b", 10)):  # step 2 settings
    row = [r for r in far if r["method"] == v and abs(float(r["threshold"]) - thr) < 1e-9][0]
    N[f"far_step2_{v}"] = round(float(row["far_per_tde_yr"]), 4)
    N[f"nfalse_step2_{v}"] = int(row["n_false"])
    N[f"rec_step2_{v}"] = r1(float(row["recovered_covered"]) * 100)
N["n_false_expected_001"] = round(0.01 * N["post_tde_yr"])
RB = ((0.03, 0.1, "r003"), (0.1, 0.3, "r01"), (0.3, 1, "r03"), (1, 3, "r1"))
DB = ((0.27, 1, "d0"), (1, 2, "d1"), (2, 4, "d2"), (4, 6, "d4"), (6, 10, "d6"))
for v in ("M1", "M3b", "M4a", "M4b"):
    r = REC[(v, "001")][1]
    for lo, hi, key in RB:
        N[f"rec_{v}_001_{key}"] = r1(r[cov & (ratio >= lo) & (ratio < hi)].mean() * 100)
    for lo, hi, key in DB:
        N[f"rec_{v}_001_{key}"] = r1(r[cov & (delay >= lo) & (delay < hi)].mean() * 100)

# known repeaters at the FAR 0.01 thresholds
for name, key in (("AT2018fyk", "fyk"), ("AT2020vdq", "vdq"), ("AT2022dbl", "dbl")):
    for v in METHODS:
        thr = REC[(v, "001")][0]
        mk = f"M1_k{int(thr)}" if v == "M1" else v
        ds = [float(o["days_from_peak"]) for o in orig if o["name"] == name and o["method"] == mk
              and (v == "M1" or float(o["score"]) >= thr) and float(o["days_from_peak"]) > 300]
        N[f"known_{key}_{v}"] = round(max(ds)) if ds else None

# ------------------------------------------------------------------ C. how many repeats are missed (M3b, FAR 0.01)
r = REC[("M3b", "001")][1]
p_all = r.mean()
N.update(P_found=r1(p_all * 100), P_data_missed=r1(np.mean(cov & ~r) * 100),
         P_gap=r1(np.mean((status == "gap") & ~r) * 100), P_after=r1(np.mean((status == "after_end") & ~r) * 100),
         P_before_end=r1(r[status != "after_end"].mean() * 100),
         pct_missed_faint=round(np.mean(ratio[cov & ~r] < 0.3) * 100),
         pct_missed_lt1yr=round(np.mean(delay[cov & ~r] < 1) * 100),
         missed_per_found=r1(1 / p_all - 1))
lit = (delay >= 1) & (delay < 4) & (ratio >= 0.3)
N.update(P_lit_all=r1(r[lit].mean() * 100), P_lit_cov=r1(r[lit & cov].mean() * 100))
for k, key in ((3, "k3"), (2, "k2")):
    lo, hi = poisson68(k)
    N[f"f_{key}"] = round(k / (N["n_tde_inj"] * p_all) * 100)
    N[f"f_{key}_lo"] = round(lo / (N["n_tde_inj"] * p_all) * 100)
    N[f"f_{key}_hi"] = round(hi / (N["n_tde_inj"] * p_all) * 100)
    N[f"n_rep_expected_{key}"] = round(k / p_all)

# ------------------------------------------------------------------ D. AT2022czy seen by each ATLAS unit
units = {}
for line in (ROOT / "01_Data" / "ATLAS" / "AT2022czy_atlas_fp.txt").read_text(encoding="utf-8").splitlines():
    if line.startswith("#"):
        continue
    p = line.split()
    mjd, ujy, dujy, chin, obs = float(p[0]), float(p[3]), float(p[4]), float(p[7]), p[18][:3]
    if 60440 <= mjd < 60540 and dujy > 0 and chin < 10:
        units.setdefault(obs, []).append((ujy, dujy))
for u, a in units.items():
    a = np.array(a)
    w = 1 / a[:, 1] ** 2
    N[f"czy_{u}_flux"] = round(float((a[:, 0] * w).sum() / w.sum()))
    N[f"czy_{u}_err"] = round(float(1 / np.sqrt(w.sum())))
N["czy_n_units"] = len(units)
N["czy_delay_d"] = N.get("czy_delay_d") or round(max(float(o["days_from_peak"]) for o in orig
                                                     if o["name"] == "AT2022czy" and o["method"] == "M3b"))

# ------------------------------------------------------------------ E. CRTS look-back
ci = read(RES / "crts_injections.csv")
ce = read(RES / "crts_events.csv")
cst = np.array([x["status"] for x in ci])
cdel = np.array([float(x["delay_yr"]) for x in ci])
cq = np.array([float(x["ratio"]) for x in ci])
cs = (RES / "crts_summary.txt").read_text(encoding="utf-8")
m = re.search(r"(\d+) TDEs with at least 30 CRTS nights.*?; (\d+) TDE-years of CRTS data; (\d+) injected earlier "
              r"flares in (\d+) TDEs", cs)
N.update(crts_n_tde=int(m[1]), crts_yr=int(m[2]), crts_n_inj=int(m[3]), crts_n_tde_inj=int(m[4]))
s5 = cdel >= 5
for st in ("covered", "gap", "outside"):
    N[f"crts_pct_{st}_5to19"] = r1(np.mean(cst[s5] == st) * 100)
crts_thr = {"M1": None, "M3b": None}
block = cs.split("At most 0.01 false")[1].split("\n\n")[0]
for v in ("M1", "M3b"):
    m = re.search(rf"^\s+{v}\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)", block, re.M)
    crts_thr[v] = float(m[1])
    N.update({f"crts_thr_{v}": float(m[1]), f"crts_far_{v}": float(m[2]), f"crts_nfalse_{v}": int(m[3]),
              f"crts_rec_{v}": int(m[4])})
crec = np.array([x["M1_k7"] == "1" for x in ci]) if crts_thr["M1"] == 7 else None
if crec is not None:
    lo, hi = poisson68(1)
    for lab, s in (("all", s5), ("bright03", s5 & (cq >= 0.3)), ("bright1", s5 & (cq >= 1))):
        p = crec[s].mean()
        N[f"crts_P_{lab}"] = r1(p * 100)
        N[f"crts_Pcov_{lab}"] = r1(crec[s & (cst == "covered")].mean() * 100)
        N[f"crts_f_{lab}"] = round(1 / (N["crts_n_tde_inj"] * p) * 100)
        N[f"crts_f_{lab}_lo"] = round(lo / (N["crts_n_tde_inj"] * p) * 100)
        N[f"crts_f_{lab}_hi"] = round(hi / (N["crts_n_tde_inj"] * p) * 100)
for name, key in (("AT2024pvu", "pvu"), ("AT2019azh", "azh")):
    ev = [x for x in ce if x["name"] == name and x["curve"] == "orig" and x["method"].startswith("M1_k")]
    best = max(ev, key=lambda x: int(x["method"][4:]))
    # flare epoch = the 3-sigma event nearest to the most significant one (at 3 sigma all nights of the flare are
    # linked, so its time is the flare peak; this is also the time marked in Fig. 7)
    k3 = [x for x in ev if x["method"] == "M1_k3"]
    epoch = min(k3, key=lambda x: abs(float(x["years_before"]) - float(best["years_before"])))
    N[f"crts_{key}_yr"] = float(epoch["years_before"])
    N[f"crts_{key}_yr_kmax_event"] = float(best["years_before"])
    N[f"crts_{key}_kmax"] = int(best["method"][4:])

# ------------------------------------------------------------------ F. flare-shape robustness
pl = read(RES / "injections_v4pl.csv")
expd = {(x["name"], x["delay_d"], x["ratio"]): x for x in inj}
pairs = [(expd[(x["name"], x["delay_d"], x["ratio"])], x) for x in pl if x["status"] == "covered"]
N.update(shape_n_inj=len(pl), shape_n_cov=len(pairs))
for v in METHODS:
    for tag in ("001", "0003"):
        thr = REC[(v, tag)][0]
        a = rec(v, thr, [p[0] for p in pairs]).mean() * 100
        b = rec(v, thr, [p[1] for p in pairs]).mean() * 100
        N[f"shape_exp_{v}_{tag}"], N[f"shape_pl_{v}_{tag}"], N[f"shape_diff_{v}_{tag}"] = r1(a), r1(b), r1(b - a)

# ------------------------------------------------------------------ G. AI variants and thin windows
av = RES / "ai_variants.csv"
if av.exists():
    for x in read(av):
        k = x["variant"].replace("-", "_")
        N[f"aiv_{k}_001"], N[f"aiv_{k}_0003"] = float(x["rec_cov_0.01"]), float(x["rec_cov_0.003"])
    t = (RES / "ai_variants.txt").read_text(encoding="utf-8")
    m = re.search(r"([\d.]+) % of all (\d+) windows", t)
    N.update(thin_pct_windows=float(m[1]), n_ai_windows=int(m[2]))
    m = re.search(r"\((\d+) of (\d+)\)", t)
    N.update(thin_n_cov=int(m[1]), thin_n_cov_total=int(m[2]))

# ------------------------------------------------------------------ H. referee checks (11, 12) and the TDECat
# repeating-flare sample plus the 1 to 10 yr repeat fraction (13_langis_comparison.py)
for fname, prefix in (("review_checks.json", "rc_"), ("finder_timing.json", "time_"),
                      ("langis_comparison.json", "lc_"), ("ai_seed_test.json", "seed_"),
                      ("completeness_models.json", "cm_"),
                      ("combined_finders.json", "cb_"), ("reviewer_checks.json", "rv_")):
    p = RES / fname
    if p.exists():
        for k, v in json.loads(p.read_text(encoding="utf-8")).items():
            N[prefix + re.sub(r"[^A-Za-z0-9_]+", "_", k).strip("_")] = v

# ------------------------------------------------------------------ claims made in the text
best001 = max(METHODS, key=lambda v: N[f"rec_{v}_001"])
best0003 = max(METHODS, key=lambda v: N[f"rec_{v}_0003"])
CLAIMS = [
    ("M3b recovers 3 of the 4 TDECat repeaters with 1 to 10 yr separations inside the ATLAS data (FAR 0.01)",
     N.get("lc_n_langis_1to10_found_M3b_001") == 3),
    ("Of the three CRTS-era TDECat repeaters only AT2024pvu passes the CRTS FAR 0.01 threshold",
     N.get("lc_langis_crts_found_names") == "AT2024pvu"),
    ("The 1 to 10 yr repeat fraction is within 2 points of the 100 d to 10 yr value",
     N.get("lc_f_ge1") is not None and abs(N["lc_f_ge1"] - N["f_k3"]) <= 2),
    ("M3b has the highest recovery at 0.01 false flares per TDE-yr", best001 == "M3b"),
    ("Over 10 AI trainings the mean M4b recovery at FAR 0.01 lies below M3b and above M1",
     N.get("seed_M4b_001_mean") is not None and N["rec_M1_001"] < N["seed_M4b_001_mean"] < N["rec_M3b_001"]),
    ("The main AI training is the lowest of the 10 for M4b at FAR 0.01 and 0.003",
     N.get("seed_M4b_001_min") == N["rec_M4b_001"] and N.get("seed_M4b_0003_min") == N["rec_M4b_0003"]),
    ("The seed test repeats the main AI training exactly", N.get("seed_main_repro_maxdiff", 1) == 0),
    ("M4a stays the weakest finder in every AI training (its best seed is below M1 at every FAR)",
     all(N.get(f"seed_M4a_{t}_max", 999) < N[f"rec_M1_{t}"] for t in FARS)),
    ("M4a has the lowest recovery at every false-alarm rate",
     all(min(METHODS, key=lambda v: N[f"rec_{v}_{t}"]) == "M4a" for t in FARS)),
    ("At the step 2 settings M2 and M3 have 10 to 40 times more false flares than M1",
     all(10 <= N[f"nfalse_step2_{v}"] / N["nfalse_step2_M1"] <= 40 for v in ("M2a", "M2b", "M3a", "M3b"))),
    ("More than 60 % of injected repeats fall after the last ATLAS night", N["pct_after_end"] > 60),
    ("Over 80 % of repeats missed despite data are fainter than 0.3 of the main peak", N["pct_missed_faint"] > 80),
    ("Every finder recovers AT2020vdq's second flare (+951 d) at FAR 0.01",
     all(N[f"known_vdq_{v}"] is not None and abs(N[f"known_vdq_{v}"] - 951) < 30 for v in METHODS)),
    ("All finders except M4a recover AT2022dbl's second flare (+714 d) at FAR 0.01",
     all(N[f"known_dbl_{v}"] is not None and abs(N[f"known_dbl_{v}"] - 714) < 30 for v in METHODS if v != "M4a")),
    ("AT2022czy's 2024 flare is seen by all four ATLAS units", N["czy_n_units"] == 4),
    ("Power-law declines change recovery by at most 5 points for every finder at FAR 0.01",
     all(abs(N[f"shape_diff_{v}_001"]) <= 5 for v in METHODS)),
    ("The finder order at FAR 0.01 is the same for power-law flares (best: M3b)",
     max(METHODS, key=lambda v: N[f"shape_pl_{v}_001"]) == "M3b"),
    ("No covered injected flare has a thin AI window", N.get("thin_n_cov", 1) == 0),
    ("Every unsupervised variant recovers less than M4b on the same flares at FAR 0.01",
     av.exists() and all(N[k] < N["shape_exp_M4b_001"] for k in N if k.startswith("aiv_") and k.endswith("_001"))),
    ("CRTS recovers AT2024pvu's earlier flare at the M1 FAR 0.01 threshold",
     N["crts_pvu_kmax"] >= N["crts_thr_M1"]),
    ("AT2019azh's CRTS flare stays below the M1 FAR 0.01 threshold", N["crts_azh_kmax"] < N["crts_thr_M1"]),
    ("Bootstrap: M3b beats M1 in at least 95 % of resamples at FAR 0.01", N.get("rc_diff_M3b_M1_001_ppos", 0) >= 95),
    ("M3b beats M4b at FAR 0.01 (bootstrap >= 90 %, paired p < 0.01)",
     N.get("rc_diff_M3b_M4b_001_ppos", 0) >= 90 and N.get("rc_paired_M3b_M4b_p", 1) < 0.01),
    ("At FAR 0.003 the mean M3b - M4b gap over 10 trainings is within one training standard deviation",
     N.get("seed_M3b_minus_M4b_0003_mean", 99) <= N.get("seed_M4b_0003_sd", 0)),
    ("Plain Bayesian Blocks (M2a) and the threshold finder (M1) do not differ (paired p > 0.05)",
     N.get("rc_paired_M2a_M1_p", 0) > 0.05),
    ("Under the published-like prior f is below 10 %", N.get("rc_f_lit", 100) < 10),
    ("AT2022czy's 2024 flare is fainter and narrower than its 2022 TDE",
     N.get("rc_czy_2024_M_peak_o", -99) > N.get("rc_czy_main_M_peak_o", 0)
     and N.get("rc_czy_2024_fwhm_d", 999) < N.get("rc_czy_main_fwhm_d", 0)),
    ("The template scan is the slowest finder per light curve",
     N.get("time_M3_template_scan_a_and_b", 0) == max(N.get(k, 0) for k in N if k.startswith("time_M"))),
]

(RES / "paper_numbers.json").write_text(json.dumps(N, indent=1), encoding="utf-8")
out = [f"{k} = {v}" for k, v in N.items()] + ["", "CLAIMS:"] + [f"  {'TRUE ' if ok else 'FALSE'}  {c}"
                                                                for c, ok in CLAIMS]
(RES / "paper_numbers.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"{len(N)} numbers; claims TRUE {sum(ok for _, ok in CLAIMS)} of {len(CLAIMS)}")
for c, ok in CLAIMS:
    if not ok:
        print("  FALSE:", c)
print(f"saved {RES / 'paper_numbers.json'} and paper_numbers.txt")
