"""Step 17 (added 19 Dec 2026). Can two finders together find more repeats than the better one alone?
OR rule: the combined finder reports an event when either finder reports one. AND rule: only when both report
events within 150 d of each other. Events of the two finders closer than 150 d count as one flare.
Calibration uses only the pre-TDE data, as for the single finders (step 4): both finders receive the same
individual false-alarm rate (FAR), and this rate is set as high as possible while the combined FAR stays at or
below the target. No injection is used to choose the thresholds.
Main pair: M3b and M4b, the two most complete finders and the most different in design (chosen before any result).
All 21 pairs are tested at FAR 0.01 (supplementary Table S2; AND only for pairs without M1, because the M1 columns
store recovered flags, not the events in the injected light curves).
Recovery rule as for one finder (step 3): the combined finder reports an event within W = max(60 d, 2 tau) of the
injected peak, and the original light curve, at the same thresholds, has no combined event there.
68 % intervals: 1000 bootstrap resamples over the TDEs, with all thresholds re-derived in every resample.
Output: 04_Results/combined_finders.json (prefix cb_ in paper_numbers.py) and 04_Results/combined_finders.txt"""
import csv
import itertools
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2

sys.stdout.reconfigure(encoding="utf-8")
RES = Path(r"E:\Repeating_TDE_Injection_Tests\04_Results")
PRE_GAP, POST_MIN, POST_START, MERGE_D, NBOOT = 200.0, 365.0, 100.0, 150.0, 1000
K1 = (3, 4, 5, 6, 7, 8, 10, 15)
GRID = np.unique(np.round(np.r_[np.arange(0.5, 10, 0.5), np.geomspace(10, 5000, 80)], 2))  # as in step 4
GRID_M4B = np.round(np.arange(0.25, 12.01, 0.25), 2)
TARGETS = {"003": 0.03, "001": 0.01, "0003": 0.003}
METHODS = ("M1", "M2a", "M2b", "M3a", "M3b", "M4a", "M4b")
MAIN = ("M3b", "M4b")
VETTED = ("AT2018fyk", "AT2022dbl", "AT2022czy")
FC = {"or": np.geomspace(1, 1 / 8, 120), "and": np.geomspace(40, 1, 160)}  # individual FAR / target, largest first
rng = np.random.default_rng(20261219)
lines, J = [], {}


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


inj = read(RES / "injections_v4.csv")
win = read(RES / "tde_windows_v4.csv")
names = [w["name"] for w in win]
tix = {n: i for i, n in enumerate(names)}
NT = len(names)
peak = np.array([float(w["peak_mjd"]) for w in win])
pre_yr_tde = np.array([max(0.0, float(w["peak_mjd"]) - PRE_GAP - float(w["first_mjd"])) for w in win]) / 365.25
post_yr = sum(max(0.0, float(w["last_mjd"]) - float(w["peak_mjd"]) - POST_START) for w in win) / 365.25
n_inj_tde = sum(w["main_ok"] == "1" for w in win)
EV = {}
for o in read(RES / "original_events_v4.csv"):
    EV.setdefault(o["method"], []).append((tix[o["name"]], float(o["t_event"]), float(o["score"]),
                                           float(o["days_from_peak"])))
EV = {k: np.array(v) for k, v in EV.items()}
TH = {v: (np.array(K1, float) if v == "M1" else GRID_M4B if v == "M4b" else GRID) for v in METHODS}

# ---- injections
itde = np.array([tix[x["name"]] for x in inj])
status = np.array([x["status"] for x in inj])
cov = status == "covered"
delay_yr = np.array([float(x["delay_d"]) for x in inj]) / 365.25
tinj = peak[itde] + np.array([float(x["delay_d"]) for x in inj])
wwin = np.maximum(60.0, 2 * np.array([float(x["decline_d"]) for x in inj]))
S_INJ = {v: np.array([float(x[f"{v}_inj"]) for x in inj]) for v in METHODS if v != "M1"}
S_ORG = {v: np.array([float(x[f"{v}_orig"]) for x in inj]) for v in METHODS if v != "M1"}
M1REC = {k: np.array([x[f"M1_k{k}"] == "1" for x in inj]) for k in K1}


def m1_org(k):  # an M1 event in the ORIGINAL light curve within W of the injected peak
    a = EV.get(f"M1_k{k}", np.empty((0, 4)))
    key = a[:, 0] * 1e6 + a[:, 1]
    o = np.sort(key)
    q = itde * 1e6 + tinj
    return np.searchsorted(o, q + wwin, "right") > np.searchsorted(o, q - wwin, "left")


M1ORG = {k: m1_org(k) for k in K1}
for k in K1:
    assert not np.any(M1REC[k] & M1ORG[k])  # a recovered flare never has an original M1 event nearby


def inj_org(v, i):
    """(event near the injected peak in the injected curve, event there in the original curve) at threshold i."""
    t = TH[v][i]
    if v == "M1":
        k = int(t)
        return M1REC[k] | M1ORG[k], M1ORG[k]  # where the original has an event the first value is not used
    return S_INJ[v] >= t, S_ORG[v] >= t


@lru_cache(maxsize=None)
def rec_vec(rule, a, ia, b, ib):
    (ja, oa), (jb, ob) = inj_org(a, ia), inj_org(b, ib)
    if rule == "or":
        return (ja | jb) & ~oa & ~ob
    return ja & jb & ~(oa & ob)


@lru_cache(maxsize=None)
def rec_single(v, i):
    j, o = inj_org(v, i)
    return j & ~o


# ---- events in the original light curves
def rows(v, i, part):
    t = TH[v][i]
    a = EV.get(f"M1_k{int(t)}" if v == "M1" else v, np.empty((0, 4)))
    m = a[:, 3] < -PRE_GAP if part == "pre" else a[:, 3] > POST_MIN
    if v != "M1":
        m &= a[:, 2] >= t
    return a[m]


def union_counts(ra, rb):
    r = np.vstack([ra[:, :2], rb[:, :2]])
    if not len(r):
        return np.zeros(NT, int)
    r = r[np.lexsort((r[:, 1], r[:, 0]))]
    new = np.ones(len(r), bool)
    new[1:] = (r[1:, 0] != r[:-1, 0]) | (r[1:, 1] - r[:-1, 1] > MERGE_D)
    return np.bincount(r[new, 0].astype(int), minlength=NT)


def and_counts(ra, rb):
    if not len(ra) or not len(rb):
        return np.zeros(NT, int)
    kb = np.sort(rb[:, 0] * 1e6 + rb[:, 1])
    ka = ra[:, 0] * 1e6 + ra[:, 1]
    hit = np.searchsorted(kb, ka + MERGE_D, "right") > np.searchsorted(kb, ka - MERGE_D, "left")
    return np.bincount(ra[hit, 0].astype(int), minlength=NT)


@lru_cache(maxsize=None)
def comb_counts(rule, a, ia, b, ib, part="pre"):
    f = union_counts if rule == "or" else and_counts
    return f(rows(a, ia, part), rows(b, ib, part))


CNT = {v: np.array([np.bincount(rows(v, i, "pre")[:, 0].astype(int), minlength=NT) for i in range(len(TH[v]))])
       for v in METHODS}


def first_ok(farc, f):
    ok = np.flatnonzero(farc <= f * (1 + 1e-9))
    return int(ok[0]) if len(ok) else None


def calibrate(rule, a, b, target, mult):
    """Thresholds (ia, ib) for the largest common individual FAR that keeps the combined FAR <= target."""
    py = pre_yr_tde @ mult
    fa, fb = CNT[a] @ mult / py, CNT[b] @ mult / py
    for x in FC[rule]:
        ia, ib = first_ok(fa, target * x), first_ok(fb, target * x)
        if ia is None or ib is None:
            continue
        if comb_counts(rule, a, ia, b, ib) @ mult / py <= target * (1 + 1e-9):
            return ia, ib, target * x
    return None


def single(v, target, mult):
    py = pre_yr_tde @ mult
    return first_ok(CNT[v] @ mult / py, target)


ONES = np.ones(NT)
say(f"STEP 17: combined finders. {NT} TDEs, pre-TDE data {pre_yr_tde.sum():.0f} TDE-years, post-peak search "
    f"{post_yr:.0f} TDE-years; {cov.sum()} injected flares with data; events closer than {MERGE_D:g} d are merged.")


def poisson68(k):
    a = 1 - 0.6827
    return (0.5 * chi2.ppf(a / 2, 2 * k) if k > 0 else 0.0), 0.5 * chi2.ppf(1 - a / 2, 2 * k + 2)


# ---- A. the main pair at the three target FARs, with the bootstrap
a, b = MAIN
boots = {(tag, r): [] for tag in TARGETS for r in ("or", "and", "single")}
for _ in range(NBOOT):
    mult = np.bincount(rng.integers(0, NT, NT), minlength=NT).astype(float)
    w = mult[itde][cov]
    for tag, T in TARGETS.items():
        im = single(a, T, mult)
        rm = (rec_single(a, im)[cov] * w).sum() / w.sum() * 100
        boots[(tag, "single")].append(rm)
        for rule in ("or", "and"):
            c = calibrate(rule, a, b, T, mult)
            boots[(tag, rule)].append(np.nan if c is None else (rec_vec(rule, a, c[0], b, c[1])[cov] * w).sum()
                                      / w.sum() * 100)
for tag, T in TARGETS.items():
    im = single(a, T, ONES)
    r3 = rec_single(a, im)
    r4 = rec_single(b, single(b, T, ONES))
    J[f"m3b_{tag}_rec"] = round(r3[cov].mean() * 100, 1)
    J[f"m4b_{tag}_rec"] = round(r4[cov].mean() * 100, 1)
    J[f"m3b_{tag}_P_ge1"] = round(r3[delay_yr >= 1].mean() * 100, 1)
    say(f"\nFAR target {T:g}: M3b alone {J[f'm3b_{tag}_rec']}% (threshold {TH[a][im]:g}), M4b alone "
        f"{J[f'm4b_{tag}_rec']}%")
    for rule in ("or", "and"):
        ia, ib, fi = calibrate(rule, a, b, T, ONES)
        rv = rec_vec(rule, a, ia, b, ib)
        nfalse = int(comb_counts(rule, a, ia, b, ib).sum())
        bc = np.array(boots[(tag, rule)])
        dd = bc - np.array(boots[(tag, "single")])
        gained, lost = int((rv & ~r3 & cov).sum()), int((~rv & r3 & cov).sum())
        p = binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else 1.0
        P = rv[delay_yr >= 1].mean()
        k = sum(1 for n in VETTED if comb_counts(rule, a, ia, b, ib, "post")[tix[n]] > 0)
        lo, hi = poisson68(k)
        post = comb_counts(rule, a, ia, b, ib, "post")
        pre = f"{rule}_{tag}"
        J.update({f"{pre}_rec": round(rv[cov].mean() * 100, 1), f"{pre}_lo": round(float(np.nanpercentile(bc, 15.87)), 1),
                  f"{pre}_hi": round(float(np.nanpercentile(bc, 84.13)), 1),
                  f"{pre}_diff": round((rv[cov].mean() - r3[cov].mean()) * 100, 1),
                  f"{pre}_diff_lo": round(float(np.nanpercentile(dd, 15.87)), 1),
                  f"{pre}_diff_hi": round(float(np.nanpercentile(dd, 84.13)), 1),
                  f"{pre}_ppos": round(float(np.mean(dd[np.isfinite(dd)] > 0) * 100)),
                  f"{pre}_gained": gained, f"{pre}_lost": lost, f"{pre}_p": float(p),
                  f"{pre}_thr_M3b": float(TH[a][ia]), f"{pre}_thr_M4b": float(TH[b][ib]),
                  f"{pre}_far_indiv": round(fi, 4), f"{pre}_nfalse": nfalse,
                  f"{pre}_far": round(nfalse / pre_yr_tde.sum(), 4),
                  f"{pre}_P_ge1": round(P * 100, 1), f"{pre}_k": k,
                  f"{pre}_f": round(k / (n_inj_tde * P) * 100), f"{pre}_f_lo": round(lo / (n_inj_tde * P) * 100),
                  f"{pre}_f_hi": round(hi / (n_inj_tde * P) * 100),
                  f"{pre}_n_post": int(post.sum()),
                  f"{pre}_flagged": ",".join(sorted(names[i] for i in np.flatnonzero(post)))})
        say(f"  {rule.upper():3s}: thresholds M3b {TH[a][ia]:g}, M4b {TH[b][ib]:g} (individual FAR {fi:.4f}); "
            f"combined {nfalse} false flares = FAR {nfalse / pre_yr_tde.sum():.4f}; recovers {J[f'{pre}_rec']}% "
            f"(68% {J[f'{pre}_lo']} to {J[f'{pre}_hi']}); minus M3b {J[f'{pre}_diff']:+} points (68% "
            f"{J[f'{pre}_diff_lo']} to {J[f'{pre}_diff_hi']}, positive in {J[f'{pre}_ppos']}% of resamples); "
            f"gained {gained}, lost {lost}, paired p = {p:.2g}")
        say(f"       P(1 to 10 yr, all injections) = {P * 100:.1f}% (M3b alone {J[f'm3b_{tag}_P_ge1']}%); vetted "
            f"repeaters flagged {k} of 3; f = {J[f'{pre}_f']}% ({J[f'{pre}_f_lo']} to {J[f'{pre}_f_hi']}%); real "
            f"flares more than 1 yr after the peak: {int(post.sum())} in {len(np.flatnonzero(post))} TDEs "
            f"(about {T * post_yr:.0f} false expected)")
    post3 = np.bincount(rows(a, im, "post")[:, 0].astype(int), minlength=NT)
    J[f"m3b_{tag}_n_post"] = int(post3.sum())
    J[f"m3b_{tag}_flagged"] = ",".join(sorted(names[i] for i in np.flatnonzero(post3)))

# ---- B. all 21 pairs at FAR 0.01 (no bootstrap)
say("\nAll pairs at FAR 0.01 (recovered % of the flares with data; gain = over the better finder of the pair):")
say("  pair         best single   OR rec  OR gain   AND rec  AND gain")
T = 0.01
best1 = {v: rec_single(v, single(v, T, ONES))[cov].mean() * 100 for v in METHODS}
gains = {}
for a2, b2 in itertools.combinations(METHODS, 2):
    tag2 = f"{a2}_{b2}"
    bs = max(best1[a2], best1[b2])
    out = {}
    for rule in ("or", "and"):
        if rule == "and" and "M1" in (a2, b2):
            continue
        c = calibrate(rule, a2, b2, T, ONES)
        if c is None:
            continue
        out[rule] = rec_vec(rule, a2, c[0], b2, c[1])[cov].mean() * 100
        J[f"pair_{tag2}_{rule}"] = round(out[rule], 1)
        J[f"pair_{tag2}_{rule}_gain"] = round(out[rule] - bs, 1)
        gains[(tag2, rule)] = out[rule] - bs
    J[f"pair_{tag2}_best"] = round(bs, 1)
    say(f"  {a2:4s} + {b2:4s}   {bs:6.1f}      " + "   ".join(
        f"{out[r]:6.1f}  {out[r] - bs:+6.1f}" if r in out else "     n/a       " for r in ("or", "and")))
bestp = max(gains, key=gains.get)
J["pairs_best"] = bestp[0].replace("_", " + ")
J["pairs_best_rule"] = bestp[1].upper()
J["pairs_best_gain"] = round(gains[bestp], 1)
J["pairs_best_rec"] = round(J[f"pair_{bestp[0]}_{bestp[1]}"], 1)
J["pairs_n_or_pos"] = sum(1 for (p, r), g in gains.items() if r == "or" and g > 0)
J["pairs_n_and_pos"] = sum(1 for (p, r), g in gains.items() if r == "and" and g > 0)
J["pairs_n_or"] = sum(1 for (p, r) in gains if r == "or")
J["pairs_n_and"] = sum(1 for (p, r) in gains if r == "and")
J["pairs_max_rec"] = round(max(J[f"pair_{p}_{r}"] for p, r in gains), 1)
say(f"largest gain: {J['pairs_best']} ({J['pairs_best_rule']}) {J['pairs_best_gain']:+} points to "
    f"{J['pairs_best_rec']}%; OR gains > 0 in {J['pairs_n_or_pos']} of {J['pairs_n_or']} pairs, AND in "
    f"{J['pairs_n_and_pos']} of {J['pairs_n_and']}")
# ---- C. the best combination of B against M3b alone. It was picked after looking at 36 results, so its gain is
# an upper estimate; the paired test and the bootstrap (thresholds re-derived) show whether it is real.
pb, rb = bestp
a3, b3 = pb.split("_")
c = calibrate(rb, a3, b3, T, ONES)
rv = rec_vec(rb, a3, c[0], b3, c[1])
r3 = rec_single("M3b", single("M3b", T, ONES))
gained, lost = int((rv & ~r3 & cov).sum()), int((~rv & r3 & cov).sum())
p = binomtest(gained, gained + lost, 0.5).pvalue
dd = []
for _ in range(NBOOT):
    mult = np.bincount(rng.integers(0, NT, NT), minlength=NT).astype(float)
    w = mult[itde][cov]
    cc, im = calibrate(rb, a3, b3, T, mult), single("M3b", T, mult)
    if cc is None:
        dd.append(np.nan)
        continue
    d1 = rec_vec(rb, a3, cc[0], b3, cc[1])[cov].astype(float) - rec_single("M3b", im)[cov].astype(float)
    dd.append((d1 * w).sum() / w.sum() * 100)
dd = np.array(dd)
post = comb_counts(rb, a3, c[0], b3, c[1], "post")
J.update(pairs_best_vs_m3b=round((rv[cov].mean() - r3[cov].mean()) * 100, 1),
         pairs_best_vs_m3b_lo=round(float(np.nanpercentile(dd, 15.87)), 1),
         pairs_best_vs_m3b_hi=round(float(np.nanpercentile(dd, 84.13)), 1),
         pairs_best_vs_m3b_ppos=round(float(np.mean(dd[np.isfinite(dd)] > 0) * 100)),
         pairs_best_vs_m3b_p=float(p), pairs_best_gained=gained, pairs_best_lost=lost,
         pairs_best_n_post=int(post.sum()),
         pairs_best_k=sum(1 for n in VETTED if post[tix[n]] > 0))
say(f"best combination {J['pairs_best']} ({rb.upper()}) against M3b alone at FAR 0.01: "
    f"{J['pairs_best_vs_m3b']:+} points (68% {J['pairs_best_vs_m3b_lo']} to {J['pairs_best_vs_m3b_hi']}, positive in "
    f"{J['pairs_best_vs_m3b_ppos']}% of resamples), gained {gained}, lost {lost}, paired p = {p:.2g}; real flares "
    f"more than 1 yr after the peak {int(post.sum())}; vetted repeaters flagged {J['pairs_best_k']} of 3")
J.update(merge_d=MERGE_D, n_boot=NBOOT, pre_yr=round(float(pre_yr_tde.sum())), post_yr=round(post_yr))
(RES / "combined_finders.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
(RES / "combined_finders.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("saved", RES / "combined_finders.json")
