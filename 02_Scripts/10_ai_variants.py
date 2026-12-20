"""Step 9. Is the weak autoencoder (M4a) a property of unsupervised anomaly detection, or of our design choices?
Eight unsupervised variants are trained and tested exactly like M4a:
- cross-fitted on the two halves of the TDEs;
- trained only on windows that end at least 200 d before each TDE;
- asinh of the 10-d bin S/N as input;
- flares are the local maxima of the score, merged within 150 d.
The variants:
  AE-24-8      = M4a of the main run (same training windows and random subsample, so the same model)
  AE-24-4      narrower bottleneck            AE-24-16    wider network
  AE-12-4      120-d window                   AE-36-8     360-d window
  AE-24-8-max  score = largest positive residual instead of the sum of squared positive residuals
  PCA-24-8     a linear autoencoder (8 principal components)
  IForest-24   Isolation Forest (200 trees), a standard anomaly detector
They are scored on the original light curves (false flares more than 200 d before each TDE) and on the first 10
injections per TDE of the main run (the same 1460 flares as the shape test). The comparison uses equal
false-alarm rates of 0.01 and 0.003 per TDE-year, with each threshold set exactly from the scores of the false
flares.
The script also counts how often the AI has too few data: 240-d windows with fewer than 6 observed 10-d bins get
score 0 (the analogue of the tidal-tail reviewer's M10).
Outputs: 04_Results/ai_variants.csv, ai_variants.txt"""
import csv
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
PROC, RES = ROOT / "03_Processed", ROOT / "04_Results"
SEED, N_DRAW, USE = 2026, 40, 10
BIN_D, AI_SEP, PRE_GAP, TRAIN_MAX = 10.0, 150.0, 200.0, 15000
TARGETS = (0.01, 0.003)
VARIANTS = [
    dict(name="AE-24-8", kind="ae", win=24, hidden=(32, 8, 32), score="sumsq", note="M4a of the main run"),
    dict(name="AE-24-4", kind="ae", win=24, hidden=(32, 4, 32), score="sumsq", note="narrower bottleneck"),
    dict(name="AE-24-16", kind="ae", win=24, hidden=(64, 16, 64), score="sumsq", note="wider network"),
    dict(name="AE-12-4", kind="ae", win=12, hidden=(16, 4, 16), score="sumsq", note="120-d window"),
    dict(name="AE-36-8", kind="ae", win=36, hidden=(48, 8, 48), score="sumsq", note="360-d window"),
    dict(name="AE-24-8-max", kind="ae", win=24, hidden=(32, 8, 32), score="max", note="largest positive residual"),
    dict(name="PCA-24-8", kind="pca", win=24, ncomp=8, score="sumsq", note="linear autoencoder"),
    dict(name="IForest-24", kind="iforest", win=24, score="iforest", note="Isolation Forest, 200 trees"),
]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def flare(t, tp, sr, td):
    x = t - tp
    return np.where(x < 0, np.exp(-0.5 * (np.minimum(x, 0) / sr) ** 2), np.exp(-np.maximum(x, 0) / td))


def load(name, scale):
    rows = read(PROC / "ATLAS_nightly" / f"{name}.csv")
    m = np.array([float(r["mjd"]) for r in rows])
    f = np.array([float(r["flux_uJy"]) for r in rows])
    e = np.array([float(r["err_uJy"]) for r in rows]) * scale
    o = np.argsort(m)
    return m[o] + np.arange(len(m)) * 1e-7, f[o], e[o]


def bins(m, f, e):
    t0 = m.min()
    k = np.floor((m - t0) / BIN_D).astype(int)
    nb = int(k.max()) + 1
    w = 1 / e ** 2
    sw = np.bincount(k, w, nb)
    swf = np.bincount(k, w * f, nb)
    obs = sw > 0
    return t0, k, w, obs, np.where(obs, swf / np.sqrt(np.where(obs, sw, 1.0)), 0.0)


def win(x, n):
    return np.lib.stride_tricks.sliding_window_view(x, n)


def min_obs(n):
    return math.ceil(n / 4)  # 6 of 24 bins, as M4a


def training_windows(lcs, n, rng_train):
    """Pre-TDE windows, drawing the random numbers exactly as 03_injection_scores.py does for its classifier, so
    that the 24-bin subsample (and so AE-24-8) is the same as M4a's."""
    neg, n_pos = [], 0
    for lc in lcs:
        t0, k, w, obs, snr = bins(lc["m"], lc["f"], lc["e"])
        nw = len(snr) - n + 1
        if nw <= 0:
            continue
        j_end = int((lc["peak"] - PRE_GAP - t0) // BIN_D) - n + 1
        ok = np.where((np.arange(nw) < j_end) & (win(obs, n).sum(1) >= min_obs(n)))[0]
        if len(ok) == 0:
            continue
        neg.append(np.arcsinh(win(snr, n)[ok]))
        for _ in ok:  # the synthetic-flare draws of 03 (values unused here)
            rng_train.uniform(-BIN_D, BIN_D)
            rng_train.uniform(np.log(5), np.log(30))
            rng_train.uniform(np.log(15), np.log(120))
            rng_train.uniform(np.log(0.5), np.log(20))
        n_pos += len(ok)
    neg = np.vstack(neg)
    if len(neg) > TRAIN_MAX:
        neg = neg[rng_train.choice(len(neg), TRAIN_MAX, replace=False)]
    if n_pos > TRAIN_MAX:
        rng_train.choice(n_pos, TRAIN_MAX, replace=False)  # the classifier's subsample in 03
    return neg


def fit(var, x):
    if var["kind"] == "ae":
        return MLPRegressor(hidden_layer_sizes=var["hidden"], activation="tanh", alpha=1e-3, max_iter=300,
                            early_stopping=True, random_state=SEED).fit(x, x)
    if var["kind"] == "pca":
        return PCA(n_components=var["ncomp"], random_state=SEED).fit(x)
    model = IsolationForest(n_estimators=200, random_state=SEED).fit(x)
    model.offset_med = float(np.median(-model.score_samples(x)))
    return model


def peaks_merged(score, times):
    prev = np.r_[-np.inf, score[:-1]]
    nxt = np.r_[score[1:], -np.inf]
    cand = np.where((score >= prev) & (score > nxt) & (score > 0))[0]
    keep = []
    for j in cand[np.argsort(-score[cand], kind="stable")]:
        if all(abs(times[j] - times[q]) >= AI_SEP for q in keep):
            keep.append(j)
    return [(float(times[j]), float(score[j])) for j in keep]


def events(var, model, m, f, e):
    n = var["win"]
    t0, k, w, obs, snr = bins(m, f, e)
    if len(snr) < n:
        return []
    x = np.arcsinh(win(snr, n))
    o = win(obs.astype(float), n)
    good = o.sum(1) >= min_obs(n)
    jj = np.arange(len(x))
    if var["kind"] in ("ae", "pca"):
        rec = model.predict(x) if var["kind"] == "ae" else model.inverse_transform(model.transform(x))
        res = np.clip(x - rec, 0, None) * o
        s = (res ** 2).sum(1) if var["score"] == "sumsq" else res.max(1)
        tt = t0 + (jj + np.argmax(res, axis=1) + 0.5) * BIN_D
    else:
        s = -model.score_samples(x) - model.offset_med
        tt = t0 + (jj + np.argmax(win(snr, n), axis=1) + 0.5) * BIN_D
    return peaks_merged(np.where(good, s, 0.0), tt)


def best_near(evs, t0, w):
    return max([s for t, s in evs if abs(t - t0) <= w], default=0.0)


def exact_threshold(pre_scores, pre_yr, target):
    """Lowest threshold whose false-flare rate is at most the target."""
    allowed = int(math.floor(target * pre_yr + 1e-9))
    s = np.sort(np.array(pre_scores))[::-1]
    if allowed >= len(s):
        return 1e-12
    return float(s[allowed]) * (1 + 1e-9) + 1e-12


# ------------------------------------------------------------------ light curves, injections (as in step 3)
t_start = time.time()
lcs = []
for r in read(PROC / "targets.csv"):
    peak, fpk, scale = float(r["peak_mjd"]), float(r["peak_flux_uJy"]), float(r["err_scale"])
    if not (np.isfinite(peak) and np.isfinite(fpk) and fpk > 0):
        continue
    m, f, e = load(r["name"], scale)
    if len(m) < 50:
        continue
    main_ok = int(np.sum((m > peak - 30) & (m < peak + 60) & (f / e > 5)) >= 3)
    lcs.append(dict(name=r["name"], peak=peak, fpk=fpk, m=m, f=f, e=e, main_ok=main_ok, fold=len(lcs) % 2))
pre_yr = sum(max(0.0, lc["peak"] - PRE_GAP - lc["m"].min()) for lc in lcs) / 365.25
rng = np.random.default_rng(SEED)
inj = []  # (lc index, tinj, amp, sr, td, status, central-window thin, used in the variant test)
for i, lc in enumerate(lcs):
    for d in range(N_DRAW):
        delay = rng.uniform(100, 3650)
        ratio = float(np.exp(rng.uniform(np.log(0.03), np.log(3))))
        sr = float(np.exp(rng.uniform(np.log(5), np.log(30))))
        td = float(np.exp(rng.uniform(np.log(15), np.log(120))))
        if not lc["main_ok"]:
            continue
        m = lc["m"]
        tinj = lc["peak"] + delay
        nights = int(np.sum((m > tinj - 2 * sr) & (m < tinj + 2 * td)))
        status = "covered" if nights >= 3 else ("after_end" if tinj - 2 * sr > m.max() else "gap")
        t0, k, w, obs, snr = bins(m, lc["f"], lc["e"])
        jc = int((tinj - t0) // BIN_D) - 12  # the 240-d window centred on the injected peak
        thin = None if jc < 0 or jc + 24 > len(obs) else bool(obs[jc:jc + 24].sum() < 6)
        inj.append(dict(i=i, tinj=tinj, amp=ratio * lc["fpk"], sr=sr, td=td, ratio=ratio, status=status, thin=thin,
                        use=d < USE))

# ------------------------------------------------------------------ thin AI windows (M10 analogue)
n_win = n_thin = 0
for lc in lcs:
    t0, k, w, obs, snr = bins(lc["m"], lc["f"], lc["e"])
    if len(obs) >= 24:
        c = win(obs, 24).sum(1)
        n_win += len(c)
        n_thin += int(np.sum(c < 6))
cov = [x for x in inj if x["status"] == "covered"]
cov_win = [x for x in cov if x["thin"] is not None]
say("STEP 9: AI variants and thin AI windows")
say(f"{len(lcs)} TDEs, {len(inj)} injections of the main run ({len(cov)} with data on the flare); pre-TDE data "
    f"{pre_yr:.0f} TDE-years.")
say(f"\nThin AI windows (fewer than 6 observed 10-d bins in 240 d, so the AI gives score 0):")
say(f"  {n_thin / n_win * 100:.1f} % of all {n_win} windows of the original light curves;")
say(f"  {np.mean([x['thin'] for x in cov_win]) * 100:.1f} % of the injected flares WITH data on the flare have a "
    f"thin window around their peak ({sum(x['thin'] for x in cov_win)} of {len(cov_win)}).")

# ------------------------------------------------------------------ variants
use = [x for x in inj if x["use"]]
use_cov = [x for x in use if x["status"] == "covered"]
rows = []
for var in VARIANTS:
    rng_train = np.random.default_rng(SEED + 1)
    models = {}
    for fold in (0, 1):
        x_train = training_windows([lc for lc in lcs if lc["fold"] == fold], var["win"], rng_train)
        models[fold] = fit(var, x_train)
    orig = []
    pre = []
    for lc in lcs:
        ev = events(var, models[1 - lc["fold"]], lc["m"], lc["f"], lc["e"])
        orig.append(ev)
        pre += [s for t, s in ev if t < lc["peak"] - PRE_GAP]
    s_inj, s_org = [], []
    for x in use_cov:
        lc = lcs[x["i"]]
        fi = lc["f"] + x["amp"] * flare(lc["m"], x["tinj"], x["sr"], x["td"])
        w = max(60.0, 2 * x["td"])
        s_inj.append(best_near(events(var, models[1 - lc["fold"]], lc["m"], fi, lc["e"]), x["tinj"], w))
        s_org.append(best_near(orig[x["i"]], x["tinj"], w))
    s_inj, s_org = np.array(s_inj), np.array(s_org)
    row = dict(variant=var["name"], note=var["note"])
    for target in TARGETS:
        thr = exact_threshold(pre, pre_yr, target)
        rec = (s_inj >= thr) & (s_org < thr)
        row[f"thr_{target:g}"] = round(thr, 4)
        row[f"false_{target:g}"] = int(sum(s >= thr for s in pre))
        row[f"rec_cov_{target:g}"] = round(float(rec.mean()) * 100, 1)
    rows.append(row)
    say(f"  {var['name']:12s} done ({time.time() - t_start:.0f} s)")

# ------------------------------------------------------------------ reference finders on the same 1460 flares
far = read(RES / "step3_far_curves.csv")
v4 = read(RES / "injections_v4.csv")
by_tde = {}
for x in v4:
    by_tde.setdefault(x["name"], []).append(x)
ref_rows = [x for name, xs in by_tde.items() for x in xs[:USE] if x["status"] == "covered"]


def threshold(v, target):
    for r in far:
        if r["method"] == v and float(r["far_per_tde_yr"]) <= target:
            return float(r["threshold"])
    return None


def rec_ref(x, v, thr):
    if v == "M1":
        return x[f"M1_k{int(thr)}"] == "1"
    return float(x[f"{v}_inj"]) >= thr and float(x[f"{v}_orig"]) < thr


say(f"\nRecovered % of the {len(use_cov)} injected flares with data (first {USE} draws per TDE), at equal "
    "false-alarm rate:")
say("  variant       what is different                  0.01 per TDE-yr   0.003 per TDE-yr")
for r in rows:
    say(f"  {r['variant']:12s}  {r['note']:33s}  {r['rec_cov_0.01']:6.1f} ({r['false_0.01']} false)   "
        f"{r['rec_cov_0.003']:6.1f} ({r['false_0.003']} false)")
say("  for comparison (main run, same flares):")
for v, lab in (("M4b", "AI classifier (supervised)"), ("M3b", "template + peak check"), ("M1", "threshold")):
    a = [100 * np.mean([rec_ref(x, v, threshold(v, t)) for x in ref_rows]) for t in TARGETS]
    say(f"  {v:12s}  {lab:33s}  {a[0]:6.1f}                {a[1]:6.1f}")
with (RES / "ai_variants.csv").open("w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
(RES / "ai_variants.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"saved {RES / 'ai_variants.txt'} ({time.time() - t_start:.0f} s)")
