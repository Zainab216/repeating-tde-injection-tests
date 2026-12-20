"""Step 3 (v4). Injection and recovery with scores, for a fair comparison of the flare finders, now including two
AI finders (M4a autoencoder, M4b classifier).

Same injections as step 2 (same targets.csv, seed 2026, same order of random draws). Every flare a finder reports
carries a score, so each finder's threshold is chosen afterwards from its false-alarm rate, measured in the years
BEFORE each TDE (04_fair_comparison.py).
  M1  threshold finder at 3, 4, 5, 6, 7, 8, 10 and 15 sigma per point (3 points, 60 d linking), as step 2.
  M2a Bayesian Blocks as step 2 (peak block above zero). M2b: same blocks scored against the valleys on both sides
      (HOP grouping, Meyer, Scargle and Blandford 2019, ApJ 877, 39), peak block shorter than 400 d.
      Bayesian Blocks are our numpy copy of the astropy algorithm (identical edges, checked in --test mode).
  M3a template scan (Delta BIC), local maxima merged within max(100 d, 2 decline times); M3b adds a 3 sigma
      peak check.
  M4a AI anomaly finder: an autoencoder (scikit-learn MLP 24-32-8-32-24, tanh) learns what NORMAL ATLAS data look
      like from 240-d windows of 10-d bins (asinh of the bin S/N), taken only from the years before each TDE.
      Score = sum of squared POSITIVE residuals (data above the reconstruction) over observed bins. No flare shape
      is assumed. Flare time = the bin with the largest positive residual.
  M4b AI classifier: an MLP (24-64-32-1) trained to tell real pre-TDE windows from the same windows with a
      synthetic flare added near the centre (same shape family as the injections, peak 0.5 to 20 times the median
      nightly error). Score = -log10(1 - p). Flare time = the brightest bin among the central 7.
  Both AI finders are cross-fitted: the TDEs are split into two halves, each model is trained on one half and used
  only on the other, so no light curve is scored by a model that saw it in training. For both, local maxima of the
  score closer than 150 d are merged into the stronger one.
TDEs whose main flare is not detected by ATLAS (fewer than 3 nights above 5 sigma from 30 d before to 60 d after
the main peak) get no injections, because the injected amplitudes are scaled to the main peak. Examples: AT2018mli
(its TNS name comes from one 2018 ZTF point; the TDE itself was classified from a Dec 2023 spectrum) and AT2020afhd.
Their original light curves are still searched and their random draws are still made, so all other injections stay
identical to step 2. Each injection is labelled covered (>= 3 nights on the flare), gap, or after_end.
Outputs in 04_Results: injections_v4.csv, original_events_v4.csv, tde_windows_v4.csv, step3_run_log.txt
Usage: python -I 03_injection_scores.py              full run, about 40 to 50 min
       python -I 03_injection_scores.py --test DIR   4 TDEs, 3 injections each, small AI training, astropy check
       python -I 03_injection_scores.py --shape powerlaw --use 10 --tag v4pl
             robustness run: the first 10 draws per TDE re-injected with power-law declines (about 10 min);
             compared with the main run by 09_shape_robustness.py
"""
import argparse
import csv
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
PROC = ROOT / "03_Processed"
ap = argparse.ArgumentParser()
ap.add_argument("--test", metavar="DIR", help="4 TDEs, 3 injections each, small AI training, output in DIR")
ap.add_argument("--shape", choices=("exp", "powerlaw"), default="exp",
                help="decline of the injected flares: exponential (main run) or power law t^-5/3 and t^-9/4")
ap.add_argument("--use", type=int, default=None,
                help="inject only the first N of the draws per TDE (the draws stay identical to the main run)")
ap.add_argument("--tag", default="v4", help="suffix of the output files (main run: v4)")
ARGS = ap.parse_args()
TEST = ARGS.test is not None
RES = Path(ARGS.test) if TEST else ROOT / "04_Results"
RES.mkdir(parents=True, exist_ok=True)
N_INJ, MAX_TDE, TRAIN_MAX = (3, 4, 3000) if TEST else (40, 10 ** 6, 15000)
USE = N_INJ if ARGS.use is None else min(ARGS.use, N_INJ)
SEED = 2026
TAG = ARGS.tag
PL_INDEX = (5 / 3, 9 / 4)  # power-law declines: full disruption (fallback rate) and partial disruption
SHAPES = [(10.0, 30.0), (15.0, 60.0), (25.0, 120.0)]  # M3 templates (rise sigma, decline time) in days, as step 2
K1 = (3, 4, 5, 6, 7, 8, 10, 15)  # M1 per-point thresholds in sigma
P0 = 0.01  # Bayesian Blocks false change-point probability, as step 2
M2B_MAX_LEN = 400.0  # M2b: longest peak block that still counts as a flare (d)
M3B_PEAK_SIG = 3.0  # M3b: data around the fitted peak must be this many sigma above zero
BIN_D, WIN, MIN_OBS, AI_SEP = 10.0, 24, 6, 150.0  # M4: bin width (d), window (bins), min observed bins, merge (d)
HALF = WIN // 2
PRE_GAP = 200.0  # M4 training uses only windows that end this many days before the main peak
rng = np.random.default_rng(SEED)  # injections: the same draws as step 2
rng_train = np.random.default_rng(SEED + 1)  # AI training only, so the injection draws are not disturbed
LOG = RES / ("step3_run_log.txt" if TAG == "v4" else f"step3_run_log_{TAG}.txt")
LOG.write_text("", encoding="utf-8")


def say(msg):
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def flare(t, tp, sr, td):
    x = t - tp
    return np.where(x < 0, np.exp(-0.5 * (np.minimum(x, 0) / sr) ** 2), np.exp(-np.maximum(x, 0) / td))


def flare_pl(t, tp, sr, t0, p):
    """Gaussian rise, then a power-law decline (1 + (t - tp) / t0)^-p (robustness run only)."""
    x = t - tp
    return np.where(x < 0, np.exp(-0.5 * (np.minimum(x, 0) / sr) ** 2), (1 + np.maximum(x, 0) / t0) ** -p)


def load(name, scale):
    with (PROC / "ATLAS_nightly" / f"{name}.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    m = np.array([float(r["mjd"]) for r in rows])
    f = np.array([float(r["flux_uJy"]) for r in rows])
    e = np.array([float(r["err_uJy"]) for r in rows]) * scale
    o = np.argsort(m)
    return m[o] + np.arange(len(m)) * 1e-7, f[o], e[o]  # tiny shift keeps times unique, as in step 2


# ------------------------------------------------------------------ M1 threshold finder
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


# ------------------------------------------------------------------ M2 Bayesian Blocks
def bb_edges(t, x, s, p0=P0):
    """Optimal block edges for point measures (Scargle et al. 2013, prior of their eq. 21), written exactly as
    astropy.stats.bayesian_blocks(t, x, s, fitness="measures", p0=p0) for sorted, unique t."""
    n = len(t)
    edges = np.concatenate([t[:1], 0.5 * (t[1:] + t[:-1]), t[-1:]])
    ncp_prior = 4 - np.log(73.53 * p0 * n ** -0.478)
    ak_raw = np.ones_like(x) / s ** 2
    bk_raw = x / s ** 2
    best = np.zeros(n)
    last = np.zeros(n, dtype=int)
    for r in range(n):
        a_k = 0.5 * np.cumsum(ak_raw[:r + 1][::-1])[::-1]
        b_k = -np.cumsum(bk_raw[:r + 1][::-1])[::-1]
        a_r = b_k * b_k / (4 * a_k) - ncp_prior
        a_r[1:] += best[:r]
        i = int(np.argmax(a_r))
        last[r] = i
        best[r] = a_r[i]
    cps, ind = [n], n
    while ind > 0:
        ind = last[ind - 1]
        cps.append(ind)
    return edges[np.array(cps[::-1])]


def events_m2(m, f, e):
    """(time, score) lists for M2a (peak block above zero) and M2b (peak block above its valleys)."""
    edges = bb_edges(m, f, e)
    nb = len(edges) - 1
    k = np.clip(np.searchsorted(edges, m, side="right") - 1, 0, nb - 1)
    w = 1 / e ** 2
    sw = np.bincount(k, w, nb)
    has = sw > 0
    lev = np.where(has, np.bincount(k, w * f, nb) / np.where(has, sw, 1), -np.inf)
    err = 1 / np.sqrt(np.where(has, sw, 1e-300))
    out_a, out_b = [], []
    for b in range(nb):
        if not has[b]:
            continue
        left = lev[b - 1] if b > 0 else -np.inf
        right = lev[b + 1] if b < nb - 1 else -np.inf
        if not (lev[b] > left and lev[b] > right):
            continue
        s = k == b
        t_ev = m[s][int(np.argmax(f[s]))]
        if lev[b] / err[b] > 0:
            out_a.append((t_ev, lev[b] / err[b]))
        vals = []
        i = b
        while i > 0 and has[i - 1] and lev[i - 1] < lev[i]:
            i -= 1
        if i < b:
            vals.append(i)
        j = b
        while j < nb - 1 and has[j + 1] and lev[j + 1] < lev[j]:
            j += 1
        if j > b:
            vals.append(j)
        if vals and edges[b + 1] - edges[b] <= M2B_MAX_LEN:
            v = max(vals, key=lambda q: lev[q])
            sb = (lev[b] - lev[v]) / np.hypot(err[b], err[v])
            if sb > 0:
                out_b.append((t_ev, sb))
    return out_a, out_b


# ------------------------------------------------------------------ M3 template scan (Delta BIC)
def events_m3(m, f, e, step=5.0):
    """(time, score) lists for M3a (local maxima of Delta BIC, merged) and M3b (M3a plus the peak check)."""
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
        return [], []
    sr_c = np.array([SHAPES[q][0] for q in shp[cand]])
    td_c = np.array([SHAPES[q][1] for q in shp[cand]])
    lo = np.searchsorted(m, tps[cand] - sr_c, side="left")
    hi = np.searchsorted(m, tps[cand] + np.maximum(td_c / 2, 10.0), side="right")
    cw = np.r_[0.0, np.cumsum(w)]
    cwf = np.r_[0.0, np.cumsum(w * f)]
    swin = cw[hi] - cw[lo]
    speak = np.where(swin > 0, (cwf[hi] - cwf[lo]) / np.sqrt(np.where(swin > 0, swin, 1.0)), 0.0)

    def merge(idx):
        keep = []
        for j in idx[np.argsort(-best[idx], kind="stable")]:
            if all(abs(tps[j] - tps[q]) >= max(100.0, 2 * SHAPES[shp[q]][1], 2 * SHAPES[shp[j]][1]) for q in keep):
                keep.append(j)
        return [(tps[j], best[j]) for j in keep]

    return merge(cand), merge(cand[speak >= M3B_PEAK_SIG])


# ------------------------------------------------------------------ M4 AI finders
def bins(m, f, e):
    """10-d bins from the first night: bin index of each night, weights, observed mask, S/N per bin."""
    t0 = m.min()
    k = np.floor((m - t0) / BIN_D).astype(int)
    nb = int(k.max()) + 1
    w = 1 / e ** 2
    sw = np.bincount(k, w, nb)
    swf = np.bincount(k, w * f, nb)
    obs = sw > 0
    snr = np.where(obs, swf / np.sqrt(np.where(obs, sw, 1.0)), 0.0)  # weighted mean / its error
    return t0, k, w, obs, snr


def win(x):
    return np.lib.stride_tricks.sliding_window_view(x, WIN)


def training_set(lcs):
    """Pre-TDE windows of these TDEs (normal data), and the same windows with a synthetic flare near the centre."""
    neg, pos = [], []
    for lc in lcs:
        m, f, e, peak = lc["m"], lc["f"], lc["e"], lc["peak"]
        t0, k, w, obs, snr = bins(m, f, e)
        nw = len(snr) - WIN + 1
        if nw <= 0:
            continue
        j_end = int((peak - PRE_GAP - t0) // BIN_D) - WIN + 1  # windows that end before the pre-TDE limit
        ok = np.where((np.arange(nw) < j_end) & (win(obs).sum(1) >= MIN_OBS))[0]
        if len(ok) == 0:
            continue
        neg.append(np.arcsinh(win(snr)[ok]))
        med_e = float(np.median(e))
        for j in ok:
            sel = (k >= j) & (k < j + WIN)
            tp = t0 + (j + HALF) * BIN_D + rng_train.uniform(-BIN_D, BIN_D)
            sr = float(np.exp(rng_train.uniform(np.log(5), np.log(30))))
            td = float(np.exp(rng_train.uniform(np.log(15), np.log(120))))
            amp = med_e * float(np.exp(rng_train.uniform(np.log(0.5), np.log(20))))
            kk = k[sel] - j
            swl = np.bincount(kk, w[sel], WIN)
            swfl = np.bincount(kk, w[sel] * (f[sel] + amp * flare(m[sel], tp, sr, td)), WIN)
            pos.append(np.arcsinh(np.where(swl > 0, swfl / np.sqrt(np.where(swl > 0, swl, 1.0)), 0.0)))
    return np.vstack(neg), np.array(pos)


def train(lcs):
    neg, pos = training_set(lcs)
    if len(neg) > TRAIN_MAX:
        neg = neg[rng_train.choice(len(neg), TRAIN_MAX, replace=False)]
    if len(pos) > TRAIN_MAX:
        pos = pos[rng_train.choice(len(pos), TRAIN_MAX, replace=False)]
    ae = MLPRegressor(hidden_layer_sizes=(32, 8, 32), activation="tanh", alpha=1e-3, max_iter=300,
                      early_stopping=True, random_state=SEED).fit(neg, neg)
    x = np.vstack([neg, pos])
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=300, early_stopping=True,
                        random_state=SEED).fit(x, y)
    return ae, clf, len(neg), len(pos)


def peaks_merged(score, times):
    prev = np.r_[-np.inf, score[:-1]]
    nxt = np.r_[score[1:], -np.inf]
    cand = np.where((score >= prev) & (score > nxt) & (score > 0))[0]
    keep = []
    for j in cand[np.argsort(-score[cand], kind="stable")]:
        if all(abs(times[j] - times[q]) >= AI_SEP for q in keep):
            keep.append(j)
    return [(float(times[j]), float(score[j])) for j in keep]


def events_m4(m, f, e, ae, clf):
    """(time, score) lists for M4a (autoencoder) and M4b (classifier)."""
    t0, k, w, obs, snr = bins(m, f, e)
    if len(snr) < WIN:
        return [], []
    x = np.arcsinh(win(snr))
    o = win(obs.astype(float))
    good = o.sum(1) >= MIN_OBS
    jj = np.arange(len(x))
    res = np.clip(x - ae.predict(x), 0, None) * o
    sa = np.where(good, (res ** 2).sum(1), 0.0)
    ta = t0 + (jj + np.argmax(res, axis=1) + 0.5) * BIN_D
    p = clf.predict_proba(x)[:, 1]
    sb = np.where(good, -np.log10(np.clip(1 - p, 1e-12, 1.0)), 0.0)
    tb = t0 + (jj + HALF - 3 + np.argmax(win(snr)[:, HALF - 3:HALF + 4], axis=1) + 0.5) * BIN_D
    return peaks_merged(sa, ta), peaks_merged(sb, tb)


# ------------------------------------------------------------------ recovery
def recovered(ev_inj, ev_orig, tinj, w):
    if not np.any(np.abs(ev_inj - tinj) <= w):
        return 0
    return 0 if np.any(np.abs(ev_orig - tinj) <= w) else 1


def best_near(evs, t0, w):
    return max([s for t, s in evs if abs(t - t0) <= w], default=0.0)


def orow(r, method, t, score, peak):
    return dict(name=r["name"], source=r["source"], method=method, t_event=round(float(t), 1),
                days_from_peak=round(float(t) - peak, 1), score=round(float(score), 4))


def main():
    with (PROC / "targets.csv").open(encoding="utf-8") as fh:
        targets = list(csv.DictReader(fh))
    t0 = time.time()
    say(f"step 3 ({TAG}) started {time.strftime('%Y-%m-%d %H:%M')}: {len(targets)} targets, "
        f"{N_INJ} injections per TDE")
    lcs = []
    for r in targets:
        peak, fpk, scale = float(r["peak_mjd"]), float(r["peak_flux_uJy"]), float(r["err_scale"])
        if not (np.isfinite(peak) and np.isfinite(fpk) and fpk > 0):
            continue
        m, f, e = load(r["name"], scale)
        if len(m) < 50:
            continue
        main_ok = int(np.sum((m > peak - 30) & (m < peak + 60) & (f / e > 5)) >= 3)
        lcs.append(dict(r=r, peak=peak, fpk=fpk, scale=scale, m=m, f=f, e=e, main_ok=main_ok, fold=len(lcs) % 2))
    no_main = [x["r"]["name"] for x in lcs if not x["main_ok"]]
    say(f"{len(lcs)} TDEs usable; main flare detected by ATLAS in {len(lcs) - len(no_main)}; "
        f"no injections for the other {len(no_main)}: " + ", ".join(no_main))

    models = {}
    for fold in (0, 1):
        ae, clf, n_neg, n_pos = train([x for x in lcs if x["fold"] == fold])
        models[fold] = (ae, clf)
        say(f"AI models trained on half {fold + 1}: {n_neg} normal windows and {n_pos} windows with a synthetic "
            f"flare; validation R2 of the autoencoder {ae.best_validation_score_:.3f}, validation accuracy of the "
            f"classifier {clf.best_validation_score_:.3f} ({time.time() - t0:.0f} s)")

    inj, orig_rows, win_rows, used = [], [], [], []
    done = 0
    for lc in lcs:
        if done >= MAX_TDE:
            break
        r, peak, fpk, m, f, e = lc["r"], lc["peak"], lc["fpk"], lc["m"], lc["f"], lc["e"]
        ae, clf = models[1 - lc["fold"]]  # cross-fitting: a model never scores its own training TDEs
        used.append((r["name"], lc["scale"]))
        o1 = {k: events_m1(m, f, e, k) for k in K1}
        o2a, o2b = events_m2(m, f, e)
        o3a, o3b = events_m3(m, f, e)
        o4a, o4b = events_m4(m, f, e, ae, clf)
        orig = {"M2a": o2a, "M2b": o2b, "M3a": o3a, "M3b": o3b, "M4a": o4a, "M4b": o4b}
        for k, ev in o1.items():
            orig_rows += [orow(r, f"M1_k{k}", t, k, peak) for t in ev]
        for v, evs in orig.items():
            orig_rows += [orow(r, v, t, s, peak) for t, s in evs]
        win_rows.append(dict(name=r["name"], source=r["source"], peak_mjd=round(peak, 2),
                             first_mjd=round(float(m.min()), 2), last_mjd=round(float(m.max()), 2), nights=len(m),
                             main_ok=lc["main_ok"], fold=lc["fold"]))
        for i_inj in range(N_INJ):
            delay = rng.uniform(100, 3650)
            ratio = float(np.exp(rng.uniform(np.log(0.03), np.log(3))))
            sr = float(np.exp(rng.uniform(np.log(5), np.log(30))))
            td = float(np.exp(rng.uniform(np.log(15), np.log(120))))
            if not lc["main_ok"] or i_inj >= USE:
                continue  # draws are still made, so all other injections stay identical to step 2
            tinj, amp = peak + delay, ratio * fpk
            if ARGS.shape == "powerlaw":
                p = PL_INDEX[i_inj % 2]
                fi = f + amp * flare_pl(m, tinj, sr, td, p)
                law = f"t^-{p:.3g}"
            else:
                fi = f + amp * flare(m, tinj, sr, td)
                law = "exp"
            w = max(60.0, 2 * td)
            nights = int(np.sum((m > tinj - 2 * sr) & (m < tinj + 2 * td)))
            status = "covered" if nights >= 3 else ("after_end" if tinj - 2 * sr > m.max() else "gap")
            row = dict(name=r["name"], source=r["source"], delay_d=round(delay, 1), ratio=round(ratio, 4),
                       amp_uJy=round(amp, 2), rise_d=round(sr, 1), decline_d=round(td, 1), decline_law=law,
                       nights_on_flare=nights, status=status)
            for k in K1:
                row[f"M1_k{k}"] = recovered(events_m1(m, fi, e, k), o1[k], tinj, w)
            i2a, i2b = events_m2(m, fi, e)
            i3a, i3b = events_m3(m, fi, e)
            i4a, i4b = events_m4(m, fi, e, ae, clf)
            for v, evs in (("M2a", i2a), ("M2b", i2b), ("M3a", i3a), ("M3b", i3b), ("M4a", i4a), ("M4b", i4b)):
                row[f"{v}_inj"] = round(float(best_near(evs, tinj, w)), 4)
                row[f"{v}_orig"] = round(float(best_near(orig[v], tinj, w)), 4)
            inj.append(row)
        done += 1
        if done % 25 == 0:
            say(f"{done} TDEs done ({time.time() - t0:.0f} s)")

    for name, rows in ((f"injections_{TAG}.csv", inj), (f"original_events_{TAG}.csv", orig_rows),
                       (f"tde_windows_{TAG}.csv", win_rows)):
        with (RES / name).open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    say(f"finished: {done} TDEs, {len(inj)} injections, {len(orig_rows)} flares in the original curves "
        f"({time.time() - t0:.0f} s)")

    if TEST:
        from astropy.stats import bayesian_blocks
        for name, scale in used:
            m, f, e = load(name, scale)
            a, b = bayesian_blocks(m, f, e, fitness="measures", p0=P0), bb_edges(m, f, e)
            same = len(a) == len(b) and bool(np.allclose(a, b, rtol=0, atol=1e-9))
            say(f"BB check {name}: astropy {len(a)} edges, ours {len(b)}, identical: {same}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        say("ERROR:\n" + traceback.format_exc())
        sys.exit(1)
