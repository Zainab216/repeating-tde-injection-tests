"""Step 16 (added 19 Dec 2026). A statistical model and a machine-learning model of the completeness.
For the injected flares with data (status 'covered'), the outcome is 1 when a finder recovers the flare at 0.01 false
flares per TDE-year (same thresholds and recovery rule as steps 4 and 7). Two models predict it from six properties
of the flare and of the data: log10 of the peak ratio R, of the main-peak flux, of the delay, of the rise time, of the
decline time and of the number of ATLAS nights on the flare.
  (1) Logistic regression (maximum likelihood by iteratively reweighted least squares). R50 is the peak ratio at
      which half of the flares are recovered, at the median of the other properties. The 68 % intervals come from
      1000 bootstrap resamples over TDEs, with the thresholds held at their main-run values.
  (2) Gradient-boosted decision trees (scikit-learn HistGradientBoostingClassifier). The settings were fixed before
      the first fit and were not tuned.
Both models are judged out of sample by 5-fold cross-validation in which all injections of one TDE stay in the same
fold (area under the ROC curve, AUC, and Brier score). The importance of each property in the tree model is the drop
in AUC when its values are permuted in the test folds.
Output: 04_Results/completeness_models.json (read by paper_numbers.py with the prefix cm_),
        04_Results/completeness_models.txt, 04_Results/figures/Fig07_completeness_models.png and
        Fig08_permutation_importance.png (and a .pdf of each)"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
RES = ROOT / "04_Results"
FIGDIR = RES / "figures"
METHODS = ["M1", "M2a", "M2b", "M3a", "M3b", "M4a", "M4b"]
FAR_T = 0.01
NBOOT = 1000
NFOLD = 5
FEATS = ["log_R", "log_Fpeak", "log_delay", "log_rise", "log_decline", "log_nights"]
NAMES = {"log_R": "peak ratio R", "log_Fpeak": "main-peak flux", "log_delay": "delay", "log_rise": "rise time",
         "log_decline": "decline time", "log_nights": "nights on the flare"}
GB = dict(learning_rate=0.05, max_iter=200, max_depth=3, min_samples_leaf=40, l2_regularization=1.0,
          early_stopping=False, random_state=0)  # fixed before the first fit, not tuned
rng = np.random.default_rng(20261219)
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


far = read(RES / "step3_far_curves.csv")
inj = [x for x in read(RES / "injections_v4.csv") if x["status"] == "covered"]


def threshold(v, target=FAR_T):  # the same rule as steps 4 and 7
    for r in far:
        if r["method"] == v and float(r["far_per_tde_yr"]) <= target:
            return float(r["threshold"])
    raise ValueError(v)


def recovered(v, thr):
    if v == "M1":
        return np.array([x[f"M1_k{int(thr)}"] == "1" for x in inj], dtype=float)
    si = np.array([float(x[f"{v}_inj"]) for x in inj])
    so = np.array([float(x[f"{v}_orig"]) for x in inj])
    return ((si >= thr) & (so < thr)).astype(float)


def col(name):
    return np.array([float(x[name]) for x in inj])


ratio = col("ratio")
X = np.column_stack([np.log10(ratio), np.log10(col("amp_uJy") / ratio), np.log10(col("delay_d")),
                     np.log10(col("rise_d")), np.log10(col("decline_d")), np.log10(col("nights_on_flare"))])
assert np.isfinite(X).all()
groups = np.array([x["name"] for x in inj])
tdes = np.unique(groups)
idx_of = {t: np.flatnonzero(groups == t) for t in tdes}
MED = np.median(X, axis=0)


def logit_fit(Xm, y):
    A = np.column_stack([np.ones(len(Xm)), Xm])
    b = np.zeros(A.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        H = A.T @ (A * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, A.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            return b, np.linalg.inv(H)
    raise RuntimeError("logistic fit did not converge")


def logit_pred(b, Xm):
    return 1 / (1 + np.exp(-np.clip(b[0] + Xm @ b[1:], -30, 30)))


def loglik(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def r50(b):
    return 10 ** (-(b[0] + MED[1:] @ b[2:]) / b[1]) if b[1] > 0 else np.nan


def wilson(k, n, z=1.0):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def q68(a):
    lo, hi = np.nanpercentile(a, [15.87, 84.13])
    return float(lo), float(hi)


J = {"n_cov": len(inj), "n_tde_cov": len(tdes), "n_boot": NBOOT, "n_fold": NFOLD, "n_feat": len(FEATS)}
folds = list(GroupKFold(n_splits=NFOLD).split(X, groups=groups))
say(f"STEP 16: completeness models for {len(inj)} injected flares with data in {len(tdes)} TDEs, FAR {FAR_T:g}")
say("properties: " + ", ".join(NAMES[f] for f in FEATS) + " (all as log10)")
say(f"medians: R = {10 ** MED[0]:.3f}, main peak {10 ** MED[1]:.0f} uJy, delay {10 ** MED[2]:.0f} d, rise "
    f"{10 ** MED[3]:.1f} d, decline {10 ** MED[4]:.1f} d, nights {10 ** MED[5]:.0f}\n")
say("finder  rec%   R50 (68%)            OR per decade of R (68%)   pseudo-R2  AUC logistic  AUC trees  "
    "Brier logistic  Brier trees")
oof = {}
for v in METHODS:
    y = recovered(v, threshold(v))
    b, cov = logit_fit(X, y)
    se = np.sqrt(np.diag(cov))
    pr2 = 1 - loglik(y, logit_pred(b, X)) / loglik(y, np.full(len(y), y.mean()))
    boots = np.array([logit_fit(X[ii], y[ii])[0] for ii in
                      (np.concatenate([idx_of[t] for t in rng.choice(tdes, len(tdes))]) for _ in range(NBOOT))])
    p_lr, p_gb = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in folds:
        p_lr[te] = logit_pred(logit_fit(X[tr], y[tr])[0], X[te])
        p_gb[te] = HistGradientBoostingClassifier(**GB).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    oof[v] = (y, p_lr, p_gb)
    r50_lo, r50_hi = q68([r50(bb) for bb in boots])
    or_lo, or_hi = q68(np.exp(boots[:, 1]))
    J.update({f"rec_{v}": round(y.mean() * 100, 1), f"R50_{v}": round(float(r50(b)), 3),
              f"R50_{v}_lo": round(r50_lo, 3), f"R50_{v}_hi": round(r50_hi, 3),
              f"OR_R_{v}": round(float(np.exp(b[1])), 1), f"OR_R_{v}_lo": round(or_lo, 1),
              f"OR_R_{v}_hi": round(or_hi, 1), f"pr2_{v}": round(pr2, 2),
              f"auc_lr_{v}": round(roc_auc_score(y, p_lr), 3), f"auc_gb_{v}": round(roc_auc_score(y, p_gb), 3),
              f"brier_lr_{v}": round(brier_score_loss(y, p_lr), 3),
              f"brier_gb_{v}": round(brier_score_loss(y, p_gb), 3)})
    say(f"{v:6s} {y.mean() * 100:5.1f}  {r50(b):.3f} ({r50_lo:.3f} to {r50_hi:.3f})  {np.exp(b[1]):8.1f} "
        f"({or_lo:.1f} to {or_hi:.1f})        {pr2:5.2f}      {J[f'auc_lr_{v}']:.3f}        "
        f"{J[f'auc_gb_{v}']:.3f}       {J[f'brier_lr_{v}']:.3f}          {J[f'brier_gb_{v}']:.3f}")
    if v == "M3b":
        say("\nM3b logistic coefficients (per unit of log10, i.e. per factor of 10):")
        for j, f in enumerate(FEATS, start=1):
            lo, hi = q68(boots[:, j])
            J.update({f"b_{f}_M3b": round(float(b[j]), 2), f"b_{f}_M3b_lo": round(lo, 2),
                      f"b_{f}_M3b_hi": round(hi, 2), f"z_{f}_M3b": round(float(b[j] / se[j]), 1),
                      f"OR_{f}_M3b": round(float(np.exp(b[j])), 2)})
            say(f"   {NAMES[f]:20s} b = {b[j]:6.2f} (68% {lo:6.2f} to {hi:6.2f}), z = {b[j] / se[j]:6.1f}, "
                f"odds x {np.exp(b[j]):.2f} per factor of 10")
        J["b_const_M3b"] = round(float(b[0]), 2)
        say("")

# ---- permutation importance in the tree model of M3b, and calibration of both models
y, p_lr, p_gb = oof["M3b"]
imp = np.zeros((NFOLD, len(FEATS)))
for k, (tr, te) in enumerate(folds):
    m = HistGradientBoostingClassifier(**GB).fit(X[tr], y[tr])
    imp[k] = permutation_importance(m, X[te], y[te], scoring="roc_auc", n_repeats=20,
                                    random_state=k).importances_mean
imp_mean, imp_sd = imp.mean(axis=0), imp.std(axis=0)
order = np.argsort(-imp_mean)
J["imp_order"] = ", ".join(NAMES[FEATS[j]] for j in order)
for j, f in enumerate(FEATS):
    J[f"imp_{f}"] = round(float(imp_mean[j]), 3)
say("M3b trees, drop in AUC when a property is permuted: " +
    ", ".join(f"{NAMES[FEATS[j]]} {imp_mean[j]:.3f}" for j in order))
edges = np.quantile(p_lr, np.linspace(0, 1, 6))
cal = {}
for lab, pp in (("lr", p_lr), ("gb", p_gb)):
    e = np.quantile(pp, np.linspace(0, 1, 6))
    grp = np.clip(np.searchsorted(e, pp, side="right") - 1, 0, 4)
    cal[lab] = max(abs(pp[grp == q].mean() - y[grp == q].mean()) * 100 for q in range(5))
    J[f"calib_max_{lab}_M3b"] = round(float(cal[lab]), 1)
say(f"calibration (fifths of the predicted probability): largest |predicted - observed| = {cal['lr']:.1f} points "
    f"(logistic), {cal['gb']:.1f} points (trees)")
J["auc_gain_max"] = round(max(J[f"auc_gb_{v}"] - J[f"auc_lr_{v}"] for v in METHODS), 3)
J["auc_gain_min"] = round(min(J[f"auc_gb_{v}"] - J[f"auc_lr_{v}"] for v in METHODS), 3)
say(f"AUC trees minus logistic: {J['auc_gain_min']:+.3f} to {J['auc_gain_max']:+.3f} over the seven finders")

# ---- figures, one graph per file as the journal asks: Fig07 observed and modelled recovery against R for M3b,
#      Fig08 permutation importance in the tree model of M3b
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8.5, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})
be = np.logspace(np.log10(0.03), np.log10(3), 9)
mid = np.sqrt(be[:-1] * be[1:])
obs, lo68, hi68, mlr, mgb = [], [], [], [], []
for a, c in zip(be[:-1], be[1:]):
    s = (ratio >= a) & (ratio < c) if c < be[-1] else (ratio >= a) & (ratio <= c)
    k, n = y[s].sum(), s.sum()
    lo, hi = wilson(k, n)
    obs.append(k / n), lo68.append(lo), hi68.append(hi), mlr.append(p_lr[s].mean()), mgb.append(p_gb[s].mean())
obs, lo68, hi68 = np.array(obs), np.array(lo68), np.array(hi68)
fig, a1 = plt.subplots(figsize=(4.6, 3.4))
a1.errorbar(mid, obs * 100, yerr=[(obs - lo68) * 100, (hi68 - obs) * 100], fmt="o", color="#0b0b0b", ms=4,
            capsize=2, label="injections (68% Wilson)")
a1.plot(mid, np.array(mlr) * 100, "-", color="#2a78d6", lw=1.6, label="logistic regression")
a1.plot(mid, np.array(mgb) * 100, "--", color="#eb6834", lw=1.6, label="gradient-boosted trees")
a1.set_xscale("log")
a1.set_xticks([0.03, 0.1, 0.3, 1, 3])
a1.set_xticklabels(["0.03", "0.1", "0.3", "1", "3"])
a1.set_xlabel("Peak ratio R of the injected flare to the main flare")
a1.set_ylabel("Recovered by M3b at FAR 0.01 (%)")
a1.set_ylim(0, 100)
a1.legend(loc="upper left", fontsize=7.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIGDIR / f"Fig07_completeness_models.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
fig, a2 = plt.subplots(figsize=(4.4, 2.8))
a2.barh(range(len(FEATS)), imp_mean[order][::-1], xerr=imp_sd[order][::-1], color="#1baf7a", capsize=2)
a2.set_yticks(range(len(FEATS)))
a2.set_yticklabels([NAMES[FEATS[j]] for j in order][::-1])
a2.set_xlabel("Drop in AUC when the property is permuted")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIGDIR / f"Fig08_permutation_importance.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
say(f"saved {FIGDIR / 'Fig07_completeness_models.png'} and {FIGDIR / 'Fig08_permutation_importance.png'}")
J["fig_bin_obs_M3b"] = [round(float(o) * 100, 1) for o in obs]
(RES / "completeness_models.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
(RES / "completeness_models.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("saved", RES / "completeness_models.json")
