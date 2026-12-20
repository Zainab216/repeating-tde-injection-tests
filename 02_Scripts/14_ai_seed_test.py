"""AI seed test (16 Dec 2026): how much do the AI finders M4a and M4b change when only their random training changes?

The rerun after the MJD 0 fix moved M4b from 45.4 to 43.3 % (FAR 0.01) and from 42.3 to 33.4 % (FAR 0.003), although
the data barely changed: the AI training draws a random sample of windows and random synthetic flares, and the
networks start from random weights. Here both AI finders are trained again with 9 more seeds (training sample,
synthetic flares and network start all change; injections, light curves and the other finders stay exactly as in the
main run). Seed "main" repeats the main run (training seed 2027, network seed 2026) and must give the same scores.
Each seed is scored with 04_fair_comparison.py, exactly as the main run.

Uses the functions of 03_injection_scores.py (imported with tag "seedtest" so that the main run log is not touched).
Output: 04_Results/ai_seed_test/seed_*/ (inputs and the 04 summary of every seed), 04_Results/ai_seed_test.txt and
ai_seed_test.json (read by paper_numbers.py with the prefix seed_). About 5 minutes with 5 processes."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # one thread per process; the seeds run in parallel instead

import csv
import importlib.util
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
RES = ROOT / "04_Results"
OUT = RES / "ai_seed_test"
S3 = ROOT / "02_Scripts" / "03_injection_scores.py"
S4 = ROOT / "02_Scripts" / "04_fair_comparison.py"
SEEDS = [("main", 2027, 2026)] + [(f"s{i}", 1000 + i, 1000 + i) for i in range(1, 10)]
TARGETS = {"003": 0.03, "001": 0.01, "0003": 0.003}
M4COLS = ("M4a_inj", "M4a_orig", "M4b_inj", "M4b_orig")


def read(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(p, rows):
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_s3():
    argv = sys.argv
    sys.argv = [str(S3), "--tag", "seedtest"]  # its log becomes step3_run_log_seedtest.txt, not the main log
    try:
        spec = importlib.util.spec_from_file_location("s3_seedtest", S3)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


def run_seed(seed):
    label, train_seed, net_seed = seed
    t0 = time.time()
    s3 = load_s3()
    s3.rng_train = np.random.default_rng(train_seed)
    s3.SEED = net_seed  # random_state of both networks
    lcs = []
    for r in read(s3.PROC / "targets.csv"):  # the same selection and halves as the main run
        peak, fpk, scale = float(r["peak_mjd"]), float(r["peak_flux_uJy"]), float(r["err_scale"])
        if not (np.isfinite(peak) and np.isfinite(fpk) and fpk > 0):
            continue
        m, f, e = s3.load(r["name"], scale)
        if len(m) < 50:
            continue
        main_ok = int(np.sum((m > peak - 30) & (m < peak + 60) & (f / e > 5)) >= 3)
        lcs.append(dict(r=r, peak=peak, fpk=fpk, m=m, f=f, e=e, main_ok=main_ok, fold=len(lcs) % 2))
    models = {}
    for fold in (0, 1):
        ae, clf, _, _ = s3.train([x for x in lcs if x["fold"] == fold])
        models[fold] = (ae, clf)
    rng = np.random.default_rng(2026)  # the injection draws of the main run
    new_inj, new_orig = [], []
    for lc in lcs:
        r, peak, fpk, m, f, e = lc["r"], lc["peak"], lc["fpk"], lc["m"], lc["f"], lc["e"]
        ae, clf = models[1 - lc["fold"]]
        o4a, o4b = s3.events_m4(m, f, e, ae, clf)
        for v, evs in (("M4a", o4a), ("M4b", o4b)):
            new_orig += [s3.orow(r, v, t, s, peak) for t, s in evs]
        for _ in range(s3.N_INJ):
            delay = rng.uniform(100, 3650)
            ratio = float(np.exp(rng.uniform(np.log(0.03), np.log(3))))
            sr = float(np.exp(rng.uniform(np.log(5), np.log(30))))
            td = float(np.exp(rng.uniform(np.log(15), np.log(120))))
            if not lc["main_ok"]:
                continue
            tinj, amp, w = peak + delay, ratio * fpk, max(60.0, 2 * td)
            i4a, i4b = s3.events_m4(m, f + amp * s3.flare(m, tinj, sr, td), e, ae, clf)
            new_inj.append(dict(name=r["name"], delay_d=round(delay, 1),
                                M4a_inj=round(float(s3.best_near(i4a, tinj, w)), 4),
                                M4a_orig=round(float(s3.best_near(o4a, tinj, w)), 4),
                                M4b_inj=round(float(s3.best_near(i4b, tinj, w)), 4),
                                M4b_orig=round(float(s3.best_near(o4b, tinj, w)), 4)))
    main_inj = read(RES / "injections_v4.csv")
    assert len(main_inj) == len(new_inj)
    diff = 0.0
    for a, b in zip(main_inj, new_inj):
        assert a["name"] == b["name"] and float(a["delay_d"]) == b["delay_d"], (a["name"], b["name"])
        for c in M4COLS:
            diff = max(diff, abs(float(a[c]) - b[c]))
            a[c] = b[c]
    orig = [o for o in read(RES / "original_events_v4.csv") if o["method"] not in ("M4a", "M4b")] + new_orig
    d = OUT / f"seed_{label}"
    d.mkdir(parents=True, exist_ok=True)
    write(d / "injections_v4.csv", main_inj)
    write(d / "original_events_v4.csv", orig)
    write(d / "tde_windows_v4.csv", read(RES / "tde_windows_v4.csv"))
    return label, diff, time.time() - t0


def matched(rows, v, target):
    for r in rows:  # thresholds in increasing order, as paper_numbers.py
        if r["method"] == v and float(r["far_per_tde_yr"]) <= target:
            return float(r["threshold"]), int(r["n_false"]), 100 * float(r["recovered_covered"])
    return None, None, None


if __name__ == "__main__":
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        done = list(ex.map(run_seed, SEEDS))
    (RES / "step3_run_log_seedtest.txt").unlink(missing_ok=True)
    rec = {}
    for label, diff, dt in done:
        d = OUT / f"seed_{label}"
        r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(S4), str(d), "v4"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            raise SystemExit(f"04 failed for {label}: {r.stderr[-2000:]}")
        far = read(d / "step3_far_curves.csv")
        rec[label] = {(v, k): matched(far, v, t) for v in ("M1", "M3b", "M4a", "M4b") for k, t in TARGETS.items()}
        print(f"seed {label}: {dt:.0f} s; largest change of an M4 score against the main run: {diff:.4g}")
    J = {"n": len(SEEDS), "main_repro_maxdiff": max(x[1] for x in done if x[0] == "main")}
    lines = [f"AI seed test: {len(SEEDS)} trainings of M4a and M4b (seed 'main' = the main run), everything else "
             "fixed.", "Recovered share of the injected flares with data (%) at equal false-alarm rate "
             "(false flares per TDE-year):", ""]
    lines.append(f"{'FAR':>6} {'finder':6} " + " ".join(f"{s[0]:>5}" for s in SEEDS) + "    mean    sd   min   max")
    for k, t in TARGETS.items():
        for v in ("M4a", "M4b", "M3b", "M1"):
            vals = np.array([rec[s[0]][(v, k)][2] for s in SEEDS])
            lines.append(f"{t:>6g} {v:6} " + " ".join(f"{x:5.1f}" for x in vals)
                         + f"   {vals.mean():5.1f} {vals.std(ddof=1):5.1f} {vals.min():5.1f} {vals.max():5.1f}")
            if v in ("M4a", "M4b"):
                J[f"{v}_{k}_mean"] = round(float(vals.mean()), 1)
                J[f"{v}_{k}_sd"] = round(float(vals.std(ddof=1)), 1)
                J[f"{v}_{k}_min"] = round(float(vals.min()), 1)
                J[f"{v}_{k}_max"] = round(float(vals.max()), 1)
        m3 = np.array([rec[s[0]][("M3b", k)][2] for s in SEEDS])
        m4 = np.array([rec[s[0]][("M4b", k)][2] for s in SEEDS])
        m1 = np.array([rec[s[0]][("M1", k)][2] for s in SEEDS])
        J[f"n_M4b_below_M3b_{k}"] = int(np.sum(m4 < m3))
        J[f"n_M4b_above_M1_{k}"] = int(np.sum(m4 > m1))
        J[f"M3b_minus_M4b_{k}_mean"] = round(float((m3 - m4).mean()), 1)
        lines.append(f"        M4b below M3b in {J[f'n_M4b_below_M3b_{k}']} of {len(SEEDS)} seeds; "
                     f"M4b above M1 in {J[f'n_M4b_above_M1_{k}']} of {len(SEEDS)}; "
                     f"mean M3b - M4b = {J[f'M3b_minus_M4b_{k}_mean']} points")
        lines.append("")
    lines.append(f"Check: seed 'main' repeats the main run; largest change of an M4 score: {J['main_repro_maxdiff']:.4g}")
    lines.append(f"Run time {time.time() - t_start:.0f} s.")
    (RES / "ai_seed_test.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RES / "ai_seed_test.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("\n".join(lines))
