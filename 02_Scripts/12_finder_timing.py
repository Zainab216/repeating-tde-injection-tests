"""Step 11. Computing cost of each finder: CPU time per ATLAS light curve (process time, one core).
The finder functions are loaded from 03_injection_scores.py in its --test mode (so its log goes to a scratch
folder and nothing in 04_Results is touched). The AI models are trained on a small set only for the timing; the
training time of the full run is read from 04_Results/step3_run_log.txt.
Usage: python -I 12_finder_timing.py SCRATCH_DIR
Outputs: 04_Results/finder_timing.json and finder_timing.txt"""
import csv
import importlib.util
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
RES = ROOT / "04_Results"
scratch = sys.argv[1]
cpu_name = sys.argv[2] if len(sys.argv) > 2 else (platform.processor() or "unknown CPU")
sys.argv = ["03_injection_scores.py", "--test", scratch, "--tag", "timing"]
spec = importlib.util.spec_from_file_location("inj3", ROOT / "02_Scripts" / "03_injection_scores.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

with (ROOT / "03_Processed" / "targets.csv").open(encoding="utf-8") as fh:
    targets = list(csv.DictReader(fh))
lcs = []
for r in targets:
    peak, fpk = float(r["peak_mjd"]), float(r["peak_flux_uJy"])
    if not (np.isfinite(peak) and np.isfinite(fpk) and fpk > 0):
        continue
    m, f, e = mod.load(r["name"], float(r["err_scale"]))
    if len(m) >= 50:
        lcs.append(dict(r=r, peak=peak, m=m, f=f, e=e, fold=len(lcs) % 2))
sample = lcs[::8][:20]  # 20 light curves spread over the list
ae, clf, _, _ = mod.train(lcs[:20])


def cpu(fn, *a):
    """CPU ms per call; repeats the call until 0.5 s of CPU time has passed (the Windows clock ticks in ~16 ms)."""
    n, t0 = 0, time.process_time()
    while True:
        fn(*a)
        n += 1
        dt = time.process_time() - t0
        if dt >= 0.5:
            return dt / n * 1000


times = {"M1 (one threshold)": [], "M2 Bayesian Blocks (a and b)": [], "M3 template scan (a and b)": [],
         "M4 AI scoring (a and b)": []}
for lc in sample:
    m, f, e = lc["m"], lc["f"], lc["e"]
    times["M1 (one threshold)"].append(cpu(mod.events_m1, m, f, e, 5))
    times["M2 Bayesian Blocks (a and b)"].append(cpu(mod.events_m2, m, f, e))
    times["M3 template scan (a and b)"].append(cpu(mod.events_m3, m, f, e))
    times["M4 AI scoring (a and b)"].append(cpu(mod.events_m4, m, f, e, ae, clf))
nights = [len(lc["m"]) for lc in sample]
log = (RES / "step3_run_log.txt").read_text(encoding="utf-8")
tr = [int(x) for x in re.findall(r"classifier [\d.]+ \((\d+) s\)", log)]
out = {"n_curves": len(sample), "median_nights": int(np.median(nights)), "cpu": cpu_name,
       "ai_training_s_both_halves": tr[-1] if tr else None}
lines = [f"STEP 11: CPU time per light curve, median over {len(sample)} ATLAS light curves "
         f"(median {out['median_nights']} nights), CPU time (all threads) on a laptop {cpu_name}:"]
for k, v in times.items():
    med = float(np.median(v))
    out[k] = round(med, 2)
    lines.append(f"  {k:32s} {med:9.2f} ms")
lines.append(f"  AI training (both halves, 15000 + 15000 windows each, full run): {out['ai_training_s_both_halves']} s "
             "in total, done once")
print("\n".join(lines))
(RES / "finder_timing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
(RES / "finder_timing.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
