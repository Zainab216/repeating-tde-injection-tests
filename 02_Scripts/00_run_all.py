"""Run the whole analysis again, in the README order (made 15 Dec 2026 after the MJD 0 fix in step 1).

Skipped on purpose:
  02_injection_recovery.py  its outputs (injections.csv, original_events.csv) are not used any more; step 3 makes
                            the same injections (same seed) and every paper number comes from step 3 onwards.
  12_finder_timing.py       CPU time per finder; needs a scratch folder and the CPU name (run it by hand).
Every script runs as python -I -X utf8 from the project folder; console output goes to the file given below
(the same file names as before). The run stops at the first error. Log: 04_Results/run_all_log.txt"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
RES = ROOT / "04_Results"
PY = sys.executable
STEPS = [
    ("01_prepare_atlas.py", [], "step1_console.txt"),
    ("03_injection_scores.py", [], "step3_console.txt"),
    ("04_fair_comparison.py", [], "step4_console.txt"),
    ("07_missing_fraction.py", [], "step7_console.txt"),
    ("08_crts_lookback.py", [], "step8_console.txt"),
    ("08b_crts_long_interval.py", [], "crts_long_interval.txt"),
    ("03_injection_scores.py", ["--shape", "powerlaw", "--use", "10", "--tag", "v4pl"], "step3_console_v4pl.txt"),
    ("09_shape_robustness.py", [], "step9_console.txt"),
    ("10_ai_variants.py", [], "ai_variants_console.txt"),
    ("11_review_checks.py", [], "step11_console.txt"),
    ("13_langis_comparison.py", [], "step13_console.txt"),
    ("14_ai_seed_test.py", [], "step14_console.txt"),
    ("16_completeness_models.py", [], "step16_console.txt"),
    ("17_combined_finders.py", [], "step17_console.txt"),
    ("18_reviewer_checks.py", [], "step18_console.txt"),
    ("paper_numbers.py", [], "paper_numbers_console.txt"),
    ("06_paper_figures.py", [], "step6_figures_console.txt"),
    ("19_supplementary_vetting_figure.py", [], "step19_console.txt"),
    ("20_bayesian_blocks_check.py", [], "step20_console.txt"),
    ("21_supplementary_injection_figure.py", [], "step21_console.txt"),
    ("05_candidates_figure.py", [], "step5_console.txt"),
]
start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
log = (RES / "run_all_log.txt").open("a", encoding="utf-8")


def say(s):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


say(f"=== run started {time.strftime('%Y-%m-%d %H:%M:%S')} from step index {start}")
for i, (script, args, out) in enumerate(STEPS):
    if i < start:
        continue
    t0 = time.time()
    with (RES / out).open("w", encoding="utf-8") as fh:
        r = subprocess.run([PY, "-I", "-X", "utf8", str(ROOT / "02_Scripts" / script), *args], cwd=ROOT,
                           stdout=fh, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    say(f"[{i}] {script} {' '.join(args)}: exit {r.returncode}, {dt / 60:.1f} min, console -> {out}")
    if r.stderr.strip():
        say("    stderr: " + r.stderr.strip()[-1500:].replace("\n", "\n    "))
    if r.returncode != 0:
        say(f"STOPPED at step index {i}; rerun with: python -I 02_Scripts\\00_run_all.py {i}")
        sys.exit(1)
say(f"=== all done {time.strftime('%Y-%m-%d %H:%M:%S')}")
