"""Step 20 (added 20 Dec 2026). Check behind Section 3.2: our NumPy Bayesian Blocks (bb_edges in
03_injection_scores.py) give the same block edges as astropy.stats.bayesian_blocks, with the settings of the main run
(fitness 'measures', p0 = 0.01), on every nightly ATLAS light curve of the sample."""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from astropy.stats import bayesian_blocks

sys.stdout.reconfigure(encoding="utf-8")
SCR = Path(__file__).with_name("03_injection_scores.py")
sys.argv = [str(SCR)]  # the module parses its own arguments on import; its main() does not run
spec = importlib.util.spec_from_file_location("injscores", SCR)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
files = sorted((mod.PROC / "ATLAS_nightly").glob("*.csv"))
same, differ, t0 = 0, [], time.time()
for p in files:
    m, f, e = mod.load(p.stem, 1.0)[:3]
    a = bayesian_blocks(m, f, e, fitness="measures", p0=mod.P0)
    b = mod.bb_edges(m, f, e)
    if len(a) == len(b) and np.allclose(a, b, rtol=0, atol=1e-9):
        same += 1
    else:
        differ.append(p.stem)
print(f"nightly light curves: {len(files)} | identical block edges: {same} | differ: {differ} | "
      f"{time.time() - t0:.0f} s")
assert not differ
