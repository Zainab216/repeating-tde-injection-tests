import sys, collections
import numpy as np
rows = [l.split() for l in open(sys.argv[1], encoding="utf-8") if not l.startswith("#")]
by = collections.defaultdict(list)
for p in rows:
    mjd, ujy, dujy, flt, chin, obs = float(p[0]), float(p[3]), float(p[4]), p[5], float(p[7]), p[18]
    if dujy <= 0 or chin >= 10:
        continue
    for lo, hi, lab in ((60250, 60420, "before (late 2023 to Apr 2024)"), (60440, 60540, "flare (May to Aug 2024)"), (60600, 60800, "after (Nov 2024 to mid 2025)")):
        if lo <= mjd < hi:
            by[(lab, obs[:3], flt)].append((ujy, dujy))
for k in sorted(by):
    a = np.array(by[k]); w = 1 / a[:, 1] ** 2
    mean = (a[:, 0] * w).sum() / w.sum(); err = 1 / np.sqrt(w.sum())
    print(f"{k[0]:32s} camera {k[1]} band {k[2]}: n={len(a):3d}  weighted mean {mean:6.1f} +- {err:4.1f} uJy")
