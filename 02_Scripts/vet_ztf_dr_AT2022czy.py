import csv, io, sys, urllib.request
import numpy as np
url = ("https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?POS=CIRCLE%20185.504708%2016.995561%200.0004"
       "&BANDNAME=g,r&BAD_CATFLAGS_MASK=32768&FORMAT=CSV")
txt = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-lookup"}), timeout=180).read().decode("utf-8", "replace")
rows = list(csv.DictReader(io.StringIO(txt)))
print("rows", len(rows))
if not rows:
    print(txt[:500]); sys.exit()
for band in ("zg", "zr"):
    r = [x for x in rows if x["filtercode"] == band]
    m = np.array([float(x["mjd"]) for x in r]); mag = np.array([float(x["mag"]) for x in r])
    o = np.argsort(m); m, mag = m[o], mag[o]
    print(band, "n", len(m), "MJD", round(m.min()), "to", round(m.max()), "| median mag", round(float(np.median(mag)), 2))
    for lo, hi, lab in ((58800, 59500, "2020-21 baseline"), (59620, 59720, "2022 TDE"), (59900, 60300, "2023"), (60400, 60560, "mid-2024"), (60560, 61500, "after")):
        s = (m >= lo) & (m < hi)
        if s.any():
            print(f"   {lab:18s} n={s.sum():3d}  median {np.median(mag[s]):.2f}  brightest {mag[s].min():.2f} at MJD {m[s][np.argmin(mag[s])]:.0f}")
