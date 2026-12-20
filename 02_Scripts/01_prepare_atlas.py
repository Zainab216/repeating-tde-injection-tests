"""Step 1. Clean and nightly-bin the ATLAS forced photometry of every TDE, find the main flare, measure the
baseline noise, and run a simple flare finder as a first check on three published repeating TDEs.
Inputs : 01_Data/ATLAS/*_atlas_fp.txt, TDECat catalogue, 01_Data/TNS_TDEs_2025_2026.csv
Outputs: 03_Processed/ATLAS_nightly/<name>.csv, 03_Processed/targets.csv,
         04_Results/Fig01_known_repeaters_ATLAS.png"""
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
RAW, PROC, RES = ROOT / "01_Data", ROOT / "03_Processed", ROOT / "04_Results"
NIGHT = PROC / "ATLAS_nightly"
for d in (NIGHT, RES):
    d.mkdir(parents=True, exist_ok=True)
KNOWN = ["AT2018fyk", "AT2020vdq", "AT2022dbl"]  # published repeating TDEs, used only as a check
SNR_DET, MIN_NIGHTS, GAP = 5.0, 3, 60.0         # flare finder: 3 nights above 5 sigma, gaps over 60 d split


def mjd_of(s):
    s = (s or "").strip()
    for fmt, n in (("%Y-%m-%d %H:%M:%S", 19), ("%Y-%m-%d", 10)):
        try:
            return (datetime.strptime(s[:n], fmt) - datetime(1858, 11, 17)).total_seconds() / 86400
        except ValueError:
            pass
    return np.nan


def deg(s):
    p = s.strip().split(":")
    return (-1 if s.strip().startswith("-") else 1) * (abs(float(p[0])) + float(p[1]) / 60 + float(p[2]) / 3600)


def year(m):
    return 2000 + (np.asarray(m) - 51544.5) / 365.25


# ---------------------------------------------------------------- targets
targets = {}
cat = next((RAW / "TDECat_github").rglob("TDE_catalogue_all.csv"))
for r in csv.DictReader(cat.open(encoding="utf-8")):
    name = re.sub(r"[^A-Za-z0-9]+", "", r["AT name"]) or "TDE_" + re.sub(r"[^0-9]+", "", r["RA"])
    targets[name] = dict(name=name, source="TDECat", ra=15 * deg(r["RA"]), dec=deg(r["DEC"]),
                         z=r.get("Redshift", ""), disc_mjd=mjd_of(r.get("Discovery date (UT)")))
for r in csv.DictReader((RAW / "TNS_TDEs_2025_2026.csv").open(encoding="utf-8-sig")):
    name = "AT" + re.sub(r"[^A-Za-z0-9]+", "", re.sub(r"^\s*(TDE|AT|SN)\s*", "", r["Name"]))
    targets.setdefault(name, dict(name=name, source="TNS", ra=15 * deg(r["RA"]), dec=deg(r["DEC"]),
                                  z=r.get("Redshift", ""), disc_mjd=mjd_of(r.get("Discovery Date (UT)"))))


# ---------------------------------------------------------------- reading, cleaning, nightly bins
def read_atlas(path):
    cols, rows = None, []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("###"):
            cols = line[3:].split()
        elif cols:
            p = line.split()
            if len(p) == len(cols):
                rows.append(p)
    if not rows:
        return None
    a = {c: np.array([r[i] for r in rows]) for i, c in enumerate(cols)}
    return dict(mjd=a["MJD"].astype(float), flux=a["uJy"].astype(float), err=a["duJy"].astype(float),
                filt=a["F"], flag=a["err"].astype(int), chin=a["chi/N"].astype(float),
                x=a["x"].astype(float), y=a["y"].astype(float), lim=a["mag5sig"].astype(float),
                cam=np.array([o[:3] for o in a["Obs"]]))


# 15 Dec 2026: one row of AT2019meg came from the server with MJD 0.000007 (exposure 01a60996o0034o, really MJD
# 60996). It passed every quality cut and set the start of that light curve to 1858, which added about 157 false
# TDE-years to the pre-TDE time. The query asked for MJD >= 57000, so any earlier date is a server glitch.
CUTS = [("date before the requested start (MJD < 57000, server glitch)", lambda d: d["mjd"] >= 57000),
        ("error <= 0", lambda d: d["err"] > 0),
        ("flagged by ATLAS", lambda d: d["flag"] == 0),
        ("poor PSF fit (chi/N >= 10)", lambda d: d["chin"] < 10),
        ("chip edge", lambda d: (d["x"] > 100) & (d["x"] < 10460) & (d["y"] > 100) & (d["y"] < 10460)),
        ("shallow image (5 sigma limit < 17 mag)", lambda d: d["lim"] > 17)]
removed = {c[0]: 0 for c in CUTS}
n_raw = n_kept = n_uncal = 0
n_groups = [0, 0]


def nightly(m, f, e):
    """Weighted mean per night (exposures closer than 0.5 d), after 3 sigma clipping within the night."""
    o = np.argsort(m)
    m, f, e = m[o], f[o], e[o]
    out = []
    for gm, gf, ge in zip(*(np.split(v, np.where(np.diff(m) > 0.5)[0] + 1) for v in (m, f, e))):
        if len(gf) >= 3:
            med = np.median(gf)
            keep = np.abs(gf - med) < 3 * np.maximum(ge, 1.4826 * np.median(np.abs(gf - med)))
            gm, gf, ge = gm[keep], gf[keep], ge[keep]
        if len(gf):
            w = 1 / ge ** 2
            out.append((np.sum(w * gm) / w.sum(), np.sum(w * gf) / w.sum(), 1 / np.sqrt(w.sum()), len(gf)))
    return np.array(out).reshape(-1, 4)


def main_peak(nb, disc):
    m, f = nb[:, 0], nb[:, 1]
    win = (m > disc - 60) & (m < disc + 250) if np.isfinite(disc) else np.ones(len(m), bool)
    if win.sum() < 3:
        return np.nan, np.nan
    fw, mw = f[win], m[win]
    sm = np.array([np.median(fw[max(k - 1, 0):k + 2]) for k in range(len(fw))])
    k = int(np.argmax(sm))
    return mw[k], sm[k]


def baseline(nb, peak):
    """Median flux and error scale (robust spread of S/N) from nights outside the main flare
    (more than 100 d before or more than 365 d after the main peak)."""
    out = nb[(nb[:, 0] < peak - 100) | (nb[:, 0] > peak + 365)] if np.isfinite(peak) else nb
    if len(out) < 20:
        return 0.0, 1.0, len(out)
    base = np.median(out[:, 1])
    s = (out[:, 1] - base) / out[:, 2]
    return base, max(1.0, 1.4826 * np.median(np.abs(s - np.median(s)))), len(out)


def segments(nb, base, scale):
    m, f, e = nb[:, 0], nb[:, 1] - base, nb[:, 2] * scale
    segs, cur = [], []
    for k in np.where(f / e > SNR_DET)[0]:
        if cur and m[k] - m[cur[-1]] > GAP:
            segs.append(cur)
            cur = []
        cur.append(k)
    if cur:
        segs.append(cur)
    out, last = [], None
    for s in segs:
        if len(s) >= MIN_NIGHTS:
            j = s[int(np.argmax(f[s]))]
            # a new flare, not the old one seen again after a seasonal gap: it rises inside the segment
            # (brightest night 1.5x the first night) or it is 1.5x brighter than the last night of the
            # previous segment
            rises = (j != s[0] and f[j] > 1.5 * f[s[0]]) or (last is not None and f[j] > 1.5 * last)
            out.append(dict(start=m[s[0]], end=m[s[-1]], peak=m[j], fpeak=f[j], n=len(s), rises=rises))
            last = f[s[-1]]
    return out


rows, curves = [], {}
for name, t in targets.items():
    p = RAW / "ATLAS" / f"{name}_atlas_fp.txt"
    if not p.exists():
        continue
    d = read_atlas(p)
    if d is None:
        continue
    n_raw += len(d["mjd"])
    good = np.ones(len(d["mjd"]), bool)
    for label, test in CUTS:
        ok = test(d)
        removed[label] += int(np.sum(good & ~ok))
        good &= ok
    # Template offsets: ATLAS templates changed at MJD 58417 and 58882 (Rest et al. 2024, ATClean) and each
    # camera and filter has its own template. A template made while the TDE was bright shifts all fluxes
    # by a constant, so every (filter, camera, template period) group is set to zero with its exposures
    # outside the main-flare window. Groups with fewer than 30 such exposures cannot be set and are dropped.
    flux = d["flux"].copy()
    per = np.digitize(d["mjd"], [58417, 58882])
    disc = t["disc_mjd"]
    inwin = (d["mjd"] > disc - 50) & (d["mjd"] < disc + 365) if np.isfinite(disc) else np.zeros(len(flux), bool)
    for key in set(zip(d["filt"][good], d["cam"][good], per[good])):
        grp = good & (d["filt"] == key[0]) & (d["cam"] == key[1]) & (per == key[2])
        cal = grp & ~inwin
        if cal.sum() >= 30:
            flux[grp] -= np.median(flux[cal])
            n_groups[0] += 1
        else:
            good &= ~grp
            n_groups[1] += 1
            n_uncal += int(grp.sum())
    n_kept += int(good.sum())
    nb = {fl: nightly(d["mjd"][good & (d["filt"] == fl)], flux[good & (d["filt"] == fl)],
                      d["err"][good & (d["filt"] == fl)]) for fl in ("o", "c")}
    with (NIGHT / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["mjd", "filter", "flux_uJy", "err_uJy", "n_exp"])
        for fl in ("o", "c"):
            for m, f, e, n in nb[fl]:
                w.writerow([f"{m:.5f}", fl, f"{f:.2f}", f"{e:.2f}", int(n)])
    fl = "o" if len(nb["o"]) >= len(nb["c"]) else "c"
    peak, fpk = main_peak(nb[fl], t["disc_mjd"]) if len(nb[fl]) else (np.nan, np.nan)
    base, scale, npre = baseline(nb[fl], peak) if len(nb[fl]) else (0.0, 1.0, 0)
    segs = segments(nb[fl], base, scale) if len(nb[fl]) else []
    later = [s for s in segs if np.isfinite(peak) and s["start"] > peak + GAP and s["rises"]]
    earlier = [s for s in segs if np.isfinite(peak) and s["end"] < peak - GAP and s["rises"]]
    curves[name] = (nb, peak, base, scale, segs)
    m_all = nb[fl][:, 0] if len(nb[fl]) else np.array([np.nan])
    rows.append(dict(name=name, source=t["source"], ra=f"{t['ra']:.6f}", dec=f"{t['dec']:.6f}", z=t["z"],
                     disc_mjd=f"{t['disc_mjd']:.2f}", band=fl, peak_mjd=f"{peak:.2f}", peak_flux_uJy=f"{fpk:.1f}",
                     nights_o=len(nb["o"]), nights_c=len(nb["c"]), baseline_nights=npre,
                     years_before_peak=f"{(peak - np.nanmin(m_all)) / 365.25:.2f}",
                     years_after_peak=f"{(np.nanmax(m_all) - peak) / 365.25:.2f}",
                     err_scale=f"{scale:.2f}", n_segments=len(segs),
                     later_rising_flares=len(later), earlier_rising_flares=len(earlier)))

with (PROC / "targets.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# ---------------------------------------------------------------- report
num = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
print(f"TDEs with ATLAS data: {len(rows)} of {len(targets)}  (TDECat {sum(r['source'] == 'TDECat' for r in rows)}, "
      f"TNS {sum(r['source'] == 'TNS' for r in rows)})")
print(f"exposures: {n_raw} raw, {n_kept} kept ({100 * n_kept / n_raw:.1f} %)")
for k, v in removed.items():
    print(f"   removed, {k}: {v} ({100 * v / n_raw:.1f} %)")
print(f"   removed, template group without calibration exposures: {n_uncal} ({100 * n_uncal / n_raw:.1f} %); "
      f"groups set to zero {n_groups[0]}, dropped {n_groups[1]}")
print(f"median nights per TDE: o {np.median(num('nights_o')):.0f}, c {np.median(num('nights_c')):.0f}")
print(f"main peak found: {np.isfinite(num('peak_mjd')).sum()} of {len(rows)}")
print(f"median years of data before / after the main peak: {np.nanmedian(num('years_before_peak')):.1f} / "
      f"{np.nanmedian(num('years_after_peak')):.1f}")
print(f"error scale from the baseline: median {np.median(num('err_scale')):.2f}, "
      f"with >=20 baseline nights: {(num('baseline_nights') >= 20).sum()} TDEs")
print("\nCheck on published repeating TDEs (flare segments above 5 sigma; * = rising new flare):")
for n in KNOWN:
    if n not in curves:
        print(f"  {n}: no ATLAS file")
        continue
    nb, peak, base, scale, segs = curves[n]
    print(f"  {n}: main peak {year(peak):.2f}; segments: " + "; ".join(
        f"{year(s['start']):.2f} to {year(s['end']):.2f} peak {year(s['peak']):.2f} "
        f"({s['fpeak']:.0f} uJy){'*' if s['rises'] else ''}" for s in segs))
cand = [r["name"] for r in rows if r["later_rising_flares"] or r["earlier_rising_flares"]]
print(f"\nTDEs with a rising extra flare >60 d away from the main peak (first look, not yet checked): {len(cand)}")
print("  " + ", ".join(cand))

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(len(KNOWN), 1, figsize=(7.5, 2.4 * len(KNOWN)), constrained_layout=True)
for ax, n in zip(np.atleast_1d(axs), KNOWN):
    if n not in curves:
        continue
    nb, peak, base, scale, segs = curves[n]
    for fl, col in (("c", "#1f9bcf"), ("o", "#e8742c")):
        if len(nb[fl]):
            ax.errorbar(year(nb[fl][:, 0]), nb[fl][:, 1], nb[fl][:, 2], fmt="o", ms=2, lw=0.5, color=col,
                        alpha=0.6, label=f"ATLAS {fl}")
    for s in segs:
        ax.axvspan(year(s["start"]), year(s["end"]), color="0.85" if not s["rises"] else "#ffe08a", zorder=0)
    allf = np.concatenate([nb[f][:, 1] for f in ("o", "c") if len(nb[f])])
    ax.set_ylim(np.percentile(allf, 0.5) - 20, np.percentile(allf, 99.8) * 1.15)
    ax.set_ylabel("Flux (uJy)")
    ax.set_title(n, fontsize=10, loc="left")
    ax.legend(fontsize=7, loc="upper left")
ax.set_xlabel("Year")
fig.savefig(RES / "Fig01_known_repeaters_ATLAS.png", dpi=200)
print("\nsaved:", NIGHT, PROC / "targets.csv", RES / "Fig01_known_repeaters_ATLAS.png")
