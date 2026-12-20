"""Figure 1 of the TDE paper: flowchart of the method. All numbers come from 04_Results/paper_numbers.json.
Output: 04_Results/figures/Fig00_method_flowchart.png (300 dpi) and .pdf (vector, for the journal)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
N = json.loads((ROOT / "04_Results" / "paper_numbers.json").read_text(encoding="utf-8"))
OUT = ROOT / "04_Results" / "figures" / "Fig00_method_flowchart.png"


def n(k):
    return f"{N[k]:,}"


MAIN = [
    f"ATLAS forced photometry of {n('n_tde_atlas')} TDEs\n({n('n_tdecat')} from TDECat, {n('n_tns')} from TNS)",
    "Quality cuts, nightly weighted means,\nreference-image offsets removed",
    f"Main peak found: {n('n_main_peak')} TDEs\nMain flare detected: {n('n_tde_inj')} TDEs",
    f"Inject {n('n_inj_per_tde')} synthetic repeats per TDE\n({n('n_inj')} injections)",
    "Seven finders score every light curve\n(M1, M2a, M2b, M3a, M3b, M4a, M4b)",
    "Thresholds at equal false-alarm rate,\nmeasured in the years before each TDE",
    "Recovery and completeness,\nmissed repeats, repeat fraction f",
]
CRTS = (f"CRTS look-back\n(2005 to 2016)\n{n('crts_n_tde')} TDEs;\n{n('crts_n_inj')} injections\n"
        f"in {n('crts_n_tde_inj')} of them;\nfalse alarms from\nsign-flipped curves")
VET = "Vetting of real flares:\nother ATLAS units,\nZTF, Gaia, TNS,\nliterature"

fig, ax = plt.subplots(figsize=(8.6, 7.6))
ax.set_xlim(-0.06, 1.06)
ax.set_ylim(0.075, 0.99)
ax.axis("off")
XM, WM, H = 0.5, 0.50, 0.082           # main column
XL, XR, WS, HS = 0.085, 0.915, 0.26, 0.19  # side boxes
HC = 0.22  # the CRTS box has one line more
ys = [0.94 - 0.135 * i for i in range(len(MAIN))]
STYLE = dict(main=("#E8F0F8", "#2F5D8A"), side=("#FBEFE3", "#B5651D"), end=("#E6F2E6", "#3A7D44"))


def box(x, y, w, h, text, kind, fs):
    face, edge = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                facecolor=face, edgecolor=edge, linewidth=1.3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.3)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="0.25", lw=1.3, shrinkA=0, shrinkB=0, mutation_scale=13))


for i, (y, t) in enumerate(zip(ys, MAIN)):
    box(XM, y, WM, H, t, "end" if i == len(MAIN) - 1 else "main", 10)
    if i:
        arrow(XM, ys[i - 1] - H / 2 - 0.006, XM, y + H / 2 + 0.006)

# CRTS look-back: from the injection step, left side, back into the results
yc = ys[3]
box(XL, yc, WS, HC, CRTS, "side", 9)
arrow(XM - WM / 2 - 0.006, yc, XL + WS / 2 + 0.006, yc)
ax.plot([XL, XL], [yc - HC / 2 - 0.006, ys[-1]], color="0.25", lw=1.3)
arrow(XL, ys[-1], XM - WM / 2 - 0.006, ys[-1])
# vetting: from the calibrated thresholds, right side, into the repeat fraction
yv = ys[5]
box(XR, yv, WS, HS, VET, "side", 9)
arrow(XM + WM / 2 + 0.006, yv, XR - WS / 2 - 0.006, yv)
ax.plot([XR, XR], [yv - HS / 2 - 0.006, ys[-1]], color="0.25", lw=1.3)
arrow(XR, ys[-1], XM + WM / 2 + 0.006, ys[-1])

plt.rcParams["pdf.fonttype"] = 42  # TrueType fonts embedded in the PDF
for ext in ("png", "pdf"):
    fig.savefig(OUT.with_suffix("." + ext), dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
print("saved", OUT, "and", OUT.with_suffix(".pdf"))
