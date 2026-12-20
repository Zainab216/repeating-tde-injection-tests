import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
lc = d["lightcurve"]
print("AT name", d["AT name"], "oid", d["oid"], "| lightcurve type", type(lc).__name__, list(lc)[:5] if isinstance(lc, dict) else len(lc))
dets = lc.get("detections", []) if isinstance(lc, dict) else lc
print("n detections", len(dets), "| forced_photometry:", type(d["forced_photometry"]).__name__, (len(d["forced_photometry"]) if d["forced_photometry"] else 0))
for x in sorted(dets, key=lambda x: x.get("mjd", 0)):
    if x.get("mjd", 0) > 59900:
        print(round(x["mjd"], 1), "g" if x.get("fid") == 1 else "r", round(x.get("magpsf", 0), 2), "isdiffpos", x.get("isdiffpos"))
