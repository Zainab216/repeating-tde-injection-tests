"""ZTF alert light curves from the public ALeRCE API for the 50 TNS TDEs of 2025 to 2026.
ZTF name taken from the TNS columns, otherwise found by a 3 arcsec cone search. Saved like the TDECat ones."""
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
UA = {"User-Agent": "reference-check/1.0"}
DATA = Path(r"E:\Repeating_TDE_Injection_Tests\01_Data")
OUT = DATA / "ZTF_ALeRCE"
OUT.mkdir(parents=True, exist_ok=True)
API = "https://api.alerce.online/ztf/v1/"


def get(path):
    for _ in range(3):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(API + path, headers=UA), timeout=90).read())
        except urllib.error.HTTPError as e:
            if e.code in (400, 404, 422):
                return None
            time.sleep(5)
        except Exception:
            time.sleep(5)
    return None


def deg(s):
    p = s.strip().split(":")
    return (-1 if s.strip().startswith("-") else 1) * (abs(float(p[0])) + float(p[1]) / 60 + float(p[2]) / 3600)


found = nolc = 0
for r in csv.DictReader((DATA / "TNS_TDEs_2025_2026.csv").open(encoding="utf-8-sig")):
    name = "AT" + re.sub(r"[^A-Za-z0-9]+", "", re.sub(r"^\s*(TDE|AT|SN)\s*", "", r["Name"]))
    m = re.search(r"ZTF\d{2}[a-z]{7}", " ".join(r.get(k) or "" for k in ("Disc. Internal Name", "Ext. catalog/s", "Remarks")))
    oid = m.group(0) if m else None
    if not oid:
        res = get("objects/?" + urllib.parse.urlencode({"ra": 15 * deg(r["RA"]), "dec": deg(r["DEC"]), "radius": 3}))
        items = (res or {}).get("items") or []
        oid = items[0]["oid"] if items else None
    if not oid:
        print(f"  {name}: no ZTF object")
        nolc += 1
        continue
    lc = get(f"objects/{oid}/lightcurve")
    (OUT / f"{oid}.json").write_text(json.dumps({"AT name": name, "oid": oid, "lightcurve": lc}), encoding="utf-8")
    found += 1
    time.sleep(0.3)
print(f"ZTF light curves saved for {found} of {found + nolc} TNS TDEs")
