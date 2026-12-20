"""Vetting: list every TNS object within 5 arcsec of each candidate TDE (another transient at the same place,
such as a supernova, would explain a second flare). Usage: python -I tns_cone.py NAME [NAME ...]"""
import csv
import io
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Repeating_TDE_Injection_Tests")
with (ROOT / "03_Processed" / "targets.csv").open(encoding="utf-8") as fh:
    tg = {r["name"]: r for r in csv.DictReader(fh)}
for name in sys.argv[1:]:
    r = tg[name]
    url = (f"https://www.wis-tns.org/search?&ra={r['ra']}&decl={r['dec']}&radius=5&coords_unit=arcsec"
           "&num_page=50&format=csv")
    txt = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-lookup"}),
                                 timeout=120).read().decode("utf-8-sig", "replace")
    got = [x for x in csv.DictReader(io.StringIO(txt)) if x.get("ID")]
    print(f"{name}: {len(got)} TNS objects within 5 arcsec")
    for x in got:
        print(f"   {x.get('Name', '')}  type={x.get('Obj. Type', '')}  disc={x.get('Discovery Date (UT)', '')}  "
              f"mag={x.get('Discovery Mag/Flux', '')}  z={x.get('Redshift', '')}")
    time.sleep(40)  # TNS answers HTTP 429 (too many requests) when searches come faster
