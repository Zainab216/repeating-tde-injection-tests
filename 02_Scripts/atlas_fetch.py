"""ATLAS forced photometry for every TDECat TDE (MJD >= 57000, difference images).
1) waits for C:\\Users\\ZBook\\.atlas\\token.txt (made by her own login window; the token is never printed),
2) reuses matching tasks already in her ATLAS queue and submits the missing ones,
3) every 5 minutes saves each finished light curve as 01_Data\\ATLAS\\<AT name>_atlas_fp.txt and removes
   that task from the ATLAS server. Safe to rerun at any time: finished TDEs are skipped.
Progress: 01_Data\\ATLAS\\download_log.txt"""
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

BASE = "https://fallingstar-data.com/forcedphot/"
TOKEN_FILE = Path(r"C:\Users\ZBook\.atlas\token.txt")
DATA = Path(r"E:\Repeating_TDE_Injection_Tests\01_Data")
OUT = DATA / "ATLAS"
OUT.mkdir(parents=True, exist_ok=True)
LOG, STATE, LOCK = OUT / "download_log.txt", OUT / "tasks.json", OUT / "running.lock"
MJD_MIN = 57000
HEAD = {}


def touch():
    LOCK.write_text(str(time.time()), encoding="utf-8")


def log(msg):
    touch()
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}\n")


def deg(s):
    p = s.strip().split(":")
    return (-1 if s.strip().startswith("-") else 1) * (abs(float(p[0])) + float(p[1]) / 60 + float(p[2]) / 3600)


def call(method, url, data=None, raw=False):
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    for _ in range(300):
        touch()
        req = urllib.request.Request(urllib.parse.urljoin(BASE, url), data=body, headers=HEAD, method=method)
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                b = r.read()
            return b if raw else (json.loads(b) if b.strip() else {})
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf-8", "replace")[:300]
            if e.code == 429:
                m = re.search(r"(\d+)\s*sec", text)
                wait = min(int(m.group(1)) + 5, 600) if m else 120
                log(f"ATLAS says wait {wait} s")
                time.sleep(wait)
                continue
            if e.code == 404:
                return None
            if e.code in (401, 403):
                log("LOGIN PROBLEM: ATLAS did not accept the token. Run the login window again.")
                LOCK.unlink(missing_ok=True)
                sys.exit(1)
            if e.code >= 500:
                log(f"ATLAS server error {e.code}; retry in 5 min")
                time.sleep(300)
                continue
            log(f"HTTP {e.code} on {method} {url}: {text}")
            return {"_error": text}
        except Exception as e:
            log(f"network problem ({e.__class__.__name__}); retry in 2 min")
            time.sleep(120)
    return {"_error": "gave up"}


def all_tasks():
    out, url = [], "queue/"
    while url:
        page = call("GET", url)
        if isinstance(page, list):
            return out + page
        if not page or "_error" in page:
            break
        out += page.get("results", [])
        url = page.get("next")
    return out


if LOCK.exists() and time.time() - LOCK.stat().st_mtime < 900:
    sys.exit(0)  # another copy is already running
touch()

waited = 0
while not TOKEN_FILE.exists():
    if waited == 0:
        log("waiting for the ATLAS login window")
    time.sleep(10)
    waited += 10
    touch()
    if waited > 6 * 3600:
        log("no login after 6 hours; stopped. Double-click ATLAS_download_restart.bat after logging in.")
        LOCK.unlink(missing_ok=True)
        sys.exit(1)
time.sleep(3)
HEAD = {"Authorization": "Token " + TOKEN_FILE.read_text(encoding="utf-8").strip(), "Accept": "application/json"}

cat = next((DATA / "TDECat_github").rglob("TDE_catalogue_all.csv"))
targets = {}
for r in csv.DictReader(cat.open(encoding="utf-8")):
    name = re.sub(r"[^A-Za-z0-9]+", "", r["AT name"]) or "TDE_" + re.sub(r"[^0-9]+", "", r["RA"])
    targets[name] = (round(15 * deg(r["RA"]), 6), round(deg(r["DEC"]), 6))
tns = DATA / "TNS_TDEs_2025_2026.csv"  # the 50 TNS-classified TDEs discovered 2025 to 2026
if tns.exists():
    for r in csv.DictReader(tns.open(encoding="utf-8-sig")):
        name = "AT" + re.sub(r"[^A-Za-z0-9]+", "", re.sub(r"^\s*(TDE|AT|SN)\s*", "", r["Name"]))
        targets.setdefault(name, (round(15 * deg(r["RA"]), 6), round(deg(r["DEC"]), 6)))

state =json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save():
    STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")


def done(n):
    return (OUT / f"{n}_atlas_fp.txt").exists() or (OUT / f"{n}_atlas_ERROR.txt").exists()


existing = all_tasks()
log(f"logged in; {len(existing)} tasks already in the ATLAS queue")
for n, (ra, dec) in targets.items():
    if done(n) or n in state:
        continue
    for t in existing:
        try:
            if (abs(float(t.get("ra")) - ra) < 2e-4 and abs(float(t.get("dec")) - dec) < 2e-4
                    and float(t.get("mjd_min") or 0) <= MJD_MIN + 1 and t.get("url") not in state.values()):
                state[n] = t["url"]
                break
        except (TypeError, ValueError):
            pass
save()
log(f"{len(state)} TDEs matched to tasks already in the queue")


def submit_missing():
    for n, (ra, dec) in targets.items():
        if done(n) or n in state:
            continue
        r = call("POST", "queue/", {"ra": ra, "dec": dec, "mjd_min": MJD_MIN, "send_email": "False", "comment": n})
        if isinstance(r, dict) and r.get("url"):
            state[n] = r["url"]
            save()
        else:
            log(f"could not submit {n} now; will try again next round")


submit_missing()
log(f"{len(state)} of {len(targets)} TDEs have an ATLAS task")

while True:
    tasks = {t.get("url"): t for t in all_tasks()}
    for n in list(state):
        if done(n):
            continue
        t = tasks.get(state[n]) or call("GET", state[n])
        if not t or "_error" in t:
            log(f"{n}: task not found on ATLAS; will submit again")
            del state[n]
            save()
            continue
        if not t.get("finishtimestamp"):
            continue
        if t.get("result_url"):
            txt = call("GET", t["result_url"], raw=True)
            if isinstance(txt, bytes) and txt.strip():
                (OUT / f"{n}_atlas_fp.txt").write_bytes(txt)
                call("DELETE", state[n])
                log(f"{n}: saved")
        else:
            (OUT / f"{n}_atlas_ERROR.txt").write_text(f"ATLAS error: {t.get('error_msg')}\n", encoding="utf-8")
            call("DELETE", state[n])
            log(f"{n}: ATLAS error {t.get('error_msg')}")
    submit_missing()
    left = sum(not done(n) for n in targets)
    log(f"{len(targets) - left} of {len(targets)} TDEs done")
    if left == 0:
        log("ALL DONE")
        LOCK.unlink(missing_ok=True)
        break
    time.sleep(300)
