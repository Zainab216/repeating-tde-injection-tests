"""TNS TDE list, discovered 2025-01-01 to 2026-11-24. TNS search uses only the FIRST objtype value per query,
so each TDE type (120 TDE, 121 TDE-H, 122 TDE-He, 123 TDE-H-He, 124 TDE-featureless) is queried separately and merged."""
import csv, io, sys, time, urllib.request
OUT = sys.argv[1]
rows, header = {}, None
for t, name in ((120, 'TDE'), (121, 'TDE-H'), (122, 'TDE-He'), (123, 'TDE-H-He'), (124, 'TDE-featureless')):
    url = ('https://www.wis-tns.org/search?&objtype%5B%5D=' + str(t) +
           '&date_start%5Bdate%5D=2025-01-01&date_end%5Bdate%5D=2026-11-24&num_page=500&format=csv')
    txt = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-lookup'}), timeout=120).read().decode('utf-8-sig', 'replace')
    rd = csv.DictReader(io.StringIO(txt))
    header = header or rd.fieldnames
    got = [r for r in rd if r.get('ID')]
    for r in got:
        rows[r['ID']] = r
    print(name, len(got), flush=True)
    time.sleep(2)
with open(OUT, 'w', encoding='utf-8', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=header)
    w.writeheader()
    w.writerows(sorted(rows.values(), key=lambda r: r.get('Discovery Date (UT)', '')))
print('total unique TDEs', len(rows))
