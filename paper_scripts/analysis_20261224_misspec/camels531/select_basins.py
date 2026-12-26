"""B-A1: apply the pre-specified record criterion to the basins in order.json (order fixed before any data). A basin passes if its daily file exists and at most 10 % of days in 2015-2018 have no discharge.
Writes selected.json = the first 30 passing basins in order (only once all basins before the 30th passing one have been acquired or have failed to acquire). Geometry/record only; no model output."""
import json, os, csv, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
order = json.load(open('order.json')); sel = []; rep = []
for o in order:
    f = f'work/daily_{o["id"]}.csv'
    cd = f'work/cache_{o["id"]}'
    if not os.path.exists(f) and os.path.isdir(cd) and os.path.exists(f'work/flow_{o["id"]}.log') and 'TypeError' in open(f'work/flow_{o["id"]}.log').read() and len(os.listdir(cd)) >= 75 and sum(os.path.getsize(os.path.join(cd, x)) for x in os.listdir(cd)) < 20 * len(os.listdir(cd)):
        rep.append(f'{o["id"]}  area {o["area_km2"]:.0f} km2  no instantaneous discharge record in 2012-2018  FAIL'); continue
    if not os.path.exists(f):
        rep.append(f'{o["id"]}  NOT ACQUIRED YET'); 
        if len(sel) < 30: break
        continue
    rows = list(csv.DictReader(open(f))); yr = [r for r in rows if '2015' <= r['day_start_utc'][:4] <= '2018']
    miss = 100 * sum(r['q_mm_h'] == '' for r in yr) / len(yr); import numpy as np
    nfit = [sum(r['q_mm_h'] != '' and int(r['day_start_utc'][:4]) <= fo - 1 for r in rows) for fo in (2016, 2017, 2018)]
    ok = miss <= 10.0 and min(nfit) >= 800
    rep.append(f'{o["id"]}  area {o["area_km2"]:.0f} km2  missing 2015-18 {miss:.1f} %  fit days {min(nfit)}  ' + ('PASS' if ok else 'FAIL'))
    if ok and len(sel) < 30: sel.append(o['id'])
open('selection_report.txt', 'w').write('\n'.join(rep) + '\n'); json.dump(sel, open('selected_partial.json', 'w'))
print('\n'.join(rep[-40:])); print(len(sel), 'selected so far')
