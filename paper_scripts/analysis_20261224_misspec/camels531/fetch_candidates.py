"""B-A1 candidate screen: NLDI basin polygon (area) and NWIS site info for the CAMELS-531 benchmark basins with USGS region code 01, 02 or 03 (eastern time zone). Geometry and site metadata only; no flow, no forcing."""
import json, os, sys, time, urllib.request, shapely.geometry as sg, shapely.ops as so, pyproj
from concurrent.futures import ThreadPoolExecutor
os.chdir(os.path.dirname(os.path.abspath(__file__)))
ids = [s for s in open('basin_list_531.txt').read().split() if s[:2] in ('01', '02', '03')]
os.makedirs('basins', exist_ok=True)
def get(u, tries=4):
    for k in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'hydro-research-client'}), timeout=90).read()
        except Exception as e: err = e; time.sleep(2 + 3 * k)
    raise err
T = pyproj.Transformer.from_crs(4326, 5070, always_xy=True).transform
def one(s):
    f = f'basins/{s}.geojson'
    try:
        if not os.path.exists(f): open(f, 'wb').write(get(f'https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-{s}/basin'))
        g = sg.shape(json.load(open(f))['features'][0]['geometry']); return s, so.transform(T, g).area / 1e6, None
    except Exception as e: return s, None, repr(e)[:80]
with ThreadPoolExecutor(4) as ex: res = list(ex.map(one, ids))
site = get('https://nwis.waterservices.usgs.gov/nwis/site/?format=rdb&sites=' + ','.join(ids)).decode().splitlines()
rows = [l.split('\t') for l in site if l.startswith('USGS')]
info = {r[1]: dict(name=r[2], lat=float(r[4]), lon=float(r[5])) for r in rows}
out = [dict(id=s, area_km2=a, err=e, **info.get(s, {})) for s, a, e in res]
json.dump(out, open('candidates.json', 'w'), indent=1)
print(len(ids), 'candidates;', sum(o['area_km2'] is not None for o in out), 'with basin;', 'errors', [o['id'] for o in out if o['err']][:10])
