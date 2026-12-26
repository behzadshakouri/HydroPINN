"""Fetch public geographic data for the four-catchment map (approved by Behzad 2026-12-25 'About the maps, ok do it'): USGS 3DEP elevation (ImageServer), NLDI upstream flowlines and gauge point,
NLCD 2021 land cover (MRLC WCS). Geographic data only: no flow, no rainfall, no dates. Output: mapdata/<key>_dem.tif, _flow.geojson, _gauge.geojson, _nlcd.tif; mapdata/SOURCES.json."""
import json, os, urllib.parse, urllib.request, numpy as np, geopandas as gpd
from pyproj import Transformer
OUT = 'mapdata'; ROOT = '/home/arash/Dropbox/HydroPINN paper'
BASIN = {'md': f'{ROOT}/data/mrms_preissue_rate_development_20261123_screened/provenance/basin.geojson', 'lr': '/mnt/3rd900/Projects/HERON/contrast/data/basin_11481200.geojson',
         'ny': f'{ROOT}/analysis_20261224_misspec/newgauges/basin_01435000.geojson', 'nc': f'{ROOT}/analysis_20261224_misspec/newgauges/basin_02111500.geojson'}
SITE = {'md': '01650800', 'lr': '11481200', 'ny': '01435000', 'nc': '02111500'}
def get(url, dest=None, tries=5):
    import time
    if dest and os.path.exists(dest) and os.path.getsize(dest) > 200: return open(dest, 'rb').read()
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'hydro-map-script'})
            with urllib.request.urlopen(req, timeout=120) as r: data = r.read()
            if dest: open(dest, 'wb').write(data)
            return data
        except Exception as e:
            print('retry', i, str(e)[:60], url[:70]); time.sleep(5 * (i + 1))
    raise RuntimeError('failed ' + url)
src = {}
for k, p in BASIN.items():
    b = gpd.read_file(p).to_crs(4326); x0, y0, x1, y1 = b.total_bounds; mx, my = 0.08 * (x1 - x0), 0.08 * (y1 - y0); bb = (x0 - mx, y0 - my, x1 + mx, y1 + my)
    latm = (y0 + y1) / 2; wkm = (bb[2] - bb[0]) * 111.32 * np.cos(np.radians(latm)); hkm = (bb[3] - bb[1]) * 110.57; px = int(min(1400, max(300, wkm * 1000 / 15))); py = int(px * hkm / wkm)
    q = dict(bbox=','.join('%.6f' % v for v in bb), bboxSR=4326, imageSR=4326, size=f'{px},{py}', format='tiff', pixelType='F32', interpolation='RSP_BilinearInterpolation', f='image')
    u = 'https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage?' + urllib.parse.urlencode(q); get(u, f'{OUT}/{k}_dem.tif'); src[f'{k}_dem'] = u
    for nm, path in (('flow', f'navigation/UT/flowlines?distance=300'), ('gauge', '')):
        u = f'https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-{SITE[k]}' + ('/' + path if path else ''); get(u, f'{OUT}/{k}_{nm}.geojson'); src[f'{k}_{nm}'] = u
    import rasterio
    with rasterio.open(f'{OUT}/{k}_dem.tif') as _r: bb = (_r.bounds.left, _r.bounds.bottom, _r.bounds.right, _r.bounds.top)  # land cover must cover the DEM grid actually returned
    bb = (bb[0] - 0.003, bb[1] - 0.003, bb[2] + 0.003, bb[3] + 0.003)
    tr = Transformer.from_crs(4326, 5070, always_xy=True); X0, Y0 = tr.transform(bb[0], bb[1]); X1, Y1 = tr.transform(bb[2], bb[3])
    xs = [tr.transform(x, y) for x in (bb[0], bb[2]) for y in (bb[1], bb[3])]; X0, X1 = min(a for a, _ in xs), max(a for a, _ in xs); Y0, Y1 = min(b_ for _, b_ in xs), max(b_ for _, b_ in xs)
    u = 'https://www.mrlc.gov/geoserver/mrlc_download/wcs?' + urllib.parse.urlencode([('service', 'WCS'), ('version', '2.0.1'), ('request', 'GetCoverage'), ('coverageId', 'mrlc_download__NLCD_2021_Land_Cover_L48'), ('subset', f'X({X0:.0f},{X1:.0f})'), ('subset', f'Y({Y0:.0f},{Y1:.0f})'), ('format', 'image/geotiff')])
    get(u, f'{OUT}/{k}_nlcd.tif'); src[f'{k}_nlcd'] = u; print(k, 'done', px, py)
json.dump(src, open(f'{OUT}/SOURCES.json', 'w'), indent=1)
