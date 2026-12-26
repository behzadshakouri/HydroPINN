"""B-A1: acquire one basin (flow, AORC rain, daily file, per-fold calibration). usage: acquire.py ID. Runs inside camels531/work. Nothing after 2018-12-31."""
import sys, os, re, json, shutil, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); W = f'{HERE}/work'; os.chdir(W)
ID = sys.argv[1]
GV = '/mnt/3rd900/Projects/GIStoOHQ/.venv/bin/python'; CLI = '/home/arash/Dropbox/HydroPINN paper/results/hydropinn_daily_five_methods_20261208/daily_methods_cli'
c = {o['id']: o for o in json.load(open(f'{HERE}/candidates.json'))}[ID]
def run(cmd, log):
    with open(log, 'a') as f: r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode
if not os.path.exists(f'daily_{ID}.csv'):
    shutil.copy(f'{HERE}/basins/{ID}.geojson', f'basin_{ID}.geojson')
    import shapely.geometry as sg, shapely.ops as so, pyproj
    g = sg.shape(json.load(open(f'basin_{ID}.geojson'))['features'][0]['geometry'])
    area = so.transform(pyproj.Transformer.from_crs(4326, 5070, always_xy=True).transform, g).area
    spec = open('site_01435000.yaml').read().replace('usgs01435000', f'usgs{ID}').replace('Neversink River near Claryville NY', c['name'].title().replace(':', ' '))
    spec = spec.replace('-74.5898056', str(c['lon'])).replace('41.88994444', str(c['lat'])); spec = re.sub(r'area_m2: [0-9.]+', 'area_m2: %.1f' % area, spec)
    open(f'site_{ID}.yaml', 'w').write(spec)
    if not os.path.exists(f'flow_hourly_{ID}.csv'): run([sys.executable, 'fetch_flow.py', ID], f'flow_{ID}.log')
    if not os.path.exists(f'flow_hourly_{ID}.csv'): print(ID, 'FLOW FAILED'); sys.exit(1)
    if not os.path.exists(f'rain_{ID}/manifest.json'):
        code = "import sys; sys.argv=['ohqbuild','data','basin-forcing','--site-spec','site_%s.yaml','--basin','basin_%s.geojson','--station-id','%s','--output','rain_%s','--max-download-mb','1500'%s]\nfrom ohqbuilder.cli import main\nsys.exit(main())" % (ID, ID, ID, ID, ",'--resume'" if os.path.isdir(f'rain_{ID}') else '')
        run([GV, '-c', code], f'rain_{ID}.log')
    if not os.path.exists(f'rain_{ID}/manifest.json'): print(ID, 'RAIN FAILED'); sys.exit(1)
    rc = run([sys.executable, 'make_daily_gauges.py', ID], f'daily_{ID}.log')
    if rc or not os.path.exists(f'daily_{ID}.csv'): print(ID, 'DAILY FAILED'); sys.exit(1)
for fo in (2016, 2017, 2018):
    d = f'{HERE}/calib/{ID}_{fo}'
    if not os.path.exists(f'{d}/baseline_params.txt'):
        os.makedirs(os.path.dirname(d), exist_ok=True)
        if os.path.isdir(d) and not os.listdir(d): os.rmdir(d)
        run([CLI, 'physical', f'{W}/daily_{ID}.csv', str(fo - 1), str(fo), str(fo), d], f'calib_{ID}.log')
shutil.rmtree(f'rain_{ID}/raw', ignore_errors=True)
print(ID, 'OK')
