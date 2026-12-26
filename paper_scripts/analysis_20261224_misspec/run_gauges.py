"""G-A1 / G-A1b: two unseen gauges (ny = USGS 01435000 Neversink NY, nc = USGS 02111500 Reddies River NC). usage: run_gauges.py count | run WORKERS
Jobs per gauge: folds 2016-2018 x seeds 42-46 x {lstm, ffn} x {control lambda=0 at calibrated params; P1 (frozen lambda) at ET x0.5, x1, x2}.
Calibrated parameters come from the frozen C++ physical calibration per fold (fit through Y-1). Fits use years <= fold-1, scores the fold year only; nothing after 2018."""
import os, sys, json, time, hashlib
from concurrent.futures import ProcessPoolExecutor
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
sys.path.insert(0, HERE); sys.path.insert(0, UP)
import run_misspec as R1
FROZEN = R1.FROZEN; SEEDS = FROZEN['seeds']; LAM = {'lstm': 1.0, 'ffn': 10.0}
G = {'ny': dict(csv=f'{HERE}/newgauges/daily_01435000.csv'), 'nc': dict(csv=f'{HERE}/newgauges/daily_02111500.csv')}
FOLDS = [2016, 2017, 2018]; OUT = f'{HERE}/runs_gauges'
def par(g, fo): return f'{HERE}/calib/{g}_{fo}/baseline_params.txt'
def jobtable():
    L = []
    for g in G:
        for fo in FOLDS:
            for s in SEEDS:
                for arch in ('lstm', 'ffn'):
                    L.append((g, arch, 'none', 0.0, fo, s, 'cal'))
                    for t in ('m0.5', 'cal', 'm2'): L.append((g, arch, 'P1', LAM[arch], fo, s, t))
    L.sort(key=lambda a: (a[1] != 'lstm', a[0])); return L
def fname(a): return f'{OUT}/{a[0]}_{a[1]}_{a[2]}_{a[6]}_{a[3]:g}_{a[4]}_{a[5]}.json'
def job(a):
    g, arch, var, lam, fold, seed, tag = a; f = fname(a)
    if os.path.exists(f): return f
    import train_misspec as T, wb
    R1.point_at(T, G[g]['csv']); p = R1.perturb(wb.load_params(par(g, fold)), tag)
    t0 = time.time()
    try: r = T.train_one(arch, var, lam, fold, seed, cfg_et=FROZEN['p1_et_mode'], params=p)
    except Exception as ex:
        open(f + '.FAILED', 'w').write(repr(ex)); return f + '.FAILED'
    r['job'] = list(a); r['params'] = p; r['seconds'] = time.time() - t0; r['scores'] = T.scores(r['obs'], r['pred'])
    json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f); return f
if __name__ == '__main__':
    R1.frozen_ok(); L = jobtable()
    if sys.argv[1] == 'count': print(len(L), 'jobs'); sys.exit()
    os.makedirs(OUT, exist_ok=True); print(len(L), 'jobs', flush=True)
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for k, f in enumerate(ex.map(job, L)):
            if k % 10 == 0: print(k, os.path.basename(f), time.strftime('%H:%M:%S'), flush=True)
    print('DONE gauges')
