"""Amendment B-A1: 30-basin test of the capacity-to-demand index. usage: run_camels.py count | run WORKERS. Basins = camels531/selected_partial.json (a prefix of the pre-specified order, fixed by select_basins.py).
LSTM only, folds 2016-2018, seeds 42-44, trainer train_misspec2. Per basin and fold: lambda=0 control at the calibrated model; P1 (weight 1) at ET x0.5, x1, x2; P1 with the capacity-aware rule on the x0.5 case.
Job order: primary conditions of every basin first, capacity-aware cells last. Resumable; failures write .FAILED. Nothing from 2019 on."""
import os, sys, json, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
sys.path.insert(0, HERE); sys.path.insert(0, UP)
import run_misspec as R1
FROZEN = R1.FROZEN; SEEDS = [42, 43, 44]; OUT = f'{HERE}/runs_camels'; FOLDS = [2016, 2017, 2018]
W = f'{HERE}/camels531'
def csvp(b): return f'{W}/work/daily_{b}.csv'
def parp(b, fo): return f'{W}/calib/{b}_{fo}/baseline_params.txt'
def jobtable():
    basins = json.load(open(f'{W}/selected_partial.json')); L = []
    for tags in ((('none', 0.0, 'cal'), ('P1', 1.0, 'm0.5'), ('P1', 1.0, 'cal'), ('P1', 1.0, 'm2')), (('P1', 1.0, 'ca_m0.5'),)):
        for b in basins:
            for fo in FOLDS:
                for s in SEEDS:
                    for var, lam, tag in tags: L.append((b, 'lstm', var, lam, fo, s, tag))
    return L
def fname(a): return f'{OUT}/{a[0]}_{a[1]}_{a[2]}_{a[6]}_{a[3]:g}_{a[4]}_{a[5]}.json'
def job(a):
    b, arch, var, lam, fold, seed, tag = a; f = fname(a)
    if os.path.exists(f) or os.path.exists(f + '.FAILED'): return f
    try:
        import train_misspec2 as T, wb, capaware
        R1.point_at(T, csvp(b)); p = wb.load_params(parp(b, fold)); info = {}
        if tag.startswith('ca_'): p = R1.perturb(p, tag[3:]); p, info = capaware.adjust(p, T.load(), fold)
        elif tag != 'cal': p = R1.perturb(p, tag)
        t0 = time.time(); r = T.train_one(arch, var, lam, fold, seed, cfg_et=FROZEN['p1_et_mode'], params=p)
        r['job'] = list(a); r['params'] = p; r['capaware'] = info; r['seconds'] = time.time() - t0; r['scores'] = T.scores(r['obs'], r['pred'])
        json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
    except Exception: open(f + '.FAILED', 'w').write(traceback.format_exc())
    return f
if __name__ == '__main__':
    R1.frozen_ok(); L = jobtable()
    if sys.argv[1] == 'count': print(len(L), 'jobs for', len(json.load(open(f'{W}/selected_partial.json'))), 'basins'); sys.exit()
    os.makedirs(OUT, exist_ok=True); print(len(L), 'jobs', flush=True)
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for k, fu in enumerate(as_completed([ex.submit(job, a) for a in L])):
            if k % 10 == 0: print(k, os.path.basename(fu.result()), time.strftime('%H:%M:%S'), flush=True)
    print('DONE camels')
