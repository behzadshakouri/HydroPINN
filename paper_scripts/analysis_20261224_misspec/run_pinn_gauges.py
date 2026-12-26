"""Amendment N-A5 (T18b, approved by Behzad 2026-12-25 'Go with your recom'): FFN with the P1 loss at physics-dominated weights 100 and 1000, calibrated physics (m=1),
at the two further gauges (ny = Neversink, nc = Reddies), folds 2016-2018, seeds 42-46 => 60 jobs. usage: run_pinn_gauges.py count | run WORKERS
Resumable, one json per job, failures write .FAILED. Fits use years <= fold-1 and score the fold year; nothing from 2019 on."""
import os, sys, json, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
sys.path.insert(0, HERE); sys.path.insert(0, UP)
import run_misspec as R1, run_gauges as RG
OUT = f'{HERE}/runs_pinn_gauges'; LAMS = [100.0, 1000.0]; FOLDS = [2016, 2017, 2018]
def jobtable(): return [(st, 'ffn', 'P1', lam, fo, s, 'cal') for st in ('ny', 'nc') for fo in FOLDS for s in R1.SEEDS for lam in LAMS]
def fname(a): return f'{OUT}/{a[0]}_{a[1]}_{a[2]}_{a[3]:g}_{a[4]}_{a[5]}.json'
def job(a):
    stage, arch, var, lam, fold, seed, tag = a; f = fname(a)
    if os.path.exists(f) or os.path.exists(f + '.FAILED'): return f
    try:
        import train_misspec2 as T, wb
        R1.point_at(T, RG.G[stage]['csv']); p = wb.load_params(RG.par(stage, fold)); t0 = time.time()
        r = T.train_one(arch, var, lam, fold, seed, cfg_et=R1.FROZEN['p1_et_mode'], params=p)
        r['job'] = list(a); r['params'] = p; r['seconds'] = time.time() - t0; r['scores'] = T.scores(r['obs'], r['pred'])
        json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
    except Exception: open(f + '.FAILED', 'w').write(traceback.format_exc())
    return f
if __name__ == '__main__':
    R1.frozen_ok(); L = jobtable()
    if sys.argv[1] == 'count': print(len(L), 'jobs')
    else:
        os.makedirs(OUT, exist_ok=True); print(len(L), 'jobs', flush=True)
        with ProcessPoolExecutor(int(sys.argv[2])) as ex:
            for k, fu in enumerate(as_completed([ex.submit(job, a) for a in L])):
                if k % 10 == 0: print(k, os.path.basename(fu.result()), time.strftime('%H:%M:%S'), flush=True)
        print('DONE pinn_gauges')
