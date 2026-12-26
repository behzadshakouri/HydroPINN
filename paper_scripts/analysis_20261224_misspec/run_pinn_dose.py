"""PINN dose-response add-on (MISSPEC_PLAN_AMENDMENTS.md amendment P-A1): FFN with the P1 water-balance loss at physics-dominated weights lambda in {100, 1000}, calibrated physics (m=1), development folds only.
usage: run_pinn_dose.py count | run WORKERS. Resumable, one json per job, failures write .FAILED. Fits use years <= fold-1, scores the fold year; nothing from 2019 on."""
import os, sys, json, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_misspec as R1
OUT = f'{HERE}/runs_pinn'; LAMS = [100.0, 1000.0]
def jobtable():
    L = []
    for stage in ('sligo', 'lr'):
        for fo in R1.cfg(stage)['folds']:
            for s in R1.SEEDS:
                for lam in LAMS: L.append((stage, 'ffn', 'P1', lam, fo, s, 'cal'))
    return L
def fname(a): return f'{OUT}/{a[0]}_{a[1]}_{a[2]}_{a[3]:g}_{a[4]}_{a[5]}.json'
def job(a):
    stage, arch, var, lam, fold, seed, tag = a; f = fname(a)
    if os.path.exists(f) or os.path.exists(f + '.FAILED'): return f
    try:
        import train_misspec2 as T, wb
        c = R1.cfg(stage); R1.point_at(T, c['csv']); p = wb.load_params(c['par'](fold)); t0 = time.time()
        r = T.train_one(arch, var, lam, fold, seed, cfg_et=R1.FROZEN['p1_et_mode'], params=p)
        r['job'] = list(a); r['params'] = p; r['seconds'] = time.time() - t0; r['scores'] = T.scores(r['obs'], r['pred'])
        json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
    except Exception: open(f + '.FAILED', 'w').write(traceback.format_exc())
    return f
if __name__ == '__main__':
    R1.frozen_ok()
    if sys.argv[1] == 'count': L = jobtable(); print(len(L), 'jobs')
    else:
        os.makedirs(OUT, exist_ok=True); L = jobtable(); print(len(L), 'jobs', flush=True)
        with ProcessPoolExecutor(int(sys.argv[2])) as ex:
            for k, fu in enumerate(as_completed([ex.submit(job, a) for a in L])):
                if k % 10 == 0: print(k, os.path.basename(fu.result()), time.strftime('%H:%M:%S'), flush=True)
        print('DONE pinn')
