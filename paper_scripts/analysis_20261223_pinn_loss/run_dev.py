"""Development-fold driver (folds 2015-2018; fit through Y-1, score year Y). Resumable: one npz per job.
usage: run_dev.py JOBSET WORKERS    JOBSET in {repro, screen}"""
import os, sys, json, itertools, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = f'{HERE}/dev_runs'; os.makedirs(OUT, exist_ok=True)
FROZEN = json.load(open(f'{HERE}/FROZEN_CONFIG.json'))
FOLDS = FROZEN['dev_folds']; SEEDS = FROZEN['seeds']; LAMS = FROZEN['lambda_grid']

def name(arch, var, lam, fold, seed): return f'{arch}_{var}_{lam:g}_{fold}_{seed}'

def job(a):
    arch, var, lam, fold, seed = a
    f = f'{OUT}/{name(*a)}.json'
    if os.path.exists(f): return f
    import train_arm as T
    t0 = time.time()
    r = T.train_one(arch, var, lam, fold, seed, cfg_et=FROZEN['p1_et_mode'])
    r['job'] = a; r['seconds'] = time.time() - t0; r['scores'] = T.scores(r['obs'], r['pred'])
    json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
    return f

def jobs(kind):
    if kind == 'repro':   # arm A2 (lambda=0) LSTM, all folds, all seeds: reproduction check against the C++ plain LSTM
        return [('lstm', 'none', 0.0, fo, s) for fo in FOLDS for s in SEEDS]
    L = []
    for fo in FOLDS:
        for s in SEEDS:
            for arch in FROZEN['archs']:
                L.append((arch, 'none', 0.0, fo, s))
                for var in ('P1', 'P2'):
                    for lam in LAMS:
                        if lam > 0: L.append((arch, var, lam, fo, s))
    return L

if __name__ == '__main__':
    kind, w = sys.argv[1], int(sys.argv[2])
    L = jobs(kind)
    # longest jobs first
    L.sort(key=lambda a: (a[0] != 'lstm', a[1] == 'none'))
    print(len(L), 'jobs', flush=True)
    with ProcessPoolExecutor(w) as ex:
        for k, f in enumerate(ex.map(job, L)):
            if k % 10 == 0: print(k, os.path.basename(f), flush=True)
    print('DONE', kind)
