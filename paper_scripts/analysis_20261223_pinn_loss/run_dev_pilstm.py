"""A4 development screen (PILSTM_ARM_PLAN_20261223.md): folds 2015-2018, seeds 42-46, lambda grid below. Resumable, one json per job.
usage: run_dev_pilstm.py check | run WORKERS"""
import os, sys, json, time, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = f'{HERE}/dev_runs_pilstm'
FROZEN = json.load(open(f'{HERE}/FROZEN_CONFIG.json'))
FOLDS, SEEDS = FROZEN['dev_folds'], FROZEN['seeds']
LAMS = [0.1, 0.25, 0.5, 0.75, 0.9]

def frozen_ok():
    assert hashlib.sha256(open(f'{HERE}/FROZEN_CONFIG.json', 'rb').read()).hexdigest() == open(f'{HERE}/FROZEN_CONFIG.sha256').read().split()[0]
    for k, v in FROZEN['code_sha256'].items():
        assert hashlib.sha256(open(f'{HERE}/{k}', 'rb').read()).hexdigest() == v, k
    print('frozen config and code hashes verified', flush=True)

def job(a):
    lam, fold, seed = a
    f = f'{OUT}/lstm_pilstm_{lam:g}_{fold}_{seed}.json'
    if os.path.exists(f): return f
    import train_pilstm as P, train_arm as T
    t0 = time.time(); r = P.train_one(lam, fold, seed)
    r['job'] = a; r['seconds'] = time.time() - t0; r['scores'] = T.scores(r['obs'], r['pred'])
    json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f); return f

if __name__ == '__main__':
    frozen_ok()
    if sys.argv[1] == 'check':
        import train_pilstm as P
        ref = json.load(open(f'{HERE}/dev_runs/lstm_none_0_2018_42.json'))
        r = P.train_one(0.0, 2018, 42)
        d = np.max(np.abs(np.array(r['pred']) - np.array(ref['pred']))); print('lambda=0 vs stored A2 (fold 2018, seed 42) max |diff| mm/h:', d)
        assert d < 1e-6; print('REGRESSION OK')
    else:
        os.makedirs(OUT, exist_ok=True); assert not os.listdir(OUT), 'dev_runs_pilstm/ not empty'
        L = [(lam, fo, s) for fo in FOLDS for s in SEEDS for lam in LAMS]
        print(len(L), 'jobs', flush=True)
        with ProcessPoolExecutor(int(sys.argv[2])) as ex:
            for k, f in enumerate(ex.map(job, L)):
                if k % 10 == 0: print(k, os.path.basename(f), flush=True)
        print('DONE')
