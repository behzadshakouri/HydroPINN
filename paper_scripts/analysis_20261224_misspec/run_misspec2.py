"""MISSPEC add-on stage (MISSPEC_PLAN_AMENDMENTS.md amendment A4: fresh-seed m=1 replicate, A5: head-scale-fixed arm and kf negative control, A6: Q-coupled placebo).
usage: run_misspec2.py check | count | run WORKERS.   Sligo development folds only. Resumable; one json per job; a failing job writes .FAILED and the pool continues (A10)."""
import os, sys, json, time, hashlib, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
sys.path.insert(0, HERE); sys.path.insert(0, UP)
import run_misspec as R1
FROZEN = R1.FROZEN; LAM = R1.LAM; FOLDS = [2015, 2016, 2017, 2018]; OUT = f'{HERE}/runs_addon'
FRESH = [47, 48, 49, 50, 51]; SHIFT = 173
def tags(tag):                       # tag -> (parameter tag for the penalty, whether head scales use the CALIBRATED parameters)
    if tag.endswith('fs'): return tag[:-2], True
    return tag, False
def perturb(p, tag):
    p = list(p)
    if tag == 'kf0.5': p[6] *= 0.5; return p   # kf x 2 would exceed 1; kf is not used by P1 (negative control)
    return R1.perturb(p, tag)
def jobtable():
    L = []
    for fo in FOLDS:
        for arch in ('lstm', 'ffn'):
            for s in FRESH:                                     # A4 fresh seeds: control and P1 at calibrated physics
                L.append((arch, 'none', 0.0, fo, s, 'cal')); L.append((arch, 'P1', LAM[(arch, 'P1')], fo, s, 'cal'))
            for s in R1.SEEDS:
                L.append((arch, 'PS', LAM[(arch, 'P1')], fo, s, 'cal'))                    # A6 Q-coupled placebo
                if arch == 'ffn':
                    for t in ('m0.5fs', 'm2fs', 'kf0.5'): L.append((arch, 'P1', LAM[(arch, 'P1')], fo, s, t))   # A5
    L.sort(key=lambda a: (a[0] != 'lstm', a[1]))
    return L
def fname(a): return f'{OUT}/{a[0]}_{a[1]}_{a[5]}_{a[2]:g}_{a[3]}_{a[4]}.json'
def job(a):
    arch, var, lam, fold, seed, tag = a; f = fname(a)
    if os.path.exists(f) or os.path.exists(f + '.FAILED'): return f
    try:
        import train_misspec2 as T, wb
        R1.point_at(T, R1.SLIGO_CSV)
        base = wb.load_params(R1.cfg('sligo')['par'](fold)); ptag, fixed = tags(tag)
        p = perturb(base, ptag); t0 = time.time()
        r = T.train_one(arch, var, lam, fold, seed, cfg_et=FROZEN['p1_et_mode'], params=p, scale_params=(base if fixed else None), placebo_shift=SHIFT)
        r['job'] = list(a); r['params'] = p; r['seconds'] = time.time() - t0; r['scores'] = T.scores(r['obs'], r['pred'])
        json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
    except Exception:
        open(f + '.FAILED', 'w').write(traceback.format_exc())
    return f
if __name__ == '__main__':
    R1.frozen_ok(); cmd = sys.argv[1]
    if cmd == 'count':
        import collections; L = jobtable(); print(len(L), 'jobs', dict(collections.Counter((a[0], a[1], a[5]) for a in L)))
    elif cmd == 'check':
        import train_misspec2 as T, wb
        R1.point_at(T, R1.SLIGO_CSV)
        r = T.train_one('ffn', 'P1', 10.0, 2018, 42, cfg_et=FROZEN['p1_et_mode'], params=wb.load_params(R1.cfg('sligo')['par'](2018)))
        st = json.load(open(f'{UP}/dev_runs/ffn_P1_10_2018_42.json')); d = float(np.max(np.abs(np.array(r['pred']) - np.array(st['pred']))))
        print('train_misspec2 regression (P1, defaults) max|diff| mm/h =', d); assert d < 1e-6; print('REGRESSION OK')
    else:
        os.makedirs(OUT, exist_ok=True); L = jobtable(); print(len(L), 'jobs', flush=True)
        with ProcessPoolExecutor(int(sys.argv[2])) as ex:
            futs = [ex.submit(job, a) for a in L]
            for k, fu in enumerate(as_completed(futs)):
                if k % 10 == 0: print(k, os.path.basename(fu.result()), time.strftime('%H:%M:%S'), flush=True)
        print('DONE addon')
