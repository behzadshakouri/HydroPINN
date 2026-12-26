"""Amendment N-A1 (A: capacity-aware penalty) and N-A2 (D1 Neversink placebo test, D2 physics-dominated LSTM). usage: run_next.py count | run WORKERS
Resumable; one json per job; failures write .FAILED. Fits use years <= fold-1, score the fold year only; nothing from 2019 on. Uses train_misspec2 (regression-checked against train_misspec by run_misspec2.py check)."""
import os, sys, json, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
sys.path.insert(0, HERE); sys.path.insert(0, UP)
import run_misspec as R1, run_gauges as RG
FROZEN = R1.FROZEN; SEEDS = FROZEN['seeds']; OUT = f'{HERE}/runs_next'; SHIFT = 173
CSV = {'sligo': R1.SLIGO_CSV, 'lr': R1.cfg('lr')['csv'], 'ny': RG.G['ny']['csv'], 'nc': RG.G['nc']['csv']}
FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018], 'ny': [2016, 2017, 2018], 'nc': [2016, 2017, 2018]}
def par(stage, fo): return RG.par(stage, fo) if stage in ('ny', 'nc') else R1.cfg(stage)['par'](fo)
def jobtable():
    L = []                                                   # (stage, arch, var, lam, fold, seed, tag)
    for stage, tags in (('sligo', ('ca_m0.25', 'ca_m0.5', 'ca_cal')), ('lr', ('ca_m0.25', 'ca_m0.5')), ('ny', ('ca_m0.5',)), ('nc', ('ca_m0.5',))):      # A
        for fo in FOLDS[stage]:
            for s in SEEDS:
                for t in tags: L.append((stage, 'lstm', 'P1', 1.0, fo, s, t))
    for fo in FOLDS['ny']:                                    # D1
        for s in SEEDS: L.append(('ny', 'lstm', 'PS', 1.0, fo, s, 'cal')); L.append(('ny', 'lstm', 'PL', 1.0, fo, s, 'cal'))
    for stage in ('sligo', 'lr'):                             # D2
        for fo in FOLDS[stage]:
            for s in SEEDS:
                for lam in (10.0, 100.0): L.append((stage, 'lstm', 'P1', lam, fo, s, 'cal'))
    return L
def fname(a): return f'{OUT}/{a[0]}_{a[1]}_{a[2]}_{a[6]}_{a[3]:g}_{a[4]}_{a[5]}.json'
def job(a):
    stage, arch, var, lam, fold, seed, tag = a; f = fname(a)
    if os.path.exists(f) or os.path.exists(f + '.FAILED'): return f
    try:
        import train_misspec2 as T, wb, capaware
        R1.point_at(T, CSV[stage]); p = wb.load_params(par(stage, fold)); info = {}
        if tag.startswith('ca_'):
            p = R1.perturb(p, tag[3:]); p, info = capaware.adjust(p, T.load(), fold)
        t0 = time.time()
        r = T.train_one(arch, var, lam, fold, seed, cfg_et=FROZEN['p1_et_mode'], params=p, placebo_shift=SHIFT)
        r['job'] = list(a); r['params'] = p; r['capaware'] = info; r['seconds'] = time.time() - t0; r['scores'] = T.scores(r['obs'], r['pred'])
        json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
    except Exception: open(f + '.FAILED', 'w').write(traceback.format_exc())
    return f
if __name__ == '__main__':
    R1.frozen_ok(); L = jobtable()
    if sys.argv[1] == 'count':
        import collections; print(len(L), 'jobs', dict(collections.Counter((a[0], a[2], a[6], a[3]) for a in L)))
    else:
        os.makedirs(OUT, exist_ok=True); print(len(L), 'jobs', flush=True)
        with ProcessPoolExecutor(int(sys.argv[2])) as ex:
            for k, fu in enumerate(as_completed([ex.submit(job, a) for a in L])):
                if k % 10 == 0: print(k, os.path.basename(fu.result()), time.strftime('%H:%M:%S'), flush=True)
        print('DONE next')
