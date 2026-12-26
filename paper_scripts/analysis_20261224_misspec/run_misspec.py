"""MISSPEC study (MISSPEC_PLAN_20261224.md). usage: run_misspec.py check | count STAGE | run STAGE WORKERS ; STAGE in {sligo, lr}
Resumable: one json per job. Fits use only years <= fold-1; scores fold year only. Nothing from 2019 onward, reserved period untouched."""
import os, sys, json, time, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
sys.path.insert(0, HERE); sys.path.insert(0, UP)
FROZEN = json.load(open(f'{UP}/FROZEN_CONFIG.json')); SEEDS = FROZEN['seeds']
LAM = {('lstm', 'P1'): 1.0, ('lstm', 'P2'): 0.01, ('ffn', 'P1'): 10.0, ('ffn', 'P2'): 1.0}
PL_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
ET_LEVELS = [0.25, 0.5, 2.0, 4.0]           # multiplier on e0 and e1; 1.0 (calibrated) is reused from earlier runs
SLIGO_CSV = '/home/arash/Dropbox/HydroPINN paper/data/hydropinn_daily_simulation_20261203/daily.csv'

def frozen_ok():
    assert hashlib.sha256(open(f'{UP}/FROZEN_CONFIG.json', 'rb').read()).hexdigest() == open(f'{UP}/FROZEN_CONFIG.sha256').read().split()[0]
    for k, v in FROZEN['code_sha256'].items(): assert hashlib.sha256(open(f'{UP}/{k}', 'rb').read()).hexdigest() == v, k

def perturb(p, tag):
    p = list(p)
    if tag.startswith('m'):                       # ET multiplier
        m = float(tag[1:]); p[3] *= m; p[4] *= m
    elif tag == 'ph':                             # seasonal ET phase shifted by half a year
        p[5] = (p[5] + 182) % 365
    elif tag != 'cal': raise ValueError(tag)
    return p

def cfg(stage):
    if stage == 'sligo': return dict(csv=SLIGO_CSV, folds=[2015, 2016, 2017, 2018], out=f'{HERE}/runs_sligo', cat='sligo',
                                     par=lambda fo: f'{UP}/cpp_folds/physical_{fo}/baseline_params.txt')
    return dict(csv=f'{UP}/transfer/littleriver_daily.csv', folds=[2016, 2017, 2018], out=f'{HERE}/runs_lr', cat='littleriver',
                par=lambda fo: f'{UP}/transfer/cpp/physical_littleriver_{fo}/baseline_params.txt')

def point_at(T, csv):
    T.DAILY = csv; T.DAILY_SHA = hashlib.sha256(open(csv, 'rb').read()).hexdigest(); return T

def jobtable(stage):
    c = cfg(stage); L = []
    for fo in c['folds']:
        for s in SEEDS:
            for arch in ('lstm', 'ffn'):
                for v in ('P1', 'P2'):
                    for m in ET_LEVELS: L.append((stage, arch, v, LAM[(arch, v)], fo, s, f'm{m:g}'))
                if stage == 'sligo':
                    L.append((stage, arch, 'P1', LAM[(arch, 'P1')], fo, s, 'ph'))
                    for lam in PL_GRID: L.append((stage, arch, 'PL', lam, fo, s, 'cal'))
    L.sort(key=lambda a: (a[1] != 'lstm', a[0]))
    return L

def fname(a): return f'{cfg(a[0])["out"]}/{a[1]}_{a[2]}_{a[6]}_{a[3]:g}_{a[4]}_{a[5]}.json'

def job(a):
    stage, arch, var, lam, fold, seed, tag = a; c = cfg(stage); f = fname(a)
    if os.path.exists(f): return f
    import train_misspec as T, wb
    point_at(T, c['csv'])
    p = perturb(wb.load_params(c['par'](fold)), tag)
    t0 = time.time(); r = T.train_one(arch, var, lam, fold, seed, cfg_et=FROZEN['p1_et_mode'], params=p)
    r['job'] = list(a); r['params'] = p; r['seconds'] = time.time() - t0; r['scores'] = T.scores(r['obs'], r['pred'])
    json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f); return f

if __name__ == '__main__':
    frozen_ok(); cmd = sys.argv[1]
    if cmd == 'check':
        import train_misspec as T, wb
        point_at(T, SLIGO_CSV)
        for arch, var, lam, ref in (('ffn', 'P1', 10.0, 'ffn_P1_10_2018_42'), ('ffn', 'none', 0.0, 'ffn_none_0_2018_42')):
            r = T.train_one(arch, var, lam, 2018, 42, cfg_et=FROZEN['p1_et_mode'], params=perturb(wb.load_params(cfg('sligo')['par'](2018)), 'cal'))
            st = json.load(open(f'{UP}/dev_runs/{ref}.json'))
            d = float(np.max(np.abs(np.array(r['pred']) - np.array(st['pred'])))); print(ref, 'regression max|diff| mm/h =', d); assert d < 1e-6
        p0 = wb.load_params(cfg('sligo')['par'](2018)); p1 = perturb(p0, 'm2'); assert abs(p1[3] - 2 * p0[3]) < 1e-12 and p1[1] == p0[1]
        print('perturbation code OK; REGRESSION OK')
    elif cmd == 'count':
        L = jobtable(sys.argv[2]); import collections
        print(len(L), 'jobs', dict(collections.Counter((a[1], a[2], a[6] if a[2] != 'PL' else 'cal') for a in L)))
    else:
        stage = sys.argv[2]; os.makedirs(cfg(stage)['out'], exist_ok=True); L = jobtable(stage)
        print(len(L), 'jobs', flush=True); done = 0
        with ProcessPoolExecutor(int(sys.argv[3])) as ex:
            for k, f in enumerate(ex.map(job, L)):
                if k % 10 == 0: print(k, os.path.basename(f), time.strftime('%H:%M:%S'), flush=True)
        print('DONE', stage)
