"""Amendment C-A1: second kind of wrong physics. The water-balance penalty (P1, LSTM, lambda=1) sees the rain multiplied by b (b in {0.5,1.5,2.0}); network inputs and the data loss are untouched.
Calibrated process-model parameters. Four catchments, same folds and seeds 42-46 as the ET study. usage: run_rain.py count | run WORKERS. Resumable; failures write .FAILED. Nothing from 2019 on."""
import os, sys, json, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
sys.path.insert(0, HERE); sys.path.insert(0, UP)
import run_misspec as R1, run_gauges as RG
FROZEN = R1.FROZEN; SEEDS = FROZEN['seeds']; OUT = f'{HERE}/runs_rain'; LEVELS = [0.5, 1.5, 2.0]
CSV = {'sligo': R1.SLIGO_CSV, 'lr': R1.cfg('lr')['csv'], 'ny': RG.G['ny']['csv'], 'nc': RG.G['nc']['csv']}
FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018], 'ny': [2016, 2017, 2018], 'nc': [2016, 2017, 2018]}
def par(stage, fo): return RG.par(stage, fo) if stage in ('ny', 'nc') else R1.cfg(stage)['par'](fo)
def jobtable():
    return [(st, 'lstm', 'P1', 1.0, fo, s, 'b%g' % b) for st in CSV for fo in FOLDS[st] for s in SEEDS for b in LEVELS]
def fname(a): return f'{OUT}/{a[0]}_{a[1]}_{a[2]}_{a[6]}_{a[3]:g}_{a[4]}_{a[5]}.json'
def job(a):
    stage, arch, var, lam, fold, seed, tag = a; f = fname(a)
    if os.path.exists(f) or os.path.exists(f + '.FAILED'): return f
    try:
        import train_misspec3 as T, wb
        R1.point_at(T, CSV[stage]); p = wb.load_params(par(stage, fold)); t0 = time.time()
        r = T.train_one(arch, var, lam, fold, seed, cfg_et=FROZEN['p1_et_mode'], params=p, p_scale=float(tag[1:]))
        r['job'] = list(a); r['params'] = p; r['seconds'] = time.time() - t0; r['scores'] = T.scores(r['obs'], r['pred'])
        json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
    except Exception: open(f + '.FAILED', 'w').write(traceback.format_exc())
    return f
if __name__ == '__main__':
    R1.frozen_ok(); L = jobtable()
    if sys.argv[1] == 'count': print(len(L), 'jobs'); sys.exit()
    os.makedirs(OUT, exist_ok=True); print(len(L), 'jobs', flush=True)
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for k, fu in enumerate(as_completed([ex.submit(job, a) for a in L])):
            if k % 10 == 0: print(k, os.path.basename(fu.result()), time.strftime('%H:%M:%S'), flush=True)
    print('DONE rain')
