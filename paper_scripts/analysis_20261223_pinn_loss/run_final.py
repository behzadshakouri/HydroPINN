"""One-time 2019-2023 scoring of the frozen loss-based PINN arm (FINAL_SCORING_PROTOCOL_20261223.md).
usage: run_final.py check          regression of the driver path on a stored DEVELOPMENT job (no 2019+ scoring)
       run_final.py run WORKERS    the 30 jobs; refuses to start if final_runs/ is not empty
Fit: days <= 2018 (train_arm.train_one with fold=2019).  Score: 2019-2023.  Frozen lambdas, seeds 42-46."""
import os, sys, json, time, re, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
A = '/home/arash/Dropbox/HydroPINN paper'
OUT = f'{HERE}/final_runs'
PARAMS = f'{A}/results/hydropinn_daily_five_methods_20261208/physical/baseline_params.txt'
FROZEN = json.load(open(f'{HERE}/FROZEN_CONFIG.json'))
SEEDS = FROZEN['seeds']
YEARS = [2019, 2020, 2021, 2022, 2023]
LAM = {('lstm', 'P1'): 1.0, ('lstm', 'P2'): 0.01, ('ffn', 'P1'): 10.0, ('ffn', 'P2'): 1.0}


def check_frozen():
    assert hashlib.sha256(open(f'{HERE}/FROZEN_CONFIG.json', 'rb').read()).hexdigest() == open(f'{HERE}/FROZEN_CONFIG.sha256').read().split()[0]
    for k, v in FROZEN['code_sha256'].items():
        assert hashlib.sha256(open(f'{HERE}/{k}', 'rb').read()).hexdigest() == v, k
    # the lambdas above must be exactly the ones the development report chose
    rep = open(f'{HERE}/dev_screen_report.txt').read()
    arch = None
    for line in rep.splitlines():
        m = re.match(r'=== (\w+) ===', line)
        if m: arch = m.group(1).lower()
        m = re.match(r'-> (P\d) chosen lambda ([\d.eE+-]+)', line)
        if m: assert LAM[(arch, m.group(1))] == float(m.group(2)), (arch, m.groups())
    print('frozen config, code hashes and chosen lambdas verified', flush=True)


def jobs():
    L = []
    for arch in ('lstm', 'ffn'):
        for var, lam in (('none', 0.0), ('P1', LAM[(arch, 'P1')]), ('P2', LAM[(arch, 'P2')])):
            for s in SEEDS: L.append((arch, var, lam, s))
    return L


def job(a):
    arch, var, lam, seed = a
    f = f'{OUT}/{arch}_{var}_{lam:g}_{seed}.json'
    import train_arm as T, wb
    p = wb.load_params(PARAMS)
    t0 = time.time()
    r = T.train_one(arch, var, lam, 2019, seed, cfg_et=FROZEN['p1_et_mode'], params=p, score_years=YEARS)
    r['job'] = a; r['seconds'] = time.time() - t0; r['scores'] = T.scores(r['obs'], r['pred'])
    json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
    return f


if __name__ == '__main__':
    mode = sys.argv[1]
    check_frozen()
    if mode == 'check':
        import train_arm as T, wb
        ref = json.load(open(f'{HERE}/dev_runs/ffn_none_0_2018_42.json'))
        r = T.train_one('ffn', 'none', 0.0, 2018, 42, cfg_et=FROZEN['p1_et_mode'])      # development fold only (scores year 2018)
        d = np.max(np.abs(np.array(r['pred']) - np.array(ref['pred'])))
        print('max |pred - stored dev pred| (mm/h):', d, 'n', len(r['pred']))
        assert d < 1e-6, 'driver path does not reproduce stored development job'
        print('REGRESSION OK')
    else:
        w = int(sys.argv[2])
        os.makedirs(OUT, exist_ok=True)
        assert not os.listdir(OUT), 'final_runs/ is not empty: one launch only'
        L = jobs(); L.sort(key=lambda a: (a[0] != 'lstm', a[1] == 'none'))
        print(len(L), 'jobs', flush=True)
        with ProcessPoolExecutor(w) as ex:
            for k, f in enumerate(ex.map(job, L)): print(k, os.path.basename(f), flush=True)
        print('DONE')
