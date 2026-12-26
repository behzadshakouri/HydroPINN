"""POST-HOC, descriptive (T18a/b, 2026-12-25): pooled and per-fold NSE/PBIAS/KGE, near-zero share and seed range for the process model and the five methods at ALL FOUR catchments, calibrated evapotranspiration.
Stored runs only. Gauges: runs_gauges (FFN, LSTM, FFN-PINN weight 10, LSTM-PINN weight 1) + runs_pinn_gauges (PINN weights 100, 1000; amendment N-A5) + calib/*/predictions.csv (process model, C++ calibration).
Sligo / Little River: same sources as five_methods.py. No fits, nothing from 2019 on."""
import sys, json, csv, glob, os, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import analysis_addendum as AD
S = [42, 43, 44, 45, 46]; UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018], 'ny': [2016, 2017, 2018], 'nc': [2016, 2017, 2018]}
NAME = {'sligo': 'Sligo Creek', 'lr': 'Little River', 'ny': 'Neversink', 'nc': 'Reddies River'}
def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def pb(o, p): return 100 * (p - o).sum() / o.sum()
def kge(o, p): r = np.corrcoef(o, p)[0, 1]; return 1 - np.sqrt((r - 1) ** 2 + (p.std() / o.std() - 1) ** 2 + (p.mean() / o.mean() - 1) ** 2)
def runs(path_fn, folds):
    O, P, FO = [], [], []
    for f in folds:
        ps = []
        for s in S:
            d = json.load(open(path_fn(f, s))); ps.append(np.array(d['pred'])); obs = np.array(d['obs'])
        m = np.isfinite(obs); O.append(obs[m]); P.append(np.array(ps)[:, m]); FO.append(np.full(m.sum(), f))
    return np.concatenate(O), np.concatenate(P, axis=1), np.concatenate(FO)
def phys(st, folds):
    O, P, FO = [], [], []
    for f in folds:
        path = {'sligo': f'{UP}/cpp_folds/physical_{f}/predictions.csv', 'lr': f'{UP}/transfer/cpp/physical_littleriver_{f}/predictions.csv'}.get(st, f'calib/{st}_{f}/predictions.csv')
        r = list(csv.DictReader(open(path))); O += [float(x['observed_mm_h']) for x in r]; P += [float(x['predicted_mm_h']) for x in r]; FO += [f] * len(r)
    return np.array(O), np.array(P)[None], np.array(FO)
def sources(st):
    G = lambda arch, var, lam: (lambda f, s: f'runs_gauges/{st}_{arch}_{var}_cal_{lam}_{f}_{s}.json')
    if st in ('ny', 'nc'):
        src = {'FFN': G('ffn', 'none', 0), 'LSTM': G('lstm', 'none', 0), 'FFN-PINN': G('ffn', 'P1', 10), 'LSTM-PINN': G('lstm', 'P1', 1)}
        for lam in (100, 1000): src[f'PINN-{lam}'] = (lambda lam: lambda f, s: f'runs_pinn_gauges/{st}_ffn_P1_{lam}_{f}_{s}.json')(lam)
        return src
    src = {}
    for name, (arch, var, lam) in {'FFN': ('ffn', 'none', 0.0), 'LSTM': ('lstm', 'none', 0.0), 'FFN-PINN': ('ffn', 'P1', 10.0), 'LSTM-PINN': ('lstm', 'P1', 1.0)}.items():
        src[name] = (lambda a, v, l: lambda f, s: AD.seedfile('main', st, a, v, 'cal', l, f, s))(arch, var, lam)
    for lam in (100, 1000): src[f'PINN-{lam}'] = (lambda lam: lambda f, s: f'runs_pinn/{st}_ffn_P1_{lam}_{f}_{s}.json')(lam)
    return src
out = ['Four-catchment skill at calibrated evapotranspiration (five-seed ensemble mean; pooled over folds; NSE, PBIAS %, KGE; share of days below 0.01 mm/day; seed range = min-max of single-seed pooled NSE).']; R = {}
for st in ('sligo', 'lr', 'ny', 'nc'):
    folds = FOLDS[st]; D = {'Process model': phys(st, folds)}
    for k, fn in sources(st).items():
        try: D[k] = runs(fn, folds)
        except FileNotFoundError: out.append(f'  ({st} {k}: not available)')
    o0 = D['LSTM'][0]; out.append(f'\n{NAME[st]}  (n={len(o0)} scored days; observed min {24*o0.min():.3f} mm/day)'); R[st] = {}
    for k, (o, P, fo) in D.items():
        assert len(o) == len(o0) and np.allclose(o, o0), (st, k, len(o), len(o0))
        p = P.mean(0); sr = (min(nse(o, x) for x in P), max(nse(o, x) for x in P)) if P.shape[0] > 1 else None
        pf = {int(f): (nse(o[fo == f], p[fo == f]), pb(o[fo == f], p[fo == f]), kge(o[fo == f], p[fo == f])) for f in folds}
        R[st][k] = dict(nse=nse(o, p), pbias=pb(o, p), kge=kge(o, p), zero=100 * float((24 * p < 0.01).mean()), seed=sr, folds=pf)
        out.append(f'  {k:14s} NSE {nse(o,p):+.3f} PBIAS {pb(o,p):+6.1f} KGE {kge(o,p):+.3f} days<0.01 {R[st][k]["zero"]:5.1f}%' + ('' if sr is None else f' seed {sr[0]:.3f}..{sr[1]:.3f}'))
open('four_catchment_report.txt', 'w').write('\n'.join(out) + '\n'); json.dump(R, open('four_catchment.json', 'w')); print('\n'.join(out))
