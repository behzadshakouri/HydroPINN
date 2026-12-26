"""POST-HOC, descriptive (requested by Behzad 2026-12-25): absolute pooled NSE and PBIAS of the five methods and the calibrated process model at Sligo Creek and Little River.
Five-seed ensembles (42-46) pooled over folds, same pooling as analysis_addendum. Stored runs only; no fits. Frozen weights: FFN-PINN 10, LSTM-PINN 1; PINN = FFN with weight 100 and 1000."""
import sys, json, csv, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import analysis_addendum as AD, aggregate_misspec as A
S = [42, 43, 44, 45, 46]; UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018]}
def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def pb(o, p): return 100 * (p - o).sum() / o.sum()
def pinn(stage, lam):
    O, PP = [], []
    for f in FOLDS[stage]:
        ps = []
        for s in S:
            d = json.load(open(f'runs_pinn/{stage}_ffn_P1_{lam:g}_{f}_{s}.json')); ps.append(np.array(d['pred'])); obs = np.array(d['obs'])
        m = np.isfinite(obs); O.append(obs[m]); PP.append(np.array(ps)[:, m])
    return np.concatenate(O), np.concatenate(PP, axis=1)
def phys(stage):
    O, P = [], []
    for f in FOLDS[stage]:
        path = f'{UP}/cpp_folds/physical_{f}/predictions.csv' if stage == 'sligo' else f'{UP}/transfer/cpp/physical_littleriver_{f}/predictions.csv'
        r = list(csv.DictReader(open(path))); O += [float(x['observed_mm_h']) for x in r]; P += [float(x['predicted_mm_h']) for x in r]
    return np.array(O), np.array(P)
rows = {}; out = ['Absolute pooled skill, five-seed ensemble pooled over folds (seed range = min-max of single-seed pooled NSE). Positive PBIAS = overprediction.']
for st in ('sligo', 'lr'):
    c = {}
    o, p = phys(st); c['Calibrated process model'] = (nse(o, p), pb(o, p), None)
    for name, (arch, var, tag, lam) in {'FFN': ('ffn', 'none', 'cal', 0.0), 'LSTM': ('lstm', 'none', 'cal', 0.0), 'FFN-PINN': ('ffn', 'P1', 'cal', 10.0), 'LSTM-PINN': ('lstm', 'P1', 'cal', 1.0)}.items():
        d = AD.load('main', st, arch, var, tag, lam, S); o, P = d['o'], d['P']
        c[name] = (nse(o, P.mean(0)), pb(o, P.mean(0)), (min(nse(o, x) for x in P), max(nse(o, x) for x in P)))
    for lam in (100, 1000):
        o, P = pinn(st, lam); c[f'PINN (weight {lam})'] = (nse(o, P.mean(0)), pb(o, P.mean(0)), (min(nse(o, x) for x in P), max(nse(o, x) for x in P)))
    rows[st] = c; out.append(f'\n{st}'); 
    for k, v in c.items(): out.append(f'  {k:26s} NSE {v[0]:.3f}  PBIAS {v[1]:+.1f}' + ('' if v[2] is None else f'  seed range {v[2][0]:.3f} to {v[2][1]:.3f}'))
open('five_methods_report.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out)); json.dump(rows, open('five_methods.json', 'w'))
