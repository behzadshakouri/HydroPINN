"""POST-HOC, descriptive (T23, 2026-12-25): fold-level change in volume bias (PBIAS) and NSE of the penalised LSTM relative to the penalty-free LSTM, by evapotranspiration level, at the four catchments.
Five-seed ensemble means; LSTM only (FFN descriptive and unstable). Stored runs only; no fits; nothing from 2019 on."""
import sys, json, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import analysis_addendum as AD
S = [42, 43, 44, 45, 46]
FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018], 'ny': [2016, 2017, 2018], 'nc': [2016, 2017, 2018]}
NAME = {'sligo': 'Sligo Creek', 'lr': 'Little River', 'ny': 'Neversink', 'nc': 'Reddies River'}
LEV = {'sligo': ['m0.25', 'm0.5', 'cal', 'm2', 'm4'], 'lr': ['m0.25', 'm0.5', 'cal', 'm2', 'm4'], 'ny': ['m0.5', 'cal', 'm2'], 'nc': ['m0.5', 'cal', 'm2']}
def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def pb(o, p): return 100 * (p - o).sum() / o.sum()
def get(st, var, tag):
    if st in ('ny', 'nc'):
        O, P, FO = [], [], []
        for f in FOLDS[st]:
            ps = []
            for s in S:
                fn = f'runs_gauges/{st}_lstm_none_cal_0_{f}_{s}.json' if var == 'none' else f'runs_gauges/{st}_lstm_P1_{tag}_1_{f}_{s}.json'
                d = json.load(open(fn)); ps.append(np.array(d['pred'])); obs = np.array(d['obs'])
            m = np.isfinite(obs); O.append(obs[m]); P.append(np.array(ps)[:, m]); FO.append(np.full(m.sum(), f))
        return dict(o=np.concatenate(O), P=np.concatenate(P, axis=1), fold=np.concatenate(FO))
    return AD.load('main', st, 'lstm', var, 'cal' if var == 'none' else tag, 0.0 if var == 'none' else 1.0, S)
out = ['Fold-level change relative to the penalty-free LSTM: dPBIAS (points) / dNSE, per scored fold, penalised LSTM (P1, frozen weight 1).']; R = {}
for st in ('sligo', 'lr', 'ny', 'nc'):
    c = get(st, 'none', 'cal'); out.append(f'\n{NAME[st]}  folds ' + ' '.join(str(f) for f in FOLDS[st])); R[st] = {}
    for t in LEV[st]:
        p = get(st, 'P1', t); assert np.allclose(c['o'], p['o'])
        row = {}
        for f in FOLDS[st]:
            m = c['fold'] == f; o = c['o'][m]; pc, pp = c['P'][:, m].mean(0), p['P'][:, m].mean(0); row[f] = (pb(o, pp) - pb(o, pc), nse(o, pp) - nse(o, pc))
        R[st][t] = row; out.append(f'  {t:6s} ' + '  '.join(f'{row[f][0]:+6.1f}/{row[f][1]:+.3f}' for f in FOLDS[st]))
open('fold_dpbias_report.txt', 'w').write('\n'.join(out) + '\n'); json.dump({s: {t: {str(f): v for f, v in r.items()} for t, r in d.items()} for s, d in R.items()}, open('fold_dpbias.json', 'w')); print('\n'.join(out))
