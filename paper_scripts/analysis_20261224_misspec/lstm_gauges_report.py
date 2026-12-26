"""POST-HOC report for amendment N-A6 (LSTM penalty weights 10 and 100 at Neversink and Reddies; stored runs only). Compares pooled five-seed-ensemble NSE/PBIAS/share of days below 0.01 mm/day at weights 0 (plain LSTM), 1 (LSTM-PINN), 10, 100,
and judges the four written predictions of N-A6. Also per-fold NSE/PBIAS. No fits; nothing from 2019 on. usage: lstm_gauges_report.py"""
import json, numpy as np
S = [42, 43, 44, 45, 46]; FOLDS = [2016, 2017, 2018]; NAME = {'ny': 'Neversink', 'nc': 'Reddies River'}
def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def pb(o, p): return 100 * (p - o).sum() / o.sum()
def path(st, lam, f, s): return f'runs_gauges/{st}_lstm_none_cal_0_{f}_{s}.json' if lam == 0 else (f'runs_gauges/{st}_lstm_P1_cal_1_{f}_{s}.json' if lam == 1 else f'runs_lstm_gauges/{st}_lstm_P1_{lam}_{f}_{s}.json')
def load(st, lam):
    O, P, FO = [], [], []
    for f in FOLDS:
        ps = []
        for s in S:
            d = json.load(open(path(st, lam, f, s))); ps.append(np.array(d['pred'])); obs = np.array(d['obs'])
            assert np.isfinite(ps[-1]).all() and len(ps[-1]) > 0, path(st, lam, f, s)
        m = np.isfinite(obs); O.append(obs[m]); P.append(np.array(ps)[:, m].mean(0)); FO.append(np.full(m.sum(), f))
    return np.concatenate(O), np.concatenate(P), np.concatenate(FO)
out = ['LSTM penalty weights at the two further gauges (N-A6): pooled five-seed ensemble over folds 2016-2018, calibrated evapotranspiration.']; R = {}
for st in ('ny', 'nc'):
    out.append(f'\n{NAME[st]}'); R[st] = {}
    for lam in (0, 1, 10, 100):
        o, p, fo = load(st, lam); R[st][lam] = dict(nse=nse(o, p), pb=pb(o, p), zero=100 * float((24 * p < 0.01).mean()), folds={int(f): (nse(o[fo == f], p[fo == f]), pb(o[fo == f], p[fo == f])) for f in FOLDS})
        r = R[st][lam]; out.append(f'  weight {lam:>3}: NSE {r["nse"]:+.3f} PBIAS {r["pb"]:+6.1f} days<0.01 {r["zero"]:5.1f}%   folds ' + ' '.join(f'{f}: {a:+.2f}/{b:+.0f}' for f, (a, b) in r['folds'].items()))
J = lambda c: 'HELD' if c else 'MISSED'
g = lambda s, l, k: R[s][l][k]
p1 = all(g(s, 100, 'nse') < g(s, 1, 'nse') for s in R); p2 = all(g(s, 100, 'pb') > g(s, 1, 'pb') for s in R); p3 = all(abs(g(s, 10, 'nse') - g(s, 1, 'nse')) <= 0.03 for s in R); p4 = g('nc', 10, 'pb') > g('nc', 1, 'pb')
out += ['', 'Predictions (written before the runs):',
        ' P1 NSE(100) < NSE(1) at both gauges: ' + J(p1) + ' (' + ', '.join('%s %+.3f vs %+.3f' % (NAME[s], g(s, 100, 'nse'), g(s, 1, 'nse')) for s in R) + ')',
        ' P2 PBIAS(100) > PBIAS(1) at both gauges: ' + J(p2) + ' (' + ', '.join('%s %+.1f vs %+.1f' % (NAME[s], g(s, 100, 'pb'), g(s, 1, 'pb')) for s in R) + ')',
        ' P3 |NSE(10) - NSE(1)| <= 0.03 at both gauges: ' + J(p3) + ' (' + ', '.join('%s %+.3f' % (NAME[s], g(s, 10, 'nse') - g(s, 1, 'nse')) for s in R) + ')',
        ' P4 Reddies PBIAS(10) > PBIAS(1): ' + J(p4) + ' (%+.1f vs %+.1f)' % (g('nc', 10, 'pb'), g('nc', 1, 'pb'))]
open('lstm_gauges_report.txt', 'w').write('\n'.join(out) + '\n'); json.dump({s: {str(k): v for k, v in d.items()} for s, d in R.items()}, open('lstm_gauges.json', 'w')); print('\n'.join(out))
