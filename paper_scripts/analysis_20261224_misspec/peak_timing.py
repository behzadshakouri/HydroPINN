"""POST-HOC, descriptive (T12, 2026-12-25): peak, timing and high/low-flow volume errors of the process model and the five methods at the four catchments, calibrated evapotranspiration.
Events = the three largest observed daily peaks of each scored fold (peaks at least 24 days apart, chosen from observations only). For each event: simulated maximum within +-3 days of the observed peak / observed peak (peak ratio) and the offset in days of that simulated maximum (timing).
Also PBIAS of the highest 5 % of observed days (high-flow volume) and the lowest 25 % (low-flow volume). Stored runs only; no fits; nothing from 2019 on."""
import sys, json, csv, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import analysis_addendum as AD
S = [42, 43, 44, 45, 46]; UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018], 'ny': [2016, 2017, 2018], 'nc': [2016, 2017, 2018]}
NAME = {'sligo': 'Sligo Creek', 'lr': 'Little River', 'ny': 'Neversink', 'nc': 'Reddies River'}
def pb(o, p): return 100 * (p - o).sum() / o.sum()
def load(fn, f):
    ps = []
    for s in S: d = json.load(open(fn(f, s))); ps.append(np.array(d['pred'])); obs = np.array(d['obs']); dates = d['date']
    return obs, np.array(ps).mean(0), dates
def physf(st, f):
    path = {'sligo': f'{UP}/cpp_folds/physical_{f}/predictions.csv', 'lr': f'{UP}/transfer/cpp/physical_littleriver_{f}/predictions.csv'}.get(st, f'calib/{st}_{f}/predictions.csv')
    r = list(csv.DictReader(open(path))); return np.array([float(x['observed_mm_h']) for x in r]), np.array([float(x['predicted_mm_h']) for x in r])
def sources(st):
    if st in ('ny', 'nc'):
        G = lambda a, v, l: (lambda f, s: f'runs_gauges/{st}_{a}_{v}_cal_{l}_{f}_{s}.json')
        return {'FFN': G('ffn', 'none', 0), 'LSTM': G('lstm', 'none', 0), 'FFN-PINN': G('ffn', 'P1', 10), 'LSTM-PINN': G('lstm', 'P1', 1), 'PINN-100': (lambda f, s: f'runs_pinn_gauges/{st}_ffn_P1_100_{f}_{s}.json'), 'PINN-1000': (lambda f, s: f'runs_pinn_gauges/{st}_ffn_P1_1000_{f}_{s}.json')}
    src = {n: (lambda a, v, l: lambda f, s: AD.seedfile('main', st, a, v, 'cal', l, f, s))(a, v, l) for n, (a, v, l) in {'FFN': ('ffn', 'none', 0.0), 'LSTM': ('lstm', 'none', 0.0), 'FFN-PINN': ('ffn', 'P1', 10.0), 'LSTM-PINN': ('lstm', 'P1', 1.0)}.items()}
    for lam in (100, 1000): src[f'PINN-{lam}'] = (lambda lam: lambda f, s: f'runs_pinn/{st}_ffn_P1_{lam}_{f}_{s}.json')(lam)
    return src
def events(o, k=3, w=12):
    o2 = np.where(np.isfinite(o), o, -1.0).copy(); ch = []
    for _ in range(k):
        j = int(np.argmax(o2)); ch.append(j); o2[max(0, j - 2 * w):j + 2 * w + 1] = -1
    return ch
out = ['Peak ratio = simulated maximum within +-3 days of the observed peak / observed peak; timing = day offset of that simulated maximum (positive = late). Medians over the events (3 per fold). HF = PBIAS of the top 5 % observed days, LF = PBIAS of the lowest 25 %.']; R = {}
for st in ('sligo', 'lr', 'ny', 'nc'):
    acc = {}
    for f in FOLDS[st]:
        obs, _, dates = load(sources(st)['LSTM'], f); idx = np.where(np.isfinite(obs))[0]
        ev = events(obs)
        preds = {'Process model': None}
        for k, fn in sources(st).items(): preds[k] = load(fn, f)[1]
        po, pp = physf(st, f); assert len(po) == len(idx) and np.allclose(po, obs[idx]); full = np.full(len(obs), np.nan); full[idx] = pp; preds['Process model'] = full
        for k, p in preds.items():
            a = acc.setdefault(k, dict(ratio=[], lag=[], o=[], p=[]))
            for j in ev:
                lo, hi = max(0, j - 3), min(len(obs), j + 4); w = np.nan_to_num(p[lo:hi], nan=-1); jm = lo + int(np.argmax(w))
                a['ratio'].append(p[jm] / obs[j]); a['lag'].append(jm - j)
            m = np.isfinite(obs) & np.isfinite(p); a['o'].append(obs[m]); a['p'].append(p[m])
    out.append(f'\n{NAME[st]}'); R[st] = {}
    for k, a in acc.items():
        o = np.concatenate(a['o']); p = np.concatenate(a['p']); hi = o >= np.quantile(o, .95); lo = o <= np.quantile(o, .25)
        R[st][k] = dict(ratio=float(np.median(a['ratio'])), lag=float(np.median(a['lag'])), abslag=float(np.median(np.abs(a['lag']))), hf=pb(o[hi], p[hi]), lf=pb(o[lo], p[lo]), n=len(a['ratio']))
        r = R[st][k]; out.append(f'  {k:14s} peak ratio {r["ratio"]:.2f}  median |lag| {r["abslag"]:.0f} d  (median lag {r["lag"]:+.0f})  HF {r["hf"]:+6.1f}  LF {r["lf"]:+7.1f}  (n events {r["n"]})')
open('peak_timing_report.txt', 'w').write('\n'.join(out) + '\n'); json.dump(R, open('peak_timing.json', 'w')); print('\n'.join(out))
