"""C-A1 report (post-run): shift d = PBIAS(P1 at rain scale b) - PBIAS(lambda=0 control), LSTM, calibrated parameters, per catchment (pooled over folds) and per catchment-fold cell, with the
index s_b computed before any fit (s_rain.py). Checks the predictions C1-C6 written in MISSPEC_PLAN_AMENDMENTS.md. Stored runs only; nothing from 2019 on. Run with /tmp/agu-f5-voice-env/bin/python -I from this folder."""
import sys, json, glob, os, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import analysis_addendum as AD, s_rain as SR, train_misspec2 as T, run_misspec as R1, wb
S = [42, 43, 44, 45, 46]; FOLDS = SR.FOLDS; LEV = [0.5, 1.5, 2.0]
NAME = {'sligo': 'Sligo Creek', 'lr': 'Little River', 'ny': 'Neversink', 'nc': 'Reddies River'}
def pb(o, p): return 100 * (p.sum() - o.sum()) / o.sum()
def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def ctrl(st, f, s): return f'runs_gauges/{st}_lstm_none_cal_0_{f}_{s}.json' if st in ('ny', 'nc') else AD.seedfile('main', st, 'lstm', 'none', 'cal', 0.0, f, s)
def pen1(st, f, s): return f'runs_gauges/{st}_lstm_P1_cal_1_{f}_{s}.json' if st in ('ny', 'nc') else AD.seedfile('main', st, 'lstm', 'P1', 'cal', 1.0, f, s)
def penb(st, f, s, b): return f'runs_rain/{st}_lstm_P1_b{b:g}_1_{f}_{s}.json'
def load(fn):
    d = json.load(open(fn)); o = np.array(d['obs']); m = np.isfinite(o); return o[m], np.array(d['pred'])[m]
def cellvals(st, f, kind, b=None):
    P = []
    for s in S:
        fn = {'ctrl': ctrl(st, f, s), 'one': pen1(st, f, s), 'b': penb(st, f, s, b) if b else None}[kind]
        o, p = load(fn); P.append(p)
    return o, np.mean(P, 0), np.array(P)
def sindex(st, f, b):
    R1.point_at(T, SR.CSV[st]); D = T.load(); p = wb.load_params(SR.par(st, f)); n = len(D['rain'])
    fit = np.array([i for i in range(128, n) if D['year'][i] <= f - 1 and np.isfinite(D['q'][i])])
    etc = np.maximum(p[3] + p[4] * np.cos(wb.CS * (D['doy'][fit] - p[5])), 0).mean(); P = D['rain'][fit].mean(); Q = D['q'][fit].mean() * 24
    den = b * P - Q; return etc / den if den > 0 else np.inf
rng = np.random.default_rng(20261225); out = []; cells = []; pooled = {}
for st in SR.CSV:
    Oc, Pc, PCs = [], [], []
    for lev in [None, 1.0] + LEV: pass
    by = {k: ([], [], []) for k in ['ctrl', 'one'] + LEV}
    for f in FOLDS[st]:
        oc, pcm, pcs = cellvals(st, f, 'ctrl')
        for k in ['one'] + LEV:
            o, pm, ps = cellvals(st, f, 'one') if k == 'one' else cellvals(st, f, 'b', k)
            b = 1.0 if k == 'one' else k
            cells.append(dict(st=st, fold=f, b=b, s=sindex(st, f, b), d=pb(o, pm) - pb(oc, pcm), dnse=nse(o, pm) - nse(oc, pcm)))
        by['ctrl'][0].append(oc); by['ctrl'][1].append(pcs)
        for k in ['one'] + LEV:
            o, pm, ps = cellvals(st, f, 'one') if k == 'one' else cellvals(st, f, 'b', k); by[k][0].append(o); by[k][1].append(ps)
    O = np.concatenate(by['ctrl'][0]); C = np.concatenate(by['ctrl'][1], axis=1)
    out.append(f'{NAME[st]} (pooled over folds {FOLDS[st]}; LSTM, shift = P1 minus lambda=0 control, PBIAS points; seed-bootstrap 95 % interval, 2000 resamples)')
    for k in ['one'] + LEV:
        K = np.concatenate(by[k][1], axis=1); d = pb(O, K.mean(0)) - pb(O, C.mean(0)); dn = nse(O, K.mean(0)) - nse(O, C.mean(0))
        bs = [pb(O, K[ii].mean(0)) - pb(O, C[jj].mean(0)) for ii, jj in ((rng.integers(0, 5, 5), rng.integers(0, 5, 5)) for _ in range(2000))]
        pooled[(st, k)] = d; lab = 'b=1 (the calibrated study)' if k == 'one' else f'b={k:g}'
        out.append(f'  {lab:28s} dPBIAS {d:+6.1f}  [{np.percentile(bs,2.5):+6.1f}, {np.percentile(bs,97.5):+6.1f}]   dNSE {dn:+.3f}')
from scipy.stats import spearmanr
fin = [c for c in cells if np.isfinite(c['s']) and c['b'] != 1.0]
rho = spearmanr([c['s'] for c in fin], [c['d'] for c in fin]).correlation
out += ['', 'Predictions (C-A1):']
cat = list(SR.CSV)
c1 = all(pooled[(st, b)] > 0 for st in cat for b in (1.5, 2.0)); out.append(f'C1 shift positive at b=1.5 and 2 at all four catchments: {c1}  ' + str({st: (round(pooled[(st,1.5)],1), round(pooled[(st,2.0)],1)) for st in cat}))
n2 = sum(pooled[(st, 2.0)] >= 10 for st in cat); out.append(f'C2 shift at b=2 at least +10 at >=3 catchments: {n2 >= 3} ({n2} of 4)')
n3 = sum(pooled[(st, 2.0)] >= pooled[(st, 1.5)] for st in cat); out.append(f'C3 shift at b=2 >= shift at b=1.5 at >=3 catchments: {n3 >= 3} ({n3} of 4)')
c4 = all(pooled[(st, 0.5)] <= 5 for st in cat); out.append(f'C4 shift at b=0.5 at most +5 at all four: {c4}  ' + str({st: round(pooled[(st, 0.5)], 1) for st in cat}))
out.append(f'C5 Spearman(s_b, d) over {len(fin)} cells with finite s_b and b != 1: rho = {rho:+.2f} (predicted <= -0.5): {rho <= -0.5}')
big = [c for c in cells if c['b'] in (1.5, 2.0) and abs(c['dnse']) > 0.05]
out.append(f'C6 cells at b=1.5 or 2 with |dNSE| > 0.05: {len(big)} of {sum(c["b"] in (1.5, 2.0) for c in cells)}; median dNSE at b=1.5 {np.median([c["dnse"] for c in cells if c["b"]==1.5]):+.3f}, b=2 {np.median([c["dnse"] for c in cells if c["b"]==2.0]):+.3f}')
open('rain_report.txt', 'w').write('\n'.join(out) + '\n'); json.dump(cells, open('rain_cells.json', 'w')); print('\n'.join(out))
