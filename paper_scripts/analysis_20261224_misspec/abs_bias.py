"""POST-HOC, descriptive (written after the reviewer's note on 2026-12-25): absolute pooled NSE and PBIAS of the penalty-free LSTM and of the penalised LSTM, 5-seed ensemble, same pooling as analysis_addendum. No fits; reads stored runs only."""
import sys, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import json, analysis_addendum as AD, run_gauges as RG, run_next as N
S = [42, 43, 44, 45, 46]
def loadf(stage, fn):
    O, PP = [], []
    for f in N.FOLDS[stage]:
        ps = []
        for s in S:
            d = json.load(open(fn(f, s))); ps.append(np.array(d['pred'])); obs = np.array(d['obs'])
        m = np.isfinite(obs); O.append(obs[m]); PP.append(np.array(ps)[:, m])
    return dict(o=np.concatenate(O), P=np.concatenate(PP, axis=1))
class AN:
    @staticmethod
    def old(stage, var, tag, lam):
        if stage in ('sligo', 'lr'): return AD.load('main', stage, 'lstm', var, tag, lam, S)
        return loadf(stage, lambda f, s: RG.fname((stage, 'lstm', var, lam, f, s, tag)))
    @staticmethod
    def new(stage, var, tag, lam): return loadf(stage, lambda f, s: N.fname((stage, 'lstm', var, lam, f, s, tag)))
def sc(c):
    o = c['o']; p = c['P'].mean(axis=0)
    return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum(), 100 * (p - o).sum() / o.sum()
out = ['Absolute pooled NSE and PBIAS (%; positive = overprediction), LSTM, 5-seed ensemble, pooled over folds.']
rows = [('sligo', ('m0.25', 'm0.5', 'cal', 'm2', 'm4')), ('lr', ('m0.25', 'm0.5', 'cal', 'm2', 'm4')), ('ny', ('m0.5', 'cal', 'm2')), ('nc', ('m0.5', 'cal', 'm2'))]
for st, lv in rows:
    c = AN.old(st, 'none', 'cal', 0.0); n, b = sc(c); out.append(f'\n{st}: control NSE {n:.3f} PBIAS {b:+.1f}')
    for t in lv:
        p = AN.old(st, 'P1', t, 1.0); n, b = sc(p); line = f'  P1 {t:6s}: NSE {n:.3f} PBIAS {b:+.1f}'
        try: q = AN.new(st, 'P1', 'ca_' + t, 1.0); n2, b2 = sc(q); line += f' | corrected NSE {n2:.3f} PBIAS {b2:+.1f}'
        except FileNotFoundError: pass
        out.append(line)
open('abs_bias_report.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
