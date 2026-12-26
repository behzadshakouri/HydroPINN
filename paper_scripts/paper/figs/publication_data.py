"""Read-only access to the closed, saved figure inputs; never trains models."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, csv, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
WORKSPACE = Path(os.environ.get('HYDROPINN_PAPER_WORKSPACE', '/home/arash/Dropbox/HydroPINN paper')).expanduser()
A = str(WORKSPACE / 'analysis_20261224_misspec'); UP = str(WORKSPACE / 'analysis_20261223_pinn_loss')
S = [42, 43, 44, 45, 46]; FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018]}
import v1style; from v1style import M, COL, MK, LS, INK, GREY, GRID; v1style.setup()
def path(st, m, f, s):
    d = {'FFN': f'{UP}/dev_runs/ffn_none_0_{f}_{s}.json', 'LSTM': f'{UP}/dev_runs/lstm_none_0_{f}_{s}.json', 'FFN-PINN': f'{UP}/dev_runs/ffn_P1_10_{f}_{s}.json', 'LSTM-PINN': f'{UP}/dev_runs/lstm_P1_1_{f}_{s}.json', 'PINN': f'{A}/runs_pinn/{st}_ffn_P1_100_{f}_{s}.json'}
    return d[m]
def lrpath(m, f, s):
    var = {'FFN': ('ffn', 'none', 0), 'LSTM': ('lstm', 'none', 0), 'FFN-PINN': ('ffn', 'P1', 10), 'LSTM-PINN': ('lstm', 'P1', 1)}
    if m == 'PINN': return f'{A}/runs_pinn/lr_ffn_P1_100_{f}_{s}.json'
    arch, recipe, weight = var[m]
    return f'{UP}/transfer/runs/littleriver_{arch}_{recipe}_{weight}_{f}_{s}.json'
def load(st):
    out = {}
    for m in M[1:]:
        P = []; O = []; D = []
        for f in FOLDS[st]:
            ps = []
            for s in S:
                p = lrpath(m, f, s) if st == 'lr' else path(st, m, f, s)
                with open(p) as stream: d = json.load(stream)
                if ps:
                    assert d['date'] == first['date'] and d['idx'] == first['idx']
                    assert np.array_equal(np.array(d['obs']), np.array(first['obs']), equal_nan=True)
                else: first = d
                pp = np.array(d['pred']); assert np.isfinite(pp).all()
                ps.append(pp)
            obs = np.array(d['obs']); ok = np.isfinite(obs); P.append(np.array(ps)[:, ok]); O.append(obs[ok]); D += [d['date'][i] for i in np.where(ok)[0]]
        out[m] = (np.concatenate(O), np.concatenate(P, axis=1), np.array(D))
    # process model
    O, P, D = [], [], []
    for f in FOLDS[st]:
        p = f'{UP}/cpp_folds/physical_{f}/predictions.csv' if st == 'sligo' else f'{UP}/transfer/cpp/physical_littleriver_{f}/predictions.csv'
        r = list(csv.DictReader(open(p))); O += [float(x['observed_mm_h']) for x in r]; P += [float(x['predicted_mm_h']) for x in r]; D += [x['date'] for x in r]
    out['Process model'] = (np.array(O), np.array(P)[None, :], np.array(D))
    ref = out['LSTM'][2]
    for m in M: assert len(out[m][2]) == len(ref) and (out[m][2] == ref).all(), (st, m)
    for m in M:
        assert np.array_equal(out[m][0], out['LSTM'][0]), (st, m, 'observation mismatch')
        assert np.isfinite(out[m][1]).all(), (st, m, 'nonfinite prediction')
    return out
def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def pb(o, p): return 100 * (p - o).sum() / o.sum()
data = {st: load(st) for st in ('sligo', 'lr')}
ens = {st: {m: data[st][m][1].mean(0) * 24 for m in M} for st in data}; obs = {st: data[st]['LSTM'][0] * 24 for st in data}; dates = {st: data[st]['LSTM'][2] for st in data}
NAME = {'sligo': 'Sligo Creek', 'lr': 'Little River'}
OBS = INK
def events(o, d, yr, k=3, w=12):
    idx = [i for i in range(len(o)) if d[i].startswith(str(yr))]; o2 = o[idx].copy(); chosen = []
    for _ in range(k):
        j = int(np.argmax(o2)); chosen.append(idx[j]); o2[max(0, j - 2 * w):j + 2 * w + 1] = -1
    return sorted(chosen)
def panel(a, t): a.set_title(t, loc='left', fontsize=8.5, fontweight='bold', color=INK)
