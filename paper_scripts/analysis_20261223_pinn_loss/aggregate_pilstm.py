"""A4 development tables (PILSTM_ARM_PLAN_20261223.md). Compares with stored A2 (LSTM lambda 0), A0/A1 C++ and A3 P1 (LSTM lambda 1)."""
import os, sys, json, glob, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_arm as T
FOLDS, SEEDS = [2015, 2016, 2017, 2018], [42, 43, 44, 45, 46]; LAMS = [0.1, 0.25, 0.5, 0.75, 0.9]
def ens(pattern_fn):
    out = {}
    for fo in FOLDS:
        P = [json.load(open(pattern_fn(fo, s))) for s in SEEDS]
        obs = np.array(P[0]['obs']); p = np.mean([np.array(x['pred']) for x in P], 0)
        out[fo] = T.scores(obs, p)
    return out
A2 = ens(lambda fo, s: f'{HERE}/dev_runs/lstm_none_0_{fo}_{s}.json')
P1 = ens(lambda fo, s: f'{HERE}/dev_runs/lstm_P1_1_{fo}_{s}.json')
L = []; P = lambda s='': (L.append(s), print(s))
P('A4 PILSTM-style reference arm, development folds (5-seed ensemble NSE)'); P(f'{"arm":26s} ' + ' '.join(f'{f:>6d}' for f in FOLDS) + '   mean')
row = lambda name, d: P(f'{name:26s} ' + ' '.join(f'{d[f]["nse"]:6.3f}' for f in FOLDS) + f'  {np.mean([d[f]["nse"] for f in FOLDS]):6.3f}')
row('A2 lambda=0 (control)', A2); row('A3 P1 lambda=1', P1)
R = {}
for lam in LAMS:
    R[lam] = ens(lambda fo, s, lam=lam: f'{HERE}/dev_runs_pilstm/lstm_pilstm_{lam:g}_{fo}_{s}.json'); row(f'A4 lambda={lam:g}', R[lam])
best = max(LAMS, key=lambda l: (round(np.mean([R[l][f]['nse'] for f in FOLDS]), 12), -l))
wins = sum(R[best][f]['nse'] > A2[f]['nse'] for f in FOLDS)
P(f'-> A4 chosen lambda {best:g} (dev mean {np.mean([R[best][f]["nse"] for f in FOLDS]):.3f}); beats A2 in {wins}/4 folds; A2 dev mean {np.mean([A2[f]["nse"] for f in FOLDS]):.3f}; ' + ('DEVELOPMENT CRITERION MET' if wins >= 3 else 'development criterion NOT met'))
wp = sum(R[best][f]['nse'] > P1[f]['nse'] for f in FOLDS); P(f'   A4 beats A3 P1 (lambda 1) in {wp}/4 folds (P1 dev mean {np.mean([P1[f]["nse"] for f in FOLDS]):.3f})')
for f in FOLDS:
    a, b = R[best][f], A2[f]
    P(f'     {f}: logNSE {a["lnse"]:.3f} vs {b["lnse"]:.3f} | KGE {a["kge"]:.3f} vs {b["kge"]:.3f} | PBIAS {a["pbias"]:+.1f} vs {b["pbias"]:+.1f}')
open(f'{HERE}/pilstm_dev_report.txt', 'w').write('\n'.join(L) + '\n')
