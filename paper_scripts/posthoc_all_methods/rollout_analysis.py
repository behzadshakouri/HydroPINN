"""POST HOC, descriptive (all-methods log1p rollout, 2026-12-29): revised (log1p_v1) vs original (legacy_v1) skill at all four catchments, every method, plus revised penalty-minus-control contrasts with the
same two-level bootstrap (seeds x month blocks, 10000 replicates, seed 20261224) as the original study. No Holm correction: all contrasts are descriptive and post hoc. Stored runs only; no fits.
usage: rollout_analysis.py OUT_PREFIX"""
import sys, json, glob, os, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'); sys.path.insert(0, '/mnt/3rd900/Projects/HydroPINN/paper_scripts/posthoc_all_methods')
import analysis_addendum as AD
R = '/home/arash/Dropbox/HydroPINN paper/results/all_methods_log1p_rollout_20261229'
tab = json.load(open(f'{R}/job_table.json')); S = [42, 43, 44, 45, 46]
FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018], 'ny': [2016, 2017, 2018], 'nc': [2016, 2017, 2018]}
CFG = {'FFN': ('ffn', 'none', 0.0), 'LSTM': ('lstm', 'none', 0.0), 'FFN-PINN': ('ffn', 'P1', 10.0), 'LSTM-PINN': ('lstm', 'P1', 1.0), 'PINN-100': ('ffn', 'P1', 100.0), 'PINN-1000': ('ffn', 'P1', 1000.0)}
reuse = {j['id']: j['reuse'] for j in tab['jobs_reused']}
def rev_pred(st, arch, var, lam, f, s):
    jid = f'{st}_{arch}_{var}_{lam:g}_{f}_{s}'
    if jid in reuse: d = json.load(open(reuse[jid] + '/predictions.json')); tr = json.load(open(reuse[jid] + '/train_predictions.json')); return d, tr
    r = json.load(open(f'{R}/{jid}/result.json')); return r, dict(pred=r['train_pred'], obs=r['train_obs'])
def orig_file(st, arch, var, lam, f, s):
    H = '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'
    if st in ('ny', 'nc'): return f'{H}/runs_gauges/{st}_{arch}_{var}_cal_{lam:g}_{f}_{s}.json' if lam in (0.0, 1.0, 10.0) else f'{H}/runs_pinn_gauges/{st}_{arch}_{var}_{lam:g}_{f}_{s}.json'
    if lam in (100.0, 1000.0): return f'{H}/runs_pinn/{st}_{arch}_{var}_{lam:g}_{f}_{s}.json'
    return AD.A.path(st, arch, var, 'cal', lam, f, s)
def load(st, cfg, which):
    arch, var, lam = CFG[cfg]; O, P, B, FO, TO, TP = [], [], [], [], [], []; dates = []
    for f in FOLDS[st]:
        ps, tps = [], []
        for s in S:
            if which == 'rev': d, tr = rev_pred(st, arch, var, lam, f, s); obs = np.array([np.nan if v is None else v for v in d['obs']]); date = d['date']; tps.append(np.array(tr['pred'])); tobs = np.array([np.nan if v is None else v for v in tr['obs']])
            else: d = json.load(open(orig_file(st, arch, var, lam, f, s))); obs = np.array(d['obs']); date = d['date']
            ps.append(np.array(d['pred']))
        m = np.isfinite(obs); O.append(obs[m]); P.append(np.array(ps)[:, m]); dates += [date[i] for i in np.where(m)[0]]
        B.append(np.array([int(date[i][:4]) * 12 + int(date[i][5:7]) for i in np.where(m)[0]])); FO.append(np.full(m.sum(), f))
        if which == 'rev': mm = np.isfinite(tobs); TO.append(tobs[mm]); TP.append(np.mean(tps, 0)[mm])
    out = dict(o=np.concatenate(O), P=np.concatenate(P, axis=1), blk=np.concatenate(B), fold=np.concatenate(FO), date=np.array(dates))
    if which == 'rev': out['to'] = np.concatenate(TO); out['tp'] = np.concatenate(TP)
    return out
def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def met(c):
    o = c['o']; P = c['P']; p = P.mean(0); lo, lp = np.log(o + .01), np.log(p + .01); hi = o >= np.quantile(o, .95)
    m = dict(nse=nse(o, p), r2=np.corrcoef(o, p)[0, 1] ** 2, pbias=100 * (p.sum() - o.sum()) / o.sum(), lognse=1 - ((lo - lp) ** 2).sum() / ((lo - lo.mean()) ** 2).sum(),
             mae_mm_day=24 * np.abs(o - p).mean(), sse_over_sst=((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum(), high_flow_bias_pct=100 * (p[hi].sum() - o[hi].sum()) / o[hi].sum(),
             near_zero_fraction=float((p * 24 < .01).mean()), seed_nse_min=min(nse(o, x) for x in P), seed_nse_max=max(nse(o, x) for x in P), n=len(o))
    if 'to' in c: m['train_nse'] = nse(c['to'], c['tp']); m['train_minus_eval'] = m['train_nse'] - m['nse']
    return m
res = dict(metrics={}, contrasts={}, july2018={})
for st in FOLDS:
    D = {(cfg, w): load(st, cfg, w) for cfg in CFG for w in ('rev', 'orig')}
    for cfg in CFG:
        a, b = D[(cfg, 'rev')], D[(cfg, 'orig')]
        assert np.array_equal(a['o'], b['o']) and np.array_equal(a['date'], b['date']), (st, cfg)
        res['metrics'][f'{st}|{cfg}'] = dict(revised=met(a), original=met(b))
    for name, (pc, cc) in {'LSTM-PINN minus LSTM': ('LSTM-PINN', 'LSTM'), 'FFN-PINN minus FFN': ('FFN-PINN', 'FFN'), 'PINN-100 minus FFN': ('PINN-100', 'FFN'), 'PINN-1000 minus FFN': ('PINN-1000', 'FFN')}.items():
        for w in ('rev', 'orig'):
            pt, lo, hi, p = AD.boot2(D[(cc, w)], D[(pc, w)])
            res['contrasts'][f'{st}|{name}|{w}'] = dict(dNSE=pt[0], ci=[lo[0], hi[0]], dlogNSE=pt[1], dPBIAS=pt[2], dPBIAS_ci=[lo[2], hi[2]], p_one_sided_dNSE_ge0=p)
    if st == 'ny':
        for cfg in CFG:
            for w in ('rev', 'orig'):
                c = D[(cfg, w)]; k = [i for i, d in enumerate(c['date']) if d in ('2018-07-24', '2018-07-25')]
                res['july2018'][f'{cfg}|{w}'] = dict(sse=float(((c['o'][k] - c['P'].mean(0)[k]) ** 2).sum()), n=len(k), obs_mm_day=(24 * c['o'][k]).tolist(), pred_mm_day=(24 * c['P'].mean(0)[k]).tolist())
json.dump(res, open(sys.argv[1] + '.json', 'w'), indent=1, default=float); print('saved', sys.argv[1] + '.json')
for key, v in res['contrasts'].items():
    if key.endswith('|rev') or key.endswith('|orig'): pass
for st in FOLDS:
    for name in ('LSTM-PINN minus LSTM', 'FFN-PINN minus FFN'):
        r, o = res['contrasts'][f'{st}|{name}|rev'], res['contrasts'][f'{st}|{name}|orig']
        print(f"{st:6s} {name:22s} revised {r['dNSE']:+.3f} ({r['ci'][0]:+.3f},{r['ci'][1]:+.3f}) p={r['p_one_sided_dNSE_ge0']:.3f} | original {o['dNSE']:+.3f} ({o['ci'][0]:+.3f},{o['ci'][1]:+.3f})")
