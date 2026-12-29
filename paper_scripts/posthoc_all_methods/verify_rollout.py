"""Independent verifier / summariser of the rollout: raw JSON + numpy only (imports neither trainer nor network).
Checks receipts, pins, claims, caps, date support (nothing after the fold year), observation identity with the archived original cells, and computes
per-configuration metrics for revised (log1p_v1) versus original (legacy_v1): NSE, R2, PBIAS, log-NSE, high-flow error (top 5% observed days), share of predictions < 0.01 mm/day,
TRAIN NSE and train-minus-evaluation gap, every seed and fold, five-seed ensemble, seconds.  usage: verify_rollout.py RESULT_DIR OUT.json"""
import json, sys, hashlib, glob, os
import numpy as np
from pathlib import Path
R = Path(sys.argv[1]); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan = json.loads((R / 'plan.json').read_text()); tab = json.loads(Path(plan['job_table']).read_text()); H = '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'
issues = []
for p, h in plan['pins'].items():
    if sha(p) != h: issues.append('pin changed: ' + p)
if sha(plan['job_table']) != plan['job_table_sha256']: issues.append('job table changed')
def orig_path(j):
    c, a, v, lam, f, s = j['catchment'], j['arch'], j['variant'], j['lam'], j['fold'], j['seed']
    if c in ('ny', 'nc'):
        return f'{H}/runs_gauges/{c}_{a}_{v}_cal_{lam:g}_{f}_{s}.json' if lam in (0.0, 1.0, 10.0) else f'{H}/runs_pinn_gauges/{c}_{a}_{v}_{lam:g}_{f}_{s}.json'
    if lam in (100.0, 1000.0): return f'{H}/runs_pinn/{c}_{a}_{v}_{lam:g}_{f}_{s}.json'
    sys.path.insert(0, H); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
    import aggregate_misspec as A          # path helper only
    return A.path(c, a, v, 'cal', lam, f, s)
def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def metrics(o, p):
    m = np.isfinite(o); o, p = o[m], p[m]; lo, lp = np.log(o + .01), np.log(p + .01)
    hi = o >= np.quantile(o, .95)
    return dict(nse=nse(o, p), r2=np.corrcoef(o, p)[0, 1] ** 2, pbias=100 * (p.sum() - o.sum()) / o.sum(), lognse=1 - ((lo - lp) ** 2).sum() / ((lo - lo.mean()) ** 2).sum(),
                high_flow_bias=100 * (p[hi].sum() - o[hi].sum()) / o[hi].sum(), share_pred_below_0p01_mm_day=float((p * 24 < .01).mean()), n=int(m.sum()))
cells = {}; secs = 0.; nfail = 0; ncomp = 0
for j in tab['jobs_new']:
    f = R / j['id']
    if (f / 'FAILURE.json').exists(): nfail += 1; cells[j['id']] = dict(job=j, failed=json.loads((f / 'FAILURE.json').read_text())['error']); continue
    if not (f / 'COMPLETION.json').exists(): continue
    rc = json.loads((f / 'COMPLETION.json').read_text()); ncomp += 1; secs += rc['seconds']
    for rel, h in rc['files'].items():
        if sha(f / rel) != h: issues.append(f'receipt mismatch {j["id"]}/{rel}')
    r = json.loads((f / 'result.json').read_text()); o = np.array([np.nan if v is None else v for v in r['obs']]); p = np.array(r['pred'])
    if any(int(d[:4]) != j['fold'] for d in r['date']): issues.append('date outside fold ' + j['id'])
    if int(r['date'][-1][:4]) > 2018 or not np.isfinite(p).all() or len(p) == 0: issues.append('bad predictions ' + j['id'])
    if not (f / 'reload.json').exists(): issues.append('no reload ' + j['id'])
    cells[j['id']] = dict(job=j, obs=o, pred=p, tobs=np.array([np.nan if v is None else v for v in r['train_obs']]), tpred=np.array(r['train_pred']), seconds=rc['seconds'], closure=r['closure_mm_day'])
    op = orig_path(j)
    if os.path.exists(op):
        oo = json.loads(open(op).read()); ob = np.array([np.nan if v is None else v for v in oo['obs']])
        if not np.array_equal(np.nan_to_num(ob, nan=-9), np.nan_to_num(o, nan=-9)): issues.append('observation differs from archived original ' + j['id'])
        cells[j['id']]['orig'] = np.array(oo['pred'])
    else: issues.append('original cell missing ' + op)
for j in tab['jobs_reused']:     # the 15 closed Neversink plain-FFN log1p fits, reused exactly (their own receipts are verified separately)
    f = Path(j['reuse']); rc = json.loads((f / 'COMPLETION.json').read_text())
    for rel, h in rc['files'].items():
        if sha(f / rel) != h: issues.append(f'reused receipt mismatch {j["id"]}/{rel}')
    r = json.loads((f / 'predictions.json').read_text()); t = json.loads((f / 'train_predictions.json').read_text())
    o = np.array([np.nan if v is None else v for v in r['obs']])
    cells[j['id']] = dict(job=j, obs=o, pred=np.array(r['pred']), tobs=np.array([np.nan if v is None else v for v in t['obs']]), tpred=np.array(t['pred']), seconds=rc['seconds_fit_plus_reload'], closure=float('nan'))
    oo = json.loads(open(orig_path(j)).read()); cells[j['id']]['orig'] = np.array(oo['pred'])
    if not np.array_equal(np.nan_to_num(np.array([np.nan if v is None else v for v in oo['obs']]), nan=-9), np.nan_to_num(o, nan=-9)): issues.append('observation differs from archived original ' + j['id'])
summary = {}
keys = sorted({(c['job']['catchment'], c['job']['arch'], c['job']['variant'], c['job']['lam']) for c in cells.values()})
for k in keys:
    cs = [c for c in cells.values() if (c['job']['catchment'], c['job']['arch'], c['job']['variant'], c['job']['lam']) == k and 'pred' in c]
    nfailed = sum(1 for c in cells.values() if (c['job']['catchment'], c['job']['arch'], c['job']['variant'], c['job']['lam']) == k and 'failed' in c)
    if not cs: summary['_'.join(map(str, k))] = dict(completed=0, failed=nfailed); continue
    folds = sorted({c['job']['fold'] for c in cs}); O, P, OP, TO, TP = [], [], [], [], []
    for f in folds:
        ss = sorted([c for c in cs if c['job']['fold'] == f], key=lambda c: c['job']['seed'])
        if len(ss) != 5: continue
        O.append(ss[0]['obs']); P.append(np.mean([c['pred'] for c in ss], 0)); OP.append(np.mean([c['orig'] for c in ss], 0)); TO.append(ss[0]['tobs']); TP.append(np.mean([c['tpred'] for c in ss], 0))
    if not O: summary['_'.join(map(str, k))] = dict(completed=len(cs), failed=nfailed, note='incomplete seed sets'); continue
    O, P, OP = map(np.concatenate, (O, P, OP)); TO = np.concatenate(TO); TP = np.concatenate(TP); m = np.isfinite(TO)
    rev = metrics(O, P); ori = metrics(O, OP); tn = float(nse(TO[m], TP[m]))
    per_seed = {str(s): float(nse(np.concatenate([c['obs'] for c in sorted(cs, key=lambda c: c['job']['fold']) if c['job']['seed'] == s])[np.isfinite(np.concatenate([c['obs'] for c in sorted(cs, key=lambda c: c['job']['fold']) if c['job']['seed'] == s]))], np.concatenate([c['pred'] for c in sorted(cs, key=lambda c: c['job']['fold']) if c['job']['seed'] == s])[np.isfinite(np.concatenate([c['obs'] for c in sorted(cs, key=lambda c: c['job']['fold']) if c['job']['seed'] == s]))])) for s in plan['seeds']}
    per_fold = {}
    for f in folds:
        mm = [c for c in cs if c['job']['fold'] == f]
        if len(mm) == 5:
            o = mm[0]['obs']; per_fold[str(f)] = dict(revised=float(nse(o[np.isfinite(o)], np.mean([c['pred'] for c in mm], 0)[np.isfinite(o)])), original=float(nse(o[np.isfinite(o)], np.mean([c['orig'] for c in mm], 0)[np.isfinite(o)])))
    summary['_'.join(map(str, k))] = dict(completed=len(cs), failed=nfailed, revised=rev, original=ori, train_nse_ensemble=tn, train_minus_eval_gap=tn - rev['nse'], seed_pooled_nse=per_seed, per_fold=per_fold, seconds_mean_per_fit=float(np.mean([c['seconds'] for c in cs])))
out = dict(issues=issues, completed=ncomp, failed=nfail, cpu_seconds_sum=secs, summary=summary)
json.dump(out, open(sys.argv[2], 'w'), indent=1, default=float); print('completed', ncomp, 'failed', nfail, 'issues', len(issues)); [print(' ', i) for i in issues[:20]]
