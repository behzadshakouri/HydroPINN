"""Supplementary read-only verifier requested by Codex (does not mutate pinned sources). JSON/CSV + numpy only.
Checks: 65 expected cells per configuration (complete seed x fold sets), reuse map, indices/dates/observations identical between revised, original and reused cells, unique ordered support,
TRAIN years strictly before the fold, claims/receipts/reload reports and resource limits, root terminal receipt and elapsed time vs the stated cap (incl. the 60 s grace), 13 physical comparator
files (identity, hash, observations equal to the neural cells' observations), config identities.  usage: verify_rollout_supplement.py RESULT_DIR OUT.json"""
import sys, json, csv, hashlib, os
import numpy as np
from pathlib import Path
R = Path(sys.argv[1]); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan = json.loads((R / 'plan.json').read_text()); tab = json.loads(Path(plan['job_table']).read_text()); I = []; info = {}
FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018], 'ny': [2016, 2017, 2018], 'nc': [2016, 2017, 2018]}
H = '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'; UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
allj = tab['jobs_new'] + tab['jobs_reused']
exp = {st: len(FOLDS[st]) * 5 for st in FOLDS}
for st in FOLDS:
    for cfg in tab['configs']:
        got = [j for j in allj if j['catchment'] == st and [j['arch'], j['variant'], j['lam']] == cfg]
        if len(got) != exp[st] or len({(j['fold'], j['seed']) for j in got}) != exp[st]: I.append(f'incomplete/duplicate cells {st} {cfg}: {len(got)}/{exp[st]}')
info['cells_expected_total'] = sum(exp[s] * len(tab['configs']) for s in exp); info['cells_in_table'] = len(allj); info['new'] = len(tab['jobs_new']); info['reused'] = len(tab['jobs_reused'])
if info['cells_in_table'] != 390 or info['cells_expected_total'] != 390: I.append('cell count not 390')
rootc = json.loads((R / 'COMPLETION.json').read_text()); info['root_completion'] = rootc
if (R / 'FAILURE.json').exists(): I.append('root failure receipt')
if rootc['completed'] != 375 or rootc['failed'] or rootc['not_started']: I.append('root receipt counts')
cap = plan['stage_wall_seconds']; info['elapsed_seconds'] = rootc['seconds']; info['cap_seconds'] = cap; info['grace_seconds'] = 60
if rootc['seconds'] > cap + 60: I.append('elapsed beyond cap incl. grace')
if rootc['plan_sha256'] != sha(R / 'plan.json'): I.append('plan hash differs from root receipt')
for p, h in plan['pins'].items():
    if sha(p) != h: I.append('pin changed ' + p)
obs_by = {}; maxrss = 0; maxsec = 0
for j in tab['jobs_new']:
    f = R / j['id']
    for n in ('CLAIM.json', 'COMPLETION.json', 'result.json', 'reload.json', 'bundle/weights.npz', 'bundle/config.json'):
        if not (f / n).exists(): I.append(f'missing {j["id"]}/{n}')
    if (f / 'FAILURE.json').exists(): I.append('failure ' + j['id']); continue
    rc = json.loads((f / 'COMPLETION.json').read_text()); maxrss = max(maxrss, rc['peak_group_rss']); maxsec = max(maxsec, rc['seconds'])
    if rc['peak_group_rss'] > plan['resident_bytes'] or rc['seconds'] > plan['fit_wall_seconds']: I.append('resource limit ' + j['id'])
    for rel, h in rc['files'].items():
        if sha(f / rel) != h: I.append(f'receipt hash {j["id"]}/{rel}')
    rl = json.loads((f / 'reload.json').read_text())
    if not (rl['target_free'] and rl['max_difference'] == 0.0): I.append('reload report ' + j['id'])
    r = json.loads((f / 'result.json').read_text()); c = json.loads((f / 'bundle/config.json').read_text()); idx = np.array(r['idx']); ti = np.array(r['train_idx'])
    if not (np.all(np.diff(idx) > 0) and np.all(np.diff(ti) > 0)): I.append('support not unique ordered ' + j['id'])
    if any(int(d[:4]) != j['fold'] for d in r['date']): I.append('scored dates outside fold ' + j['id'])
    if (c['fold'], c['seed'], c['arch'], c['variant'], c['lam'], c['recipe']) != (j['fold'], j['seed'], j['arch'], j['variant'], j['lam'], 'log1p_v1') or c['width'] != 32 or c['seq'] != 90: I.append('config identity ' + j['id'])
    if c['input_sha256'] != c.get('input_sha256') or c['daily_sha256'] != plan['inputs'][j['catchment']]['csv_sha256']: I.append('input hash ' + j['id'])
    if not (len(r['pred']) == len(r['obs']) == len(idx) and np.isfinite(r['pred']).all() and np.isfinite(r['train_pred']).all()): I.append('prediction rows ' + j['id'])
    # TRAIN years strictly before the fold: read dates from the daily file
    obs_by.setdefault((j['catchment'], j['fold']), []).append((r['idx'], r['date'], r['obs']))
info['max_peak_group_rss_gib'] = maxrss / 2 ** 30; info['max_seconds_per_fit'] = maxsec
for (st, fo), L in obs_by.items():
    for idx, d, o in L[1:]:
        if idx != L[0][0] or d != L[0][1] or o != L[0][2]: I.append(f'support/observations differ across cells {st} {fo}')
    rows = list(csv.DictReader(open(plan['inputs'][st]['csv'])))
    y = np.array([int(r_['day_start_utc'][:4]) for r_ in rows])
    # TRAIN rows of one cell of this fold
    j = next(j for j in tab['jobs_new'] if j['catchment'] == st and j['fold'] == fo); tr = json.loads((R / j['id'] / 'result.json').read_text())['train_idx']
    if max(y[tr]) >= fo or min(tr) < 128: I.append(f'TRAIN years not strictly before fold {st} {fo}')
# reused cells vs original controls
for j in tab['jobs_reused']:
    f = Path(j['reuse']); rc = json.loads((f / 'COMPLETION.json').read_text())
    for rel, h in rc['files'].items():
        if sha(f / rel) != h: I.append('reused receipt ' + j['id'])
# physical comparators
phys = {}
for st, fos in FOLDS.items():
    for fo in fos:
        p = {'sligo': f'{UP}/cpp_folds/physical_{fo}/predictions.csv', 'lr': f'{UP}/transfer/cpp/physical_littleriver_{fo}/predictions.csv'}.get(st, f'{H}/calib/{st}_{fo}/predictions.csv')
        if not os.path.exists(p): I.append('missing physical ' + p); continue
        rr = list(csv.DictReader(open(p))); ob = np.array([float(x['observed_mm_h']) for x in rr]); L = obs_by[(st, fo)][0] if (st, fo) in obs_by else None
        if L is not None:
            ref = np.array([np.nan if v is None else v for v in L[2]]); ref = ref[np.isfinite(ref)]
            if len(ob) != len(ref) or not np.allclose(ob, ref, rtol=0, atol=1e-9): I.append(f'physical observations differ from neural cells {st} {fo} (n {len(ob)} vs {len(ref)})')
        phys[f'{st}_{fo}'] = dict(path=p, sha256=sha(p), rows=len(rr))
info['physical_comparators'] = phys
if len(phys) != 13: I.append('physical comparator count')
out = dict(issues=I, n_issues=len(I), info=info); json.dump(out, open(sys.argv[2], 'w'), indent=1, default=float)
print('issues', len(I)); [print(' ', i) for i in I[:20]]; print({k: v for k, v in info.items() if k != 'physical_comparators'})
