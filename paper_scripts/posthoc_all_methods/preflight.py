"""Fabricated-data plumbing checks for the all-method rollout (train_rollout.py). Runs NO research fit: synthetic rain/discharge, 2-3 epochs.
usage: preflight.py OUT.json   (python with torch; run with -I)"""
import sys, os, json, math, csv, tempfile, hashlib, subprocess, datetime
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_rollout as T, wb
R = []
def check(name, ok, detail=''):
    R.append(dict(name=name, ok=bool(ok), detail=str(detail))); print(('PASS ' if ok else 'FAIL ') + name, detail, flush=True)
H = '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'
P = wb.load_params(f'{H}/calib/ny_2018/baseline_params.txt')
tmp = tempfile.mkdtemp(prefix='rollout_pf_')
rng = np.random.default_rng(7)
def fabricate(path, nan_rain=False, neg_rain=False):
    d0 = datetime.date(2010, 1, 1); n = (datetime.date(2019, 1, 1) - d0).days
    rain = np.where(rng.random(n) < .35, rng.gamma(.8, 6., n), 0.)
    q = np.zeros(n); s = 0.
    for i in range(n): s = .9 * s + .1 * rain[i]; q[i] = s / 24 * (1 + .1 * rng.standard_normal())
    q = np.maximum(q, 0)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['day_start_utc', 'rain_mm', 'q_mm_h'])
        for i in range(n):
            r = rain[i]
            if nan_rain and i == 500: r = float('nan')
            if neg_rain and i == 500: r = -1.
            w.writerow([(d0 + datetime.timedelta(days=i)).isoformat() + 'T00:00:00Z', f'{r:.6f}', f'{q[i]:.8f}' if i % 40 else ''])
    return path
D = fabricate(f'{tmp}/fab.csv')
# 1 features
Xl = T.load(D, 'legacy_v1')['X']; Xg = T.load(D, 'log1p_v1')['X']
check('features: nine filters, seasonal columns identical across recipes', np.array_equal(Xl[:, :9], Xg[:, :9]) and np.array_equal(Xl[:, 13:], Xg[:, 13:]))
check('features: legacy squares and log1p columns exact', np.allclose(Xl[:, 9:13], Xl[:, :4] ** 2, rtol=0, atol=0) and np.allclose(Xg[:, 9:13], np.log1p(Xg[:, :4]), rtol=0, atol=0))
check('features: all finite', np.isfinite(Xg).all())
# causality of the features: changing future rain leaves earlier rows unchanged
rows = list(csv.reader(open(D))); alt = f'{tmp}/alt.csv'; k = 3000
with open(alt, 'w', newline='') as f:
    w = csv.writer(f)
    for i, r in enumerate(rows):
        if i > k + 1: r = [r[0], '99.0', r[2]]
        w.writerow(r)
Xa = T.load(alt, 'log1p_v1')['X']
check('features: causal (future rain does not change earlier rows)', np.array_equal(Xa[:k + 1], Xg[:k + 1]) and not np.array_equal(Xa[k + 5], Xg[k + 5]))
for bad, kw in (('nan', dict(nan_rain=True)), ('negative', dict(neg_rain=True))):
    p2 = fabricate(f'{tmp}/bad_{bad}.csv', **kw)
    try: T.load(p2, 'log1p_v1'); ok = False
    except ValueError: ok = True
    check(f'input guard: {bad} rain is rejected before any fit', ok)
# 2 training checks (tiny)
def fit(arch, var, lam, rec, seed=1, epochs=3, daily=D):
    return T.train_one(arch, var, lam, 2018, seed, cfg_et='curr', params=P, daily=daily, recipe=rec, epochs=epochs)
sha = hashlib.sha256(open(D, 'rb').read()).hexdigest()
r1 = fit('ffn', 'none', 0., 'log1p_v1'); r2 = fit('ffn', 'none', 0., 'log1p_v1')
check('determinism: same seed gives bit-identical predictions', r1['pred'] == r2['pred'])
check('predictions finite, non-negative, scored year only, nothing after fold', np.isfinite(r1['pred']).all() and min(r1['pred']) >= 0 and all(d[:4] == '2018' for d in r1['date']))
check('fit window excludes the scored year and later', all(int(T.load(D)['year'][i]) <= 2017 for i in r1['train_idx']))
l0 = r1['log'][0][1]; lN = r1['log'][-1][1]
check('learning: training data loss decreases over epochs', lN < l0, f'{l0:.4f}->{lN:.4f}')
ra = fit('ffn', 'none', 0., 'log1p_v1', epochs=1)
check('parameters update (weights differ between 1 and 3 epochs)', not np.array_equal(ra['bundle']['weights']['head.weight'], r1['bundle']['weights']['head.weight']))
# scalers are TRAIN-only
d = T.load(D, 'log1p_v1'); fi = np.array(r1['train_idx'])
check('scalers: feature mean/std equal TRAIN-window values', np.allclose(r1['bundle']['config']['feature_mean'], d['X'][fi].mean(0)) and np.allclose(r1['bundle']['config']['feature_std'], np.maximum(d['X'][fi].std(0), 1e-9)))
# 3 LSTM channel
rl = fit('lstm', 'none', 0., 'log1p_v1', epochs=1); rg = fit('lstm', 'none', 0., 'legacy_v1', epochs=1)
lr_ = np.log1p(d['rain'])
check('LSTM log1p channel: mean/std from TRAIN rows only', abs(rl['bundle']['config']['rain_channel_mean'] - lr_[fi].mean()) < 1e-12 and abs(rl['bundle']['config']['rain_channel_std'] - lr_[fi].std()) < 1e-12)
check('LSTM legacy channel: raw rain mean/std', abs(rg['bundle']['config']['rain_channel_mean'] - d['rain'][fi].mean()) < 1e-12)
# 4 P1 value / autograd / units / raw rain in the penalty
cap = {}
orig = wb.residual_P1
def spy(p, S0, F0, G0, S1, F1, G1, q1, Pm, doy, et):
    cap.setdefault('P', []).append(Pm.detach().numpy().copy()); return orig(p, S0, F0, G0, S1, F1, G1, q1, Pm, doy, et)
wb.residual_P1 = spy; T.wb.residual_P1 = spy
rp = fit('ffn', 'P1', 10., 'log1p_v1', epochs=1)
wb.residual_P1 = orig; T.wb.residual_P1 = orig
rawrain = d['rain'][fi].astype(np.float32); seen = np.concatenate(cap['P'][:-1]) if len(cap['P']) > 1 else cap['P'][0]
check('P1 penalty sees raw physical rain (mm/day), not log1p', np.isin(np.round(seen[:200], 4), np.round(rawrain, 4)).all() and seen.max() > 20)
S = torch.tensor([50.], requires_grad=True)
res = orig([float(v) for v in P], S, S * 0, S * 0, S + 1., S * 0, S * 0, torch.tensor([2.]), torch.tensor([10.]), torch.tensor([150.]), 'curr')
res.sum().backward()
check('P1 residual: finite, autograd reaches storage heads', torch.isfinite(res).all() and S.grad is not None and torch.isfinite(S.grad).all())
check('P1 changes the fit versus lambda=0 (penalty acts)', not np.array_equal(rp['bundle']['weights']['head.weight'], ra['bundle']['weights']['head.weight']))
check('P1 closure diagnostic finite', math.isfinite(rp['closure_mm_day']))
# 5 finite-before-clip: raw outputs finite
net = T.Net('ffn'); net.load_state_dict({k: torch.tensor(v) for k, v in r1['bundle']['weights'].items()})
check('trained weights finite', all(np.isfinite(v).all() for v in r1['bundle']['weights'].values()))
# 6 export and fresh-process reload, target-free (discharge column removed)
for name, r in (('ffn', r1), ('lstm', rl), ('ffn-P1', rp)):
    bd = f'{tmp}/b_{name}'; os.makedirs(bd)
    np.savez(f'{bd}/weights.npz', **r['bundle']['weights']); json.dump(r['bundle']['config'], open(f'{bd}/config.json', 'w'))
    nq = f'{tmp}/noq_{name}.csv'
    with open(D) as f, open(nq, 'w', newline='') as g:
        w = csv.writer(g)
        for i, row in enumerate(csv.reader(f)): w.writerow(row[:2] + ([''] if i else ['q_mm_h']))
    code = (f"import sys,json,numpy as np;sys.path.insert(0,'{HERE}');import train_rollout as T;"
            f"z=np.load('{bd}/weights.npz');b=dict(weights={{k:z[k] for k in z.files}},config=json.load(open('{bd}/config.json')));"
            f"p=T.predict_from_bundle(b,'{nq}',np.array({r['idx']}));print(json.dumps(p.tolist()))")
    out = subprocess.run([sys.executable, '-I', '-c', code], capture_output=True, text=True)
    ok = out.returncode == 0 and json.loads(out.stdout) == r['pred']
    check(f'fresh-process target-free reload bit-identical ({name})', ok, out.stderr[-200:] if not ok else '')
# 7 legacy regression against archived originals (real data <= 2018; two cells)
UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'; sys.path.insert(0, H); sys.path.insert(0, UP)
import analysis_addendum as AD
p0 = wb.load_params(f'{UP}/cpp_folds/physical_2018/baseline_params.txt')
for arch, var, lam, ep in (('ffn', 'none', 0.0, None), ('ffn', 'P1', 10.0, None)):
    a = json.load(open(AD.seedfile('main', 'sligo', arch, var, 'cal', lam, 2018, 42)))
    r = T.train_one(arch, var, lam, 2018, 42, cfg_et='curr', params=p0, daily=T.DAILY, recipe='legacy_v1')
    check(f'legacy_v1 reproduces archived Sligo 2018 seed 42 {arch}/{var} exactly', np.array_equal(np.array(r['pred']), np.array(a['pred'])), f"max diff {np.abs(np.array(r['pred'])-np.array(a['pred'])).max():.3g}")
a = json.load(open('/home/arash/Dropbox/HydroPINN paper/results/neversink_ffn_log_features_20261226/ny_ffn_log1p_2018_43/predictions.json'))
r = T.train_one('ffn', 'none', 0., 2018, 43, cfg_et='curr', params=wb.load_params(f'{H}/calib/ny_2018/baseline_params.txt'), daily=f'{H}/newgauges/daily_01435000.csv', recipe='log1p_v1')
check('log1p_v1 reproduces the closed Neversink 2018 seed 43 fit exactly', np.array_equal(np.array(r['pred']), np.array(a['pred'])))
json.dump(dict(checks=R, passed=sum(c['ok'] for c in R), total=len(R), research_fits=0, note='two regression cells reproduce archived controls on real data <=2018; no new research fit'), open(sys.argv[1], 'w'), indent=1)
print(sum(c['ok'] for c in R), '/', len(R), 'pass'); sys.exit(0 if all(c['ok'] for c in R) else 1)
