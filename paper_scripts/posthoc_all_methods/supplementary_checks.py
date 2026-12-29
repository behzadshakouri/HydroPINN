"""Supplementary, read-only/fabricated checks requested by Codex (R29-2). Does NOT modify pinned sources or any completed run.
Part A (fabricated, 2 epochs, no research fit): LSTM-P1 combined path, P1 weight 1000 reload, raw-output-before-clip rejection, NaN/Inf/scaler/corruption rejection.
Part B (read-only on saved real bundles): every completed bundle's weights/scalers/config finite and valid, raw network outputs finite BEFORE clipping, schema identities, and clipped==saved predictions.
usage: supplementary_checks.py RESULT_DIR OUT.json"""
import sys, os, json, csv, math, datetime, tempfile, hashlib
import numpy as np, torch
torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import train_rollout as T, wb
R = []; RES = sys.argv[1]
def check(name, ok, detail=''): R.append(dict(name=name, ok=bool(ok), detail=str(detail))); print(('PASS ' if ok else 'FAIL ') + name, detail, flush=True)
def raw_outputs(bundle, daily, idx):
    """raw (unclipped) head-0 outputs in discharge units, rebuilt from rain/dates only; mirrors predict_from_bundle but returns the value before np.maximum(0, .)"""
    c = bundle['config']; rows = list(csv.DictReader(open(daily)))
    rain = np.array([float(r['rain_mm']) for r in rows]); cum = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    def doy(s):
        y, m, d = int(s[:4]), int(s[5:7]), int(s[8:10]); return cum[m-1] + d + (1 if ((y % 4 == 0 and y % 100 != 0) or y % 400 == 0) and m > 2 else 0)
    dd = np.array([doy(r['day_start_utc']) for r in rows]); X = np.zeros((len(rain), 15))
    for k, tau in enumerate(T.TAUS):
        a = math.exp(-1. / tau); acc = 0.
        for i in range(len(rain)): acc = a * acc + (1 - a) * rain[i]; X[i, k] = acc
    for k in range(4): X[:, 9 + k] = X[:, k] ** 2 if c['recipe'] == 'legacy_v1' else np.log1p(X[:, k])
    w = 2 * math.pi * dd / 365.25; X[:, 13] = np.sin(w); X[:, 14] = np.cos(w); rin = np.log1p(rain) if c['recipe'] == 'log1p_v1' else rain
    net = T.Net(c['arch']); net.load_state_dict({k: torch.tensor(v) for k, v in bundle['weights'].items()}); net.eval(); idx = np.asarray(idx)
    if c['arch'] == 'ffn': x = torch.tensor((X[idx] - np.array(c['feature_mean'])) / np.array(c['feature_std']), dtype=torch.float32)
    else:
        o = np.zeros((len(idx), T.SEQ, 3), dtype=np.float32)
        for r, i in enumerate(idx):
            ks = np.arange(i - T.SEQ + 1, i + 1); o[r, :, 0] = (rin[ks] - c['rain_channel_mean']) / c['rain_channel_std']; o[r, :, 1] = X[ks, 13]; o[r, :, 2] = X[ks, 14]
        x = torch.tensor(o)
    with torch.no_grad(): o = net(x)
    return (o[:, 0] * c['target_std'] + c['target_mean']).numpy().astype(np.float64)
def validate_bundle(b, daily=None):
    """returns list of problems"""
    c = b['config']; p = []
    for k, v in b['weights'].items():
        if not np.isfinite(v).all(): p.append('nonfinite weights ' + k)
    for k in ('feature_mean', 'feature_std', 'rain_channel_mean', 'rain_channel_std', 'target_mean', 'target_std'):
        if not np.isfinite(np.asarray(c[k], dtype=float)).all(): p.append('nonfinite scaler ' + k)
    if not (np.asarray(c['feature_std']) > 0).all() or not c['rain_channel_std'] > 0 or not c['target_std'] > 0: p.append('nonpositive scale')
    if c['arch'] not in ('ffn', 'lstm') or c['recipe'] != 'log1p_v1' or c['width'] != 32 or c['seq'] != 90 or c['spin'] != 128: p.append('schema identity')
    return p
# ---- Part A fabricated
tmp = tempfile.mkdtemp(prefix='rollout_sup_'); rng = np.random.default_rng(11); D = f'{tmp}/fab.csv'
d0 = datetime.date(2010, 1, 1); n = (datetime.date(2019, 1, 1) - d0).days; rain = np.where(rng.random(n) < .35, rng.gamma(.8, 6., n), 0.); s = 0.; q = np.zeros(n)
for i in range(n): s = .9 * s + .1 * rain[i]; q[i] = s / 24
with open(D, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['day_start_utc', 'rain_mm', 'q_mm_h'])
    for i in range(n): w.writerow([(d0 + datetime.timedelta(days=i)).isoformat() + 'T00:00:00Z', f'{rain[i]:.6f}', f'{q[i]:.8f}' if i % 40 else ''])
P = wb.load_params('/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec/calib/ny_2018/baseline_params.txt')
def fit(arch, var, lam, ep=2): return T.train_one(arch, var, lam, 2018, 3, cfg_et='curr', params=P, daily=D, recipe='log1p_v1', epochs=ep)
for name, (arch, var, lam) in {'LSTM-P1 (combined path, weight 1)': ('lstm', 'P1', 1.0), 'FFN P1 weight 1000': ('ffn', 'P1', 1000.0), 'FFN P1 weight 100': ('ffn', 'P1', 100.0)}.items():
    r = fit(arch, var, lam); b = r['bundle']
    raw = raw_outputs(b, D, r['idx']); pr = T.predict_from_bundle(b, D, np.array(r['idx']))
    check(f'{name}: raw outputs finite before clipping', np.isfinite(raw).all()); check(f'{name}: clip(raw) equals saved and reloaded predictions bit-exactly', np.array_equal(np.maximum(0., raw), np.array(r['pred'])) and np.array_equal(pr, np.array(r['pred'])))
    check(f'{name}: exported bundle valid', validate_bundle(b) == [], validate_bundle(b)); check(f'{name}: closure finite and P1 term nonzero in log', math.isfinite(r['closure_mm_day']) and r['log'][-1][2] > 0)
    if arch == 'lstm': lb = b
for label, mut in {'NaN weight': lambda b: b['weights'].__setitem__('head.weight', np.where(np.arange(b['weights']['head.weight'].size).reshape(b['weights']['head.weight'].shape) == 0, np.nan, b['weights']['head.weight'])),
                   'Inf weight': lambda b: b['weights'].__setitem__('head.bias', np.full_like(b['weights']['head.bias'], np.inf)),
                   'zero feature scale (LSTM log1p channel)': lambda b: b['config'].__setitem__('rain_channel_std', 0.0),
                   'NaN target scale': lambda b: b['config'].__setitem__('target_std', float('nan')),
                   'wrong recipe key': lambda b: b['config'].__setitem__('recipe', 'legacy_v1')}.items():
    b = {'weights': {k: v.copy() for k, v in lb['weights'].items()}, 'config': json.loads(json.dumps(lb['config']))}; mut(b)
    check(f'corruption rejected by validator: {label}', validate_bundle(b) != [])
b = {'weights': {k: v.copy() for k, v in lb['weights'].items()}, 'config': json.loads(json.dumps(lb['config']))}; b['weights']['head.weight'][0, 0] = np.inf
out = raw_outputs(b, D, [3000]); check('raw-before-clip check detects non-finite raw output that np.maximum would pass on', not np.isfinite(out).all())
# ---- Part B real bundles, read-only
nb = 0; bad = []
for fdir in sorted(os.listdir(RES)):
    fd = f'{RES}/{fdir}'
    if not os.path.exists(f'{fd}/COMPLETION.json') or not os.path.exists(f'{fd}/result.json'): continue
    z = np.load(f'{fd}/bundle/weights.npz'); b = dict(weights={k: z[k] for k in z.files}, config=json.load(open(f'{fd}/bundle/config.json'))); res = json.load(open(f'{fd}/result.json'))
    pb = validate_bundle(b); raw = raw_outputs(b, res['job']['csv'], res['idx']); rawt = raw_outputs(b, res['job']['csv'], res['train_idx'])
    if pb or not np.isfinite(raw).all() or not np.isfinite(rawt).all(): bad.append((fdir, pb, bool(np.isfinite(raw).all()), bool(np.isfinite(rawt).all())))
    elif not (np.array_equal(np.maximum(0., raw), np.array(res['pred'])) and np.array_equal(np.maximum(0., rawt), np.array(res['train_pred']))): bad.append((fdir, 'clipped raw != saved'))
    elif b['config']['fold'] != res['job']['fold'] or b['config']['seed'] != res['job']['seed'] or b['config']['arch'] != res['job']['arch'] or b['config']['lam'] != res['job']['lam'] or b['config']['variant'] != res['job']['variant']: bad.append((fdir, 'config identity'))
    nb += 1
check(f'real bundles ({nb} completed, read-only): finite weights/scalers, raw outputs finite before clipping, clip(raw)==saved, identities', bad == [], bad[:5])
json.dump(dict(checks=R, passed=sum(c['ok'] for c in R), total=len(R), part_A='fabricated data, 2 epochs, no research fit', part_B_real_bundles=nb), open(sys.argv[2], 'w'), indent=1)
print(sum(c['ok'] for c in R), '/', len(R), 'pass'); sys.exit(0 if all(c['ok'] for c in R) else 1)
