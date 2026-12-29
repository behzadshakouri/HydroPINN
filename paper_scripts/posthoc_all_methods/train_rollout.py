"""ROLLOUT (all methods, all watersheds; Behzad 2026-12-27/29 instruction): copy of analysis_20261224_misspec/train_misspec2.py (frozen, untouched) with three additions only:
(1) recipe: legacy_v1 reproduces the original inputs exactly; log1p_v1 replaces the four squared short-memory rain filters of the FFN by log1p(filter) and the standardised rain channel of the LSTM by standardised log1p(rain) (TRAIN-only mean/std); seasonal channels, all other inputs, architecture, optimiser, epochs, loss and scalers of the other channels are unchanged;
(2) the csv/sha of the catchment is an argument; (3) the trained weights, scalers and parameters are returned for export and the fit-window (TRAIN) predictions are returned.
Physical rain and the P term of the P1 residual are never transformed.
"""
import csv, math, json, os, sys, time, hashlib
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import wb

A = '/home/arash/Dropbox/HydroPINN paper'
DAILY = f'{A}/data/hydropinn_daily_simulation_20261203/daily.csv'
DAILY_SHA = 'c0f4d7d64213dafee58e4285c7ed0a18f404b415033933d5b7ea8e68f48ea7e9'
SPIN, SEQ, WIDTH, BATCH, LR, WD = 128, 90, 32, 128, 2e-3, 1e-4
EPOCHS = {'lstm': 150, 'ffn': 600}
TAUS = [.5, 1, 2, 4, 8, 16, 32, 64, 128]


def load(daily=None, recipe='legacy_v1'):
    daily = daily or DAILY
    rows = list(csv.DictReader(open(daily)))
    cum = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    def doy(s):
        y, m, d = int(s[:4]), int(s[5:7]), int(s[8:10])
        return cum[m-1] + d + (1 if ((y % 4 == 0 and y % 100 != 0) or y % 400 == 0) and m > 2 else 0)
    rain = np.array([float(r['rain_mm']) for r in rows])
    q = np.array([float(r['q_mm_h']) if r['q_mm_h'] != '' else np.nan for r in rows])
    year = np.array([int(r['day_start_utc'][:4]) for r in rows])
    dd = np.array([doy(r['day_start_utc']) for r in rows])
    date = [r['day_start_utc'][:10] for r in rows]
    if not np.isfinite(rain).all() or (rain < 0).any(): raise ValueError('invalid rain (non-finite or negative)')
    n = len(rain); X = np.zeros((n, 15))
    for k, tau in enumerate(TAUS):
        a = math.exp(-1. / tau); acc = 0.
        for i in range(n):
            acc = a * acc + (1 - a) * rain[i]; X[i, k] = acc
    for k in range(4):
        if recipe == 'legacy_v1': X[:, 9 + k] = X[:, k] ** 2
        elif recipe == 'log1p_v1': X[:, 9 + k] = np.log1p(X[:, k])
        else: raise ValueError(recipe)
    if not np.isfinite(X).all(): raise ValueError('nonfinite features')
    w = 2 * math.pi * dd / 365.25
    X[:, 13] = np.sin(w); X[:, 14] = np.cos(w)
    return dict(rain=rain, q=q, year=year, doy=dd, date=date, X=X)


class Net(torch.nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.arch = arch
        if arch == 'ffn':
            self.trunk = torch.nn.Sequential(torch.nn.Linear(15, WIDTH), torch.nn.SiLU(), torch.nn.Linear(WIDTH, WIDTH), torch.nn.SiLU())
        else:
            self.rnn = torch.nn.LSTM(3, WIDTH, batch_first=True)
        self.head = torch.nn.Linear(WIDTH, 4)

    def forward(self, x):
        if self.arch == 'ffn':
            h = self.trunk(x)
        else:
            o, _ = self.rnn(x); h = o[:, -1]
        return self.head(h)


def train_one(arch, variant, lam, fold, seed, cfg_et='curr', params=None, score_years=None, epochs=None, scale_params=None, placebo_shift=0, daily=None, daily_sha=None, recipe='legacy_v1'):
    """variant in {'none','P1','P2'}; fold = scored year Y (fit on years <= Y-1). Returns dict with predictions (mm/h) for score_years."""
    torch.set_num_threads(1)
    if daily_sha is not None: assert hashlib.sha256(open(daily or DAILY, 'rb').read()).hexdigest() == daily_sha, 'daily file changed'
    D = load(daily, recipe); rain, q, year, dd, X = D['rain'], D['q'], D['year'], D['doy'], D['X']
    fit_end = fold - 1
    n = len(rain)
    fitidx = np.array([i for i in range(SPIN, n) if year[i] <= fit_end and np.isfinite(q[i])])
    assert len(fitidx) >= 800
    p = params if params is not None else wb.load_params(f'{A}/analysis_20261223_pinn_loss/cpp_folds/physical_{fold}/baseline_params.txt')
    # scalers from the fit window only (population std as the C++ code)
    mu = X[fitidx].mean(0); sd = np.maximum(X[fitidx].std(0), 1e-9)
    rin = np.log1p(rain) if recipe == 'log1p_v1' else rain            # LSTM rain channel only; the physical rain below is never transformed
    rm = rin[fitidx].mean(); rs = max(rin[fitidx].std(), 1e-9)
    qm = q[fitidx].mean(); qs = q[fitidx].std()
    sigma = 24. * qs                                   # physics-residual normaliser (mm/day)
    # state-head scales from the calibrated baseline simulation on the fit window (rain only + fit-window parameters)
    _, S_sim, F_sim, G_sim, _ = wb.simulate(p if scale_params is None else scale_params, rain, dd, True)
    sF = max(F_sim[fitidx].std(), 1e-3); sG = max(G_sim[fitidx].std(), 1e-3)
    C = p[1]
    def feats(idx):
        idx = np.asarray(idx)
        if arch == 'ffn':
            return torch.tensor((X[idx] - mu) / sd, dtype=torch.float32)
        out = np.zeros((len(idx), SEQ, 3), dtype=np.float32)
        for r, i in enumerate(idx):
            ks = np.arange(i - SEQ + 1, i + 1)
            out[r, :, 0] = (rin[ks] - rm) / rs; out[r, :, 1] = X[ks, 13]; out[r, :, 2] = X[ks, 14]
        return torch.tensor(out)
    xf = feats(fitidx); xp = feats(fitidx - 1) if variant != 'none' else None
    yf = torch.tensor((q[fitidx] - qm) / qs, dtype=torch.float32)
    Pt = torch.tensor(rain[fitidx], dtype=torch.float32)
    if variant == 'PS': Pt = torch.roll(Pt, int(placebo_shift))   # rain of the fit window only, rolled in time: same marginal statistics, no causal link to Q
    dt_ = torch.tensor(dd[fitidx].astype(np.float32))
    pT = [float(v) for v in p]
    torch.manual_seed(seed)
    net = Net(arch)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    ne = epochs or EPOCHS[arch]
    def unpack(o):
        qh = (o[:, 0] * qs + qm) * 24.                 # mm/day
        S = C * torch.sigmoid(o[:, 1]); F = sF * torch.nn.functional.softplus(o[:, 2]); G = sG * torch.nn.functional.softplus(o[:, 3])
        return qh, S, F, G
    net.train(); N = len(fitidx); log = []
    for e in range(ne):
        perm = torch.randperm(N); tl = tp = 0.; nb = 0
        for s in range(0, N, BATCH):
            id_ = perm[s:s + BATCH]
            opt.zero_grad()
            o1 = net(xf[id_]); ld = torch.nn.functional.mse_loss(o1[:, 0], yf[id_])
            lp = torch.zeros(())
            if variant != 'none' and lam > 0:
                o0 = net(xp[id_])
                _, S0, F0, G0 = unpack(o0); qh, S1, F1, G1 = unpack(o1)
                qh = torch.relu(qh)
                if variant == 'PS':
                    r = wb.residual_P1(pT, S0, F0, G0, S1, F1, G1, qh, Pt[id_], dt_[id_], cfg_et)
                    lp = (r ** 2).mean() / sigma ** 2
                elif variant == 'PL':
                    lp = (((S1 - S0) / C) ** 2 + ((F1 - F0) / sF) ** 2 + ((G1 - G0) / sG) ** 2).mean()
                elif variant == 'P1':
                    r = wb.residual_P1(pT, S0, F0, G0, S1, F1, G1, qh, Pt[id_], dt_[id_], cfg_et)
                    lp = (r ** 2).mean() / sigma ** 2
                else:
                    r = wb.residual_P2(pT, S0, F0, G0, S1, F1, G1, qh, Pt[id_], dt_[id_])
                    lp = ((r ** 2).mean(0) / sigma ** 2).sum()
            loss = ld + lam * lp
            if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
            loss.backward(); opt.step(); tl += ld.item(); tp += float(lp); nb += 1
        if e % 25 == 0 or e == ne - 1: log.append((e, tl / nb, tp / nb))
    net.eval()
    sy = score_years if score_years is not None else [fold]
    pi = np.array([i for i in range(SPIN, n) if year[i] in sy])
    with torch.no_grad():
        o = net(feats(pi)); pred = np.maximum(0., (o[:, 0] * qs + qm).numpy().astype(np.float64))
        # closure on the scored days (uses heads of day t-1 and t) -- meaningful only when lam > 0
        o0 = net(feats(pi - 1)); _, S0, F0, G0 = unpack(o0); qh, S1, F1, G1 = unpack(o)
        r1 = wb.residual_P1(pT, S0, F0, G0, S1, F1, G1, torch.relu(qh), torch.tensor(rain[pi], dtype=torch.float32), torch.tensor(dd[pi].astype(np.float32)), cfg_et)
        closure = float(r1.abs().mean())
    ti = fitidx
    with torch.no_grad():
        tpred = np.maximum(0., (net(feats(ti))[:, 0] * qs + qm).numpy().astype(np.float64))
    bundle = dict(weights={k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
                  config=dict(arch=arch, recipe=recipe, variant=variant, lam=lam, fold=fold, seed=seed, cfg_et=cfg_et, width=WIDTH, seq=SEQ, spin=SPIN,
                              feature_mean=mu.tolist(), feature_std=sd.tolist(), rain_channel_mean=float(rm), rain_channel_std=float(rs),
                              target_mean=float(qm), target_std=float(qs), params=pT, daily_sha256=hashlib.sha256(open(daily or DAILY, 'rb').read()).hexdigest(), input_sha256=input_hash(daily or DAILY)))
    return dict(idx=pi.tolist(), pred=pred.tolist(), log=log, closure_mm_day=closure,
                obs=q[pi].tolist(), date=[D['date'][i] for i in pi],
                train_idx=ti.tolist(), train_pred=tpred.tolist(), train_obs=q[ti].tolist(), bundle=bundle)


def scores(obs, pred):
    obs = np.asarray(obs); pred = np.asarray(pred); m = np.isfinite(obs)
    o, p = obs[m], pred[m]
    sse = ((o - p) ** 2).sum(); sst = ((o - o.mean()) ** 2).sum()
    nse = 1 - sse / sst; pb = 100 * (p.sum() - o.sum()) / o.sum()
    lo, lp = np.log(o + 0.01), np.log(p + 0.01)
    lnse = 1 - ((lo - lp) ** 2).sum() / ((lo - lo.mean()) ** 2).sum()
    r = np.corrcoef(o, p)[0, 1]; kge = 1 - math.sqrt((r - 1) ** 2 + (p.std() / o.std() - 1) ** 2 + (p.mean() / o.mean() - 1) ** 2)
    return dict(nse=nse, lnse=lnse, kge=kge, pbias=pb, n=int(m.sum()))


def input_hash(daily):
    """hash of the date and rain columns only (the target column is not part of the inference input)"""
    rows = list(csv.DictReader(open(daily)))
    return hashlib.sha256('\n'.join(r['day_start_utc'] + ',' + r['rain_mm'] for r in rows).encode()).hexdigest()


def predict_from_bundle(bundle, daily, idx):
    """Target-free inference from exported weights/scalers/config: rebuilds features from raw rain and dates only (discharge column is never read)."""
    cfgb = bundle['config']; arch = cfgb['arch']; recipe = cfgb['recipe']
    rows = list(csv.DictReader(open(daily)))
    assert input_hash(daily) == cfgb['input_sha256'], 'rain/date input differs from the one used in training'
    cum = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    def doy(s):
        y, m, d = int(s[:4]), int(s[5:7]), int(s[8:10])
        return cum[m-1] + d + (1 if ((y % 4 == 0 and y % 100 != 0) or y % 400 == 0) and m > 2 else 0)
    rain = np.array([float(r['rain_mm']) for r in rows]); dd = np.array([doy(r['day_start_utc']) for r in rows]); n = len(rain)
    X = np.zeros((n, 15))
    for k, tau in enumerate(TAUS):
        a = math.exp(-1. / tau); acc = 0.
        for i in range(n):
            acc = a * acc + (1 - a) * rain[i]; X[i, k] = acc
    for k in range(4):
        X[:, 9 + k] = X[:, k] ** 2 if recipe == 'legacy_v1' else np.log1p(X[:, k])
    w = 2 * math.pi * dd / 365.25; X[:, 13] = np.sin(w); X[:, 14] = np.cos(w)
    rin = np.log1p(rain) if recipe == 'log1p_v1' else rain
    net = Net(arch); net.load_state_dict({k: torch.tensor(v) for k, v in bundle['weights'].items()}); net.eval()
    idx = np.asarray(idx)
    if arch == 'ffn':
        x = torch.tensor((X[idx] - np.array(cfgb['feature_mean'])) / np.array(cfgb['feature_std']), dtype=torch.float32)
    else:
        out = np.zeros((len(idx), SEQ, 3), dtype=np.float32)
        for r, i in enumerate(idx):
            ks = np.arange(i - SEQ + 1, i + 1)
            out[r, :, 0] = (rin[ks] - cfgb['rain_channel_mean']) / cfgb['rain_channel_std']; out[r, :, 1] = X[ks, 13]; out[r, :, 2] = X[ks, 14]
        x = torch.tensor(out)
    with torch.no_grad():
        o = net(x)
    return np.maximum(0., (o[:, 0] * cfgb['target_std'] + cfgb['target_mean']).numpy().astype(np.float64))
