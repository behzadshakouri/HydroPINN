"""A4 trainer: PILSTM-style Q-pull toward the calibrated water balance (PILSTM_ARM_PLAN_20261223.md).
Copy of train_arm.train_one (frozen, hash-pinned) with one change: the loss is (1-lam)*MSE(Q,Qobs) + lam*MSE(Q,Qsim) (standardised).
lam = 0 takes exactly the A2 code path (no extra RNG use), so it reproduces A2 bitwise."""
import os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_arm as T, wb


def train_one(lam, fold, seed, epochs=None):
    torch.set_num_threads(1)
    arch = 'lstm'
    D = T.load(); rain, q, year, dd, X = D['rain'], D['q'], D['year'], D['doy'], D['X']
    n = len(rain)
    fitidx = np.array([i for i in range(T.SPIN, n) if year[i] <= fold - 1 and np.isfinite(q[i])])
    p = wb.load_params(f'{T.A}/analysis_20261223_pinn_loss/cpp_folds/physical_{fold}/baseline_params.txt')
    rm = rain[fitidx].mean(); rs = max(rain[fitidx].std(), 1e-9)
    qm = q[fitidx].mean(); qs = q[fitidx].std()
    qsim = wb.simulate(p, rain, dd) / 24.                       # mm/h
    qsim_std = torch.tensor((qsim[fitidx] - qm) / qs, dtype=torch.float32)
    def feats(idx):
        idx = np.asarray(idx)
        out = np.zeros((len(idx), T.SEQ, 3), dtype=np.float32)
        for r, i in enumerate(idx):
            ks = np.arange(i - T.SEQ + 1, i + 1)
            out[r, :, 0] = (rain[ks] - rm) / rs; out[r, :, 1] = X[ks, 13]; out[r, :, 2] = X[ks, 14]
        return torch.tensor(out)
    xf = feats(fitidx)
    yf = torch.tensor((q[fitidx] - qm) / qs, dtype=torch.float32)
    torch.manual_seed(seed)
    net = T.Net(arch)
    opt = torch.optim.Adam(net.parameters(), lr=T.LR, weight_decay=T.WD)
    ne = epochs or T.EPOCHS[arch]
    net.train(); N = len(fitidx); log = []
    for e in range(ne):
        perm = torch.randperm(N); tl = tp = 0.; nb = 0
        for s in range(0, N, T.BATCH):
            id_ = perm[s:s + T.BATCH]
            opt.zero_grad()
            o1 = net(xf[id_]); ld = torch.nn.functional.mse_loss(o1[:, 0], yf[id_])
            if lam > 0:
                lp = torch.nn.functional.mse_loss(o1[:, 0], qsim_std[id_])
                loss = (1. - lam) * ld + lam * lp; tp += float(lp)
            else:
                loss = ld
            if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
            loss.backward(); opt.step(); tl += ld.item(); nb += 1
        if e % 25 == 0 or e == ne - 1: log.append((e, tl / nb, tp / nb))
    net.eval()
    pi = np.array([i for i in range(T.SPIN, n) if year[i] == fold])
    with torch.no_grad():
        o = net(feats(pi)); pred = np.maximum(0., (o[:, 0] * qs + qm).numpy().astype(np.float64))
    return dict(idx=pi.tolist(), pred=pred.tolist(), log=log, obs=q[pi].tolist(), date=[D['date'][i] for i in pi])
