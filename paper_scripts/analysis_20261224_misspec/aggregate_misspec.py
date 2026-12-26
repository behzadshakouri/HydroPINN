"""MISSPEC analysis (MISSPEC_PLAN_20261224.md section 3). Frozen and hashed BEFORE any MISSPEC score is read.
usage: aggregate_misspec.py selftest   -> reproduces known development numbers from the OLD stored dev jobs only (no MISSPEC scores)
       aggregate_misspec.py report     -> misspec_report.txt
Month-block bootstrap, folds pooled, 10,000 replicates, seed 20261224, 95% percentile intervals."""
import os, sys, json, math, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
sys.path.insert(0, HERE); sys.path.insert(0, UP)
SEEDS = [42, 43, 44, 45, 46]
LAM = {('lstm', 'P1'): 1.0, ('lstm', 'P2'): 0.01, ('ffn', 'P1'): 10.0, ('ffn', 'P2'): 1.0}
LEVELS = ['m0.25', 'm0.5', 'cal', 'm2', 'm4']
NB, BSEED = 10000, 20261224
STAGES = {
    'sligo': dict(folds=[2015, 2016, 2017, 2018], runs=f'{HERE}/runs_sligo', old=f'{UP}/dev_runs',
                  old_name=lambda a, v, l, f, s: f'{a}_{"none" if v == "none" else v}_{l:g}_{f}_{s}.json',
                  csv='/home/arash/Dropbox/HydroPINN paper/data/hydropinn_daily_simulation_20261203/daily.csv',
                  par=lambda f: f'{UP}/cpp_folds/physical_{f}/baseline_params.txt'),
    'lr': dict(folds=[2016, 2017, 2018], runs=f'{HERE}/runs_lr', old=f'{UP}/transfer/runs',
               old_name=lambda a, v, l, f, s: f'littleriver_{a}_{"none" if v == "none" else v}_{l:g}_{f}_{s}.json',
               csv=f'{UP}/transfer/littleriver_daily.csv', par=lambda f: f'{UP}/transfer/cpp/physical_littleriver_{f}/baseline_params.txt'),
}


def path(stage, arch, var, tag, lam, fold, seed):
    c = STAGES[stage]
    if var == 'none' or (tag == 'cal' and var in ('P1', 'P2')):
        return f'{c["old"]}/{c["old_name"](arch, var, lam, fold, seed)}'
    return f'{c["runs"]}/{arch}_{var}_{tag}_{lam:g}_{fold}_{seed}.json'


def ens(stage, arch, var, tag, lam, fold):
    P, obs, date, idx = [], None, None, None
    for s in SEEDS:
        d = json.load(open(path(stage, arch, var, tag, lam, fold, s)))
        P.append(np.array(d['pred'])); obs = np.array(d['obs']); date = d['date']; idx = d['idx']
    return dict(obs=obs, pred=np.mean(P, 0), seed_pred=P, date=date, idx=np.array(idx))


def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def lnse(o, p):
    a, b = np.log(o + .01), np.log(p + .01); return 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()
def pbias(o, p): return 100 * (p.sum() - o.sum()) / o.sum()


def cond(stage, arch, var, tag, lam):
    """per-fold ensemble arrays restricted to observed days"""
    out = {}
    for f in STAGES[stage]['folds']:
        e = ens(stage, arch, var, tag, lam, f); m = np.isfinite(e['obs'])
        out[f] = dict(o=e['obs'][m], p=e['pred'][m], d=[e['date'][i] for i in np.where(m)[0]],
                      sd=float(np.std([nse(e['obs'][m], q[m]) for q in e['seed_pred']], ddof=1)))
    return out


def pooled(c):
    o = np.concatenate([c[f]['o'] for f in c]); p = np.concatenate([c[f]['p'] for f in c])
    blk = np.array([int(d[:4]) * 12 + int(d[5:7]) for f in c for d in c[f]['d']])
    return o, p, blk


def blockstats(o, a, b, blk):
    ub = np.unique(blk); S = []
    for k in ub:
        m = blk == k; oo, aa, bb = o[m], a[m], b[m]
        la, lb, lo = np.log(aa + .01), np.log(bb + .01), np.log(oo + .01)
        S.append([m.sum(), oo.sum(), (oo ** 2).sum(), ((oo - aa) ** 2).sum(), ((oo - bb) ** 2).sum(), aa.sum(), bb.sum(),
                  lo.sum(), (lo ** 2).sum(), ((lo - la) ** 2).sum(), ((lo - lb) ** 2).sum()])
    return np.array(S)


def boot_diff(ctrl, pen):
    """penalty minus control; returns point estimates and 95% CI for dNSE, dlogNSE, dPBIAS (folds pooled, month blocks)"""
    o, a, blk = pooled(ctrl); _, b, _ = pooled(pen)
    S = blockstats(o, a, b, blk); nb = len(S)
    def stats(T):
        n, so, soo, sa, sb, pa, pb, sl, sll, ea, eb = T
        sst = soo - so ** 2 / n; lsst = sll - sl ** 2 / n
        return np.array([(1 - sb / sst) - (1 - sa / sst), (1 - eb / lsst) - (1 - ea / lsst), 100 * (pb - pa) / so])
    pt = stats(S.sum(0)); rng = np.random.default_rng(BSEED)
    C = rng.multinomial(nb, np.ones(nb) / nb, size=NB) @ S
    d = np.array([stats(c) for c in C])
    return pt, np.percentile(d, 2.5, axis=0), np.percentile(d, 97.5, axis=0)


def foldmean(c, fn): return float(np.mean([fn(c[f]['o'], c[f]['p']) for f in c]))


def baseline_phys(stage, level):
    """misspecified physical model alone: fold NSE / PBIAS on the scored days (deterministic)"""
    import wb, train_misspec as T, hashlib
    from run_misspec import perturb
    c = STAGES[stage]; T.DAILY = c['csv']; T.DAILY_SHA = hashlib.sha256(open(c['csv'], 'rb').read()).hexdigest()
    D = T.load(); res = {}
    for f in c['folds']:
        p = perturb(wb.load_params(c['par'](f)), level)
        q = wb.simulate(p, D['rain'], D['doy']) / 24.
        e = ens(stage, 'ffn', 'none', 'cal', 0.0, f); m = np.isfinite(e['obs'])
        o = e['obs'][m]; s = q[e['idx']][m]
        res[f] = (nse(o, s), pbias(o, s))
    return res


def selftest():
    for arch, exp_ctrl, exp_pen in (('lstm', 0.789, 0.809), ('ffn', 0.611, 0.806)):
        c = cond('sligo', arch, 'none', 'cal', 0.0); p = cond('sligo', arch, 'P1', 'cal', LAM[(arch, 'P1')])
        a, b = foldmean(c, nse), foldmean(p, nse)
        print(f'{arch}: control {a:.3f} (known {exp_ctrl}) P1 {b:.3f} (known {exp_pen})'); assert abs(a - exp_ctrl) < 6e-4 and abs(b - exp_pen) < 6e-4
    pt, lo, hi = boot_diff(cond('sligo', 'lstm', 'none', 'cal', 0.0), cond('sligo', 'lstm', 'P1', 'cal', 1.0))
    print('bootstrap runs, LSTM P1-control pooled dev folds: dNSE', np.round(pt, 3), np.round(lo, 3), np.round(hi, 3))
    print('SELFTEST OK')


def tag_of(m): return 'cal' if m == 'cal' else m


def report():
    L = []; P = L.append
    P('MISSPEC report (MISSPEC_PLAN_20261224.md). Development folds only; nothing from 2019 on; reserved period untouched.')
    P('Penalty minus lambda=0 control; 5-seed ensemble-mean predictions; paired month-block bootstrap, folds pooled, 10000 reps, seed 20261224, 95% CI.')
    P('m = multiplier on (e0, e1); cal = calibrated (m=1, reused earlier runs; its effect is optimistic because lambda was chosen on these folds); ph = ET phase shifted 182 d.')
    endpoints = {}
    for stage in ('sligo', 'lr'):
        if not os.path.isdir(STAGES[stage]['runs']): continue
        P(f'\n################ stage {stage} ################')
        phys = {lv: baseline_phys(stage, lv) for lv in LEVELS if lv != 'ph'}
        phys['ph'] = baseline_phys(stage, 'ph')
        for arch in ('lstm', 'ffn'):
            ctrl = cond(stage, arch, 'none', 'cal', 0.0)
            for var in ('P1', 'P2'):
                lam = LAM[(arch, var)]
                P(f'\n=== {stage} | {arch} | {var} (lambda {lam:g}) | control fold-mean NSE {foldmean(ctrl, nse):.3f}, logNSE {foldmean(ctrl, lnse):.3f}, PBIAS {foldmean(ctrl, pbias):+.1f}, seed SD {np.mean([ctrl[f]["sd"] for f in ctrl]):.3f}')
                P('level  physModel(NSE,PBIAS fold-mean) | pen NSE logNSE PBIAS seedSD | dNSE [CI] | dlogNSE [CI] | dPBIAS [CI] | folds won')
                rows = {}
                for lv in LEVELS + (['ph'] if (stage == 'sligo' and var == 'P1') else []):
                    try: pen = cond(stage, arch, var, lv, lam)
                    except FileNotFoundError: P(f'{lv:6s} MISSING JOBS'); continue
                    pt, lo, hi = boot_diff(ctrl, pen)
                    won = sum(nse(pen[f]['o'], pen[f]['p']) > nse(ctrl[f]['o'], ctrl[f]['p']) for f in ctrl)
                    ph = phys[lv]; rows[lv] = (pt, lo, hi)
                    P(f'{lv:6s} ({np.mean([ph[f][0] for f in ph]):+.2f},{np.mean([ph[f][1] for f in ph]):+.0f}%) | {foldmean(pen, nse):.3f} {foldmean(pen, lnse):.3f} {foldmean(pen, pbias):+.1f} {np.mean([pen[f]["sd"] for f in pen]):.3f} | '
                      f'{pt[0]:+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}] | {pt[1]:+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}] | {pt[2]:+.1f} [{lo[2]:+.1f},{hi[2]:+.1f}] | {won}/{len(ctrl)}')
                if var == 'P1' and all(k in rows for k in ('m0.5', 'm2')):
                    R = all(rows[k][1][0] > -0.02 for k in ('m0.5', 'm2'))
                    harm = [abs(math.log2(float(k[1:]))) for k in rows if k.startswith('m') and rows[k][2][0] < 0]
                    Hn = min(harm) if harm else None
                    endpoints[(stage, arch)] = (R, Hn)
                    P(f'  ENDPOINT R (factor-2 ET error, lower bound > -0.02 at m=0.5 and m=2): {"ROBUST" if R else "NOT ROBUST"}')
                    P(f'  ENDPOINT H (smallest |log2 m| with CI entirely below zero): {Hn if Hn is not None else "none within the grid"}')
                # volume-bias transmission
                xs, ys = [], []
                for f in ctrl:
                    for lv in LEVELS:
                        try: pen = cond(stage, arch, var, lv, lam)
                        except FileNotFoundError: continue
                        xs.append((f, phys[lv][f][1] - phys['cal'][f][1], pbias(pen[f]['o'], pen[f]['p']) - pbias(ctrl[f]['o'], ctrl[f]['p'])))
                if xs:
                    X = np.array([[a[1], a[2]] for a in xs]); sl = np.polyfit(X[:, 0], X[:, 1], 1)[0]
                    rng = np.random.default_rng(BSEED); fl = sorted(set(a[0] for a in xs)); bs = []
                    for _ in range(2000):
                        ch = rng.choice(fl, len(fl)); Z = np.array([[a[1], a[2]] for f in ch for a in xs if a[0] == f])
                        if Z[:, 0].std() > 0: bs.append(np.polyfit(Z[:, 0], Z[:, 1], 1)[0])
                    P(f'  volume-bias transmission slope (network dPBIAS per unit physical-model dPBIAS; descriptive, {len(xs)} level x fold cells): {sl:+.3f}  fold-cluster 95% [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]')
    if os.path.isdir(STAGES['sligo']['runs']):
        P('\n################ placebo (non-physical storage-head penalty), Sligo development folds ################')
        for arch in ('lstm', 'ffn'):
            ctrl = cond('sligo', arch, 'none', 'cal', 0.0); p1 = cond('sligo', arch, 'P1', 'cal', LAM[(arch, 'P1')])
            P(f'{arch}: control {foldmean(ctrl, nse):.3f} | P1 (m=1, lambda {LAM[(arch, "P1")]:g}) {foldmean(p1, nse):.3f}')
            best = None
            for lam in [0.001, 0.01, 0.1, 1.0, 10.0]:
                try: pl = cond('sligo', arch, 'PL', 'cal', lam)
                except FileNotFoundError: P(f'  placebo lambda {lam:g}: MISSING JOBS'); continue
                sc = foldmean(pl, nse); won = sum(nse(pl[f]['o'], pl[f]['p']) > nse(ctrl[f]['o'], ctrl[f]['p']) for f in ctrl)
                P(f'  placebo lambda {lam:g}: dev mean NSE {sc:.3f}, beats control in {won}/4 folds')
                if best is None or sc > best[1] + 1e-12: best = (lam, sc, pl)
            if best:
                pt, lo, hi = boot_diff(ctrl, best[2]); pt2, lo2, hi2 = boot_diff(best[2], p1)
                P(f'  chosen placebo lambda {best[0]:g}: dev mean {best[1]:.3f}; placebo-control dNSE {pt[0]:+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}]; P1-placebo dNSE {pt2[0]:+.3f} [{lo2[0]:+.3f},{hi2[0]:+.3f}]')
                P(f'  placebo "matches P1" (dev mean within 0.005 of P1): {abs(foldmean(p1, nse) - best[1]) <= 0.005}')
    open(f'{HERE}/misspec_report.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    {'selftest': selftest, 'report': report}[sys.argv[1]]()
