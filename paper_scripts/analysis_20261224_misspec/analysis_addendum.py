"""MISSPEC analysis addendum (MISSPEC_PLAN_AMENDMENTS.md, amendments A1-A4, A8, A10 outputs). Frozen and hashed BEFORE any MISSPEC score is read.
The frozen aggregate_misspec.py is imported and left unchanged; its month-block intervals are printed next to the two-level ones.
usage: analysis_addendum.py selftest | report      (selftest touches OLD stored dev jobs only)
Definitions: dNSE etc. are POOLED over folds (one NSE on the concatenated scored days), penalty minus lambda=0 control, 5-seed ensemble means.
Two-level bootstrap: resample seeds (with replacement, paired between arms) and calendar-month blocks; 10,000 replicates, seed 20261224."""
import os, sys, json, math, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import aggregate_misspec as A
NB, BSEED = 10000, 20261224
FRESH = [47, 48, 49, 50, 51]
ADDON = f'{HERE}/runs_addon'
MARGIN_NSE, MARGIN_PB = 0.02, 5.0


def seedfile(src, stage, arch, var, tag, lam, fold, seed):
    if src == 'addon': return f'{ADDON}/{arch}_{var}_{tag}_{lam:g}_{fold}_{seed}.json'
    return A.path(stage, arch, var, tag, lam, fold, seed)


def load(src, stage, arch, var, tag, lam, seeds):
    """pooled arrays: o (N), P (S,N) seed predictions, blk (N) month block, fold (N); only observed days"""
    O, PP, B, FO = [], [], [], []
    for f in A.STAGES[stage]['folds']:
        ps = []
        for s in seeds:
            d = json.load(open(seedfile(src, stage, arch, var, tag, lam, f, s))); ps.append(np.array(d['pred'])); obs = np.array(d['obs']); date = d['date']
        m = np.isfinite(obs); O.append(obs[m]); PP.append(np.array(ps)[:, m])
        B.append(np.array([int(date[i][:4]) * 12 + int(date[i][5:7]) for i in np.where(m)[0]])); FO.append(np.full(m.sum(), f))
    return dict(o=np.concatenate(O), P=np.concatenate(PP, axis=1), blk=np.concatenate(B), fold=np.concatenate(FO))


def boot2(c, p, nrep=NB, seed=BSEED):
    """penalty p minus control c; returns point, 2.5%, 97.5% for [dNSE, dlogNSE, dPBIAS] and one-sided p(dNSE >= 0)"""
    o = c['o']; blk = c['blk']; ub, b = np.unique(blk, return_inverse=True); nb = len(ub); S = c['P'].shape[0]
    assert p['P'].shape[0] == S and np.array_equal(o, p['o']) and np.array_equal(blk, p['blk'])
    lo = np.log(o + .01); rng = np.random.default_rng(seed)
    def stats(w, ec, ep):
        n = w.sum(); so = (w * o).sum(); soo = (w * o * o).sum(); sst = soo - so ** 2 / n
        sl = (w * lo).sum(); sll = (w * lo * lo).sum(); lsst = sll - sl ** 2 / n
        la, lb = np.log(ec + .01), np.log(ep + .01)
        return np.array([((w * (o - ec) ** 2).sum() - (w * (o - ep) ** 2).sum()) / sst,
                         ((w * (lo - la) ** 2).sum() - (w * (lo - lb) ** 2).sum()) / lsst, 100 * ((w * ep).sum() - (w * ec).sum()) / so])
    pt = stats(np.ones(len(o)), c['P'].mean(0), p['P'].mean(0))
    C = rng.multinomial(nb, np.ones(nb) / nb, size=nrep); SI = rng.integers(0, S, size=(nrep, S)); out = np.empty((nrep, 3))
    for r in range(nrep):
        out[r] = stats(C[r][b].astype(float), c['P'][SI[r]].mean(0), p['P'][SI[r]].mean(0))
    return pt, np.percentile(out, 2.5, axis=0), np.percentile(out, 97.5, axis=0), float((out[:, 0] >= 0).mean())


def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()


def single_seed_median(c):
    """median over seeds of the fold-mean NSE of the single-seed prediction"""
    folds = np.unique(c['fold'])
    return float(np.median([np.mean([nse(c['o'][c['fold'] == f], c['P'][s][c['fold'] == f]) for f in folds]) for s in range(c['P'].shape[0])]))


def seed_sd_ratio(c, p):
    """median over folds of SD(control seed NSE) / SD(penalty seed NSE)"""
    r = []
    for f in np.unique(c['fold']):
        m = c['fold'] == f; a = [nse(c['o'][m], c['P'][s][m]) for s in range(c['P'].shape[0])]; b = [nse(p['o'][m], p['P'][s][m]) for s in range(p['P'].shape[0])]
        r.append(np.std(a, ddof=1) / max(np.std(b, ddof=1), 1e-12))
    return float(np.median(r))


def sindex(stage, fold, tag):
    """capacity-to-demand ratio s = m * mean(ET demand law on fit window) / (mean P - mean Q); calibrated parameters of the fold"""
    import wb, train_misspec as T, hashlib
    from run_misspec import perturb
    c = A.STAGES[stage]; T.DAILY = c['csv']; T.DAILY_SHA = hashlib.sha256(open(c['csv'], 'rb').read()).hexdigest(); D = T.load()
    p = perturb(wb.load_params(c['par'](fold)), 'cal' if tag == 'cal' else tag)
    fit = np.array([i for i in range(128, len(D['rain'])) if D['year'][i] <= fold - 1 and np.isfinite(D['q'][i])])
    etc = np.maximum(p[3] + p[4] * np.cos(wb.CS * (D['doy'][fit] - p[5])), 0).mean()
    return float(etc / (D['rain'][fit].mean() - D['q'][fit].mean() * 24))


def outcome_nse(lo, hi):
    if lo > -MARGIN_NSE: return 'ROBUST (lower bound > -0.02)'
    if hi < 0: return 'HARMED (upper bound < 0)'
    return 'INCONCLUSIVE'


def outcome_pb(lo, hi):
    if lo >= -MARGIN_PB and hi <= MARGIN_PB: return 'VOLUME-NEUTRAL (CI within +-5 pp)'
    if lo > MARGIN_PB: return 'VOLUME-BIASED UP (lower bound > +5 pp)'
    if hi < -MARGIN_PB: return 'VOLUME-BIASED DOWN (upper bound < -5 pp)'
    return 'INCONCLUSIVE'


def holm(ps, alpha=0.05):
    order = np.argsort(ps); k = len(ps); rej = [False] * k
    for i, j in enumerate(order):
        if ps[j] <= alpha / (k - i): rej[j] = True
        else: break
    return rej


def selftest():
    s42 = [42, 43, 44, 45, 46]
    c = load('main', 'sligo', 'lstm', 'none', 'cal', 0.0, s42); p = load('main', 'sligo', 'lstm', 'P1', 'cal', 1.0, s42)
    pt, lo, hi, pv = boot2(c, p, nrep=2000)
    fc = A.cond('sligo', 'lstm', 'none', 'cal', 0.0); fp = A.cond('sligo', 'lstm', 'P1', 'cal', 1.0); fpt, flo, fhi = A.boot_diff(fc, fp)
    print('two-level dNSE', np.round(pt, 4), np.round(lo, 3), np.round(hi, 3), 'p', pv); print('frozen month-block dNSE', np.round(fpt, 4), np.round(flo, 3), np.round(fhi, 3))
    assert np.allclose(pt, fpt, atol=1e-9) and lo[0] <= pt[0] <= hi[0]
    print('single-seed medians (control, P1):', round(single_seed_median(c), 3), round(single_seed_median(p), 3), '| seed SD ratio', round(seed_sd_ratio(c, p), 2))
    print('s index Sligo 2015-2018 (calibrated):', [round(sindex('sligo', f, 'cal'), 2) for f in A.STAGES['sligo']['folds']], 'm* = 1/s =', [round(1 / sindex('sligo', f, 'cal'), 2) for f in A.STAGES['sligo']['folds']])
    print('holm test:', holm([0.001, 0.2, 0.03, 0.9])); print('SELFTEST OK')


def report():
    L = []; P = L.append
    P('MISSPEC addendum report (amendments A1-A4, A8). Development folds only; nothing from 2019 on; reserved period untouched.')
    P('dNSE/dlogNSE/dPBIAS: POOLED over folds, penalty minus lambda=0 control, 5-seed ensemble, two-level bootstrap (seeds x month blocks), 10000 reps, seed 20261224.')
    P('Outcome rules (pre-specified in the amendment file): NSE margin 0.02, PBIAS margin 5 pp; FFN results are DESCRIPTIVE (unstable control, very wide intervals); Holm over the 8 arch x level harm tests uses p(dNSE>=0).')
    s42 = [42, 43, 44, 45, 46]; harm_rows = []
    for stage in ('sligo', 'lr'):
        if not os.path.isdir(A.STAGES[stage]['runs']): continue
        levels = A.LEVELS + (['ph'] if stage == 'sligo' else [])
        P(f'\n################ stage {stage} ################')
        P('capacity-to-demand index s = m*mean(ET demand)/(P-Q), per fold (m*=1/s: below m* the penalty cannot close the balance):')
        for lv in A.LEVELS:
            P(f'  level {lv:6s}: ' + ' '.join(f'{sindex(stage, f, lv):.2f}' for f in A.STAGES[stage]['folds']))
        for arch in ('lstm', 'ffn'):
            ctrl = load('main', stage, arch, 'none', 'cal', 0.0, s42)
            for var in ('P1', 'P2'):
                lam = A.LAM[(arch, var)]; desc = ' (DESCRIPTIVE ONLY)' if arch == 'ffn' else ''
                P(f'\n=== {stage} | {arch} | {var} | lambda {lam:g}{desc} | single-seed median fold-NSE: control {single_seed_median(ctrl):.3f}')
                P('level  s(fold mean) | dNSE [two-level CI] (frozen month-block CI) | dlogNSE [CI] | dPBIAS [CI] | seedSD ctrl/pen | NSE outcome | volume outcome | single-seed median pen')
                for lv in levels:
                    try: pen = load('main', stage, arch, var, lv, lam, s42)
                    except FileNotFoundError: P(f'{lv:6s} MISSING JOBS'); continue
                    pt, lo, hi, pv = boot2(ctrl, pen)
                    mb = A.boot_diff(A.cond(stage, arch, 'none', 'cal', 0.0), A.cond(stage, arch, var, lv, lam))
                    sv = np.mean([sindex(stage, f, lv if lv != 'cal' else 'cal') for f in A.STAGES[stage]['folds']]) if lv != 'ph' else float('nan')
                    P(f'{lv:6s} {sv:5.2f} | {pt[0]:+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}] ({mb[1][0]:+.3f},{mb[2][0]:+.3f}) | {pt[1]:+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}] | {pt[2]:+.1f} [{lo[2]:+.1f},{hi[2]:+.1f}] | {seed_sd_ratio(ctrl, pen):.2f} | {outcome_nse(lo[0], hi[0])} | {outcome_pb(lo[2], hi[2])} | {single_seed_median(pen):.3f}')
                    if var == 'P1' and lv.startswith('m'): harm_rows.append((stage, arch, lv, pv))
    if harm_rows:
        for stage in ('sligo', 'lr'):
            rows = [r for r in harm_rows if r[0] == stage]
            if not rows: continue
            rej = holm([r[3] for r in rows])
            P(f'\n--- Holm over {len(rows)} P1 harm tests ({stage}; p = fraction of replicates with dNSE >= 0; reject at family alpha 0.05) ---')
            for r, j in zip(rows, rej): P(f'  {r[1]:4s} {r[2]:6s} p={r[3]:.4f} {"HARM CONFIRMED" if j else "not confirmed"}' + ('  (FFN descriptive)' if r[1] == 'ffn' else ''))
    # A8 diagnostics from job logs (no decisions)
    if os.path.isdir(A.STAGES['sligo']['runs']):
        P('\n--- A8 diagnostics, Sligo: mean over folds and seeds of the LAST logged [data loss, penalty] and closure (mm/day, at the job\'s own parameters) ---')
        for arch in ('lstm', 'ffn'):
            for var in ('P1', 'P2'):
                for lv in A.LEVELS + (['ph'] if var == 'P1' else []):
                    vals = []
                    for f in A.STAGES['sligo']['folds']:
                        for s in s42:
                            try: d = json.load(open(A.path('sligo', arch, var, lv, A.LAM[(arch, var)], f, s)))
                            except FileNotFoundError: continue
                            vals.append((d['log'][-1][1], d['log'][-1][2], d['closure_mm_day']))
                    if vals: v = np.mean(vals, 0); P(f'  {arch} {var} {lv:6s}: data {v[0]:.4f} penalty {v[1]:.5f} closure {v[2]:.3f}  (n={len(vals)})')
        for arch in ('lstm', 'ffn'):
            for lam in (0.001, 0.01, 0.1, 1.0, 10.0):
                vals = []
                for f in A.STAGES['sligo']['folds']:
                    for s in s42:
                        try: d = json.load(open(A.path('sligo', arch, 'PL', 'cal', lam, f, s)))
                        except FileNotFoundError: continue
                        vals.append((d['log'][-1][1], d['log'][-1][2]))
                if vals: v = np.mean(vals, 0); P(f'  placebo(head) {arch} lambda {lam:g}: data {v[0]:.4f} final placebo penalty {v[1]:.6f} (n={len(vals)})')
    # add-on stage (A4, A5, A6)
    if os.path.isdir(ADDON):
        P('\n################ add-on stage (A4 fresh seeds, A5 head-scale and negative control, A6 Q-coupled placebo), Sligo dev folds ################')
        for arch in ('lstm', 'ffn'):
            lam = A.LAM[(arch, 'P1')]; desc = ' (DESCRIPTIVE ONLY)' if arch == 'ffn' else ''
            c42 = load('main', 'sligo', arch, 'none', 'cal', 0.0, s42); p42 = load('main', 'sligo', arch, 'P1', 'cal', lam, s42)
            try:
                cf = load('addon', 'sligo', arch, 'none', 'cal', 0.0, FRESH); pf = load('addon', 'sligo', arch, 'P1', 'cal', lam, FRESH)
                a = boot2(c42, p42); b = boot2(cf, pf)
                P(f'A4 {arch}{desc}: P1(m=1)-control, seeds 42-46 (lambda was chosen on these): dNSE {a[0][0]:+.3f} [{a[1][0]:+.3f},{a[2][0]:+.3f}] dPBIAS {a[0][2]:+.1f} | FRESH seeds 47-51: dNSE {b[0][0]:+.3f} [{b[1][0]:+.3f},{b[2][0]:+.3f}] dPBIAS {b[0][2]:+.1f} [{b[1][2]:+.1f},{b[2][2]:+.1f}]')
            except FileNotFoundError: P(f'A4 {arch}: MISSING JOBS')
            try:
                ps = load('addon', 'sligo', arch, 'PS', 'cal', lam, s42); a = boot2(c42, ps); b = boot2(ps, p42)
                P(f'A6 {arch}{desc}: Q-coupled placebo (rain rolled 173 d) - control: dNSE {a[0][0]:+.3f} [{a[1][0]:+.3f},{a[2][0]:+.3f}] dPBIAS {a[0][2]:+.1f} [{a[1][2]:+.1f},{a[2][2]:+.1f}];  P1 - placebo: dNSE {b[0][0]:+.3f} [{b[1][0]:+.3f},{b[2][0]:+.3f}] dPBIAS {b[0][2]:+.1f} [{b[1][2]:+.1f},{b[2][2]:+.1f}]')
            except FileNotFoundError: P(f'A6 {arch}: MISSING JOBS')
        c42 = load('main', 'sligo', 'ffn', 'none', 'cal', 0.0, s42)
        for lv in ('m0.5', 'm2'):
            try:
                fs = load('addon', 'sligo', 'ffn', 'P1', lv + 'fs', 10.0, s42); pp = load('main', 'sligo', 'ffn', 'P1', lv, 10.0, s42); a = boot2(c42, fs); b = boot2(c42, pp); d = boot2(pp, fs)
                P(f'A5a ffn (DESCRIPTIVE ONLY) {lv}: fixed head scales - control dNSE {a[0][0]:+.3f} [{a[1][0]:+.3f},{a[2][0]:+.3f}] dPBIAS {a[0][2]:+.1f} | perturbed head scales - control dNSE {b[0][0]:+.3f} [{b[1][0]:+.3f},{b[2][0]:+.3f}] dPBIAS {b[0][2]:+.1f} | fixed - perturbed dNSE {d[0][0]:+.3f} [{d[1][0]:+.3f},{d[2][0]:+.3f}]')
            except FileNotFoundError: P(f'A5a ffn {lv}: MISSING JOBS')
        try:
            kf = load('addon', 'sligo', 'ffn', 'P1', 'kf0.5', 10.0, s42); p42 = load('main', 'sligo', 'ffn', 'P1', 'cal', 10.0, s42); a = boot2(p42, kf)
            P(f'A5b ffn (DESCRIPTIVE ONLY) negative control kf x 0.5 (unused by P1) minus P1(m=1), same seeds: dNSE {a[0][0]:+.3f} [{a[1][0]:+.3f},{a[2][0]:+.3f}] dPBIAS {a[0][2]:+.1f} [{a[1][2]:+.1f},{a[2][2]:+.1f}]  (expected about 0 if only the head-scale confound and noise act)')
        except FileNotFoundError: P('A5b ffn: MISSING JOBS')
        P('A10: failed add-on jobs: ' + str(len(glob.glob(f'{ADDON}/*.FAILED'))))
    open(f'{HERE}/misspec_addendum_report.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    {'selftest': selftest, 'report': report}[sys.argv[1]]()
