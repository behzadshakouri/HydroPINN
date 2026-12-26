"""Analysis of amendment P-A1 (physics-weight dose-response, FFN, lambda 0/10/100/1000). Reuses the frozen analysis_addendum functions. Descriptive only (FFN). Run once."""
import sys, json, numpy as np
sys.path.insert(0, '.')
import analysis_addendum as AD, aggregate_misspec as A
S = [42, 43, 44, 45, 46]
def L(stage, lam):
    if lam == 0: return AD.load('main', stage, 'ffn', 'none', 'cal', 0.0, S)
    if lam == 10: return AD.load('main', stage, 'ffn', 'P1', 'cal', 10.0, S)
    # runs_pinn files: {stage}_ffn_P1_{lam}_{fold}_{seed}.json  -> reuse load by temporarily mapping path
    import analysis_addendum as m
    orig = m.seedfile
    m.seedfile = lambda src, st, arch, var, tag, l, fold, seed: f'runs_pinn/{st}_ffn_P1_{l:g}_{fold}_{seed}.json'
    try: return m.load('x', stage, 'ffn', 'P1', 'cal', lam, S)
    finally: m.seedfile = orig
out = []
for stage in ('sligo', 'lr'):
    c = L(stage, 0); p10 = L(stage, 10); out.append(f'\n=== {stage} FFN physics-weight dose-response (pooled over folds; 5-seed ensemble; two-level bootstrap; DESCRIPTIVE ONLY) ===')
    out.append(f'single-seed median fold-NSE: lambda0 {AD.single_seed_median(c):.3f}')
    for lam in (10, 100, 1000):
        p = L(stage, lam); a = AD.boot2(c, p); line = f'lambda {lam:5g}: vs lambda0 dNSE {a[0][0]:+.3f} [{a[1][0]:+.3f},{a[2][0]:+.3f}]  dPBIAS {a[0][2]:+.1f} [{a[1][2]:+.1f},{a[2][2]:+.1f}]  seedSD ratio(ctrl/pen) {AD.seed_sd_ratio(c, p):.1f}  single-seed median {AD.single_seed_median(p):.3f}'
        if lam != 10: b = AD.boot2(p10, p); line += f'  | vs lambda10 dNSE {b[0][0]:+.3f} [{b[1][0]:+.3f},{b[2][0]:+.3f}] dPBIAS {b[0][2]:+.1f} [{b[1][2]:+.1f},{b[2][2]:+.1f}]'
        out.append(line)
open('misspec_pinn_report.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
