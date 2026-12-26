"""G-A1 analysis: P1 minus lambda=0 control per gauge, architecture and ET multiplier; two-level bootstrap of analysis_addendum (seeds x month blocks, 10,000 reps).
FFN is descriptive only (control unstable). Written and frozen BEFORE any gauge score is read."""
import sys, json, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import analysis_addendum as AD, run_gauges as RG
def L(g, arch, var, tag, lam):
    O, PP, B, FO = [], [], [], []
    for f in RG.FOLDS:
        ps = []
        for s in RG.SEEDS:
            d = json.load(open(RG.fname((g, arch, var, lam, f, s, tag)))); ps.append(np.array(d['pred'])); obs = np.array(d['obs']); date = d['date']
        m = np.isfinite(obs); O.append(obs[m]); PP.append(np.array(ps)[:, m]); B.append(np.array([int(date[i][:4]) * 12 + int(date[i][5:7]) for i in np.where(m)[0]])); FO.append(np.full(m.sum(), f))
    return dict(o=np.concatenate(O), P=np.concatenate(PP, axis=1), blk=np.concatenate(B), fold=np.concatenate(FO))
out = []
for g in RG.G:
    for arch in ('lstm', 'ffn'):
        c = L(g, arch, 'none', 'cal', 0.0); lam = RG.LAM[arch]
        out.append(f'\n=== {g} {arch.upper()}  P1 (lambda {lam:g}) minus lambda=0 control {"[DESCRIPTIVE ONLY]" if arch == "ffn" else ""} ===')
        out.append('control single-seed median fold-NSE %.3f' % AD.single_seed_median(c))
        for tag in ('m0.5', 'cal', 'm2'):
            p = L(g, arch, 'P1', tag, lam); pt, lo, hi, p1 = AD.boot2(c, p)
            out.append(f'ET {tag:5s}: dNSE {pt[0]:+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}]  dlogNSE {pt[1]:+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}]  dPBIAS {pt[2]:+.1f} [{lo[2]:+.1f},{hi[2]:+.1f}]  seedSD ratio {AD.seed_sd_ratio(c, p):.1f}  single-seed median NSE {AD.single_seed_median(p):.3f}')
open('gauges_report.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
