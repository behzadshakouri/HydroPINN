"""B-A1 report (post-run): checks B1-B5 of amendment B-A1 on the selected basins. Cell = basin x fold x ET level (0.5, 1, 2); d = PBIAS(P1, 3-seed ensemble) - PBIAS(control, same seeds), points; s = capacity-to-demand index (s_camels.json, fit window, computed before the fits).
Basin-cluster bootstrap: 10,000 resamples of basins, seed 20261225. Stored runs only; nothing from 2019 on. usage: /tmp/agu-f5-voice-env/bin/python -I b_report.py"""
import sys, json, numpy as np
sys.path.insert(0, '.')
from scipy.stats import spearmanr
import run_camels as RC
S = RC.SEEDS; rows = json.load(open('s_camels.json')); sel = json.load(open(f'{RC.W}/selected_partial.json'))
def load(b, tag, var, lam, fo):
    P = []
    for s in S:
        d = json.load(open(RC.fname((b, 'lstm', var, lam, fo, s, tag)))); o = np.array(d['obs']); m = np.isfinite(o); P.append(np.array(d['pred'])[m])
    return o[m], np.mean(P, 0)
def pb(o, p): return 100 * (p.sum() - o.sum()) / o.sum()
def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
cells = []
for r in rows:
    b, fo = r['basin'], r['fold']; oc, pc = load(b, 'cal', 'none', 0.0, fo)
    for lev, tag, si in ((0.5, 'm0.5', 0), (1.0, 'cal', 1), (2.0, 'm2', 2)):
        o, p = load(b, tag, 'P1', 1.0, fo); c = dict(basin=b, fold=fo, lev=lev, s=r['s'][si], d=pb(o, p) - pb(oc, pc), dnse=nse(o, p) - nse(oc, pc))
        if lev == 0.5:
            o2, p2 = load(b, 'ca_m0.5', 'P1', 1.0, fo); c['d_ca'] = pb(o2, p2) - pb(oc, pc); c['dnse_ca'] = nse(o2, p2) - nse(oc, pc); c['kappa'] = r['kappa_m0_5']
        cells.append(c)
s = np.array([c['s'] for c in cells]); d = np.array([c['d'] for c in cells]); fin = np.isfinite(s)
rho = spearmanr(s[fin], d[fin]).correlation
rng = np.random.default_rng(20261225); bas = sorted(set(c['basin'] for c in cells)); idx = {b: [i for i, c in enumerate(cells) if c['basin'] == b] for b in bas}; bs = []
for _ in range(10000):
    ii = np.concatenate([idx[bas[k]] for k in rng.integers(0, len(bas), len(bas))]); bs.append(spearmanr(s[ii], d[ii]).correlation)
lo, hi = np.nanpercentile(bs, [2.5, 97.5])
lowc = d[s < 1]; hic = d[s >= 1.5]
out = [f'B-A1 report: {len(sel)} basins, {len(cells)} cells (basin x fold x level)', f'B1 Spearman(s, d) = {rho:+.2f}, 95 % basin-cluster interval [{lo:+.2f}, {hi:+.2f}]; predicted <= -0.40 with upper end < 0: {rho <= -0.40 and hi < 0}',
       f'B2 median d for s < 1: {np.median(lowc):+.1f} (n={len(lowc)}; predicted >= +5: {np.median(lowc) >= 5}); median d for s >= 1.5: {np.median(hic):+.1f} (n={len(hic)}; predicted within +-5: {abs(np.median(hic)) <= 5})',
       f'B3 share of cells with s < 1 and d > 0: {100 * (lowc > 0).mean():.0f} % (predicted >= 70 %: {(lowc > 0).mean() >= 0.7})']
unc = [c for c in cells if c['lev'] == 0.5 and c['s'] < 1.5]
mu = np.median([abs(c['d']) for c in unc]); mc = np.median([abs(c['d_ca']) for c in unc])
out.append(f'B4 cells at level 0.5 with s < 1.5 (n={len(unc)}): median |d| uncorrected {mu:.1f}, capacity-aware {mc:.1f}; predicted corrected <= half: {mc <= 0.5 * mu}')
dn = np.array([c['dnse'] for c in cells]); out.append(f'B5 median dNSE all cells {np.median(dn):+.3f}; share of cells with dNSE < -0.05: {100 * (dn < -0.05).mean():.0f} %; by level: ' + ', '.join(f'{L}: median {np.median([c["dnse"] for c in cells if c["lev"] == L]):+.3f}' for L in (0.5, 1.0, 2.0)))
out.append('Median d by level: ' + ', '.join(f'{L}: {np.median([c["d"] for c in cells if c["lev"] == L]):+.1f}' for L in (0.5, 1.0, 2.0)))
out.append('Per-basin median d at level 0.5: ' + ' '.join(f'{b}:{np.median([c["d"] for c in cells if c["basin"] == b and c["lev"] == 0.5]):+.0f}' for b in bas))
open('camels_report.txt', 'w').write('\n'.join(out) + '\n'); json.dump(cells, open('camels_cells.json', 'w')); print('\n'.join(out))
