"""POST HOC, descriptive (not among the written B-A1 predictions): extra summaries of camels_cells.json for the text. No fits."""
import json, numpy as np
c = json.load(open('camels_cells.json')); out = []
for L in (0.5, 1.0, 2.0):
    d = np.array([x['d'] for x in c if x['lev'] == L]); s = np.array([x['s'] for x in c if x['lev'] == L])
    out.append(f'level {L}: n={len(d)}, s range {s.min():.2f}-{s.max():.2f}, median d {np.median(d):+.1f}, IQR [{np.percentile(d,25):+.1f}, {np.percentile(d,75):+.1f}], share d>0 {100*(d>0).mean():.0f} %, share d>10 {100*(d>10).mean():.0f} %')
s = np.array([x['s'] for x in c]); d = np.array([x['d'] for x in c]); dn = np.array([x['dnse'] for x in c])
for lab, m in (('s<1', s < 1), ('1<=s<1.5', (s >= 1) & (s < 1.5)), ('s>=1.5', s >= 1.5)):
    out.append(f'{lab}: n={m.sum()}, median d {np.median(d[m]):+.1f}, median dNSE {np.median(dn[m]):+.3f}, share dNSE<-0.05 {100*(dn[m]<-0.05).mean():.0f} %')
u = [x for x in c if x['lev'] == 0.5]; 
out.append(f'level 0.5 uncorrected: median d {np.median([x["d"] for x in u]):+.1f}; capacity-aware: median d {np.median([x["d_ca"] for x in u]):+.1f}, share |d_ca| <= 10: {100*np.mean([abs(x["d_ca"])<=10 for x in u]):.0f} %, share d_ca > d: {100*np.mean([x["d_ca"]>x["d"] for x in u]):.0f} %')
out.append(f'level 0.5 dNSE uncorrected median {np.median([x["dnse"] for x in u]):+.3f}, capacity-aware {np.median([x["dnse_ca"] for x in u]):+.3f}; share dNSE < -0.05: {100*np.mean([x["dnse"]<-0.05 for x in u]):.0f} % -> {100*np.mean([x["dnse_ca"]<-0.05 for x in u]):.0f} %')
kk = np.array([x['kappa'] for x in u]); out.append(f'kappa at 0.5: median {np.median(kk):.2f}, range {kk.min():.2f}-{kk.max():.2f}')
from scipy.stats import spearmanr
out.append('Spearman by level: ' + ', '.join(f'{L}: {spearmanr([x["s"] for x in c if x["lev"]==L],[x["d"] for x in c if x["lev"]==L]).correlation:+.2f}' for L in (0.5, 1.0, 2.0)))
open('camels_extra_report.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
