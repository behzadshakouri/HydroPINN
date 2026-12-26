"""Supplement figure for the rain-scaled penalty study (C-A1): values from analysis_20261224_misspec/rain_report.txt and rain_cells.json (stored; no recomputation of fits)."""
import sys, os, re, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, v1style
v1style.setup(8.5)
A = '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'
cells = json.load(open(f'{A}/rain_cells.json')); rep = open(f'{A}/rain_report.txt').read().split('\n')
NAMES = {'sligo': 'Sligo Creek', 'lr': 'Little River', 'ny': 'Neversink', 'nc': 'Reddies River'}
CAT = {'sligo': ('#2f80a8', 'o'), 'lr': ('#1a8a78', 's'), 'ny': ('#c9594a', '^'), 'nc': ('#c4903a', 'D')}
pooled = {}; cur = None
for l in rep:
    for st, nm in NAMES.items():
        if l.startswith(nm + ' ('): cur = st
    m = re.match(r'\s+b=([\d.]+|1 \(the calibrated study\))\s+dPBIAS\s+([+-][\d.]+)\s+\[\s*([+-][\d.]+),\s*([+-][\d.]+)\]\s+dNSE\s+([+-][\d.]+)', l)
    if m and cur: b = 1.0 if m.group(1).startswith('1 ') else float(m.group(1)); pooled[(cur, b)] = [float(m.group(i)) for i in (2, 3, 4, 5)]
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={'wspace': 0.42})
a = ax[0]
for st, (c, mk) in CAT.items():
    P = [x for x in cells if x['st'] == st and np.isfinite(x['s'])]
    a.plot([x['s'] for x in P], [x['d'] for x in P], mk, color=c, ms=5, mec='white', mew=0.5, alpha=0.9, label=NAMES[st])
a.set_xscale('log'); a.axhline(0, color=v1style.GREY, lw=0.7); a.axvline(1, color=v1style.GREY, lw=0.7, ls='--'); a.set_xlabel('index $s_b$'); a.set_ylabel('volume bias added by the penalty (points)'); a.set_title('a  Fold-level shifts', loc='left', fontweight='bold', fontsize=9); a.legend(fontsize=6.5, loc='upper right')
for k, (key, lab) in enumerate(((0, 'b  Pooled volume-bias shift (points)'), (3, 'c  Pooled NSE change'))):
    b = ax[k + 1]
    for st, (c, mk) in CAT.items():
        bs = [0.5, 1.0, 1.5, 2.0]; y = [pooled[(st, x)][0 if key == 0 else 3] for x in bs]; b.plot(bs, y, '-' + mk, color=c, lw=1.1, ms=5, mfc='white', mew=1.0)
        if key == 0: b.fill_between(bs, [pooled[(st, x)][1] for x in bs], [pooled[(st, x)][2] for x in bs], color=c, alpha=0.12, lw=0)
    b.axhline(0, color=v1style.GREY, lw=0.7); b.set_xlabel('rain multiplier $b$ seen by the penalty'); b.set_xticks([0.5, 1, 1.5, 2]); b.set_title(lab, loc='left', fontweight='bold', fontsize=9)
fig.savefig('fig_rain.pdf', bbox_inches='tight'); fig.savefig('fig_rain.png', dpi=170, bbox_inches='tight'); print('ok', len(pooled))
