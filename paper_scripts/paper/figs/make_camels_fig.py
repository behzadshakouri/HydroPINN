"""Figure for the 30-basin test (B-A1): from analysis_20261224_misspec/camels_cells.json (stored; no fits)."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, v1style
from scipy.stats import spearmanr
v1style.setup(8.5)
c = json.load(open('/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec/camels_cells.json'))
LC = {0.5: ('#c9594a', '^'), 1.0: ('#2f80a8', 'o'), 2.0: ('#1a8a78', 's')}; LAB = {0.5: 'evapotranspiration x0.5', 1.0: 'calibrated', 2.0: 'evapotranspiration x2'}
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={'wspace': 0.42})
a = ax[0]
for L, (col, mk) in LC.items():
    P = [x for x in c if x['lev'] == L]; a.plot([x['s'] for x in P], [x['d'] for x in P], mk, color=col, ms=4, mec='white', mew=0.4, alpha=0.85, label=LAB[L])
a.set_xscale('log'); a.axhline(0, color=v1style.GREY, lw=0.7); a.axvline(1, color=v1style.GREY, lw=0.7, ls='--'); a.axvline(1.5, color=v1style.GREY, lw=0.7, ls=':')
rho = spearmanr([x['s'] for x in c], [x['d'] for x in c]).correlation; a.text(0.97, 0.97, f'Spearman {rho:+.2f}\n270 cells', transform=a.transAxes, ha='right', va='top', fontsize=7)
a.set_xlabel('capacity-to-demand index $s$'); a.set_ylabel('volume bias added by the penalty (points)'); a.set_title('a  Shift against the index', loc='left', fontweight='bold', fontsize=9); a.legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)
b = ax[1]; u = [x for x in c if x['lev'] == 0.5]
for x in u: b.plot([x['d'], x['d_ca']], [x['s'], x['s']], '-', color='#c5ccd2', lw=0.6, zorder=1)
b.plot([x['d'] for x in u], [x['s'] for x in u], '^', color='#c9594a', ms=4, mec='white', mew=0.4, label='penalty on mis-scaled model', zorder=3); b.plot([x['d_ca'] for x in u], [x['s'] for x in u], 'o', color='#1a8a78', ms=4, mec='white', mew=0.4, label='after the correction', zorder=3)
b.axvline(0, color=v1style.GREY, lw=0.7); b.set_xlabel('volume bias added (points)'); b.set_ylabel('index $s$ of the mis-scaled model'); b.set_title('b  Correction at x0.5', loc='left', fontweight='bold', fontsize=9); b.legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.2))
d = ax[2]
for L, (col, mk) in LC.items():
    P = [x for x in c if x['lev'] == L]; d.plot([x['s'] for x in P], [x['dnse'] for x in P], mk, color=col, ms=4, mec='white', mew=0.4, alpha=0.85)
d.set_xscale('log'); d.axhline(0, color=v1style.GREY, lw=0.7); d.axvline(1, color=v1style.GREY, lw=0.7, ls='--'); d.set_xlabel('capacity-to-demand index $s$'); d.set_ylabel('NSE change'); d.set_title('c  NSE change', loc='left', fontweight='bold', fontsize=9)
fig.savefig('fig_camels.pdf', bbox_inches='tight'); fig.savefig('fig_camels.png', dpi=170, bbox_inches='tight'); print('ok')
