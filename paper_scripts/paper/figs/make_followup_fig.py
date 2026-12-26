"""T5: follow-up analyses figure. Values copied from analysis_20261224_misspec/next_report.txt and misspec_pinn_report.txt (frozen reports); no recomputation."""
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v1style
v1style.setup(7.5)
OK = ['#2f80a8', '#c9594a', '#1a8a78', '#7a5aa6', '#c4903a']
fig = plt.figure(figsize=(7.2, 5.4)); gs = fig.add_gridspec(2, 6, hspace=0.5, wspace=1.2)
a = fig.add_subplot(gs[0, :4])
cats = ['Sligo\nm=0.25', 'Sligo\nm=0.5', 'Little R.\nm=0.25', 'Little R.\nm=0.5', 'Neversink\nm=0.5', 'Reddies\nm=0.5']
unc = [(53.6, 44.7, 64.7), (33.0, 24.9, 42.1), (12.9, 5.8, 23.7), (9.5, 2.3, 19.2), (8.6, 1.0, 16.4), (34.4, 25.8, 44.2)]
cor = [(8.5, 2.6, 13.9), (8.5, 2.6, 13.9), (6.4, 0.3, 14.6), (6.4, 0.3, 14.6), (1.2, -5.4, 8.3), (4.9, -5.7, 14.6)]
x = np.arange(6); w = 0.36
for j, (d, c, lab) in enumerate(((unc, '#aab4bc', 'penalty on mis-scaled ET'), (cor, OK[2], 'corrected (index set to 1.5)'))):
    v = np.array(d); a.bar(x + (j - 0.5) * w, v[:, 0], w, color=c, label=lab, edgecolor='k', lw=0.3); a.errorbar(x + (j - 0.5) * w, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', ecolor='k', lw=0.6, capsize=1.5)
a.axhline(0, color='k', lw=0.5); a.set_xticks(x); a.set_xticklabels(cats, fontsize=6.2); a.set_ylabel('$\\Delta$PBIAS vs. penalty-free LSTM, points'); a.legend(fontsize=6, frameon=False)
a.set_title('(a) Correcting the evapotranspiration level (Sligo: one corrected condition)', fontsize=7.5, loc='left')
b = fig.add_subplot(gs[0, 4:]); names = ['Physical\npenalty', 'Flow-coupled\nplacebo', 'Head-only\nplacebo']; v = np.array([(0.116, 0.031, 0.269), (-0.024, -0.127, 0.126), (-0.002, -0.070, 0.070)])
b.bar(range(3), v[:, 0], 0.6, color=[OK[2], '#9A9A9A', '#9A9A9A'], edgecolor='k', lw=0.3); b.errorbar(range(3), v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', ecolor='k', lw=0.6, capsize=1.5)
b.axhline(0, color='k', lw=0.5); b.set_xticks(range(3)); b.set_xticklabels(names, fontsize=6); b.set_ylabel('$\\Delta$NSE vs. penalty-free LSTM'); b.set_title('(b) Neversink placebo test', fontsize=7.5, loc='left')
c1 = fig.add_subplot(gs[1, :3]); c2 = fig.add_subplot(gs[1, 3:])
sets = {('LSTM', 'Sligo'): ([1, 10, 100], [(0.016, -0.010, 0.049), (-0.007, -0.070, 0.066), (-0.430, -0.568, -0.322)], [(8.8, 2.1, 15.0), (25.7, 14.8, 35.9), (69.2, 52.7, 87.5)], OK[0], '-'),
        ('LSTM', 'Little River'): ([1, 10, 100], [(0.009, -0.023, 0.063), (-0.041, -0.092, 0.025), (-0.229, -0.378, -0.119)], [(2.7, -4.1, 10.8), (6.2, -3.2, 18.6), (20.3, 5.2, 42.5)], OK[0], '--'),
        ('FFN', 'Sligo'): ([10, 100, 1000], [(0.297, 0.066, 0.877), (0.239, -0.008, 0.794), (-0.072, -0.345, 0.493)], [(5.1, -8.8, 15.6), (31.5, 16.1, 44.3), (49.9, 31.6, 66.3)], OK[4], '-'),
        ('FFN', 'Little River'): ([10, 100, 1000], [(0.062, -0.030, 0.170), (0.006, -0.125, 0.131), (-0.027, -0.178, 0.102)], [(4.8, -7.6, 18.0), (14.4, -0.8, 32.9), (18.9, 2.3, 39.6)], OK[4], '--')}
for (arch, st), (xs, dn, dp, col, ls) in sets.items():
    for ax_, d in ((c1, dn), (c2, dp)):
        d = np.array(d); ax_.errorbar(np.array(xs) * (1.0 if st == 'Sligo' else 1.06), d[:, 0], yerr=[d[:, 0] - d[:, 1], d[:, 2] - d[:, 0]], color=col, ls=ls, marker='o', ms=3.5, lw=0.9, capsize=1.5, elinewidth=0.5, label=f'{arch}, {st}')
for ax_, yl in ((c1, '$\\Delta$NSE vs. penalty-free network'), (c2, '$\\Delta$PBIAS vs. penalty-free network, points')):
    ax_.set_xscale('log'); ax_.axhline(0, color='k', lw=0.5); ax_.set_xlabel('penalty weight $\\lambda$'); ax_.set_ylabel(yl)
c1.set_title('(c) NSE against penalty weight', fontsize=7.5, loc='left'); c2.set_title('(d) Volume bias against penalty weight (FFN descriptive)', fontsize=7.5, loc='left'); c2.legend(fontsize=5.8, frameon=False, loc='upper left')
fig.savefig('fig_followup.pdf', bbox_inches='tight'); fig.savefig('fig_followup.png', dpi=170, bbox_inches='tight'); print('ok')
