"""Results figures from STORED runs only (T2-T4): hydrographs, one-to-one, Taylor + bias, flow-duration and error share, for the five methods and the calibrated process model
at Sligo Creek (folds 2015-2018) and Little River (2016-2018), calibrated ET, five-seed ensembles. No fits; nothing from 2019 on."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, csv, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
A = '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'; UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
S = [42, 43, 44, 45, 46]; FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018]}
import v1style; from v1style import M, COL, MK, LS, INK, GREY, GRID; v1style.setup()
def path(st, m, f, s):
    d = {'FFN': f'{UP}/dev_runs/ffn_none_0_{f}_{s}.json', 'LSTM': f'{UP}/dev_runs/lstm_none_0_{f}_{s}.json', 'FFN-PINN': f'{UP}/dev_runs/ffn_P1_10_{f}_{s}.json', 'LSTM-PINN': f'{UP}/dev_runs/lstm_P1_1_{f}_{s}.json', 'PINN': f'{A}/runs_pinn/{st}_ffn_P1_100_{f}_{s}.json'}
    if st == 'lr':
        d.update({'FFN': f'{A}/../analysis_20261223_pinn_loss/dev_runs/x'})
    return d[m]
def lrpath(m, f, s):   # Little River stored locations (as read by aggregate_misspec.STAGES['lr'])
    import aggregate_misspec as G
    var = {'FFN': ('ffn', 'none', 0.0), 'LSTM': ('lstm', 'none', 0.0), 'FFN-PINN': ('ffn', 'P1', 10.0), 'LSTM-PINN': ('lstm', 'P1', 1.0)}
    if m == 'PINN': return f'{A}/runs_pinn/lr_ffn_P1_100_{f}_{s}.json'
    a, v, l = var[m]; return G.path('lr', a, v, 'cal', l, f, s)
sys.path.insert(0, A); sys.path.insert(0, UP)
def load(st):
    out = {}
    for m in M[1:]:
        P = []; O = []; D = []
        for f in FOLDS[st]:
            ps = []
            for s in S:
                p = lrpath(m, f, s) if st == 'lr' else path(st, m, f, s); d = json.load(open(p)); ps.append(np.array(d['pred']))
            obs = np.array(d['obs']); ok = np.isfinite(obs); P.append(np.array(ps)[:, ok]); O.append(obs[ok]); D += [d['date'][i] for i in np.where(ok)[0]]
        out[m] = (np.concatenate(O), np.concatenate(P, axis=1), np.array(D))
    # process model
    O, P, D = [], [], []
    for f in FOLDS[st]:
        p = f'{UP}/cpp_folds/physical_{f}/predictions.csv' if st == 'sligo' else f'{UP}/transfer/cpp/physical_littleriver_{f}/predictions.csv'
        r = list(csv.DictReader(open(p))); O += [float(x['observed_mm_h']) for x in r]; P += [float(x['predicted_mm_h']) for x in r]; D += [x['date'] for x in r]
    out['Process model'] = (np.array(O), np.array(P)[None, :], np.array(D))
    ref = out['LSTM'][2]
    for m in M: assert len(out[m][2]) == len(ref) and (out[m][2] == ref).all(), (st, m)
    return out
def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def pb(o, p): return 100 * (p - o).sum() / o.sum()
data = {st: load(st) for st in ('sligo', 'lr')}
ens = {st: {m: data[st][m][1].mean(0) * 24 for m in M} for st in data}; obs = {st: data[st]['LSTM'][0] * 24 for st in data}; dates = {st: data[st]['LSTM'][2] for st in data}
NAME = {'sligo': 'Sligo Creek', 'lr': 'Little River'}
OBS = INK
def events(o, d, yr, k=3, w=12):
    idx = [i for i in range(len(o)) if d[i].startswith(str(yr))]; o2 = o[idx].copy(); chosen = []
    for _ in range(k):
        j = int(np.argmax(o2)); chosen.append(idx[j]); o2[max(0, j - 2 * w):j + 2 * w + 1] = -1
    return sorted(chosen)
def panel(a, t): a.set_title(t, loc='left', fontsize=8.5, fontweight='bold', color=INK)
# ---------- Fig hydrograph
fig = plt.figure(figsize=(7.2, 6.8)); gs = fig.add_gridspec(4, 3, hspace=0.9, wspace=0.28)
for r, (st, yr) in enumerate((('sligo', 2018), ('lr', 2018))):
    d = dates[st]; i0 = [i for i in range(len(d)) if d[i].startswith(str(yr))]; t = np.arange(len(i0))
    a = fig.add_subplot(gs[2 * r, :]); a.plot(t, obs[st][i0], color=OBS, lw=2.4, label='Observed', solid_capstyle='round')
    for m in M: v1style.line(a, t, ens[st][m][i0], m, lw=0.9, ms=3.6, every=36)
    a.set_yscale('symlog', linthresh=0.1, linscale=0.35); a.set_ylim(0, None); a.set_yticks([0, 0.1, 1, 10]); a.set_yticklabels(['0', '0.1', '1', '10']); a.axhline(0.1, color='#c5ccd2', lw=0.5, ls=':')
    panel(a, f'{"ab"[r]}  {NAME[st]}, fold {yr} (fit through {yr-1}); axis linear below 0.1 mm/day, logarithmic above'); a.set_ylabel('Daily flow (mm/day)'); a.set_xlim(0, len(t)); a.set_xlabel('day of the year' if r else '')
    if r == 0:
        from matplotlib.lines import Line2D
        a.legend(handles=[Line2D([0], [0], color=OBS, lw=2.4, label='Observed')] + v1style.handles(), ncol=7, fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 1.2), columnspacing=1.0, handlelength=2.4)
    for k, ev in enumerate(events(obs[st], d, yr)):
        b = fig.add_subplot(gs[2 * r + 1, k]); lo, hi = max(0, ev - 12), min(len(d) - 1, ev + 12); tt = np.arange(lo, hi + 1) - ev
        b.fill_between(tt, 0, obs[st][lo:hi + 1], color='#dfe5e9', lw=0); b.plot(tt, obs[st][lo:hi + 1], color=OBS, lw=2.2, marker='o', ms=2.6)
        for m in M: v1style.line(b, tt, ens[st][m][lo:hi + 1], m, lw=0.9, ms=3.6, every=4)
        panel(b, f'{"cde"[k] if r == 0 else "fgh"[k]}  {d[ev]}'); b.set_xlabel('days from the observed peak', fontsize=7)
        if k == 0: b.set_ylabel('Daily flow (mm/day)')
fig.savefig('fig_hydro.pdf', bbox_inches='tight'); fig.savefig('fig_hydro.png', dpi=170, bbox_inches='tight'); plt.close(fig)
# ---------- Fig one-to-one
fig, ax = plt.subplots(2, 6, figsize=(7.4, 3.6), sharex=True, sharey=True)
for r, st in enumerate(('sligo', 'lr')):
    o = obs[st]
    for c, m in enumerate(M):
        a = ax[r, c]; p = ens[st][m]; a.plot(o, np.maximum(p, 0), MK[m], ms=2.4, mfc='none', mec=COL[m], mew=0.45, alpha=0.6, rasterized=True); a.plot([0, 200], [0, 200], color=INK, lw=0.6); a.set_xscale('symlog', linthresh=0.1, linscale=0.35); a.set_yscale('symlog', linthresh=0.1, linscale=0.35); a.axvline(0.1, color='#c5ccd2', lw=0.4, ls=':'); a.axhline(0.1, color='#c5ccd2', lw=0.4, ls=':')
        a.set_title(m, fontsize=7.5, color=COL[m] if m != 'Process model' else GREY, fontweight='bold'); a.text(0.04, 0.96, f'NSE {nse(o, p):.2f}\nPBIAS {pb(o, p):+.0f}%', transform=a.transAxes, va='top', fontsize=6.6)
        if c == 0: a.set_ylabel(f'{NAME[st]}\nsimulated (mm/day)')
        if r == 1: a.set_xlabel('observed (mm/day)')
        a.set_xticks([0.1, 1, 10]); a.set_xticklabels(['0.1', '1', '10'], fontsize=6.5); a.set_yticks([0, 0.1, 1, 10]); a.set_yticklabels(['0', '0.1', '1', '10'], fontsize=6.5)
a0 = ax[0, 0]; a0.set_xlim(0.04, 100); a0.set_ylim(0, 100)
fig.savefig('fig_onetoone.pdf', bbox_inches='tight', dpi=200); fig.savefig('fig_onetoone.png', dpi=170, bbox_inches='tight'); plt.close(fig)
# ---------- Fig Taylor + bias
fig = plt.figure(figsize=(7.4, 3.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.42)
for k, st in enumerate(('sligo', 'lr')):
    a = fig.add_subplot(gs[0, k], projection='polar'); a.set_thetamin(0); a.set_thetamax(90); o = obs[st]; a.grid(color=GRID, lw=0.6)
    for m in M:
        p = ens[st][m]; rr = np.corrcoef(o, p)[0, 1]; sd = p.std() / o.std(); a.plot(np.arccos(rr), sd, MK[m], color=COL[m], ms=7, mec=INK, mew=0.8, label=m, zorder=5)
    th = np.linspace(0, np.pi / 2, 100)
    for rad in (0.5, 1.0): a.plot(th, np.full_like(th, rad), color='#c5ccd2', lw=0.6, ls='--' if rad != 1.0 else '-')
    a.set_ylim(0, 1.5); a.set_xticks(np.arccos([0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0])); a.set_xticklabels(['0.2', '0.4', '0.6', '0.8', '0.9', '0.95', '1'], fontsize=6.5, color=GREY)
    a.tick_params(axis='x', pad=1); a.set_xlabel('standard deviation / observed', fontsize=7, labelpad=10)
    a.text(0.70, 0.78, 'correlation', transform=a.transAxes, rotation=-42, fontsize=7, ha='center', va='center', color=GREY, style='italic')
    a.plot(0, 1, '*', color=INK, ms=10, zorder=6); a.set_title(f'{"ab"[k]}  {NAME[st]}', fontsize=8.5, fontweight='bold', loc='left', y=1.10); a.tick_params(axis='y', labelsize=6.5); a.spines['polar'].set_color(INK)
b = fig.add_subplot(gs[0, 2]); b.grid(axis='y', visible=False)
for j, m in enumerate(M):
    yy = len(M) - 1 - j
    for k, st in enumerate(('sligo', 'lr')):
        v = pb(obs[st], ens[st][m]); b.plot(v, yy + (0.16 if k == 0 else -0.16), MK[m], ms=7, mfc=COL[m] if k == 0 else 'white', mec=INK if k == 0 else COL[m], mew=0.9 if k == 0 else 1.3)
b.axvline(0, color=GREY, lw=0.8); b.set_yticks(range(len(M))); b.set_yticklabels([m.replace('Process model', 'Process\nmodel') for m in M[::-1]], fontsize=7); b.set_xlabel('PBIAS (%)')
b.set_title('c  Volume bias', fontsize=8.5, fontweight='bold', loc='left'); b.text(0.98, 0.02, 'filled: Sligo Creek\nopen: Little River', transform=b.transAxes, ha='right', va='bottom', fontsize=6.5, color=GREY)
fig.legend(v1style.handles(), M, fontsize=7, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.07), handlelength=1.6)
fig.savefig('fig_taylor.pdf', bbox_inches='tight'); fig.savefig('fig_taylor.png', dpi=170, bbox_inches='tight'); plt.close(fig)
# ---------- Fig FDC + error share
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4))
for k, st in enumerate(('sligo', 'lr')):
    a = ax[0, k]; o = obs[st]; n = len(o); ex = (np.arange(n) + 1) / (n + 1) * 100
    a.plot(ex, np.sort(o)[::-1], color=OBS, lw=2.4, label='Observed')
    for m in M: v1style.line(a, ex, np.sort(ens[st][m])[::-1], m, lw=0.9, ms=3.6, every=max(1, n // 9))
    a.set_yscale('symlog', linthresh=0.1, linscale=0.35); a.set_ylim(0, None); a.set_yticks([0, 0.1, 1, 10]); a.set_yticklabels(['0', '0.1', '1', '10'])
    a.set_xlabel('Exceedance probability (% of days)'); a.set_ylabel('Daily flow (mm/day)'); panel(a, f'{"ab"[k]}  {NAME[st]}: flow-duration curve')
    q = ax[1, k]; edges = np.percentile(o, [0, 25, 50, 75, 90, 99, 100]); cls = np.digitize(o, edges[1:-1]); names = ['<25', '25-50', '50-75', '75-90', '90-99', '>99']
    tot = {m: ((ens[st][m] - o) ** 2).sum() for m in M}
    for j, m in enumerate(M):
        sh = [((ens[st][m] - o)[cls == c] ** 2).sum() / tot[m] * 100 for c in range(6)]
        q.bar(np.arange(6) + (j - 2.5) * 0.14, sh, 0.14, color=COL[m], edgecolor=INK, lw=0.3)
    q.grid(axis='x', visible=False); q.set_xticks(range(6)); q.set_xticklabels(names, fontsize=7); q.set_xlabel('Observed-flow percentile class (%)'); q.set_ylabel('Share of squared error (%)'); panel(q, f'{"cd"[k]}  {NAME[st]}: where the error sits')
from matplotlib.lines import Line2D
fig.legend([Line2D([0], [0], color=OBS, lw=2.4)] + v1style.handles(), ['Observed'] + M, loc='upper center', ncol=7, fontsize=7, bbox_to_anchor=(0.5, 1.03), handlelength=2.2, columnspacing=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig('fig_fdc.pdf', bbox_inches='tight'); fig.savefig('fig_fdc.png', dpi=170, bbox_inches='tight'); plt.close(fig)

rep = []
for st in ('sligo', 'lr'):
    o = obs[st]; top = o >= np.percentile(o, 95); low = o <= np.percentile(o, 25)
    rep.append(f'{st}: n={len(o)} obs min {o.min():.3f} mm/d, obs 5th pct {np.percentile(o,5):.3f}')
    for m in M:
        p = ens[st][m]; rep.append(f'  {m:14s} days<0.01 {100*(p<0.01).mean():5.1f}%  days<0.001 {100*(p<0.001).mean():5.1f}%  PBIAS top5% {pb(o[top],p[top]):+6.1f}  PBIAS low25% {pb(o[low],p[low]):+7.1f}  NSE {nse(o,p):.3f}')
open('results_figs_report.txt','w').write('\n'.join(rep)+'\n'); print('\n'.join(rep))
print('ok')
