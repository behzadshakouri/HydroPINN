"""Results figures from STORED runs only (T2-T4): hydrographs, one-to-one, Taylor + bias, flow-duration and error share, for the five methods and the calibrated process model
at Sligo Creek (folds 2015-2018) and Little River (2016-2018), calibrated ET, five-seed ensembles. No fits; nothing from 2019 on."""
import sys, json, csv, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
A = '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'; UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
S = [42, 43, 44, 45, 46]; FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018]}
M = ['Process model', 'FFN', 'LSTM', 'FFN-PINN', 'LSTM-PINN', 'PINN']
COL = {'Process model': '#000000', 'FFN': '#E69F00', 'LSTM': '#0072B2', 'FFN-PINN': '#009E73', 'LSTM-PINN': '#D55E00', 'PINN': '#CC79A7'}
LS = {'Process model': '--', 'FFN': '-', 'LSTM': '-', 'FFN-PINN': '-', 'LSTM-PINN': '-', 'PINN': ':'}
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
plt.rcParams.update({'font.size': 7, 'axes.linewidth': 0.6})
# ---------- Fig hydrograph
def events(o, d, yr, k=3, w=12):
    idx = [i for i in range(len(o)) if d[i].startswith(str(yr))]; o2 = o[idx].copy(); chosen = []
    for _ in range(k):
        j = int(np.argmax(o2)); chosen.append(idx[j]); o2[max(0, j - 2 * w):j + 2 * w + 1] = -1
    return sorted(chosen)
fig = plt.figure(figsize=(7.2, 6.6)); gs = fig.add_gridspec(4, 3, hspace=0.85, wspace=0.28)
for r, (st, yr) in enumerate((('sligo', 2018), ('lr', 2018))):
    d = dates[st]; i0 = [i for i in range(len(d)) if d[i].startswith(str(yr))]; t = np.arange(len(i0))
    a = fig.add_subplot(gs[2 * r, :]); a.semilogy(t, np.maximum(obs[st][i0], 1e-3), color='#888', lw=2.2, label='Observed')
    for m in M: a.semilogy(t, np.maximum(ens[st][m][i0], 1e-3), color=COL[m], ls=LS[m], lw=0.7, label=m)
    a.set_title(f'({"ab"[r]}) {NAME[st]}, fold {yr} (fit through {yr-1}), daily flow, log scale', fontsize=7.5, loc='left'); a.set_ylabel('mm/day'); a.set_xlim(0, len(t))
    if r == 0: a.legend(ncol=7, fontsize=6, loc='lower center', bbox_to_anchor=(0.5, 1.12), frameon=False)
    for k, ev in enumerate(events(obs[st], d, yr)):
        b = fig.add_subplot(gs[2 * r + 1, k]); lo, hi = max(0, ev - 12), min(len(d) - 1, ev + 12); tt = np.arange(lo, hi + 1) - ev
        b.plot(tt, obs[st][lo:hi + 1], color='#888', lw=2.2)
        for m in M: b.plot(tt, ens[st][m][lo:hi + 1], color=COL[m], ls=LS[m], lw=0.8)
        b.set_title(f'{d[ev]}', fontsize=6.5, loc='left'); b.set_xlabel('days from peak', fontsize=6); 
        if k == 0: b.set_ylabel('mm/day')
fig.savefig('fig_hydro.pdf', bbox_inches='tight'); fig.savefig('fig_hydro.png', dpi=170, bbox_inches='tight'); plt.close(fig)
# ---------- Fig one-to-one
fig, ax = plt.subplots(2, 6, figsize=(7.2, 3.3), sharex=True, sharey=True)
for r, st in enumerate(('sligo', 'lr')):
    o = obs[st]
    for c, m in enumerate(M):
        a = ax[r, c]; p = ens[st][m]; a.loglog(np.maximum(o, 1e-3), np.maximum(p, 1e-3), '.', ms=1.6, color=COL[m], alpha=0.45, rasterized=True); a.plot([1e-3, 200], [1e-3, 200], 'k-', lw=0.5)
        a.set_title(m, fontsize=6.5); a.text(0.03, 0.97, f'NSE {nse(o, p):.2f}\nPBIAS {pb(o, p):+.0f}%', transform=a.transAxes, va='top', fontsize=5.8)
        if c == 0: a.set_ylabel(f'{NAME[st]}\nsimulated, mm/day')
        if r == 1: a.set_xlabel('observed')
        a.set_xticks([0.1, 1, 10]); a.set_xticklabels(['0.1', '1', '10'], fontsize=5.5)
a0 = ax[0, 0]; a0.set_xlim(2e-2, 100); a0.set_ylim(2e-2, 100)
fig.savefig('fig_onetoone.pdf', bbox_inches='tight', dpi=200); fig.savefig('fig_onetoone.png', dpi=170, bbox_inches='tight'); plt.close(fig)
# ---------- Fig Taylor + bias
fig = plt.figure(figsize=(7.4, 3.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.42)
for k, st in enumerate(('sligo', 'lr')):
    a = fig.add_subplot(gs[0, k], projection='polar'); a.set_thetamin(0); a.set_thetamax(90); o = obs[st]
    for m in M:
        p = ens[st][m]; rr = np.corrcoef(o, p)[0, 1]; sd = p.std() / o.std(); a.plot(np.arccos(rr), sd, 'o', color=COL[m], ms=5, mec='white', mew=0.5, label=m)
    th = np.linspace(0, np.pi / 2, 100)
    for rad in (0.5, 1.0, 1.5): a.plot(th, np.full_like(th, rad), color='#bbb', lw=0.4)
    a.plot(np.linspace(0, np.pi / 2, 2), [1, 1], alpha=0); a.set_ylim(0, 1.5); a.set_xticks(np.arccos([0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0])); a.set_xticklabels(['0.2', '0.4', '0.6', '0.8', '0.9', '0.95', '1'], fontsize=5.5)
    a.tick_params(axis='x', pad=1); a.set_xlabel('standard deviation / observed', fontsize=5.8, labelpad=10)
    a.text(0.70, 0.78, 'correlation', transform=a.transAxes, rotation=-42, fontsize=5.8, ha='center', va='center')
    a.plot(0, 1, '*', color='k', ms=7, zorder=6); a.set_title(f'({"ab"[k]}) {NAME[st]}', fontsize=7, loc='left', y=1.10); a.tick_params(axis='y', labelsize=5.5)
    if k == 0: h, l = a.get_legend_handles_labels()
b = fig.add_subplot(gs[0, 2]); w = 0.38
for k, st in enumerate(('sligo', 'lr')):
    for j, m in enumerate(M): b.bar(j + (k - 0.5) * w, pb(obs[st], ens[st][m]), w, color=COL[m], alpha=0.95 if k == 0 else 0.5, edgecolor='k', lw=0.3)
b.axhline(0, color='k', lw=0.5); b.set_xticks(range(len(M))); b.set_xticklabels([m.replace(' ', '\n').replace('-', '-\n') if len(m) > 6 else m for m in M], rotation=0, fontsize=5.2); b.set_ylabel('PBIAS, %'); b.set_title('(c) Volume bias (dark: Sligo, light: Little River)', fontsize=6.5, loc='left')
fig.legend(h, l, fontsize=6, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.05))
fig.savefig('fig_taylor.pdf', bbox_inches='tight'); fig.savefig('fig_taylor.png', dpi=170, bbox_inches='tight'); plt.close(fig)
# ---------- Fig FDC + error share
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0))
for k, st in enumerate(('sligo', 'lr')):
    a = ax[0, k]; o = obs[st]; n = len(o); ex = (np.arange(n) + 1) / (n + 1) * 100
    a.semilogy(ex, np.sort(o)[::-1].clip(1e-3), color='#888', lw=2.2, label='Observed')
    for m in M: a.semilogy(ex, np.sort(ens[st][m])[::-1].clip(1e-3), color=COL[m], ls=LS[m], lw=0.8, label=m)
    a.set_xlabel('exceedance probability, %'); a.set_ylabel('mm/day'); a.set_title(f'({"ab"[k]}) {NAME[st]}: flow-duration curve', fontsize=7.5, loc='left')
    if k == 0: a.legend(fontsize=5.5, ncol=2, frameon=False)
    q = ax[1, k]; edges = np.percentile(o, [0, 25, 50, 75, 90, 99, 100]); cls = np.digitize(o, edges[1:-1]); names = ['<25', '25-50', '50-75', '75-90', '90-99', '>99']
    tot = {m: ((ens[st][m] - o) ** 2).sum() for m in M}
    for j, m in enumerate(M):
        sh = [((ens[st][m] - o)[cls == c] ** 2).sum() / tot[m] * 100 for c in range(6)]
        q.bar(np.arange(6) + (j - 2.5) * 0.14, sh, 0.14, color=COL[m], label=m)
    if k == 0: q.legend(fontsize=5.5, ncol=2, frameon=False, loc='upper left')
    q.set_xticks(range(6)); q.set_xticklabels(names, fontsize=6); q.set_xlabel('observed-flow percentile class, %'); q.set_ylabel('share of squared error, %'); q.set_title(f'({"cd"[k]}) {NAME[st]}: where the error sits', fontsize=7.5, loc='left')
fig.tight_layout(); fig.savefig('fig_fdc.pdf', bbox_inches='tight'); fig.savefig('fig_fdc.png', dpi=170, bbox_inches='tight'); plt.close(fig)

rep = []
for st in ('sligo', 'lr'):
    o = obs[st]; top = o >= np.percentile(o, 95); low = o <= np.percentile(o, 25)
    rep.append(f'{st}: n={len(o)} obs min {o.min():.3f} mm/d, obs 5th pct {np.percentile(o,5):.3f}')
    for m in M:
        p = ens[st][m]; rep.append(f'  {m:14s} days<0.01 {100*(p<0.01).mean():5.1f}%  days<0.001 {100*(p<0.001).mean():5.1f}%  PBIAS top5% {pb(o[top],p[top]):+6.1f}  PBIAS low25% {pb(o[low],p[low]):+7.1f}  NSE {nse(o,p):.3f}')
open('results_figs_report.txt','w').write('\n'.join(rep)+'\n'); print('\n'.join(rep))
print('ok')
