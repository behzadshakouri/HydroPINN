"""Supplement figure (T19/T16): fold-2018 daily flow at Neversink and Reddies River from STORED runs (observed, process model, five methods; seed range of LSTM and LSTM-PINN shaded).
No fits; nothing from 2019 on. Run from this folder."""
import json, csv, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
A = '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'; S = [42, 43, 44, 45, 46]; F = 2018
COL = {'Process model': '#000000', 'FFN': '#E69F00', 'LSTM': '#0072B2', 'FFN-PINN': '#009E73', 'LSTM-PINN': '#D55E00', 'PINN (100)': '#CC79A7'}
LS = {'Process model': '--', 'PINN (100)': ':'}
NAME = {'ny': 'Neversink River', 'nc': 'Reddies River'}
def runs(fn):
    ps = []
    for s in S: d = json.load(open(fn(s))); ps.append(np.array(d['pred'])); obs = np.array(d['obs'])
    return obs, np.array(ps)
plt.rcParams.update({'font.size': 7, 'axes.linewidth': 0.6})
fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.2), gridspec_kw={'hspace': 0.45})
for a, st in zip(ax, ('ny', 'nc')):
    src = {'FFN': f'runs_gauges/{st}_ffn_none_cal_0_{F}_%d.json', 'LSTM': f'runs_gauges/{st}_lstm_none_cal_0_{F}_%d.json', 'FFN-PINN': f'runs_gauges/{st}_ffn_P1_cal_10_{F}_%d.json',
           'LSTM-PINN': f'runs_gauges/{st}_lstm_P1_cal_1_{F}_%d.json', 'PINN (100)': f'runs_pinn_gauges/{st}_ffn_P1_100_{F}_%d.json'}
    obs, _ = runs(lambda s: f'{A}/' + src['LSTM'] % s); date = json.load(open(f'{A}/' + src['LSTM'] % 42))['date']; ok = np.isfinite(obs); t = np.arange(len(obs))
    r = list(csv.DictReader(open(f'{A}/calib/{st}_{F}/predictions.csv'))); pm = np.full(len(obs), np.nan); pm[ok] = [float(x['predicted_mm_h']) for x in r]
    a.semilogy(t[ok], np.maximum(obs[ok] * 24, 1e-3), color='#888', lw=2.2, label='Observed')
    a.semilogy(t[ok], np.maximum(pm[ok] * 24, 1e-3), color=COL['Process model'], ls='--', lw=0.7, label='Process model')
    for m, fn in src.items():
        _, P = runs(lambda s: f'{A}/' + fn % s); a.semilogy(t[ok], np.maximum(P.mean(0)[ok] * 24, 1e-3), color=COL[m], ls=LS.get(m, '-'), lw=0.7, label=m)
        if m in ('LSTM', 'LSTM-PINN'): a.fill_between(t[ok], np.maximum(P.min(0)[ok] * 24, 1e-3), np.maximum(P.max(0)[ok] * 24, 1e-3), color=COL[m], alpha=0.2, lw=0)
    a.set_title(f'({"ab"[("ny", "nc").index(st)]}) {NAME[st]}, fold {F} (fit through {F-1}), daily flow, log scale', fontsize=7.5, loc='left'); a.set_ylabel('mm/day'); a.set_xlim(0, len(t))
    if st == 'ny': a.legend(ncol=7, fontsize=6, loc='lower center', bbox_to_anchor=(0.5, 1.15), frameon=False)
fig.savefig('fig_gauge_hydro.pdf', bbox_inches='tight'); fig.savefig('fig_gauge_hydro.png', dpi=170, bbox_inches='tight'); print('ok')
