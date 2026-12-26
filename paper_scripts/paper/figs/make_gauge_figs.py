"""Supplement figure (T19/T16): fold-2018 daily flow at Neversink and Reddies River from STORED runs (observed, process model, five methods; seed range of LSTM and LSTM-PINN shaded).
No fits; nothing from 2019 on. Run from this folder."""
import json, csv, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v1style
from matplotlib.lines import Line2D
COL = dict(v1style.COL); COL['PINN (100)'] = COL['PINN']; MKK = dict(v1style.MK); MKK['PINN (100)'] = MKK['PINN']; LSS = dict(v1style.LS); LSS['PINN (100)'] = LSS['PINN']
A = '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'; S = [42, 43, 44, 45, 46]; F = 2018
NAME = {'ny': 'Neversink River', 'nc': 'Reddies River'}
def runs(fn):
    ps = []
    for s in S: d = json.load(open(fn(s))); ps.append(np.array(d['pred'])); obs = np.array(d['obs'])
    return obs, np.array(ps)
v1style.setup(7.5)
fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.2), gridspec_kw={'hspace': 0.45})
for a, st in zip(ax, ('ny', 'nc')):
    src = {'FFN': f'runs_gauges/{st}_ffn_none_cal_0_{F}_%d.json', 'LSTM': f'runs_gauges/{st}_lstm_none_cal_0_{F}_%d.json', 'FFN-PINN': f'runs_gauges/{st}_ffn_P1_cal_10_{F}_%d.json',
           'LSTM-PINN': f'runs_gauges/{st}_lstm_P1_cal_1_{F}_%d.json', 'PINN (100)': f'runs_pinn_gauges/{st}_ffn_P1_100_{F}_%d.json'}
    obs, _ = runs(lambda s: f'{A}/' + src['LSTM'] % s); date = json.load(open(f'{A}/' + src['LSTM'] % 42))['date']; ok = np.isfinite(obs); t = np.arange(len(obs))
    r = list(csv.DictReader(open(f'{A}/calib/{st}_{F}/predictions.csv'))); pm = np.full(len(obs), np.nan); pm[ok] = [float(x['predicted_mm_h']) for x in r]
    a.plot(t[ok], obs[ok] * 24, color=v1style.INK, lw=2.4, label='Observed')
    def L(y, m, lab): a.plot(t[ok], y, color=COL[m], ls=LSS[m], lw=0.9, marker=MKK[m], ms=3.6, mfc='white', mew=0.9, markevery=(int(list(COL).index(m)) * 6, 36), label=lab)
    L(pm[ok] * 24, 'Process model', 'Process model')
    for m, fn in src.items():
        _, P = runs(lambda s: f'{A}/' + fn % s); L(P.mean(0)[ok] * 24, m, m)
        if m in ('LSTM', 'LSTM-PINN'): a.fill_between(t[ok], P.min(0)[ok] * 24, P.max(0)[ok] * 24, color=COL[m], alpha=0.18, lw=0)
    a.set_yscale('symlog', linthresh=0.1, linscale=0.35); a.set_ylim(0, None); a.set_yticks([0, 0.1, 1, 10]); a.set_yticklabels(['0', '0.1', '1', '10']); a.axhline(0.1, color='#c5ccd2', lw=0.5, ls=':')
    a.set_title(f'{"ab"[("ny", "nc").index(st)]}  {NAME[st]}, fold {F} (fit through {F-1}), daily flow; axis linear below 0.1 mm/day, logarithmic above', fontsize=8.5, loc='left', fontweight='bold'); a.set_ylabel('Daily flow (mm/day)'); a.set_xlim(0, len(t))
    if st == 'ny': a.legend(ncol=7, fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 1.2), handlelength=2.4, columnspacing=1.0)
fig.savefig('fig_gauge_hydro.pdf', bbox_inches='tight'); fig.savefig('fig_gauge_hydro.png', dpi=170, bbox_inches='tight'); print('ok')
