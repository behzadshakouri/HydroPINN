"""POST-HOC, descriptive (supervisor task T9/T11, 2026-12-25): per-fold NSE / PBIAS / KGE of the process model and the five methods at calibrated ET, and a day-of-year climatology benchmark.
Stored runs only; no fits; nothing from 2019 on (folds <= 2018). Same 5-seed ensembles as five_methods.py (frozen weights; PINN = FFN weight 100/1000)."""
import sys, json, csv, numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import analysis_addendum as AD, run_misspec as R
S = [42, 43, 44, 45, 46]; UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018]}
def nse(o, p): return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def pb(o, p): return 100 * (p - o).sum() / o.sum()
def kge(o, p):
    r = np.corrcoef(o, p)[0, 1]; return 1 - np.sqrt((r - 1) ** 2 + (p.std() / o.std() - 1) ** 2 + (p.mean() / o.mean() - 1) ** 2)
def pinn(stage, lam, f):
    ps = []
    for s in S:
        d = json.load(open(f'runs_pinn/{stage}_ffn_P1_{lam:g}_{f}_{s}.json')); ps.append(np.array(d['pred'])); obs = np.array(d['obs']); dates = d['date']
    m = np.isfinite(obs); return obs[m], np.array(ps)[:, m].mean(0), [x for x, k in zip(dates, m) if k]
def phys(stage, f):
    path = f'{UP}/cpp_folds/physical_{f}/predictions.csv' if stage == 'sligo' else f'{UP}/transfer/cpp/physical_littleriver_{f}/predictions.csv'
    r = list(csv.DictReader(open(path))); return np.array([float(x['observed_mm_h']) for x in r]), np.array([float(x['predicted_mm_h']) for x in r])
def climatology(stage, f, dates):
    df = pd.read_csv(R.cfg(stage)['csv']); t = pd.to_datetime(df['day_start_utc'], utc=True).dt.tz_convert(None); q = df['q_mm_h'].values
    fit = (t < pd.Timestamp(f'{f}-01-01')) & (t >= t.iloc[0] + pd.Timedelta(days=128)) & np.isfinite(q)
    doy = t.dt.dayofyear.values; clim = np.array([np.mean(q[fit & (np.abs(((doy - d + 182) % 365) - 182) <= 7)]) for d in range(1, 367)])
    sc = pd.to_datetime([x[:10] for x in dates]).dayofyear.values; return clim[sc - 1]
out = ['Per-fold skill (five-seed ensemble mean; calibrated evapotranspiration; NSE / PBIAS % / KGE). Climatology = day-of-year mean of observed flow (+-7 d) over the fit window.']; rows = {}
for st in ('sligo', 'lr'):
    for f in FOLDS[st]:
        o0, _, dates = pinn(st, 100, f); c = {}
        op, pp = phys(st, f)
        c['Process model'] = (op, pp)
        for name, (arch, var, lam) in {'FFN': ('ffn', 'none', 0.0), 'LSTM': ('lstm', 'none', 0.0), 'FFN-PINN': ('ffn', 'P1', 10.0), 'LSTM-PINN': ('lstm', 'P1', 1.0)}.items():
            d = AD.load('main', st, arch, var, 'cal', lam, S); m = d['fold'] == f; c[name] = (d['o'][m], d['P'][:, m].mean(0))
        for lam in (100, 1000):
            o, p, _ = pinn(st, lam, f); c[f'PINN-{lam}'] = (o, p)
        c['Climatology'] = (o0, climatology(st, f, dates))
        rows[f'{st}_{f}'] = {}
        out.append(f'\n{st} {f}  (n scored days: {len(o0)})')
        for k, (o, p) in c.items():
            if k == 'Process model' and len(o) != len(o0): out.append(f'  {k:14s} different scored-day set ({len(o)} vs {len(o0)})')
            rows[f'{st}_{f}'][k] = (nse(o, p), pb(o, p), kge(o, p)); out.append(f'  {k:14s} NSE {nse(o,p):+.3f}  PBIAS {pb(o,p):+6.1f}  KGE {kge(o,p):+.3f}')
open('per_fold_report.txt', 'w').write('\n'.join(out) + '\n'); json.dump(rows, open('per_fold.json', 'w')); print('\n'.join(out))
