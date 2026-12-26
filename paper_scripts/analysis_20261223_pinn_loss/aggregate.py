"""Aggregate development-fold results per FROZEN_CONFIG.json.  usage: aggregate.py [repro|screen]"""
import json, glob, csv, os, sys, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from train_arm import scores
F = json.load(open(f'{HERE}/FROZEN_CONFIG.json'))
kind = sys.argv[1] if len(sys.argv) > 1 else 'screen'

R = collections.defaultdict(list)       # (arch,var,lam,fold) -> list of run dicts
for f in glob.glob(f'{HERE}/dev_runs/*.json'):
    r = json.load(open(f)); a = r['job']; R[(a[0], a[1], a[2], a[3])].append(r)

def ens(runs):
    pred = np.mean([r['pred'] for r in runs], 0); obs = np.array(runs[0]['obs'])
    s = scores(obs, pred); s['single_nse'] = [r['scores']['nse'] for r in runs]
    s['closure'] = float(np.mean([r['closure_mm_day'] for r in runs])); s['nseeds'] = len(runs)
    return s

def cpp(job, fold):
    f = f'{HERE}/cpp_folds/{job}_{fold}/predictions.csv'
    if not os.path.exists(f): return None
    rows = list(csv.reader(open(f)))[1:]
    obs = np.array([float(r[1]) if r[1] not in ('', 'nan') else np.nan for r in rows]); pred = np.array([float(r[2]) for r in rows])
    return scores(obs, pred)

out = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)

folds = F['dev_folds']
if kind == 'repro':
    P('Reproduction check: Python A2 (LSTM, lambda=0, 5 seeds) vs C++ plain LSTM (3 seeds)')
    d = []
    for fo in folds:
        py = ens(R[('lstm', 'none', 0.0, fo)]); c = cpp('lstm', fo)
        dd = py['nse'] - c['nse'] if c else float('nan'); d.append(dd)
        P(f'fold {fo}: python NSE {py["nse"]:.3f} (single {min(py["single_nse"]):.3f}..{max(py["single_nse"]):.3f}, n seeds {py["nseeds"]}) | C++ NSE {c["nse"] if c else float("nan"):.3f} | diff {dd:+.3f} | PBIAS py {py["pbias"]:+.1f} C++ {c["pbias"] if c else float("nan"):+.1f}')
    ok = np.nanmean(np.abs(d)) <= 0.03 and np.nanmax(np.abs(d)) <= 0.05
    P('mean |diff| %.3f, max |diff| %.3f -> %s' % (np.nanmean(np.abs(d)), np.nanmax(np.abs(d)), 'PASS' if ok else 'FAIL (stop; investigate before reading A3)'))
else:
    for arch in F['archs']:
        P(f'\n=== {arch.upper()} ===')
        P('fold NSE (5-seed ensemble)       ' + '  '.join(f'{fo}' for fo in folds) + '   mean')
        def row(label, key):
            v = []
            for fo in folds:
                runs = R.get(key + (fo,)); v.append(ens(runs)['nse'] if runs and len(runs) == len(F['seeds']) else np.nan)
            P(f'{label:30s}' + '  '.join(f'{x:.3f}' for x in v) + f'   {np.nanmean(v):.3f}'); return v
        base = row('A2 lambda=0', (arch, 'none', 0.0))
        for jn, lab in (('ffn', 'A0 C++ plain FFN'), ('ffn_hybrid', 'A1 C++ FFN-ResCorr')) if arch == 'ffn' else (('lstm', 'A0 C++ plain LSTM'), ('lstm_hybrid', 'A1 C++ LSTM-ResCorr')):
            v = [cpp(jn, fo)['nse'] if cpp(jn, fo) else np.nan for fo in folds]; P(f'{lab:30s}' + '  '.join(f'{x:.3f}' for x in v) + f'   {np.nanmean(v):.3f}')
        for var in ('P1', 'P2'):
            best = None
            for lam in F['lambda_grid']:
                if lam == 0: continue
                v = row(f'A3 {var} lambda={lam:g}', (arch, var, float(lam)))
                m = np.nanmean(v)
                if np.isfinite(m) and (best is None or m > best[0] + 1e-12): best = (m, lam, v)
            if best:
                wins = sum(1 for a, b in zip(best[2], base) if a > b)
                P(f'-> {var} chosen lambda {best[1]:g} (dev mean {best[0]:.3f}); beats A2 in {wins}/4 folds; A2 dev mean {np.nanmean(base):.3f}; WIN CRITERION {"MET" if wins >= 3 else "NOT MET"}')
                # secondary metrics at chosen lambda
                for fo in folds:
                    a = ens(R[(arch, var, float(best[1]), fo)]); b = ens(R[(arch, 'none', 0.0, fo)])
                    P(f'     {fo}: logNSE {a["lnse"]:.3f} vs {b["lnse"]:.3f} | KGE {a["kge"]:.3f} vs {b["kge"]:.3f} | PBIAS {a["pbias"]:+.1f} vs {b["pbias"]:+.1f} | closure {a["closure"]:.3f} mm/d')
open(f'{HERE}/dev_{kind}_report.txt', 'w').write('\n'.join(out) + '\n')
