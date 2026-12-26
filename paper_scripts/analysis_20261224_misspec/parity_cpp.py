"""N-A3 parity: C++ (3-seed ensemble, daily_methods_cli --lambda) vs stored Python runs (seeds 42-44), same folds. Reports only; tolerance |dNSE|<=0.05 and |dPBIAS|<=5 for the physics-dominated runs (FFN lambda=0 reported only)."""
import sys, json, csv, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import train_misspec2 as T
out = []
for fo in (2016, 2018):
    for name, lam in (('ffn_l0', 0), ('ffn_pinn_l100', 100), ('ffn_pinn_l1000', 1000)):
        rows = list(csv.DictReader(open(f'cpp_parity/{name}_{fo}/predictions.csv')))
        ob = np.array([float(r['observed_mm_h']) for r in rows]); cp = np.array([float(r['predicted_mm_h']) for r in rows])
        P = []
        for s in (42, 43, 44):
            f = f'runs_pinn/sligo_ffn_P1_{lam:g}_{fo}_{s}.json' if lam else f'../analysis_20261223_pinn_loss/dev_runs/ffn_none_0_{fo}_{s}.json'
            d = json.load(open(f)); o = np.array(d['obs']); m = np.isfinite(o); P.append(np.array(d['pred'])[m]); po = o[m]
        pp = np.mean(P, axis=0)
        assert len(po) == len(ob) and np.allclose(po, ob, rtol=1e-6, atol=1e-9), (name, fo, len(po), len(ob))
        a = T.scores(po, pp); b = T.scores(ob, cp)
        out.append(f'fold {fo} {name:15s} Python NSE {a["nse"]:.3f} PBIAS {a["pbias"]:+.1f} | C++ NSE {b["nse"]:.3f} PBIAS {b["pbias"]:+.1f} | dNSE {b["nse"]-a["nse"]:+.3f} dPBIAS {b["pbias"]-a["pbias"]:+.1f}' + ('' if lam == 0 else ('  WITHIN' if abs(b["nse"]-a["nse"]) <= .05 and abs(b["pbias"]-a["pbias"]) <= 5 else '  OUTSIDE')))
open('parity_cpp_report.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
