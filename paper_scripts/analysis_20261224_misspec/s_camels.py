"""B-A1: capacity-to-demand index per basin, fold and ET level (0.5, 1, 2), fit window only, calibrated parameters; written BEFORE any B-A1 fit. Also the capacity-aware kappa for the 0.5 case. No network.
usage: /tmp/agu-f5-voice-env/bin/python -I s_camels.py  (reads camels531/selected_partial.json)"""
import sys, json, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import run_camels as RC, run_misspec as R1, train_misspec2 as T, wb, capaware
out = []; rows = []
for b in json.load(open(f'{RC.W}/selected_partial.json')):
    R1.point_at(T, RC.csvp(b)); D = T.load()
    for fo in RC.FOLDS:
        p = wb.load_params(RC.parp(b, fo)); n = len(D['rain']); fit = np.array([i for i in range(128, n) if D['year'][i] <= fo - 1 and np.isfinite(D['q'][i])])
        etc = np.maximum(p[3] + p[4] * np.cos(wb.CS * (D['doy'][fit] - p[5])), 0).mean(); pq = D['rain'][fit].mean() - D['q'][fit].mean() * 24
        s = [m * etc / pq if pq > 0 else float('inf') for m in (0.5, 1.0, 2.0)]
        _, info = capaware.adjust(R1.perturb(p, 'm0.5'), D, fo)
        rows.append(dict(basin=b, fold=fo, s=s, P_minus_Q=float(pq), etc=float(etc), kappa_m0_5=info['kappa']))
        out.append(f'{b} {fo} | P-Q {pq:6.3f} ET-dem {etc:5.3f} | s(x0.5/cal/x2) ' + ' '.join('%.2f' % v for v in s) + ' | kappa(x0.5) %.2f' % info['kappa'])
open('s_camels_report.txt', 'w').write('\n'.join(out) + '\n'); json.dump(rows, open('s_camels.json', 'w')); print('\n'.join(out[-12:]), len(rows), 'rows')
