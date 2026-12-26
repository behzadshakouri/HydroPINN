"""Capacity-to-demand index s = m * mean(ET demand law on fit window) / (mean P - mean Q) per gauge, fold and ET multiplier, from the calibrated parameters.
Computed BEFORE any network is trained (G-A1). Uses only fit-window data (years <= fold-1)."""
import sys, hashlib, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import run_gauges as RG, run_misspec as R1, train_misspec as T, wb
out = []
for g in RG.G:
    R1.point_at(T, RG.G[g]['csv']); D = T.load()
    for fo in RG.FOLDS:
        p = wb.load_params(RG.par(g, fo))
        fit = np.array([i for i in range(128, len(D['rain'])) if D['year'][i] <= fo - 1 and np.isfinite(D['q'][i])])
        etc = np.maximum(p[3] + p[4] * np.cos(wb.CS * (D['doy'][fit] - p[5])), 0).mean(); pq = D['rain'][fit].mean() - D['q'][fit].mean() * 24
        out.append(f'{g} fold {fo}: fit days {len(fit)}  P-Q {pq:.3f} mm/d  ET-demand {etc:.3f} mm/d  s(x0.5) {0.5*etc/pq:.2f}  s(cal) {etc/pq:.2f}  s(x2) {2*etc/pq:.2f}   params ' + ' '.join('%.3g' % v for v in p))
print('\n'.join(out)); open('s_gauges_report.txt', 'w').write('\n'.join(out) + '\n')
