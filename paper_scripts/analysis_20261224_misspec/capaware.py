"""Capacity-aware penalty (amendment N-A1). Given the (possibly mis-scaled) ET-demand parameters p = [.., e0 (p[3]), e1 (p[4]), phi (p[5]), ..], compute on the FIT window
s = mean ET demand / (mean P - mean Q) (Q in mm/day) and, if s < S_TARGET, scale e0 and e1 by kappa = S_TARGET / s so that s = S_TARGET. If s >= S_TARGET nothing changes.
Uses only fit-window rain and discharge (years <= fold-1). S_TARGET = 1.5 is fixed a priori (not tuned)."""
import numpy as np, sys
sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import wb
S_TARGET = 1.5
def adjust(p, D, fold, spin=128):
    p = list(p); n = len(D['rain'])
    fit = np.array([i for i in range(spin, n) if D['year'][i] <= fold - 1 and np.isfinite(D['q'][i])])
    etc = np.maximum(p[3] + p[4] * np.cos(wb.CS * (D['doy'][fit] - p[5])), 0).mean()
    pq = D['rain'][fit].mean() - D['q'][fit].mean() * 24
    s = etc / pq if pq > 0 else float('inf')
    kappa = max(1.0, S_TARGET / s) if np.isfinite(s) and s > 0 else 1.0
    p[3] *= kappa; p[4] *= kappa
    return p, dict(kappa=float(kappa), s_before=float(s), s_after=float(s * kappa))
