"""C-A1: capacity-to-demand index when the rain seen by the penalty is scaled by b: s_b = mean ET demand / (b*mean P - mean Q), fit window only (years <= fold-1), calibrated parameters. No network."""
import sys, numpy as np
sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import run_misspec as R1, run_gauges as RG, train_misspec2 as T, wb
CSV = {'sligo': R1.SLIGO_CSV, 'lr': R1.cfg('lr')['csv'], 'ny': RG.G['ny']['csv'], 'nc': RG.G['nc']['csv']}
FOLDS = {'sligo': [2015, 2016, 2017, 2018], 'lr': [2016, 2017, 2018], 'ny': [2016, 2017, 2018], 'nc': [2016, 2017, 2018]}
def par(st, fo): return RG.par(st, fo) if st in ('ny', 'nc') else R1.cfg(st)['par'](fo)
B = [0.5, 1.5, 2.0, 3.0]
if __name__ == '__main__':
    print('catchment fold | s_b at b = ' + ' '.join('%.1f' % b for b in B))
    for st in CSV:
        R1.point_at(T, CSV[st]); D = T.load()
        for fo in FOLDS[st]:
            p = wb.load_params(par(st, fo)); n = len(D['rain'])
            fit = np.array([i for i in range(128, n) if D['year'][i] <= fo - 1 and np.isfinite(D['q'][i])])
            etc = np.maximum(p[3] + p[4] * np.cos(wb.CS * (D['doy'][fit] - p[5])), 0).mean(); P = D['rain'][fit].mean(); Q = D['q'][fit].mean() * 24
            print(st, fo, '|', ' '.join(('%.2f' % (etc / (b * P - Q))) if b * P - Q > 0 else 'inf' for b in B), '| s(b=1) %.2f' % (etc / (P - Q)))
