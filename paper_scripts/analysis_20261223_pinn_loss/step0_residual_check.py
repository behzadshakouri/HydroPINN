"""Step 0 of PINN_LOSS_ARM_PLAN_20261223.md: check the physics residuals against the exact process model.
Uses ONLY rain (no discharge) and the calibrated parameters of the 2016 development fold (fit <= 2015).
Checks: (1) python port vs C++ output baseline predictions (physical_2016/predictions.csv),
        (2) P2 residual of the true states is ~0, (3) P1 closure of true states for each ET mode (to choose),
        (4) P1 is satisfied by an arbitrary wrong state path only up to the same constraint (informational)."""
import csv, math, sys, numpy as np, torch
sys.path.insert(0, '.')
import wb
A = '/home/arash/Dropbox/HydroPINN paper'
rows = list(csv.DictReader(open(f'{A}/data/hydropinn_daily_simulation_20261203/daily.csv')))
rain = np.array([float(r['rain_mm']) for r in rows])
def doy(s):
    y, m, d = int(s[:4]), int(s[5:7]), int(s[8:10])
    cum = [0,31,59,90,120,151,181,212,243,273,304,334]
    leap = (y % 4 == 0 and y % 100 != 0) or y % 400 == 0
    return cum[m-1] + d + (1 if leap and m > 2 else 0)
dd = np.array([doy(r['day_start_utc']) for r in rows])
p = wb.load_params('cpp_folds/physical_2016/baseline_params.txt')
q, S, F, G, ET = wb.simulate(p, rain, dd, True)
# (1) compare with the C++ output (mm/h) of the same fold
cpp = list(csv.reader(open('cpp_folds/physical_2016/predictions.csv')))
print('C++ predictions header:', cpp[0])
dates=[r['day_start_utc'][:10] for r in rows]; idx={d:i for i,d in enumerate(dates)}
diffs=[abs(float(r[2])*24-q[idx[r[0]]]) for r in cpp[1:]]
print('port vs C++ baseline on', len(diffs), 'scored days: max abs diff (mm/day) =', max(diffs))
# (2)/(3) residuals with true states
T = lambda x: torch.tensor(x, dtype=torch.float64)
pT = [float(x) for x in p]
Pt, dt = T(rain[1:]), T(dd[1:].astype(float))
S0, F0, G0 = T(S[:-1]), T(F[:-1]), T(G[:-1]); S1, F1, G1 = T(S[1:]), T(F[1:]), T(G[1:]); q1 = T(q[1:])
r2 = wb.residual_P2(pT, S0, F0, G0, S1, F1, G1, q1, Pt, dt)
print('P2 residual with true states: max abs per component', r2.abs().max(0).values.numpy())
qsd = q.std()
print('discharge sd (mm/day) of simulated q:', qsd)
for mode in ('prev', 'curr', 'mean'):
    r1 = wb.residual_P1(pT, S0, F0, G0, S1, F1, G1, q1, Pt, dt, mode)
    print(f'P1 [{mode}] true-state residual: rms {r1.pow(2).mean().sqrt():.5f} mm/day (= {r1.pow(2).mean().sqrt()/qsd:.4f} of q sd), max {r1.abs().max():.4f}')
# exact total balance identity using the TRUE ET that was taken
r1x = (S1 + F1 + G1) - (S0 + F0 + G0) - (Pt - T(ET[1:]) - q1)
print('P1 with the true ET taken (identity check): max abs', r1x.abs().max().item())
