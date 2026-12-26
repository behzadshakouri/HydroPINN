"""Analysis of amendments N-A1 (capacity-aware penalty) and N-A2 (Neversink placebo test, physics-dominated LSTM). Written and frozen BEFORE any runs_next score is read.
All contrasts are POOLED over folds, 5-seed ensembles, two-level bootstrap (analysis_addendum.boot2, 10,000 reps). boot2(c, p) returns p minus c."""
import sys, os, json, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
import analysis_addendum as AD, aggregate_misspec as A, run_gauges as RG, run_next as N
S = [42, 43, 44, 45, 46]
def loadf(stage, fn):
    O, PP, B, FO = [], [], [], []
    for f in N.FOLDS[stage]:
        ps = []
        for s in S:
            d = json.load(open(fn(f, s))); ps.append(np.array(d['pred'])); obs = np.array(d['obs']); date = d['date']
        m = np.isfinite(obs); O.append(obs[m]); PP.append(np.array(ps)[:, m]); B.append(np.array([int(date[i][:4]) * 12 + int(date[i][5:7]) for i in np.where(m)[0]])); FO.append(np.full(m.sum(), f))
    return dict(o=np.concatenate(O), P=np.concatenate(PP, axis=1), blk=np.concatenate(B), fold=np.concatenate(FO))
def old(stage, var, tag, lam):                      # earlier stored runs
    if stage in ('sligo', 'lr'): return AD.load('main', stage, 'lstm', var, tag, lam, S)
    return loadf(stage, lambda f, s: RG.fname((stage, 'lstm', var, lam, f, s, tag)))
def new(stage, var, tag, lam): return loadf(stage, lambda f, s: N.fname((stage, 'lstm', var, lam, f, s, tag)))
def fmt(a, k=0): return f'dNSE {a[0][0]:+.3f} [{a[1][0]:+.3f},{a[2][0]:+.3f}]  dlogNSE {a[0][1]:+.3f} [{a[1][1]:+.3f},{a[2][1]:+.3f}]  dPBIAS {a[0][2]:+.1f} [{a[1][2]:+.1f},{a[2][2]:+.1f}]'
out = []; P = out.append
P('NEXT report (N-A1 capacity-aware penalty, N-A2 placebo test and physics-dominated LSTM). LSTM only. Development folds / gauge folds 2016-2018 only; nothing from 2019 on.')
P('Capacity-aware rule: e0, e1 scaled by kappa = max(1, 1.5/s) so that s = 1.5 on the fit window (fit-window rain and flow only).')
P('\n################ A: capacity-aware penalty (LSTM, P1, lambda 1) ################')
for stage, levels in (('sligo', ('m0.25', 'm0.5', 'cal')), ('lr', ('m0.25', 'm0.5')), ('ny', ('m0.5',)), ('nc', ('m0.5',))):
    c = old(stage, 'none', 'cal', 0.0)
    for lv in levels:
        ca = new(stage, 'P1', 'ca_' + lv, 1.0); un = old(stage, 'P1', lv, 1.0)
        ks = [json.load(open(N.fname((stage, 'lstm', 'P1', 1.0, f, 42, 'ca_' + lv))))['capaware'] for f in N.FOLDS[stage]]
        P(f'\n{stage} ET {lv}: kappa per fold {[round(k["kappa"], 2) for k in ks]}, s before {[round(k["s_before"], 2) for k in ks]} -> after {[round(k["s_after"], 2) for k in ks]}')
        P(f'  capaware minus control        : ' + fmt(AD.boot2(c, ca)))
        P(f'  uncorrected P1 minus control  : ' + fmt(AD.boot2(c, un)))
        P(f'  capaware minus uncorrected P1 : ' + fmt(AD.boot2(un, ca)))
P('\n################ D1: Neversink mechanism test (LSTM, calibrated ET, lambda 1) ################')
c = old('ny', 'none', 'cal', 0.0); p1 = old('ny', 'P1', 'cal', 1.0); ps = new('ny', 'PS', 'cal', 1.0); pl = new('ny', 'PL', 'cal', 1.0)
P('P1 (physical) minus control        : ' + fmt(AD.boot2(c, p1)))
P('PS (flow-coupled placebo) - control : ' + fmt(AD.boot2(c, ps)))
P('PL (head-only placebo) minus control: ' + fmt(AD.boot2(c, pl)))
P('P1 minus PS                         : ' + fmt(AD.boot2(ps, p1)))
P('\n################ D2: physics-dominated LSTM (calibrated ET) ################')
for stage in ('sligo', 'lr'):
    c = old(stage, 'none', 'cal', 0.0); l1 = old(stage, 'P1', 'cal', 1.0)
    P(f'\n{stage}: single-seed median fold-NSE: lambda0 {AD.single_seed_median(c):.3f}, lambda1 {AD.single_seed_median(l1):.3f}')
    for lam in (10.0, 100.0):
        p = new(stage, 'P1', 'cal', lam); P(f'  lambda {lam:g}: single-seed median {AD.single_seed_median(p):.3f} | vs lambda0: ' + fmt(AD.boot2(c, p)) + ' | vs lambda1: ' + fmt(AD.boot2(l1, p)))
open('next_report.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
