"""Tables and paired month-block bootstrap for the one-time 2019-2023 scoring (FINAL_SCORING_PROTOCOL_20261223.md).
usage: bootstrap_final.py   -> final_scoring_report.txt, final_scores.csv"""
import os, sys, json, glob, csv, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
A = '/home/arash/Dropbox/HydroPINN paper'
ARCH = f'{A}/results/hydropinn_daily_five_methods_20261208'
LAM = {('lstm', 'P1'): 1.0, ('lstm', 'P2'): 0.01, ('ffn', 'P1'): 10.0, ('ffn', 'P2'): 1.0}
NB, BSEED = 10000, 20261223
SEEDS = [42, 43, 44, 45, 46]


def metrics(o, p):
    sse = ((o - p) ** 2).sum(); nse = 1 - sse / ((o - o.mean()) ** 2).sum()
    lo, lp = np.log(o + .01), np.log(p + .01)
    lnse = 1 - ((lo - lp) ** 2).sum() / ((lo - lo.mean()) ** 2).sum()
    r = np.corrcoef(o, p)[0, 1]
    kge = 1 - math.sqrt((r - 1) ** 2 + (p.std() / o.std() - 1) ** 2 + (p.mean() / o.mean() - 1) ** 2)
    return dict(nse=nse, lnse=lnse, kge=kge, pbias=100 * (p.sum() - o.sum()) / o.sum())


def load_new(arch, var, lam):
    R = {}
    for s in SEEDS:
        d = json.load(open(f'{HERE}/final_runs/{arch}_{var}_{lam:g}_{s}.json'))
        R[s] = d
    d0 = R[SEEDS[0]]
    obs = np.array(d0['obs']); dates = d0['date']; m = np.isfinite(obs)
    P = {s: np.array(R[s]['pred'])[m] for s in SEEDS}
    clo = float(np.mean([R[s]['closure_mm_day'] for s in SEEDS]))
    return obs[m], [dates[i] for i in np.where(m)[0]], P, clo


def load_cpp(name):
    rows = list(csv.DictReader(open(f'{ARCH}/{name}/predictions.csv')))
    return ([r['date'] for r in rows], np.array([float(r['observed_mm_h']) for r in rows]),
            np.array([float(r['predicted_mm_h']) for r in rows]),
            {s: np.array([float(r[f'seed{s}']) for r in rows]) for s in (42, 43, 44)})


def boot_diff(o, pa, pb, blocks, rng_seed=BSEED):
    """paired block bootstrap of metric(pa) - metric(pb); blocks = integer month id per day."""
    rng = np.random.default_rng(rng_seed)
    ub = np.unique(blocks); idx = [np.where(blocks == b)[0] for b in ub]
    out = {'nse': [], 'lnse': []}
    for _ in range(NB):
        pick = rng.integers(0, len(ub), len(ub)); ii = np.concatenate([idx[k] for k in pick])
        ma, mb = metrics(o[ii], pa[ii]), metrics(o[ii], pb[ii])
        out['nse'].append(ma['nse'] - mb['nse']); out['lnse'].append(ma['lnse'] - mb['lnse'])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float(np.mean(np.array(v) > 0))) for k, v in out.items()}


L = []; CSV = []
def P(s=''): L.append(s); print(s)

P('ONE-TIME 2019-2023 SCORING of the frozen loss-based PINN arm (FINAL_SCORING_PROTOCOL_20261223.md)')
P('Reporting window already examined in earlier analyses: NOT independent evidence. Reserved period x>=77016 untouched.')
P(f'Fit: days <= 2018 (one fit). Seeds 42-46 for new arms; A0/A1 are the archived 2026-12-08 C++ runs (3 seeds). Bootstrap: calendar-month blocks, {NB} replicates, seed {BSEED}, 95% percentile CI.')
for arch in ('lstm', 'ffn'):
    P(); P(f'==================== {arch.upper()} ====================')
    arms = {}
    o, dates, Pn, clo2 = load_new(arch, 'none', 0.0)
    arms['A2 lambda=0'] = (Pn, 0.0, None)
    for v in ('P1', 'P2'):
        ov, dv, Pv, c = load_new(arch, v, LAM[(arch, v)])
        assert np.allclose(ov, o) and dv == dates
        arms[f'A3 {v} lambda={LAM[(arch, v)]:g}'] = (Pv, c, v)
    d0, o0, p0, s0 = load_cpp(arch); d1, o1, p1, s1 = load_cpp(arch + '_hybrid')
    # align C++ arms to the days with observed flow used above
    key = {d: i for i, d in enumerate(d0)}; sel = [key[d] for d in dates]
    assert np.allclose(o0[sel], o), 'observed series differ from archived run'
    p0, p1 = p0[sel], p1[sel]; s0 = {k: v[sel] for k, v in s0.items()}; s1 = {k: v[sel] for k, v in s1.items()}
    ens = {'A0 C++ plain (3 seeds)': p0, 'A1 C++ ResCorr (3 seeds)': p1}
    for k, (Pn_, c, v) in arms.items(): ens[k] = np.mean([Pn_[s] for s in SEEDS], 0)
    ens3 = {k: np.mean([Pn_[s] for s in (42, 43, 44)], 0) for k, (Pn_, c, v) in arms.items()}
    years = np.array([int(d[:4]) for d in dates]); months = np.array([int(d[:4]) * 12 + int(d[5:7]) for d in dates])
    P(f'n = {len(o)} days with observed flow')
    P(f'{"arm":28s} {"NSE":>6s} {"logNSE":>7s} {"KGE":>6s} {"PBIAS":>7s} {"closure":>8s}   per-year NSE 2019..2023   seed NSEs')
    for k, p in ens.items():
        m = metrics(o, p)
        py = [metrics(o[years == y], p[years == y])['nse'] for y in range(2019, 2024)]
        cl = arms[k][1] if k in arms and arms[k][1] else float('nan')
        sn = ''
        if k in arms: sn = ' '.join(f'{metrics(o, arms[k][0][s])["nse"]:.3f}' for s in SEEDS)
        elif k.startswith('A0'): sn = ' '.join(f'{metrics(o, s0[s])["nse"]:.3f}' for s in (42, 43, 44))
        else: sn = ' '.join(f'{metrics(o, s1[s])["nse"]:.3f}' for s in (42, 43, 44))
        P(f'{k:28s} {m["nse"]:6.3f} {m["lnse"]:7.3f} {m["kge"]:6.3f} {m["pbias"]:+7.1f} {cl:8.3f}   ' + ' '.join(f'{x:.3f}' for x in py) + '   ' + sn)
        CSV.append([arch, k, m['nse'], m['lnse'], m['kge'], m['pbias'], cl] + py)
    P(); P('Like-for-like seed count (new arms restricted to seeds 42-44):')
    for k, p in ens3.items():
        m = metrics(o, p); P(f'  {k:26s} NSE {m["nse"]:.3f}  logNSE {m["lnse"]:.3f}  PBIAS {m["pbias"]:+.1f}')
    P(); P('Paired month-block bootstrap, difference in ensemble-mean metric (first minus second):')
    a2 = ens['A2 lambda=0']; p1k = [k for k in ens if k.startswith('A3 P1')][0]; p2k = [k for k in ens if k.startswith('A3 P2')][0]
    pairs = [(p1k, 'A2 lambda=0', 'PRIMARY'), (p2k, 'A2 lambda=0', ''), (p1k, 'A1 C++ ResCorr (3 seeds)', ''), (p2k, 'A1 C++ ResCorr (3 seeds)', ''),
             (p1k, 'A0 C++ plain (3 seeds)', ''), (p2k, 'A0 C++ plain (3 seeds)', ''), ('A1 C++ ResCorr (3 seeds)', 'A0 C++ plain (3 seeds)', 'context')]
    for a, b, tag in pairs:
        r = boot_diff(o, ens[a], ens[b], months)
        dn = metrics(o, ens[a])['nse'] - metrics(o, ens[b])['nse']
        P(f'  {a} - {b}: dNSE {dn:+.3f}  95% CI [{r["nse"][0]:+.3f}, {r["nse"][1]:+.3f}]   dlogNSE CI [{r["lnse"][0]:+.3f}, {r["lnse"][1]:+.3f}]  {tag}')
        CSV.append([arch, 'boot', a, b, dn, r['nse'][0], r['nse'][1], r['lnse'][0], r['lnse'][1]])
    r = boot_diff(o, ens[p1k], a2, months)
    ok = r['nse'][0] > 0 or r['nse'][1] < 0
    P(f'  Plan win criterion for {arch.upper()} P1 (dev criterion met; bootstrap CI of P1-A2 excludes zero): {"CI excludes zero -> " + ("physics term helps" if r["nse"][0] > 0 else "P1 WORSE than control") if ok else "CI includes zero -> no clear gain"}')
open(f'{HERE}/final_scoring_report.txt', 'w').write('\n'.join(L) + '\n')
with open(f'{HERE}/final_scores.csv', 'w', newline='') as f: csv.writer(f).writerows(CSV)
