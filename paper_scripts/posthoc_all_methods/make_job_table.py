"""Builds the immutable candidate job table of the all-method / all-watershed log1p rollout. Data files only; no fits.
usage: make_job_table.py OUTDIR"""
import json, sys, os, hashlib
H = '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'; UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
A = '/home/arash/Dropbox/HydroPINN paper'
CATCH = {
 'sligo': dict(csv=f'{A}/data/hydropinn_daily_simulation_20261203/daily.csv', folds=[2015, 2016, 2017, 2018], par=lambda f: f'{UP}/cpp_folds/physical_{f}/baseline_params.txt'),
 'lr':    dict(csv=f'{UP}/transfer/littleriver_daily.csv', folds=[2016, 2017, 2018], par=lambda f: f'{UP}/transfer/cpp/physical_littleriver_{f}/baseline_params.txt'),
 'ny':    dict(csv=f'{H}/newgauges/daily_01435000.csv', folds=[2016, 2017, 2018], par=lambda f: f'{H}/calib/ny_{f}/baseline_params.txt'),
 'nc':    dict(csv=f'{H}/newgauges/daily_02111500.csv', folds=[2016, 2017, 2018], par=lambda f: f'{H}/calib/nc_{f}/baseline_params.txt'),
}
CONFIGS = [('ffn', 'none', 0.0), ('ffn', 'P1', 10.0), ('ffn', 'P1', 100.0), ('ffn', 'P1', 1000.0), ('lstm', 'none', 0.0), ('lstm', 'P1', 1.0)]
SEEDS = [42, 43, 44, 45, 46]; RECIPE = 'log1p_v1'
NY_REUSE = '/home/arash/Dropbox/HydroPINN paper/results/neversink_ffn_log_features_20261226/ny_ffn_log1p_{fold}_{seed}'
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def build():
    jobs = []
    for st, c in CATCH.items():
        for arch, var, lam in CONFIGS:
            for fo in c['folds']:
                for s in SEEDS:
                    j = dict(id=f'{st}_{arch}_{var}_{lam:g}_{fo}_{s}', catchment=st, arch=arch, variant=var, lam=lam, fold=fo, seed=s, recipe=RECIPE, csv=c['csv'], params=c['par'](fo), tag='cal')
                    if st == 'ny' and arch == 'ffn' and var == 'none':
                        j['reuse'] = NY_REUSE.format(fold=fo, seed=s); j['status'] = 'reused'
                    else: j['status'] = 'new'
                    jobs.append(j)
    return jobs
if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); jobs = build()
    new = [j for j in jobs if j['status'] == 'new']; reused = [j for j in jobs if j['status'] == 'reused']
    # order: cheap first within fixed deterministic order; LSTM-P1 last (most expensive)
    cost = {('ffn', 'none'): 1, ('ffn', 'P1'): 2, ('lstm', 'none'): 3, ('lstm', 'P1'): 4}
    new.sort(key=lambda j: (cost[(j['arch'], j['variant'])], j['catchment'], j['lam'], j['fold'], j['seed']))
    inputs = {st: dict(csv=c['csv'], csv_sha256=sha(c['csv']), params={str(f): dict(path=c['par'](f), sha256=sha(c['par'](f))) for f in c['folds']}) for st, c in CATCH.items()}
    tbl = dict(version=1, recipe=RECIPE, seeds=SEEDS, n_new=len(new), n_reused=len(reused), n_total=len(jobs), configs=[list(c) for c in CONFIGS], inputs=inputs, jobs_new=new, jobs_reused=reused,
               physical_comparator='no new calibration or fit: calibrated parameters and C++ physical predictions are reused unchanged; rain stays raw mm/day',
               original_controls='the original (legacy_v1) fits of the same 65 cells per configuration are the retained matched controls and are not rerun')
    json.dump(tbl, open(f'{out}/job_table.json', 'w'), indent=1); print(len(new), 'new,', len(reused), 'reused,', len(jobs), 'total')
    from collections import Counter
    print(Counter((j['catchment']) for j in new)); print(Counter((j['arch'], j['variant'], j['lam']) for j in new))
