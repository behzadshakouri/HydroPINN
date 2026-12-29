"""Freezes plan.json (pins, caps, hashes) for run_rollout.py from the job table. usage: make_plan.py RESULT_DIR"""
import json, sys, hashlib
from pathlib import Path
R = Path(sys.argv[1]); H = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
tab = json.loads((R / 'job_table.json').read_text())
FRZ = '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec'; UP = '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss'
pins = [str(H / f) for f in ('train_rollout.py', 'run_rollout.py', 'preflight.py', 'make_job_table.py', 'verify_rollout.py')] + [f'{UP}/wb.py', f'{R}/job_table.json', f'{R}/preflight.json']
for st, c in tab['inputs'].items():
    pins.append(c['csv']); pins += [v['path'] for v in c['params'].values()]
plan = dict(version=1, recipe='log1p_v1', cfg_et='curr', fit_cap=tab['n_new'], seeds=tab['seeds'], job_table=str(R / 'job_table.json'), job_table_sha256=sha(R / 'job_table.json'),
            inputs=tab['inputs'], workers=2, cpu_limit=2, torch_threads=1, gpu=False, retries=0, automatic_expansion=False,
            stage_wall_seconds=24 * 3600, fit_wall_seconds=20 * 60, resident_bytes=4 * 2 ** 30, address_space_bytes=16 * 2 ** 30, artifact_bytes=2 * 2 ** 30,
            runtime_python='/mnt/3rd900/Projects/ohq_rl_env/bin/python', pins={p: sha(p) for p in pins},
            interpretation='Revised-input rollout; original legacy_v1 fits remain the matched controls and are not rerun or replaced. Calibrated ET only (m=1). Post hoc development on reused 2015-2018 data; no confirmation claim.')
(R / 'plan.json').write_text(json.dumps(plan, indent=1)); print('plan frozen', len(plan['pins']), 'pins')
