"""One-shot, pinned runner of the all-method / all-watershed log1p rollout. Immutable job table; no retries; <=2 one-thread workers; hard caps.
usage: run_rollout.py --plan plan.json --root RESULT_DIR            (parent)
       run_rollout.py --plan plan.json --root RESULT_DIR --worker JOBID fit|reload"""
import argparse, datetime, hashlib, json, os, resource, signal, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p, o): Path(p).write_text(json.dumps(o))
def exclusive(p, o):
    with Path(p).open('x') as f: json.dump(o, f, indent=1)
def rss_group(pid):
    tot = 0
    for p in Path('/proc').glob('[0-9]*/stat'):
        try:
            t = p.read_text(); f = t[t.rfind(')') + 2:].split()
            if int(f[2]) == pid or int(f[3]) == pid: tot += int(f[21]) * os.sysconf('SC_PAGE_SIZE')
        except (OSError, ValueError, IndexError): pass
    return tot
def worker(plan, root, jid, mode):
    sys.path.insert(0, str(HERE)); sys.path.insert(0, '/home/arash/Dropbox/HydroPINN paper/analysis_20261223_pinn_loss')
    import numpy as np, train_rollout as T, wb
    job = {j['id']: j for j in json.loads(Path(plan['job_table']).read_text())['jobs_new']}[jid]; folder = Path(root) / jid
    if mode == 'fit':
        r = T.train_one(job['arch'], job['variant'], job['lam'], job['fold'], job['seed'], cfg_et=plan['cfg_et'], params=wb.load_params(job['params']), daily=job['csv'], daily_sha=plan['inputs'][job['catchment']]['csv_sha256'], recipe=job['recipe'])
        b = r.pop('bundle'); (folder / 'bundle').mkdir()
        import numpy as np; np.savez(folder / 'bundle/weights.npz', **b['weights']); (folder / 'bundle/config.json').write_text(json.dumps(b['config']))
        assert all(d[:4] <= str(job['fold']) for d in r['date']) and int(r['date'][-1][:4]) == job['fold']
        r['units'] = 'mm/h'; r['job'] = job; r['scores'] = T.scores(r['obs'], r['pred'])
        for k in ('pred', 'train_pred'):
            if len(r[k]) == 0 or not np.isfinite(r[k]).all(): raise ValueError('empty or non-finite ' + k)
        dump(folder / 'result.json', r)
    else:
        z = np.load(folder / 'bundle/weights.npz'); b = dict(weights={k: z[k] for k in z.files}, config=json.loads((folder / 'bundle/config.json').read_text())); res = json.loads((folder / 'result.json').read_text())
        p = T.predict_from_bundle(b, job['csv'], np.array(res['idx'])); tp = T.predict_from_bundle(b, job['csv'], np.array(res['train_idx']))
        if not (np.array_equal(p, np.array(res['pred'])) and np.array_equal(tp, np.array(res['train_pred']))): raise ValueError('fresh target-free reload mismatch')
        dump(folder / 'reload.json', dict(time=now(), target_free=True, max_difference=0.0, rows=len(p), train_rows=len(tp)))
def parent(planpath, root):
    plan = json.loads(Path(planpath).read_text()); root = Path(root); root.mkdir(exist_ok=True, parents=True)
    for p, h in plan['pins'].items():
        if sha(p) != h: raise ValueError('pinned file changed: ' + p)
    tab = json.loads(Path(plan['job_table']).read_text()); jobs = tab['jobs_new']
    if len(jobs) != plan['fit_cap'] or sha(plan['job_table']) != plan['job_table_sha256']: raise ValueError('job table differs from the frozen plan')
    exclusive(root / 'CLAIM.json', dict(time=now(), plan_sha256=sha(planpath), fits=len(jobs), no_retries=True, workers=plan['workers']))
    start = time.monotonic(); queue = list(jobs); running = {}; done = 0; failed = 0; peak = 0
    def launch(j):
        folder = root / j['id']; folder.mkdir(exist_ok=False); exclusive(folder / 'CLAIM.json', dict(time=now(), attempt=1)); return folder
    def spawn(j, folder, mode):
        cmd = [sys.executable, '-I', str(HERE / 'run_rollout.py'), '--plan', str(planpath), '--root', str(root), '--worker', j['id'], mode]
        def lim(): resource.setrlimit(resource.RLIMIT_AS, (plan['address_space_bytes'],) * 2)
        log = (folder / (mode + '.log')).open('w')
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=lim, env={**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': ''})
    def finish(j, st, ok, err=None):
        nonlocal done, failed
        folder = root / j['id']
        if ok: exclusive(folder / 'COMPLETION.json', dict(time=now(), seconds=time.monotonic() - st['t0'], peak_group_rss=st['peak'], files={str(x.relative_to(folder)): sha(x) for x in folder.rglob('*') if x.is_file() and x.name != 'COMPLETION.json'})); done += 1
        else: exclusive(folder / 'FAILURE.json', dict(time=now(), error=err, seconds=time.monotonic() - st['t0'])); failed += 1
        print(('COMPLETED' if ok else 'FAILED'), j['id'], round(time.monotonic() - st['t0'], 1), err or '', flush=True)
    try:
        affin = sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0, affin[:plan['cpu_limit']])
        while queue or running:
            while queue and len(running) < plan['workers'] and time.monotonic() - start < plan['stage_wall_seconds']:
                j = queue.pop(0); folder = launch(j); running[j['id']] = dict(j=j, folder=folder, mode='fit', p=spawn(j, folder, 'fit'), t0=time.monotonic(), peak=0)
            if not queue and not running: break
            if time.monotonic() - start >= plan['stage_wall_seconds'] and not running: break
            for jid, st in list(running.items()):
                p = st['p']; rss = rss_group(p.pid); st['peak'] = max(st['peak'], rss); err = None
                if p.poll() is None:
                    if time.monotonic() - st['t0'] > plan['fit_wall_seconds']: err = 'per-fit wall cap exceeded'
                    elif rss > plan['resident_bytes']: err = 'resident memory cap exceeded'
                    elif time.monotonic() - start > plan['stage_wall_seconds'] + 60: err = 'stage wall cap exceeded'
                    if err:
                        os.killpg(p.pid, signal.SIGKILL); p.wait(); finish(st['j'], st, False, err); del running[jid]
                    continue
                if p.returncode: finish(st['j'], st, False, f"{st['mode']} exited {p.returncode}"); del running[jid]; continue
                if st['mode'] == 'fit': st['mode'] = 'reload'; st['p'] = spawn(st['j'], st['folder'], 'reload'); continue
                finish(st['j'], st, True); del running[jid]
            if sum(x.stat().st_size for x in root.rglob('*') if x.is_file()) > plan['artifact_bytes']: raise RuntimeError('stage artifact cap exceeded')
            time.sleep(1)
        exclusive(root / 'COMPLETION.json', dict(time=now(), completed=done, failed=failed, not_started=len(queue), seconds=time.monotonic() - start, plan_sha256=sha(planpath)))
    except BaseException as e:
        for st in running.values():
            try: os.killpg(st['p'].pid, signal.SIGKILL)
            except OSError: pass
        exclusive(root / 'FAILURE.json', dict(time=now(), completed=done, failed=failed, error=repr(e))); raise
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--plan', required=True); a.add_argument('--root', required=True); a.add_argument('--worker'); a.add_argument('mode', nargs='?'); n = a.parse_args()
    plan = json.loads(Path(n.plan).read_text())
    if n.worker: worker(plan, n.root, n.worker, n.mode)
    else: parent(n.plan, n.root)
