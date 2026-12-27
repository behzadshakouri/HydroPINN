"""One-shot, prospectively pinned Neversink feature experiment; no retries."""
import argparse, csv, datetime, hashlib, json, os, resource, signal, subprocess, sys, time
from pathlib import Path

def dump(path,obj):Path(path).write_text(json.dumps(obj,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def exclusive(p,obj):
    with Path(p).open('x') as f:json.dump(obj,f,indent=2)
def worker(planpath,folder,fold,seed,verify=False):
    import model,numpy as np
    plan=json.loads(Path(planpath).read_text());folder=Path(folder);daily=plan['daily']
    dates,rain,q=model.read_daily(daily,require_q=not verify)
    if verify:
        net,config=model.load_bundle(folder/'bundle');X=model.features(dates,rain);raw,p=model.predict(net,X,config);saved=json.loads((folder/'predictions.json').read_text());ix=np.array(saved['idx']);train=json.loads((folder/'train_predictions.json').read_text());ti=np.array(train['idx'])
        if not np.array_equal(p[ix],np.array(saved['pred'])) or not np.array_equal(p[ti],np.array(train['pred'])):raise ValueError('Fresh target-free reload mismatch')
        dump(folder/'reload.json',{'time':now(),'target_free':True,'max_difference':0,'evaluation_rows':len(ix),'train_rows':len(ti),'bundle_hashes':json.loads((folder/'bundle/manifest.json').read_text())});return
    net,config,logs,X=model.fit(dates,rain,q,fold,seed);config.update({'daily_sha256':sha(daily),'plan_sha256':sha(planpath)})
    model.save_bundle(folder/'bundle',net,config);raw,p=model.predict(net,X,config);years=np.array([int(d[:4]) for d in dates]);ix=np.flatnonzero((np.arange(len(q))>=128)&(years==fold));ti=np.flatnonzero((np.arange(len(q))>=128)&(years<fold)&np.isfinite(q))
    def rows(ix):return {'idx':ix.tolist(),'date':dates[ix].tolist(),'pred':p[ix].tolist(),'raw_pred':raw[ix].tolist(),'obs':[float(v) if np.isfinite(v) else None for v in q[ix]],'units':'mm/h'}
    dump(folder/'predictions.json',rows(ix));dump(folder/'train_predictions.json',rows(ti));dump(folder/'training_log.json',logs)
def rss_group(pid):
    total=0
    for p in Path('/proc').glob('[0-9]*/stat'):
        try:
            txt=p.read_text();fields=txt[txt.rfind(')')+2:].split()
            if int(fields[2])==pid:total+=int(fields[21])*os.sysconf('SC_PAGE_SIZE')
        except (OSError,ValueError,IndexError):pass
    return total

def parent(planpath,root):
    root=Path(root);planpath=Path(planpath);plan=json.loads(planpath.read_text());root.mkdir(exist_ok=True,parents=True)
    for p,h in plan['pins'].items():
        if sha(p)!=h:raise ValueError('Pinned source/input changed: '+p)
    if plan['fit_cap']!=15 or plan['jobs']!=[[f,s] for f in [2016,2017,2018] for s in range(42,47)]:raise ValueError('Unexpected job budget')
    exclusive(root/'CLAIM.json',{'time':now(),'plan_sha256':sha(planpath),'fits':15,'no_retries':True});start=time.monotonic();completed=[]
    try:
        cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,cpus[:2])
        for fold,seed in plan['jobs']:
            folder=root/f'ny_ffn_log1p_{fold}_{seed}';folder.mkdir(exist_ok=False);exclusive(folder/'CLAIM.json',{'time':now(),'fold':fold,'seed':seed,'attempt':1});deadline=min(start+plan['stage_wall_seconds'],time.monotonic()+plan['fit_wall_seconds']);peak=0;fitstart=time.monotonic()
            try:
                for mode in ['fit','reload']:
                    cmd=[sys.executable,str(Path(__file__).resolve()),'--plan',str(planpath),'--root',str(folder),'--fold',str(fold),'--seed',str(seed),'--worker',mode]
                    def limits():resource.setrlimit(resource.RLIMIT_AS,(plan['address_space_bytes'],plan['address_space_bytes']))
                    with (folder/(mode+'.log')).open('w') as log:
                        p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=limits,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''})
                        try:
                            while p.poll() is None:
                                rss=rss_group(p.pid);peak=max(peak,rss)
                                if time.monotonic()>deadline:raise TimeoutError('Shared fit/reload deadline exceeded')
                                if rss>plan['resident_bytes']:raise MemoryError('Process-group RSS limit exceeded')
                                if sum(x.stat().st_size for x in root.rglob('*') if x.is_file())>plan['artifact_bytes']:raise RuntimeError('Stage artifact cap exceeded')
                                time.sleep(.1)
                            if p.returncode:raise RuntimeError(f'{mode} exited {p.returncode}; see saved log')
                        finally:
                            if p.poll() is None:os.killpg(p.pid,signal.SIGKILL);p.wait()
                receipt={'time':now(),'seconds_fit_plus_reload':time.monotonic()-fitstart,'peak_group_rss':peak,'files':{str(x.relative_to(folder)):sha(x) for x in folder.rglob('*') if x.is_file()}}
                exclusive(folder/'COMPLETION.json',receipt);completed.append(str(folder.name));print('COMPLETED',folder.name,round(receipt['seconds_fit_plus_reload'],1),flush=True)
            except BaseException as e:
                exclusive(folder/'FAILURE.json',{'time':now(),'error':repr(e)});raise
        exclusive(root/'COMPLETION.json',{'time':now(),'completed':completed,'fits':15,'seconds':time.monotonic()-start,'plan_sha256':sha(planpath)})
    except BaseException as e:
        exclusive(root/'FAILURE.json',{'time':now(),'completed':completed,'error':repr(e)});raise
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',required=True);p.add_argument('--root',required=True);p.add_argument('--worker',choices=['fit','reload']);p.add_argument('--fold',type=int);p.add_argument('--seed',type=int);a=p.parse_args()
    if a.worker:worker(a.plan,a.root,a.fold,a.seed,a.worker=='reload')
    else:parent(a.plan,a.root)
