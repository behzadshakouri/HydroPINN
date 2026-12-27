"""Independent raw-math, provenance and acceptance review; no training imports."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(o,p):
    o=np.asarray(o);p=np.asarray(p);sse=np.square(p-o).sum();sst=np.square(o-o.mean()).sum()
    return {'n':len(o),'nse':float(1-sse/sst),'pbias':float(100*(p-o).sum()/o.sum()),'r2':float(np.corrcoef(o,p)[0,1]**2),'mae':float(abs(p-o).mean()),'below_0_01_mm_day_percent':float(100*(p*24<.01).mean())}
def main(planpath,root):
    root=Path(root);plan=json.loads(Path(planpath).read_text());completion=json.loads((root/'COMPLETION.json').read_text());assert completion['fits']==15 and len(completion['completed'])==15 and completion['plan_sha256']==sha(planpath)
    for p,h in plan['pins'].items():assert sha(p)==h,p
    daily=list(csv.DictReader(open(plan['daily'])));O=[];old=[];new=[];seedold=[[] for _ in range(5)];seednew=[[] for _ in range(5)];folds={};jul=[]
    for fold in [2016,2017,2018]:
        co=[];cn=[]
        for j,seed in enumerate(range(42,47)):
            folder=root/f'ny_ffn_log1p_{fold}_{seed}';assert not (folder/'FAILURE.json').exists();receipt=json.loads((folder/'COMPLETION.json').read_text())
            assert receipt['seconds_fit_plus_reload']<=plan['fit_wall_seconds'] and receipt['peak_group_rss']<=plan['resident_bytes']
            for p,h in receipt['files'].items():assert sha(folder/p)==h
            reload=json.loads((folder/'reload.json').read_text());assert reload['target_free'] and reload['max_difference']==0
            c=json.loads((folder/'bundle/config.json').read_text());assert c['epochs']==600 and c['checkpoint']=='fixed_last' and c['fit_days']>=800 and c['parameter_change_squared']>0 and c['plan_sha256']==sha(planpath) and c['daily_sha256']==sha(plan['daily'])
            log=json.loads((folder/'training_log.json').read_text());assert log[0][0]==0 and log[-1][0]==599
            with np.load(folder/'bundle/weights.npz',allow_pickle=False) as z:assert all(np.isfinite(z[k]).all() for k in z.files)
            saved=json.loads((folder/'predictions.json').read_text());baseline=json.loads(Path(plan['controls'][f'{fold}_{seed}']).read_text());assert saved['idx']==baseline['idx'] and saved['date']==baseline['date']
            obs=np.array([float(v) if v is not None else np.nan for v in saved['obs']]);assert np.array_equal(obs,np.array(baseline['obs']),equal_nan=True)
            for i,d,o in zip(saved['idx'],saved['date'],obs):assert daily[i]['day_start_utc'][:10]==d and int(d[:4])==fold and (float(daily[i]['q_mm_h'])==o if np.isfinite(o) else not daily[i]['q_mm_h'])
            pp=np.array(saved['pred']);assert np.isfinite(pp).all() and (pp>=0).all();mask=np.isfinite(obs)
            cn.append(pp[mask]);co.append(np.array(baseline['pred'])[mask]);seednew[j].extend(pp[mask]);seedold[j].extend(np.array(baseline['pred'])[mask])
            ti=json.loads((folder/'train_predictions.json').read_text());assert all(int(d[:4])<fold for d in ti['date']);assert len(ti['idx'])==c['fit_days']
        o=obs[mask];p=np.mean(cn,axis=0);b=np.mean(co,axis=0);folds[str(fold)]={'candidate':stats(o,p),'original':stats(o,b)};O.extend(o);old.extend(b);new.extend(p)
        for d,oo,bb,pp in zip(np.array(saved['date'])[mask],o,b,p):
            if d in ['2018-07-24','2018-07-25']:jul.append({'date':d,'obs':float(oo),'original':float(bb),'candidate':float(pp)})
    o=np.array(O);b=np.array(old);p=np.array(new);oldscore=stats(o,b);newscore=stats(o,p);peakratio=sum((r['candidate']-r['obs'])**2 for r in jul)/sum((r['original']-r['obs'])**2 for r in jul)
    gates={'nse_gain_at_least_0_10':newscore['nse']-oldscore['nse']>=.1,'absolute_pbias_at_most_10_percent':abs(newscore['pbias'])<=10,'no_fold_nse_drop_over_0_02':all(v['candidate']['nse']>=v['original']['nse']-.02 for v in folds.values()),'two_diagnosed_day_sse_reduction_at_least_25_percent':peakratio<=.75}
    result={'status':'ADVANCED_DEVELOPMENT_ONLY' if all(gates.values()) else 'NOT_ADVANCED','original':oldscore,'candidate':newscore,'folds':folds,'seed_original':[stats(o,np.array(x)) for x in seedold],'seed_candidate':[stats(o,np.array(x)) for x in seednew],'diagnosed_days_mm_h':jul,'diagnosed_days_sse_ratio':peakratio,'gates':gates,'fits':15,'plan_sha256':sha(planpath),'limitations':['Post hoc reused development, no blind confirmation','Archived controls reused without fitting; historical runtime versions not recorded','Original primary study not replaced','No physics gain or transfer claim']}
    (root/'independent_review.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--root',required=True);a=p.parse_args();main(a.plan,a.root)
