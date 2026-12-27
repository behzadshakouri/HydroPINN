"""Read-only diagnosis of the frozen Neversink predictions and input features."""
import json,csv,math,hashlib,datetime
from pathlib import Path
import numpy as np
import argparse, os
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--workspace',type=Path,default=Path(os.environ.get('HYDROPINN_PAPER_WORKSPACE','/home/arash/Dropbox/HydroPINN paper')))
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args();R=args.workspace.resolve();A=R/'analysis_20261224_misspec';out=args.output_dir;out.mkdir(parents=True,exist_ok=True);pins={}
def pin(p):
 b=p.read_bytes();pins[str(p)]=hashlib.sha256(b).hexdigest();return b
def load(p):return json.loads(pin(p))
p=A/'newgauges/daily_01435000.csv';rows=list(csv.DictReader(pin(p).decode().splitlines()));date=np.array([r['day_start_utc'][:10] for r in rows]);year=np.array([int(d[:4]) for d in date]);rain=np.array([float(r['rain_mm']) for r in rows]);q=np.array([float(r['q_mm_h']) if r['q_mm_h'] else np.nan for r in rows]);assert np.all(np.diff(date.astype('datetime64[D]')).astype(int)==1);assert np.isfinite(rain).all() and (rain>=0).all()
doy=np.array([datetime.date.fromisoformat(d).timetuple().tm_yday for d in date]);X=np.zeros((len(rain),15))
for j,tau in enumerate([.5,1,2,4,8,16,32,64,128]):
 acc=0.;a=math.exp(-1/tau)
 for i,p in enumerate(rain):acc=a*acc+(1-a)*p;X[i,j]=acc
X[:,9:13]=X[:,:4]**2;X[:,13]=np.sin(2*np.pi*doy/365.25);X[:,14]=np.cos(2*np.pi*doy/365.25)
report={};O=[];PP=[];DD=[];PEAK=[]
for fold in [2016,2017,2018]:
 fit=np.flatnonzero((np.arange(len(q))>=128)&(year<fold)&np.isfinite(q));mu=X[fit].mean(0);sd=np.maximum(X[fit].std(0),1e-9);preds={};logs={};seedstats={}
 for label,arch,var,lam in [('FFN','ffn','none',0),('FFN-PINN','ffn','P1',10),('LSTM','lstm','none',0),('LSTM-PINN','lstm','P1',1)]:
  zz=[load(A/'runs_gauges'/f'ny_{arch}_{var}_cal_{lam}_{fold}_{s}.json') for s in range(42,47)];ix=np.array(zz[0]['idx']);mask=np.isfinite(q[ix]);idx=ix[mask];o=q[idx]*24;ds=date[idx]
  for z in zz:
   assert z['date']==date[ix].tolist() and np.array_equal(np.array(z['obs']),q[ix],equal_nan=True)
   assert z['job']==['ny',arch,var,float(lam),fold,42+zz.index(z),'cal']
  pp=np.array([z['pred'] for z in zz])[:,mask]*24;preds[label]=pp.mean(0);e=(preds[label]-o)**2
  logs[label]={'first_median_logged_minibatch_train_MSE':float(np.median([z['log'][0][1] for z in zz])),'final_median_logged_minibatch_train_MSE':float(np.median([z['log'][-1][1] for z in zz])),'final_loss_range':[float(min(z['log'][-1][1] for z in zz)),float(max(z['log'][-1][1] for z in zz))],'epochs_recorded_last':[z['log'][-1][0] for z in zz]}
  seedstats[label]=[float(1-((p-o)**2).sum()/((o-o.mean())**2).sum()) for p in pp]
 zscore=(X[idx]-mu)/sd;above=(X[idx]>X[fit].max(0));below=(X[idx]<X[fit].min(0));outside=(above|below).any(1);o=q[idx]*24;p=preds['FFN'];e=(p-o)**2;season=np.array(['DJF' if int(d[5:7]) in [12,1,2] else 'MAM' if int(d[5:7]) in [3,4,5] else 'JJA' if int(d[5:7]) in [6,7,8] else 'SON' for d in date[idx]])
 def top(k):
  t=np.argsort(e)[-k:][::-1];return [{'date':str(date[idx[j]]),'observed_mm_day':float(o[j]),'ffn_mm_day':float(p[j]),'lstm_mm_day':float(preds['LSTM'][j]),'ffn_pinn_mm_day':float(preds['FFN-PINN'][j]),'rain_mm':float(rain[idx[j]]),'ffn_sse_share_percent':float(100*e[j]/e.sum()),'max_abs_feature_z':float(abs(zscore[j]).max()),'features_above_fit_max':np.flatnonzero(above[j]).tolist(),'features_below_fit_min':np.flatnonzero(below[j]).tolist()} for j in t]
 report[str(fold)]={'fit_days':len(fit),'eval_days':len(idx),'fit_rain_max_mm':float(rain[fit].max()),'eval_rain_max_mm':float(rain[idx].max()),'fit_discharge_max_mm_day':float(q[fit].max()*24),'eval_discharge_max_mm_day':float(o.max()),'logs':logs,'per_seed_fold_nse':seedstats,'top10_error_days':top(10),'outside_any_feature_fit_range':int(outside.sum()),'outside_feature_sse_percent':float(100*e[outside].sum()/e.sum()),'seasonal':{s:{'days':int((season==s).sum()),'sse_share_percent':float(100*e[season==s].sum()/e.sum()),'pbias':float(100*(p[season==s]-o[season==s]).sum()/o[season==s].sum())} for s in ['DJF','MAM','JJA','SON']}}
 O.extend(o);PP.extend(p);DD.extend(date[idx]);PEAK.extend(top(10))
o=np.array(O);p=np.array(PP);e=(o-p)**2;report['pooled']={'n':len(o),'nse':float(1-e.sum()/((o-o.mean())**2).sum()),'top5_percent':float(100*np.sort(e)[-5:].sum()/e.sum()),'top10_percent':float(100*np.sort(e)[-10:].sum()/e.sum())}
for path in [A/'train_misspec.py',A/'run_gauges.py',A/'newgauges/make_daily_gauges.py']:pin(path)
(out/'diagnosis.json').write_text(json.dumps(report,indent=2));(out/'inputs_sha256.json').write_text(json.dumps(pins,indent=2))
print(json.dumps(report,indent=2))
