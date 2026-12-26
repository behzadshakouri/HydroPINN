"""Frozen-output diagnosis: fold/seed NSE, moment decomposition and largest errors."""
import json,csv,hashlib
from pathlib import Path
import numpy as np
import argparse, os
parser = argparse.ArgumentParser(description='Read saved predictions and diagnose weak NSEs; no fitting or acquisition.')
parser.add_argument('--workspace', type=Path, default=Path(os.environ.get('HYDROPINN_PAPER_WORKSPACE', '/home/arash/Dropbox/HydroPINN paper')))
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
R = args.workspace.resolve(); M = R/'analysis_20261224_misspec'; U = R/'analysis_20261223_pinn_loss'
def stpaths(st, arch, var, lam):
    folds = [2015,2016,2017,2018] if st == 'sligo' else [2016,2017,2018]
    out = []
    for f in folds:
        if st in ['ny','nc']:
            files = [M/'runs_gauges'/f'{st}_{arch}_{var}_cal_{lam:g}_{f}_{seed}.json' for seed in range(42,47)]
        else:
            base = U/('dev_runs' if st == 'sligo' else 'transfer/runs')
            prefix = '' if st == 'sligo' else 'littleriver_'
            files = [base/f'{prefix}{arch}_{var}_{lam:g}_{f}_{seed}.json' for seed in range(42,47)]
        out.append((f, files))
    return out
report={};pins={}
def read(p):
 b=p.read_bytes();pins[str(p)]=hashlib.sha256(b).hexdigest();return json.loads(b)
def metric(o,p):
 e=(p-o)**2;den=((o-o.mean())**2).sum(); bias=len(o)*(p.mean()-o.mean())**2; amp=len(o)*(p.std()-o.std())**2; timing=2*len(o)*p.std()*o.std()*(1-np.corrcoef(o,p)[0,1]); top=np.argsort(e)[-5:][::-1]
 assert np.isclose(e.sum(),bias+amp+timing)
 return dict(n=len(o),nse=float(1-e.sum()/den),pbias=float(100*(p-o).sum()/o.sum()),correlation=float(np.corrcoef(o,p)[0,1]),sd_ratio=float(p.std()/o.std()),sse=float(e.sum()),sst=float(den),nse_loss_mean_bias=float(bias/den),nse_loss_variance_mismatch=float(amp/den),nse_loss_imperfect_correlation=float(timing/den),top5_sse_percent=float(100*e[top].sum()/e.sum()),top5_indices=top.tolist())
for st in ['sligo','lr','ny','nc']:
 report[st]={};folds=[2015,2016,2017,2018] if st=='sligo' else [2016,2017,2018]
 configs={'FFN':('ffn','none',0),'LSTM':('lstm','none',0),'FFN-PINN':('ffn','P1',10),'LSTM-PINN':('lstm','P1',1),'PINN-100':None,'PINN-1000':None,'Process model':None}
 for name,c in configs.items():
  O=[];P=[];D=[];seeds=[[] for _ in range(5)]; per={}
  for f in folds:
   if name=='Process model':
    p=U/f'cpp_folds/physical_{f}/predictions.csv' if st=='sligo' else U/f'transfer/cpp/physical_littleriver_{f}/predictions.csv' if st=='lr' else M/f'calib/{st}_{f}/predictions.csv';b=p.read_bytes();pins[str(p)]=hashlib.sha256(b).hexdigest();rows=list(csv.DictReader(b.decode().splitlines()));o=np.array([float(z['observed_mm_h']) for z in rows]); pp=np.array([[float(z['predicted_mm_h']) for z in rows]]);d=[z['date'] for z in rows]
   else:
    paths=dict(stpaths(st,*c))[f] if c else [M/('runs_pinn' if st in ['sligo','lr'] else 'runs_pinn_gauges')/f'{st}_ffn_P1_{name.split("-")[1]}_{f}_{s}.json' for s in range(42,47)];zs=[read(p) for p in paths];o=np.array(zs[0]['obs']);d=zs[0]['date'];pp=np.array([z['pred'] for z in zs]);assert all(z['date']==d and np.array_equal(np.array(z['obs']),o,equal_nan=True) for z in zs)
   mask=np.isfinite(o);o=o[mask];pp=pp[:,mask];d=np.array(d)[mask].tolist();p=pp.mean(0);assert np.isfinite(pp).all();mm=metric(o,p);mm['top5_dates']=[d[i] for i in mm.pop('top5_indices')];per[str(f)]=mm;O.extend(o);P.extend(p);D.extend(d)
   for si in range(5):seeds[si].extend(pp[min(si,len(pp)-1)])
  o=np.array(O);p=np.array(P);mm=metric(o,p);mm['top5_dates']=[D[i] for i in mm.pop('top5_indices')];mm['folds']=per;mm['single_seed_nse']=[metric(o,np.array(s))['nse'] for s in seeds] if name!='Process model' else None;report[st][name]=mm
out=args.output_dir;out.mkdir(parents=True, exist_ok=True);(out/'results.json').write_text(json.dumps(report,indent=2));(out/'inputs_sha256.json').write_text(json.dumps(pins,indent=2))
for st,rs in report.items():
 print('\n'+st)
 for name,v in rs.items():
  print(name,'NSE',round(v['nse'],3),'bias',round(v['pbias'],1),'r',round(v['correlation'],3),'sd',round(v['sd_ratio'],2),'folds',[(f,round(x['nse'],3)) for f,x in v['folds'].items()],'lossparts',[round(v[k],3) for k in ['nse_loss_mean_bias','nse_loss_variance_mismatch','nse_loss_imperfect_correlation']],'top5%',round(v['top5_sse_percent'],1))
