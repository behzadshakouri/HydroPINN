"""Fabricated-only plumbing and legacy feature/initialisation checks; no research fit."""
import ast, datetime, json, tempfile
from pathlib import Path
import numpy as np
import torch
import model

def main(output,legacy):
    torch.set_num_threads(1);checks=[]
    def check(label,ok):
        if not ok:raise AssertionError(label)
        checks.append(label)
    dates=np.array([str(datetime.date(2009,1,1)+datetime.timedelta(days=i)) for i in range(1461)])
    rain=np.maximum(0,8*np.sin(np.arange(len(dates))*.31)+3);q=(.05+.007*np.convolve(rain,np.ones(5)/5,mode='same'))
    X=model.features(dates,rain);old=model.features(dates,rain,'legacy_squared_v1')
    check('Only four feature columns change',np.array_equal(X[:,:9],old[:,:9]) and np.array_equal(X[:,13:],old[:,13:]))
    check('Candidate columns exactly log1p of short filters',np.array_equal(X[:,9:13],np.log1p(X[:,:4])))
    for tau,j in zip(model.TAUS,range(9)):
        reference=np.zeros(len(rain));a=np.exp(-1/tau)
        for i,p in enumerate(rain):reference[i]=(a*reference[i-1] if i else 0)+(1-a)*p
        check('Independent scalar filter '+str(tau),np.allclose(reference,X[:,j],rtol=1e-14,atol=1e-14))
    tree=ast.parse(Path(legacy).read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Net');ns={'torch':torch,'WIDTH':32};exec(compile(ast.Module(body=[node],type_ignores=[]),'legacy_net','exec'),ns)
    torch.manual_seed(42);a=ns['Net']('ffn');torch.manual_seed(42);b=model.Net()
    check('Legacy initialization order and all weights exact',all(torch.equal(a.state_dict()[k],v) for k,v in b.state_dict().items()))
    xx=torch.tensor(old[:20],dtype=torch.float32);ya=a(xx);yb=b(xx);check('Legacy raw forward exact',torch.equal(ya,yb))
    ya[:,0].sum().backward();yb[:,0].sum().backward();check('Legacy gradients exact',all(torch.equal(pa.grad,pb.grad) for pa,pb in zip(a.parameters(),b.parameters())))
    net,config,logs,_=model.fit(dates,rain,q,2012,42,epochs=2)
    check('Actual fabricated parameter updates',config['parameter_change_squared']>0)
    before,pred=model.predict(net,X,config)
    with tempfile.TemporaryDirectory() as td:
        folder=Path(td)/'bundle';model.save_bundle(folder,net,config);reloaded,c=model.load_bundle(folder);raw,p2=model.predict(reloaded,X,c)
        check('NPZ checkpoint reload exactly equal',np.array_equal(before,raw) and np.array_equal(pred,p2))
        changed=rain.copy();changed[1200:]+=200;raw2,_=model.predict(reloaded,model.features(dates,changed),c)
        check('Future-rain causality after reload',np.array_equal(raw[:1200],raw2[:1200]))
        check('Future perturbation is effective',not np.array_equal(raw[1200:],raw2[1200:]))
        try:model.save_bundle(folder,net,config);ok=False
        except FileExistsError:ok=True
        check('Checkpoint overwrite refused',ok)
        with (folder/'weights.npz').open('ab') as stream:stream.write(b'corrupt')
        try:model.load_bundle(folder);ok=False
        except ValueError:ok=True
        check('Corrupt weights rejected by hash',ok)
    for bad in [np.nan,np.inf,-1]:
        rr=rain.copy();rr[2]=bad
        try:model.features(dates,rr);ok=False
        except ValueError:ok=True
        check('Invalid rain rejected '+str(bad),ok)
    bad=X.copy();bad[0,0]=np.inf
    try:model.predict(net,bad,config);ok=False
    except ValueError:ok=True
    check('Nonfinite inference features rejected',ok)
    with torch.no_grad():next(net.parameters()).fill_(float('nan'))
    try:model.predict(net,X,config);ok=False
    except ValueError:ok=True
    check('Nonfinite parameters rejected before clipping',ok)
    Path(output).write_text(json.dumps({'passed':len(checks),'checks':checks,'synthetic_epochs':2,'research_fits':0,'torch':torch.__version__},indent=2)+'\n')
    print(len(checks),'checks passed; no research fit')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--legacy-trainer',required=True);a=p.parse_args();main(a.output,a.legacy_trainer)
