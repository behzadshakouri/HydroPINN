"""Post hoc FFN feature-response experiment. No execution on import."""
import csv, datetime, hashlib, json, math
from pathlib import Path
import numpy as np
import torch
TAUS = [.5, 1, 2, 4, 8, 16, 32, 64, 128]
RECIPE = 'log1p_short_memory_v1'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_daily(path, require_q=True):
    with open(path) as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['day_start_utc','rain_mm','q_mm_h','q_source','q_flag']:
            raise ValueError('Unexpected daily schema')
        rows = list(reader)
    dates=[]; rain=[]; q=[]
    for row in rows:
        dt=datetime.datetime.strptime(row['day_start_utc'], '%Y-%m-%d %H:%M:%S%z')
        if dt.hour != 5 or dt.minute or dt.second or dt.utcoffset()!=datetime.timedelta(0):
            raise ValueError('Daily start must be 05:00 UTC')
        if dt.year > 2018: raise ValueError('This study admits no post-2018 input')
        if dates and dt.date()-dates[-1] != datetime.timedelta(days=1): raise ValueError('Noncontinuous dates')
        p=float(row['rain_mm'])
        if not math.isfinite(p) or p<0: raise ValueError('Invalid rain')
        z=float(row['q_mm_h']) if require_q and row['q_mm_h'] else np.nan
        if require_q and row['q_mm_h'] and (not math.isfinite(z) or z<0): raise ValueError('Invalid discharge')
        dates.append(dt.date());rain.append(p);q.append(z)
    return np.array([str(d) for d in dates]), np.array(rain), np.array(q)

def features(dates, rain, recipe=RECIPE):
    rain=np.asarray(rain, dtype=np.float64)
    if not np.isfinite(rain).all() or (rain<0).any(): raise ValueError('Invalid raw rain')
    X=np.zeros((len(rain),15))
    for j,tau in enumerate(TAUS):
        a=math.exp(-1/tau); acc=0.
        for i,p in enumerate(rain): acc=a*acc+(1-a)*p; X[i,j]=acc
    if recipe == RECIPE: X[:,9:13]=np.log1p(X[:,:4])
    elif recipe == 'legacy_squared_v1': X[:,9:13]=X[:,:4]**2
    else: raise ValueError('Unknown feature recipe')
    doy=np.array([datetime.date.fromisoformat(str(d)).timetuple().tm_yday for d in dates])
    X[:,13]=np.sin(2*math.pi*doy/365.25);X[:,14]=np.cos(2*math.pi*doy/365.25)
    if not np.isfinite(X).all(): raise ValueError('Nonfinite features')
    return X

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk=torch.nn.Sequential(torch.nn.Linear(15,32),torch.nn.SiLU(),torch.nn.Linear(32,32),torch.nn.SiLU())
        self.head=torch.nn.Linear(32,4)
    def forward(self,x): return self.head(self.trunk(x))

def predict(net, X, config):
    mu=np.array(config['feature_mean']);sd=np.array(config['feature_std'])
    if mu.shape!=(15,) or sd.shape!=(15,) or not np.isfinite(mu).all() or not np.isfinite(sd).all() or (sd<=0).any(): raise ValueError('Invalid feature scaler')
    qm,qs=config['target_mean'],config['target_std']
    if not math.isfinite(qm) or not math.isfinite(qs) or qs<=0:raise ValueError('Invalid target scaler')
    if not np.isfinite(X).all() or any(not torch.isfinite(p).all() for p in net.parameters()): raise ValueError('Nonfinite input/weights')
    net.eval()
    with torch.no_grad(): raw=net(torch.tensor((X-mu)/sd,dtype=torch.float32))[:,0]*qs+qm
    if not torch.isfinite(raw).all(): raise ValueError('Nonfinite raw output before clipping')
    return raw.numpy().astype(np.float64), np.maximum(0,raw.numpy().astype(np.float64))

def save_bundle(folder,net,config):
    folder=Path(folder);folder.mkdir(exist_ok=False)
    np.savez(folder/'weights.npz',**{k:v.detach().numpy() for k,v in net.state_dict().items()})
    (folder/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    (folder/'manifest.json').write_text(json.dumps({n:sha(folder/n) for n in ['weights.npz','config.json']},indent=2)+'\n')

def load_bundle(folder):
    folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_text())
    for n in ['weights.npz','config.json']:
        if sha(folder/n)!=manifest[n]:raise ValueError('Bundle hash mismatch')
    config=json.loads((folder/'config.json').read_text())
    if config['recipe']!=RECIPE or config['version']!=1: raise ValueError('Unknown bundle schema/recipe')
    net=Net()
    with np.load(folder/'weights.npz',allow_pickle=False) as z:
        state={k:torch.from_numpy(z[k].copy()) for k in z.files}
    net.load_state_dict(state,strict=True)
    return net,config

def fit(dates,rain,q,fold,seed,epochs=600):
    torch.set_num_threads(1);X=features(dates,rain);years=np.array([int(str(d)[:4]) for d in dates]);fitidx=np.flatnonzero((np.arange(len(q))>=128)&(years<fold)&np.isfinite(q))
    if len(fitidx)<800:raise ValueError('Insufficient training support')
    mu=X[fitidx].mean(0);sd=np.maximum(X[fitidx].std(0),1e-9);qm=q[fitidx].mean();qs=q[fitidx].std()
    if not np.isfinite(qs) or qs<=0:raise ValueError('Invalid training target scale')
    config={'version':1,'recipe':RECIPE,'fold':int(fold),'seed':int(seed),'epochs':epochs,'fit_days':len(fitidx),'feature_mean':mu.tolist(),'feature_std':sd.tolist(),'target_mean':float(qm),'target_std':float(qs),'architecture':'15-32-SiLU-32-SiLU-4','optimizer':'Adam','learning_rate':.002,'weight_decay':.0001,'batch_size':128,'checkpoint':'fixed_last','torch_version':torch.__version__,'numpy_version':np.__version__}
    xf=torch.tensor((X[fitidx]-mu)/sd,dtype=torch.float32);yf=torch.tensor((q[fitidx]-qm)/qs,dtype=torch.float32)
    torch.manual_seed(seed);net=Net();initial={k:v.detach().clone() for k,v in net.state_dict().items()};opt=torch.optim.Adam(net.parameters(),lr=.002,weight_decay=.0001);logs=[]
    for epoch in range(epochs):
        net.train();perm=torch.randperm(len(fitidx));losses=[]
        for start in range(0,len(fitidx),128):
            ix=perm[start:start+128];opt.zero_grad();y=net(xf[ix]);loss=torch.nn.functional.mse_loss(y[:,0],yf[ix])
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):raise ValueError('Nonfinite gradient')
            opt.step();losses.append(loss.item())
        if epoch%25==0 or epoch==epochs-1:logs.append([epoch,float(np.mean(losses))])
    change=sum(float(torch.sum((v-initial[k])**2)) for k,v in net.state_dict().items())
    if not change>0:raise ValueError('No parameter change')
    config['parameter_change_squared']=change
    return net,config,logs,X
