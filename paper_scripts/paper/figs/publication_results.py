"""Publication layouts from existing saved predictions only; no fitting."""
from pathlib import Path
import os, sys, json, ast
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.lines import Line2D
HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', type=Path, required=True)
parser.add_argument('--workspace', type=Path, help='Paper workspace containing the two analysis directories')
args = parser.parse_args()
if args.workspace: os.environ['HYDROPINN_PAPER_WORKSPACE'] = str(args.workspace.resolve())
args.output_dir.mkdir(parents=True, exist_ok=True)
os.chdir(args.output_dir)
from publication_data import *
v1style.setup(9)
def display(m): return 'FFN-original' if m == 'FFN' else m
_base_handles = v1style.handles
def _recipe_handles(*args, **kwargs):
    hs = _base_handles(*args, **kwargs)
    for h in hs: h.set_label(display(h.get_label()))
    return hs
v1style.handles = _recipe_handles
metrics={st:{m:{'n':len(obs[st]),'nse':float(nse(obs[st],ens[st][m])), 'pbias':float(pb(obs[st],ens[st][m])), 'r':float(np.corrcoef(obs[st],ens[st][m])[0,1]),'sd_ratio':float(ens[st][m].std()/obs[st].std())} for m in M} for st in data}
def save(fig,name):
    for ext in ['pdf','svg','png']: fig.savefig(name+'.'+ext,bbox_inches='tight',**({'dpi':180} if ext=='png' else {}))
    plt.close(fig)
def title(a,t): a.set_title(t,loc='left',fontsize=10,fontweight='bold',pad=8)
def sy(a,axis='y'):
    getattr(a,'set_'+axis+'scale')('symlog',linthresh=.1,linscale=.5)
    getattr(a,'set_'+axis+'ticks')([0,.1,1,10,100]); getattr(a,'set_'+axis+'ticklabels')(['0','0.1','1','10','100'])
def legend(fig,y=1):
    fig.legend(handles=[Line2D([],[],color=INK,lw=2.1,label='Observed')]+v1style.handles(),loc='upper center',bbox_to_anchor=(.5,y),ncol=4,fontsize=9,columnspacing=1.5)
# Calendar-correct hydrographs: preserve old selected peaks, insert NaNs for missing days.
fig=plt.figure(figsize=(8,7.2)); gs=fig.add_gridspec(4,3,hspace=.9,wspace=.28); event_dates={}
for r,st in enumerate(data):
    dd=np.array(dates[st],dtype='datetime64[D]'); full=np.arange(np.datetime64('2018-01-01'),np.datetime64('2019-01-01')); lookup={d:i for i,d in enumerate(dd)}
    def aligned(vals,cal): return np.array([vals[lookup[d]] if d in lookup else np.nan for d in cal])
    a=fig.add_subplot(gs[2*r,:]); a.plot(full,aligned(obs[st],full),color=INK,lw=2,zorder=4)
    for m in M: v1style.line(a,full,aligned(ens[st][m],full),m,lw=1,ms=3.5,every=34)
    sy(a); a.set_ylim(0,max(obs[st][dd>=np.datetime64('2018-01-01')].max(),max(ens[st][m][dd>=np.datetime64('2018-01-01')].max() for m in M))*1.2)
    a.xaxis.set_major_locator(md.MonthLocator(interval=2)); a.xaxis.set_major_formatter(md.DateFormatter('%b')); a.set_ylabel('Flow (mm/day)'); title(a,f'{"ab"[r]}  {NAME[st]} · 2018')
    event_dates[st]=[]
    for k,ev in enumerate(events(obs[st],dates[st],2018)):
        peak=dd[ev]; event_dates[st].append(str(peak)); cal=np.arange(peak-np.timedelta64(12,'D'),peak+np.timedelta64(13,'D')); xx=np.arange(-12,13)
        b=fig.add_subplot(gs[2*r+1,k]); yy=aligned(obs[st],cal); b.fill_between(xx,0,yy,color='#e6ebef'); b.plot(xx,yy,color=INK,lw=2,marker='o',ms=3,zorder=4)
        for m in M: v1style.line(b,xx,aligned(ens[st][m],cal),m,lw=1,ms=3.5,every=4)
        b.set_xlim(-12,12); b.set_ylim(bottom=0); b.set_xticks([-12,0,12]); b.set_xlabel('Calendar days from peak'); title(b,f'{"cde"[k] if r==0 else "fgh"[k]}  {peak}')
        if k==0: b.set_ylabel('Flow (mm/day)')
legend(fig,1.01); fig.subplots_adjust(top=.89); save(fig,'fig_hydro')
# Larger 4 x 3 panels, true zeros and no discarded extremes.
fig,ax=plt.subplots(4,3,figsize=(8,9.1),sharex=True,sharey=True)
lim=max(max(obs[s].max(),max(ens[s][m].max() for m in M)) for s in data)*1.15
for si,st in enumerate(data):
    for j,m in enumerate(M):
        a=ax[si*2+j//3,j%3]; o=obs[st]; p=ens[st][m]
        a.scatter(o,p,marker=MK[m],s=12,facecolors='none',edgecolors=COL[m],linewidths=.6,alpha=.6,rasterized=True); a.plot([0,lim],[0,lim],color=INK,lw=.8)
        sy(a,'x'); sy(a); a.set_xlim(0,lim); a.set_ylim(0,lim)
        title(a,f'{chr(97+si*6+j)}  {"Process model" if m=="Process model" else display(m)}'); a.text(.04,.95,f'NSE {nse(o,p):.2f} · PBIAS {pb(o,p):+.0f}%',transform=a.transAxes,va='top',fontsize=8.5,bbox=dict(fc='white',ec='none',alpha=.9,pad=2))
        if j%3==0: a.set_ylabel(NAME[st]+'\nSimulated (mm/day)')
        if si*2+j//3==3: a.set_xlabel('Observed (mm/day)')
fig.tight_layout(h_pad=1.8,w_pad=1); save(fig,'fig_onetoone')
# Larger Taylor quarter planes; leave RMS annotations out to avoid collisions.
fig=plt.figure(figsize=(8,6.5)); gs=fig.add_gridspec(2,2,height_ratios=[1.65,1],hspace=.53,wspace=.27)
for k,st in enumerate(data):
    a=fig.add_subplot(gs[0,k]); theta=np.linspace(0,np.pi/2,200); R=1.5
    for rad in [.5,1,1.5]: a.plot(rad*np.cos(theta),rad*np.sin(theta),color=GRID,lw=.9); a.text(rad*.06,rad*.998,f'{rad:g}',fontsize=8,color=GREY)
    for corr in [.2,.4,.6,.8,.9,.95]:
        th=np.arccos(corr); a.plot([0,R*np.cos(th)],[0,R*np.sin(th)],color=GRID,lw=.7); a.text((R+.035)*np.cos(th),(R+.035)*np.sin(th),str(corr),fontsize=8,ha='center',va='center',color=GREY)
    for m in M:
        mm=metrics[st][m]; x=mm['sd_ratio']*mm['r']; y=mm['sd_ratio']*np.sqrt(1-mm['r']**2); a.plot(x,y,MK[m],ms=8,color=COL[m],mec=INK,mew=.6,zorder=5)
    a.plot(1,0,'*',ms=13,color=INK,clip_on=False,zorder=6); a.set_aspect('equal'); a.set_xlim(0,1.6); a.set_ylim(0,1.6); a.set_xticks([0,.5,1,1.5]); a.set_yticks([]); a.grid(False); a.set_xlabel('Standard deviation / observed'); title(a,f'{"ab"[k]}  {NAME[st]}'); a.text(.65,1.5,'Correlation',fontsize=9,color=GREY,rotation=-24)
b=fig.add_subplot(gs[1,:]); b.axhline(0,color=GREY,lw=.8)
for j,m in enumerate(M):
    for k,st in enumerate(data): b.plot(j+(-.10 if k==0 else .10),metrics[st][m]['pbias'],MK[m],ms=8,mfc=COL[m] if k==0 else 'white',mec=COL[m],mew=1.2)
b.set_xticks(range(6)); b.set_xticklabels([display(m).replace('Process model','Process\nmodel') for m in M]); b.set_ylabel('PBIAS (%)'); title(b,'c  Volume bias · filled: Sligo Creek; open: Little River'); b.grid(axis='x',visible=False)
fig.legend(handles=v1style.handles(),loc='lower center',ncol=3,fontsize=9,bbox_to_anchor=(.5,-.045)); save(fig,'fig_taylor')
# FDC + directly labelled error-share heatmaps, common colour scale.
fig,ax=plt.subplots(2,2,figsize=(8,6.5),gridspec_kw={'height_ratios':[1.2,1]},layout='constrained'); shares={}
for k,st in enumerate(data):
    a=ax[0,k]; o=obs[st]; ex=100*(np.arange(len(o))+1)/(len(o)+1); a.plot(ex,np.sort(o)[::-1],color=INK,lw=2.2,zorder=4)
    for m in M: v1style.line(a,ex,np.sort(ens[st][m])[::-1],m,lw=1,ms=4,every=len(o)//8)
    sy(a); a.set_ylim(bottom=0); a.set_xlabel('Exceedance probability (%)'); a.set_ylabel('Flow (mm/day)'); title(a,f'{"ab"[k]}  {NAME[st]}')
    edges=np.percentile(o,[0,25,50,75,90,99,100]); cls=np.digitize(o,edges[1:-1]); values=np.array([[100*np.square(ens[st][m]-o)[cls==c].sum()/np.square(ens[st][m]-o).sum() for c in range(6)] for m in M]); shares[st]=values.tolist(); assert np.allclose(values.sum(1),100)
    q=ax[1,k]; im=q.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto'); q.grid(False); q.set_xticks(range(6)); q.set_xticklabels(['0–25','25–50','50–75','75–90','90–99','99–100'],rotation=35,ha='right'); q.set_yticks(range(6)); q.set_yticklabels([display(m).replace('Process model','Process\nmodel') for m in M],fontsize=8); q.set_xlabel('Observed-flow percentile (%)'); title(q,f'{"cd"[k]}  Share of squared error')
    for i in range(6):
        for j in range(6): q.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if values[i,j]>50 else INK)
fig.colorbar(im,ax=list(ax[1]),label='Within-method share (%)',shrink=.8,pad=.02)
fig.legend([Line2D([],[],color=INK,lw=2)]+v1style.handles(),['Observed']+[display(m) for m in M],loc='outside upper center',ncol=4,fontsize=9); save(fig,'fig_fdc')
# Facets remove all horizontal offsets from the dose-response graphic.
tree=ast.parse((HERE/'make_figs.py').read_text()); D=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='D' for t in n.targets))
fig,ax=plt.subplots(2,2,figsize=(8,5.5),sharex=True,sharey=True,layout='constrained'); cats=['#2f80a8','#1a8a78','#c9594a','#c4903a']; shapes=['o','s','^','D']
for k,(name,v) in enumerate(D.items()):
    a=ax.flat[k]; v=np.array(v); x,y,lo,hi=v.T; a.axhspan(-5,5,color='#eef1f3',zorder=0); a.axhline(0,color=GREY,lw=.7); a.axvline(1,color=GREY,ls='--',lw=.8); a.plot(x,y,color=cats[k],lw=1.4); a.errorbar(x,y,yerr=[y-lo,hi-y],fmt=shapes[k],ms=7,color=cats[k],mec='white',mew=.7,capsize=3); a.set_xscale('log'); a.set_xlim(.25,10); a.set_ylim(-13,70); a.set_xticks([.3,1,3,10]); a.set_xticklabels(['0.3','1','3','10']); title(a,f'{chr(97+k)}  {name}'); a.text(.97,.95,'95% bootstrap interval',transform=a.transAxes,ha='right',va='top',fontsize=8,color=GREY)
    if k//2: a.set_xlabel('Capacity-to-demand index $s$')
    if k%2==0: a.set_ylabel('Added PBIAS (percentage points)')
fig.suptitle('LSTM: water-balance penalty minus penalty-free control',fontsize=11); save(fig,'fig_dose_response')
json.dump({'metrics':metrics,'selected_peak_dates_unchanged':event_dates,'error_shares':shares,'dose_reported_coordinates':D,'notes':['No fitting or acquisition','Unchanged saved predictions and five-seed arithmetic means','Calendar gaps retained as missing; event centres unchanged','No horizontal offset in dose-response coordinates']},open('publication_figure_evidence.json','w'),indent=2)
print('Completed five figures from unchanged saved predictions; evidence saved.')
