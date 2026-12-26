#!/usr/bin/env python3
"""Render already-verified grouped attribution CSVs. No model execution."""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
D=Path(sys.argv[1]);font_manager.findfont('Times New Roman',fallback_to_default=False)
plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'mathtext.fontset':'stix'})
methods=['Physical comparator','FFN','FFN-ResCorr','LSTM','LSTM-ResCorr'];groups=['Discharge\nhistory','Released weather\n+ physical memory','Issued radar\nsnapshots'];colors=['#536878','#b58232','#bb5044','#347da6','#138575']
rows=list(csv.DictReader((D/'attributions.csv').open()));rows=[z for z in rows if z['seed'] in ['ensemble','physical']]
assert len(rows)==640
ens={m:np.array([[float(z[k+'_phi_mm_h']) for k in ['Q','W','R']] for z in rows if z['method']==m]) for m in methods}
assert all(a.shape==(128,3) and np.isfinite(a).all() for a in ens.values())
def save(fig,name):
 for e in ['pdf','png','svg']:
  p=D/f'{name}.{e}'
  if p.exists():raise FileExistsError(p)
  fig.savefig(p,dpi=350,facecolor='white')
 plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(8,5.3),sharey=True);fig.subplots_adjust(left=.19,right=.98,bottom=.27,top=.76,wspace=.13)
limit=max(abs(z).max() for z in ens.values())*1000
for j,ax in enumerate(axes):
 for i,method in enumerate(methods):
  vals=ens[method][:,j]*1000;offset=np.zeros(128);t=np.sign(vals)*np.log1p(abs(vals)/2);bins=np.round(t/.14).astype(int)
  for b in np.unique(bins):
   ids=np.flatnonzero(bins==b);n=len(ids);offset[ids]=(np.arange(n)-(n-1)/2)*min(.045,.6/max(1,n-1))
  ax.scatter(vals,i+offset,color=colors[i],s=10,alpha=.55,linewidths=0)
  ax.scatter(vals.mean(),i,marker='D',s=32,facecolors='white',edgecolors='#233340',linewidth=.9,zorder=6)
 ax.set_xscale('symlog',linthresh=2,linscale=.8);ax.set_xlim(-limit*1.4,limit*1.4);ax.set_ylim(4.6,-.6)
 ax.set_xticks([-100,-10,-2,0,2,10,100]);ax.set_xticklabels(['−100','−10','−2','0','2','10','100'],fontsize=8)
 ax.axvline(0,lw=.7,color='#a9b1b7');ax.grid(axis='x',color='#edf0f2',lw=.6);ax.set_axisbelow(True)
 ax.set_title('abc'[j]+'  '+groups[j],loc='left',fontsize=11,pad=13);ax.set_yticks(range(5));ax.set_yticklabels(methods);ax.tick_params(axis='y',length=0)
 ax.set_xlabel('Signed attribution')
fig.text(.19,.95,'Complete hourly predictions · matched grouped attribution',fontsize=13,color='#233340')
fig.text(.19,.89,'128 common hours · 8 TRAIN references · frozen 2015–2018 radar arm',fontsize=10,color='#53636e')
fig.text(.59,.18,'Dots: hourly attributions; diamonds: signed means. Neural rows use three-seed mean predictions.',ha='center',fontsize=8.7)
fig.text(.59,.13,'Units: $10^{-3}$ mm/h. Symmetric-log axes; linear within ±2. Physical row: one calibration.',ha='center',fontsize=9)
fig.text(.59,.08,'W includes completed weather and its derived state; Q includes all discharge-dependent references.',ha='center',fontsize=8.5)
fig.text(.59,.035,'Finite-background information attribution, not causal importance or forcing sensitivity.',ha='center',fontsize=9)
save(fig,'five_method_attribution')
summary=list(csv.DictReader((D/'summary.csv').open()));a=np.array([[float(next(z['mean_abs_ensemble_phi_mm_h'] for z in summary if z['method']==m and z['group']==g))*1000 for g in ['Q','W','R']] for m in methods])
assert np.allclose(a,np.array([np.abs(ens[m]).mean(0)*1000 for m in methods]),rtol=1e-13,atol=1e-13)
fig,ax=plt.subplots(figsize=(7.3,4.2));fig.subplots_adjust(left=.25,right=.86,top=.70,bottom=.19)
im=ax.imshow(a,cmap='Blues',vmin=0,vmax=a.max(),aspect='auto')
ax.set_yticks(range(5));ax.set_yticklabels(methods);ax.set_xticks(range(3));ax.set_xticklabels(groups);ax.xaxis.tick_top();ax.tick_params(axis='both',length=0,pad=9)
for i in range(5):
 for j in range(3):ax.text(j,i,f'{a[i,j]:.2f}',ha='center',va='center',fontsize=12,color='white' if a[i,j]>a.max()*.55 else '#233340')
ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True);ax.grid(which='minor',color='white',lw=2);ax.tick_params(which='minor',length=0)
for spine in ax.spines.values():spine.set_visible(False)
cax=fig.add_axes([.89,.19,.025,.51]);cb=fig.colorbar(im,cax=cax);cb.set_label('Mean |attribution| ($10^{-3}$ mm/h)',fontsize=9);cb.ax.tick_params(labelsize=9)
fig.text(.25,.95,'Which information changes each prediction?',fontsize=13,color='#233340')
fig.text(.25,.89,'Mean absolute grouped attribution · identical hours and TRAIN references',fontsize=9.5,color='#53636e')
fig.text(.56,.09,'Neural rows: attribution of the three-seed mean prediction. Physical row: one calibration.',ha='center',fontsize=9)
fig.text(.56,.035,'Values describe this finite-reference sample; they do not measure forecast skill or causal effects.',ha='center',fontsize=9)
save(fig,'five_method_attribution_magnitudes')
print('Rendered two figures from verified tables; no arithmetic or model run repeated.')
