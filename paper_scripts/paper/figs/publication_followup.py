"""Redraw only: exact intervals and estimates from existing frozen figure data."""
import ast,numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import v1style
import argparse, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
os.chdir(args.output_dir)
v1style.setup(9)
tree=ast.parse((HERE / 'make_followup_fig.py').read_text());ns={}
for n in tree.body:
 if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['OK','unc','cor','sets'] for t in n.targets):exec(compile(ast.Module(body=[n],type_ignores=[]),'frozen_figure_values','exec'),{},ns)
fig=plt.figure(figsize=(8,7.3));gs=fig.add_gridspec(2,2,height_ratios=[1.1,1],wspace=.4,hspace=.55)
a=fig.add_subplot(gs[0,0]);cats=['Sligo, $m=0.25$','Sligo, $m=0.5$','Little River, $m=0.25$','Little River, $m=0.5$','Neversink, $m=0.5$','Reddies, $m=0.5$']
for k,(values,color,label) in enumerate([(ns['unc'],'#8b99a4','Uncorrected ET'),(ns['cor'],'#1a8a78','Corrected ET')]):
 v=np.array(values);y=np.arange(6)+(k-.5)*.24;a.errorbar(v[:,0],y,xerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt='o' if k else 's',ms=5,color=color,mfc=color if k else 'white',capsize=2,label=label)
a.set_yticks(range(6));a.set_yticklabels(cats,fontsize=8);a.invert_yaxis();a.axvline(0,color=v1style.GREY,lw=.7);a.set_xlabel('Added PBIAS (percentage points)');a.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.25),ncol=2);a.set_title('a  Correcting the ET level',loc='left',fontweight='bold',fontsize=10);a.grid(axis='y',visible=False)
b=fig.add_subplot(gs[0,1]);v=np.array([(.116,.031,.269),(-.024,-.127,.126),(-.002,-.070,.070)]);labels=['Physical penalty','Flow-coupled placebo','Head-only placebo']
for k in range(3):b.errorbar(v[k,0],k,xerr=[[v[k,0]-v[k,1]],[v[k,2]-v[k,0]]],fmt=['o','s','D'][k],color='#1a8a78' if k==0 else '#8b99a4',capsize=3,ms=6)
b.set_yticks(range(3));b.set_yticklabels(labels,fontsize=8);b.invert_yaxis();b.axvline(0,color=v1style.GREY,lw=.7);b.set_xlabel('Added NSE');b.set_title('b  Neversink placebo controls',loc='left',fontweight='bold',fontsize=10);b.grid(axis='y',visible=False)
for j in range(2):
 a=fig.add_subplot(gs[1,j]);a.axhline(0,color=v1style.GREY,lw=.7)
 for (arch,st),(xs,dn,dp,col,ls) in ns['sets'].items():
  v=np.array(dn if j==0 else dp);mk='o' if arch=='LSTM' else '^';a.errorbar(xs,v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt=mk,color=col,ls=ls,ms=5,mfc=col if st=='Sligo' else 'white',capsize=2,elinewidth=.8,lw=1,label=f'{"FFN-original" if arch=="FFN" else arch}, {st}')
 a.set_xscale('log');a.set_xticks([1,10,100,1000]);a.set_xticklabels(['1','10','100','1000']);a.set_xlabel('Penalty weight $\\lambda$');a.set_ylabel('Added NSE' if j==0 else 'Added PBIAS (percentage points)');a.set_title('c  Accuracy against penalty weight' if j==0 else 'd  Bias against penalty weight',loc='left',fontweight='bold',fontsize=10)
 if j==1:a.legend(loc='upper left',fontsize=8)
fig.text(.5,.005,'95% bootstrap intervals · differences from the penalty-free network · FFN comparisons descriptive',ha='center',fontsize=8,color=v1style.GREY)
for ext in ['pdf','svg','png']:fig.savefig('fig_followup.'+ext,bbox_inches='tight',**({'dpi':180} if ext=='png' else {}))
