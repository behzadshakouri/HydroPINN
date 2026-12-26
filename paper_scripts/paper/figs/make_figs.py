import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v1style
v1style.setup(9.5)
INK=v1style.INK; MUTED=v1style.GREY
CAT={'Sligo Creek, MD':'#2f80a8','Little River, CA':'#1a8a78','Neversink River, NY':'#c9594a','Reddies River, NC':'#c4903a'}
MK={'Sligo Creek, MD':'o','Little River, CA':'s','Neversink River, NY':'^','Reddies River, NC':'D'}
# (s, dPBIAS, lo, hi) LSTM, P1 minus control, from tables in the paper (frozen reports)
D={
'Sligo Creek, MD':[(0.32,53.6,44.7,64.7),(0.65,33.0,24.9,42.1),(1.29,8.8,2.1,15.0),(2.59,3.2,-2.7,8.2),(5.18,2.2,-2.5,6.4)],
'Little River, CA':[(0.50,12.9,5.8,23.7),(1.01,9.5,2.3,19.2),(2.02,2.7,-4.1,10.8),(4.04,1.3,-5.2,8.4),(8.07,-1.9,-8.2,5.0)],
'Neversink River, NY':[(0.63,8.6,1.0,16.4),(1.26,1.7,-5.1,8.7),(2.52,-0.9,-7.1,5.6)],
'Reddies River, NC':[(0.63,34.4,25.8,44.2),(1.25,9.2,-1.2,18.5),(2.50,0.6,-9.0,9.6)],
}
OFF={'Sligo Creek, MD':0.94,'Neversink River, NY':1.06}   # small horizontal offsets so points at nearly the same s stay visible
def dose(ax, big=False):
    ax.axhspan(-5,5,color='#eeeeee',zorder=0)
    ax.axhline(0,color=MUTED,lw=0.8,zorder=1)
    ax.axvline(1,color=MUTED,lw=0.8,ls=(0,(4,3)),zorder=1)
    for k,v in D.items():
        x=[a[0]*OFF.get(k,1.0) for a in v]; y=[a[1] for a in v]
        e=[[a[1]-a[2] for a in v],[a[3]-a[1] for a in v]]
        ax.plot(x,y,color=CAT[k],lw=1.4,zorder=2)
        ax.errorbar(x,y,yerr=e,fmt=MK[k],color=CAT[k],mfc=CAT[k],mec='white',mew=0.8,ms=7,elinewidth=1.1,capsize=2.5,zorder=3,label=k)
    ax.set_xscale('log'); ax.set_xticks([0.3,0.5,1,2,4,8]); ax.set_xticklabels(['0.3','0.5','1','2','4','8'])
    ax.set_xlabel('capacity-to-demand index $s$ (computed before any network is trained)')
    ax.set_ylabel('volume bias added by the penalty\n(PBIAS points, LSTM)')
    ax.text(1.03,62,'$s=1$: ET capacity equals rainfall minus runoff',color=MUTED,fontsize=8,va='top')
    ax.text(0.29,-3.6,'within $\\pm5$ points',color=MUTED,fontsize=8,va='top')
    for s in ('top','right'): ax.spines[s].set_visible(False)
    ax.set_ylim(-12,68); ax.set_xlim(0.27,9.5)
    ax.legend(frameon=False,loc='upper right',fontsize=8.5,bbox_to_anchor=(1.0,0.86))
# Figure: dose-response
fig,ax=plt.subplots(figsize=(6.4,4.0)); dose(ax); fig.tight_layout(); fig.savefig('fig_dose_response.pdf'); fig.savefig('fig_dose_response.png',dpi=200); plt.close(fig)
# (graphical abstract now made by make_ga.py)
# Figure: study design flowchart
fig,ax=plt.subplots(figsize=(7.4,3.6)); ax.set_xlim(0,100); ax.set_ylim(3,48); ax.axis('off')
def box(x,y,w,h,t,fc='#f4f6f8',ec='#7a8794',b=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.2',fc=fc,ec=ec,lw=1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8,color=INK,fontweight='bold' if b else 'normal',linespacing=1.25)
def arr(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=9,color=MUTED,lw=1))
box(1,31,19,15,'Daily data\nAORC rain, USGS flow\n4 catchments\nfolds fit to $Y-1$, score $Y$')
box(26,31,21,15,'Conceptual model\n9 parameters, calibrated\non the fit window only\n(fixed)')
box(53,38,21,9,'Index $s=m\\,\\overline{ET}/(\\overline{P}-\\overline{Q})$\nbefore any network fit',fc='#fff4e5',ec='#c98a2b')
box(53,26,21,9,'Misspecify the model:\nET $\\times m$ (0.25 to 4),\nor shift its season',fc='#fdeaea',ec='#b8554f')
box(26,5,21,19,'Networks (5 seeds)\nFFN, LSTM: no penalty\nFFN-PINN, LSTM-PINN:\n+ $\\lambda\\cdot$ water-balance loss\n(from the possibly\nwrong model)\nPINN: FFN, large $\\lambda$')
box(53,8,21,13,'Controls\nhead-only placebo, rain\nrolled 173 d, unused\nparameter, head scales')
box(79,18,20,22,'Outcomes vs. control\n$\\Delta$NSE, $\\Delta$log-NSE,\n$\\Delta$PBIAS\ntwo-level bootstrap\n(seeds $\\times$ month blocks)\nrules fixed in advance',fc='#eaf3fb',ec='#4a86b8')
arr(20,38.5,26,38.5); arr(47,40,53,42.5); arr(47,36,53,31); arr(47,14.5,53,14.5); arr(36.5,31,36.5,24); arr(74,42,79,33); arr(74,30,79,28); arr(74,15,79,22)
fig.tight_layout(); fig.savefig('fig_design.pdf'); fig.savefig('fig_design.png',dpi=200); plt.close(fig)
