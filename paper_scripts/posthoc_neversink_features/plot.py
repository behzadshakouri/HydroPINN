"""Post hoc feature-test diagnostic panels from saved rows, never model inference."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'paper/figs'))
import v1style

def main(root,output):
    root=Path(root);output=Path(output);output.mkdir(exist_ok=True,parents=True);d=json.loads((root/'independent_review.json').read_text());v1style.setup(9);old='#c4903a';new='#2f80a8';fig=plt.figure(figsize=(8,5.7));gs=fig.add_gridspec(2,2,height_ratios=[1,1.1],hspace=.55,wspace=.35)
    a=fig.add_subplot(gs[0,0])
    for j,fold in enumerate([2016,2017,2018]):
        for name,col,offset,mk in [('original',old,-.1,'s'),('candidate',new,.1,'o')]:a.plot(j+offset,d['folds'][str(fold)][name]['nse'],mk,color=col,ms=7,label=name if j==0 else None)
    a.axhline(0,lw=.7,color=v1style.GREY);a.set_xticks(range(3));a.set_xticklabels([2016,2017,2018]);a.set_ylabel('Five-seed ensemble NSE');a.set_title('a  Same three scored folds',loc='left',fontweight='bold');a.legend(['Original squared features','Log1p feature candidate'],fontsize=8,loc='lower left');a.grid(axis='x',visible=False)
    b=fig.add_subplot(gs[0,1])
    for j,(name,col,mk) in enumerate([('seed_original',old,'s'),('seed_candidate',new,'o')]):
        scores=[r['nse'] for r in d[name]];b.scatter(np.full(5,j),scores,marker=mk,color=col,s=28);key='original' if j==0 else 'candidate';b.scatter(j,d[key]['nse'],marker='D',s=70,facecolors='none',edgecolors=v1style.INK,linewidths=1.2,zorder=5)
    b.axhline(0,lw=.7,color=v1style.GREY);b.set_xticks([0,1]);b.set_xticklabels(['Original','Log1p candidate']);b.set_ylabel('Pooled NSE');b.set_title('b  Five seeds; open diamond: ensemble',loc='left',fontweight='bold');b.set_xlim(-.6,1.6);b.grid(axis='x',visible=False)
    c=fig.add_subplot(gs[1,:]);pred=[];base=[]
    for seed in range(42,47):
        p=json.loads((root/f'ny_ffn_log1p_2018_{seed}/predictions.json').read_text());oldp=json.loads(Path(json.loads((root/'protocol.json').read_text())['controls'][f'2018_{seed}']).read_text());pred.append(p['pred']);base.append(oldp['pred'])
    dates=np.array(p['date'],dtype='datetime64[D]');mask=(dates>=np.datetime64('2018-07-15'))&(dates<=np.datetime64('2018-08-02'));o=np.array([float(x) if x is not None else np.nan for x in p['obs']])*24
    c.plot(dates[mask],o[mask],color=v1style.INK,marker='o',ms=4,lw=2,label='Observed');c.plot(dates[mask],np.mean(base,axis=0)[mask]*24,color=old,marker='s',mfc='white',ms=4,ls='--',label='Original FFN');c.plot(dates[mask],np.mean(pred,axis=0)[mask]*24,color=new,marker='D',mfc='white',ms=4,label='Log1p FFN')
    from matplotlib.dates import DateFormatter,DayLocator
    c.xaxis.set_major_locator(DayLocator(interval=4));c.xaxis.set_major_formatter(DateFormatter('%d %b'));c.set_ylabel('Daily flow (mm/day)');c.set_ylim(bottom=0);c.set_title('c  Previously diagnosed July 2018 wet spell',loc='left',fontweight='bold');c.legend(fontsize=8)
    fig.text(.5,.005,'Post hoc reused development · original controls retained · no independent confirmation',ha='center',fontsize=8,color=v1style.GREY)
    for ext in ['pdf','svg','png']:fig.savefig(output/('fig_neversink_features.'+ext),bbox_inches='tight',**({'dpi':180} if ext=='png' else {}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output-dir',required=True);a=p.parse_args();main(a.root,a.output_dir)
