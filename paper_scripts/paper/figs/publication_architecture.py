"""Schematic only: matches the saved training recipe; no model execution."""
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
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
fig,ax=plt.subplots(figsize=(8,5.3));ax.set_xlim(0,100);ax.set_ylim(0,72);ax.axis('off')
def box(x,y,w,h,t,fc='#f3f6f8',ec='#8b99a4',fs=9):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.4,rounding_size=1',fc=fc,ec=ec,lw=1));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,linespacing=1.4)
def arr(x,y,xx,yy,color='#7a8794'):ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=11,lw=1,color=color))
ax.text(0,71,'Rainfall–runoff prediction with an optional water-balance loss',fontsize=13,fontweight='bold',va='top')
box(0,39,24,23,'NETWORK INPUTS\nRainfall + seasonal terms\n\nFFN: 15 features\nLSTM: 90 daily steps\nNo observed discharge',fs=9)
box(31,44,22,13,'NEURAL TRUNK\nFFN: width 32, SiLU\nLSTM: width 32')
box(61,49,37,13,'DISCHARGE OUTPUT\nStandardised prediction → data MSE\nBack-transform to flow for the penalty',fc='#eaf3fb',ec='#2f80a8')
box(31,24,22,14,'AUXILIARY OUTPUTS\nBounded soil storage $S$\nNonnegative stores $F$, $G$\nUnused when $\\lambda=0$',fc='#fff5e6',ec='#c4903a')
box(61,23,37,20,'WATER-BALANCE LOSS\n$r_t=\\Delta(S+F+G)_t$\n$\\quad-[P_t-\\mathrm{ET}(S_t)-\\max(Q_t,0)]$\n$\\mathcal{L}=\\mathrm{MSE}+\\lambda\\,\\overline{r^2}/\\sigma^2$',fc='#fbeeee',ec='#c9594a',fs=10)
box(0,1,46,15,'FROZEN PROCESS-MODEL CALIBRATION\nTraining period only\nSupplies $C$, ET law and storage scales\nET coefficients may be multiplied by $m$',fc='#eef7f3',ec='#1a8a78')
box(53,1,45,15,'TRAINING DISCHARGE STATISTICS\nTarget normalisation and $\\sigma$\n$\\sigma=24\\,\\mathrm{std}(Q_{\\mathrm{fit}})$ in mm/day\nNot an input to the prediction network',fc='#f3f6f8')
arr(24.5,51,30.5,51);arr(53.5,51,60.5,55);arr(42,43.5,42,38.5);arr(53.5,31,60.5,31);arr(80,48.5,80,43.5);arr(25,16.5,35,23.5,color='#1a8a78');arr(76,16.5,76,22.5)
for ext in ['pdf','svg','png']:fig.savefig('fig_architecture.'+ext,bbox_inches='tight',**({'dpi':180} if ext=='png' else {}))
