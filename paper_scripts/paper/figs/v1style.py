"""Figure style of the first version of the paper (Times, navy observed line, muted method colours with a fixed marker per method, open markers on lines, no top/right spines, light grid).
Mapping of the first paper's five methods onto the present ones: physical baseline (grey square), FFN (gold circle), LSTM (blue diamond), FFN-PINN (red triangle, the colour of FFN-ResCorr), LSTM-PINN (teal plus, the colour of LSTM-ResCorr); PINN (purple pentagon) is new."""
import glob, matplotlib
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
for p in ('/home/arash/.local/share/fonts/microsoft-times',):
    for f in glob.glob(p + '/*.TTF') + glob.glob(p + '/*.ttf'): fm.fontManager.addfont(f)
INK = '#1f2d3a'; GREY = '#6b7a86'; GRID = '#e3e8ec'
M = ['Process model', 'FFN', 'LSTM', 'FFN-PINN', 'LSTM-PINN', 'PINN']
COL = {'Process model': '#7d8a96', 'FFN': '#c4903a', 'LSTM': '#2f80a8', 'FFN-PINN': '#c9594a', 'LSTM-PINN': '#1a8a78', 'PINN': '#7a5aa6'}
MK = {'Process model': 's', 'FFN': 'o', 'LSTM': 'D', 'FFN-PINN': '^', 'LSTM-PINN': 'P', 'PINN': 'p'}
LS = {'Process model': '--', 'FFN': ':', 'LSTM': '--', 'FFN-PINN': '-', 'LSTM-PINN': '-', 'PINN': '-.'}
def setup(size=7.5):
    plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'font.size': size, 'axes.linewidth': 0.7, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
        'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'axes.axisbelow': True, 'legend.frameon': False, 'axes.titleweight': 'normal'})
def line(a, x, y, m, lw=1.1, ms=4.2, every=None, off=0, **k):
    """line with sparse open markers in the first paper's style; markers staggered per method"""
    n = len(x); every = every or max(1, n // 11); i = list(M).index(m) if m in M else 0
    return a.plot(x, y, color=COL[m], ls=LS[m], lw=lw, marker=MK[m], ms=ms, mfc='white', mew=0.9, markevery=(int(off + i * every / 6) % every, every), **k)
def handles(names=None):
    from matplotlib.lines import Line2D
    return [Line2D([0], [0], color=COL[m], ls=LS[m], lw=1.2, marker=MK[m], ms=4.5, mfc='white', mew=0.9, label=m) for m in (names or M)]
