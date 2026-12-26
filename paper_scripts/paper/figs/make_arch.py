"""Schematic of the five methods and the water-balance penalty (new figure; not a protected figure)."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
INK = '#222'
fig, ax = plt.subplots(figsize=(7.4, 3.9)); ax.set_xlim(0, 100); ax.set_ylim(-3, 54); ax.axis('off')
def box(x, y, w, h, t, fc='#f4f6f8', ec='#7a8794', fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=ec, lw=1.1)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=INK, linespacing=1.3)
def arr(x1, y1, x2, y2, c='#666'): ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.1))
box(0.5, 20, 22, 16, 'Rainfall only\nFFN: 15 rain features\n(rain, smoothed rain,\nseason)\nLSTM: last 90 days\nof [rain, sin, cos]', fs=6.6)
box(27, 22, 15, 12, 'Trunk\nwidth 32\nSiLU (FFN) or\nLSTM', fs=6.8)
box(48, 36, 19, 12, 'Discharge head $Q$\n(standardised)\nplain FFN, LSTM:\nthis head only', fc='#eaf3fb', ec='#4a86b8')
box(48, 8, 19, 22, 'Auxiliary storage\nhead (penalised\nnetworks only)\n$S=C\\,\\sigma(\\cdot)$\n$F,G$: softplus\nused only by\nthe penalty', fc='#fff4e3', ec='#c98a1b', fs=6.8)
box(74, 31, 24, 9, 'Data loss\nMSE of standardised $Q$', fc='#eaf3fb', ec='#4a86b8')
box(74, 8, 24, 20, 'Water-balance penalty\n$r_t=\\Delta(S\\!+\\!F\\!+\\!G)_t-\\{P_t-\\mathrm{ET}_t(S_t)-Q_t\\}$\n$\\mathcal{L}=\\mathrm{MSE}+\\lambda\\,\\overline{r^2}/\\sigma^2$\n$\\lambda$: FFN-PINN 10,\nLSTM-PINN 1,\nPINN 100 or 1000 (FFN)', fc='#fdeceb', ec='#b8534f', fs=6.4)
box(36, -2.5, 40, 5.2, 'Calibrated process model: $C$, $\\mathrm{ET}(S)$ with $(e_0,e_1)\\times m$, $\\sigma$', fc='#eef7ee', ec='#5b9b5b', fs=6.8)
arr(23, 28, 26.7, 28); arr(42.3, 31, 47.7, 41); arr(42.3, 25, 47.7, 22); arr(67.3, 42, 73.7, 36); arr(67.3, 19, 73.7, 19); arr(86, 31, 86, 28.4, c='#999')
arr(57, 2.9, 57, 7.7, c='#5b9b5b'); arr(76.3, 0, 86, 7.7, c='#5b9b5b')
ax.text(1, 52.5, 'Five methods: FFN, LSTM (no penalty); FFN-PINN, LSTM-PINN (penalty at the fixed weight); PINN (FFN, large weight)', fontsize=7, color=INK, va='top')
fig.savefig('fig_architecture.pdf', bbox_inches='tight'); fig.savefig('fig_architecture.png', dpi=200, bbox_inches='tight'); print('ok')
