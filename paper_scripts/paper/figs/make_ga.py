"""Graphical abstract (conceptual, in the style of the earlier paper's three-column schematic): catchments -> methods -> result. Dose-response values from the paper tables (make_figs.py D)."""
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, geopandas as gpd
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, FancyArrowPatch, Rectangle
from matplotlib import font_manager as fm
for p in ('/home/arash/.local/share/fonts/microsoft-times',):
    import glob
    for f in glob.glob(p + '/*.TTF') + glob.glob(p + '/*.ttf'): fm.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'Times New Roman', 'pdf.fonttype': 42, 'mathtext.fontset': 'stix'})
NAVY = '#203b52'; GREY = '#5b6770'; LIGHT = '#c8cfd5'
C = {'FFN': '#c08a2a', 'LSTM': '#2f7fa8', 'FFN-PINN': '#c8503c', 'LSTM-PINN': '#1b9a78', 'PINN': '#7a5aa6'}
CAT = {'md': ('Sligo Creek, MD', '#0072B2', 'mapdata/md_nldi_basin.geojson', '19 km$^2$'), 'lr': ('Little River, CA', '#D55E00', 'mapdata/lr_nldi_basin.geojson', '107 km$^2$'),
       'ny': ('Neversink River, NY', '#009E73', '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec/newgauges/basin_01435000.geojson', '183 km$^2$'),
       'nc': ('Reddies River, NC', '#CC79A7', '/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec/newgauges/basin_02111500.geojson', '233 km$^2$')}
fig = plt.figure(figsize=(14, 8.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(-11, 53); ax.axis('off')
T = lambda x, y, s, **k: ax.text(x, y, s, **{'color': NAVY, **k})
T(1.5, 50.3, 'Testing a water-balance penalty when the physics is wrong', fontsize=27, fontweight='bold', va='center')
for x0, x1, h in ((1.5, 28.5, 'Four small catchments'), (33.5, 66.5, 'Five methods'), (71.5, 98.5, 'Evapotranspiration too low')):
    ax.plot([x0, x1], [45.2, 45.2], color=NAVY, lw=2); T(x0, 42.6, h, fontsize=21, fontweight='bold', va='center')
# ---- left: rain + catchments
cx, cy = 15, 38.0
cl = ((-2.8, -0.4, 1.9), (-0.6, 0.9, 2.6), (2.3, 0.2, 2.1), (4.0, -0.9, 1.5), (-4.2, -1.1, 1.3), (0.2, -1.2, 2.0))
for dx, dy, r in cl: ax.add_patch(Circle((cx + dx, cy + dy), r + 0.14, fc=NAVY, ec=NAVY, zorder=2))
ax.add_patch(Rectangle((cx - 4.3, cy - 3.0), 9.0, 2.2, fc=NAVY, ec=NAVY, zorder=2))
for dx, dy, r in cl: ax.add_patch(Circle((cx + dx, cy + dy), r, fc='#f1f3f5', ec='none', zorder=3))
ax.add_patch(Rectangle((cx - 4.3, cy - 2.9), 9.0, 2.1, fc='#f1f3f5', ec='none', zorder=3))
for k in range(5): ax.plot([cx - 3.6 + 1.9 * k, cx - 4.4 + 1.9 * k], [cy - 3.6, cy - 5.3], color='#3a86b4', lw=1.6)
T(15, 30.4, 'rainfall is the only network input', fontsize=14, ha='center', va='center', color=GREY)
pos = {'md': (3.0, 15.6), 'lr': (15.8, 15.6), 'ny': (3.0, 3.0), 'nc': (15.8, 3.0)}
for k, (nm, col, path, area) in CAT.items():
    g = gpd.read_file(path).to_crs(5070); geom = g.geometry.unary_union
    if geom.geom_type == 'MultiPolygon': geom = max(geom.geoms, key=lambda p: p.area)
    xy = np.array(geom.exterior.coords); xy -= xy.mean(0); sc = 9.0 / max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])); xy *= sc
    x0, y0 = pos[k]; ax.add_patch(Polygon(xy + [x0 + 5.0, y0 + 5.2], fc=col, ec=NAVY, lw=1.1, alpha=0.9))
    T(x0 + 5.0, y0 - 0.7, nm, fontsize=13.5, ha='center', va='center'); T(x0 + 5.0, y0 - 2.2, area, fontsize=12, ha='center', va='center', color=GREY)
# ---- middle: process model and five methods
def box(x, y, w, h, fc='white', ec=NAVY, lw=1.6, r=0.6): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw))
box(34.5, 35.0, 31, 6.3, fc='#f1f3f5', ec=GREY)
T(50, 39.0, 'Calibrated process model', fontsize=17, fontweight='bold', ha='center', va='center'); T(50, 36.6, 'water balance; evapotranspiration scaled by 0.25 to 4', fontsize=13, ha='center', va='center', color=GREY)
def ffn(x, y, col):
    L = [(0, 3), (1, 4), (2, 1)]; P = {}
    for li, n in L:
        for j in range(n): P[(li, j)] = (x + 2.6 * li, y + (j - (n - 1) / 2) * 1.5)
    for (a, b) in ((0, 1), (1, 2)):
        for i in range(L[a][1]):
            for j in range(L[b][1]): ax.plot([P[(a, i)][0], P[(b, j)][0]], [P[(a, i)][1], P[(b, j)][1]], color=col, lw=0.9)
    for p in P.values(): ax.add_patch(Circle(p, 0.5, fc='white', ec=col, lw=1.4, zorder=3))
def lstm(x, y, col):
    for i in range(3):
        box(x + i * 2.4, y - 1.2, 1.9, 2.4, ec=col, lw=1.5, r=0.2)
        if i < 2: ax.annotate('', (x + (i + 1) * 2.4, y), (x + i * 2.4 + 1.9, y), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.1))
M = {'FFN': (36.5, 25.0, ffn), 'LSTM': (36.5, 15.6, lstm), 'FFN-PINN': (53.0, 25.0, ffn), 'LSTM-PINN': (53.0, 15.6, lstm)}
for nm, (x, y, f) in M.items():
    f(x + 3.5, y, C[nm]); T(x + 5.5, y - 4.0, nm, fontsize=18, fontweight='bold', color=C[nm], ha='center', va='center')
T(41.5, 29.9, 'no penalty', fontsize=13, ha='center', va='center', color=GREY); T(58.5, 29.9, 'with penalty', fontsize=13, ha='center', va='center', color=GREY)
ffn(46.5, 7.8, C['PINN']); T(50, 3.4, 'PINN', fontsize=18, fontweight='bold', color=C['PINN'], ha='center', va='center'); T(50, 1.5, 'FFN, penalty weight 100 or 1000', fontsize=12.5, ha='center', va='center', color=GREY)
ax.plot([65.0, 65.0], [35.0, 15.6], color=GREY, lw=1.8); ax.plot([62.0, 65.0], [41.3 - 6.3 + 0.0, 35.0], lw=0)
for yy in (25.0, 15.6): ax.annotate('', (64.1 if yy < 20 else 62.6, yy), (65.0, yy), arrowprops=dict(arrowstyle='-|>', color=GREY, lw=1.8, mutation_scale=16))
# ---- right: dose-response miniature
D = {'md': [(0.32, 53.6), (0.65, 33.0), (1.29, 8.8), (2.59, 3.2), (5.18, 2.2)], 'lr': [(0.50, 12.9), (1.01, 9.5), (2.02, 2.7), (4.04, 1.3), (8.07, -1.9)],
     'ny': [(0.63, 8.6), (1.26, 1.7), (2.52, -0.9)], 'nc': [(0.63, 34.4), (1.25, 9.2), (2.50, 0.6)]}
px0, px1, py0, py1 = 76.0, 97.0, 10.0, 37.0
X = lambda s: px0 + (np.log(s) - np.log(0.28)) / (np.log(9.5) - np.log(0.28)) * (px1 - px0); Y = lambda v: py0 + (v + 12) / 80 * (py1 - py0)
ax.add_patch(Rectangle((px0, Y(-5)), px1 - px0, Y(5) - Y(-5), fc='#eceff1', ec='none')); ax.plot([px0, px1], [Y(0)] * 2, color=GREY, lw=1); ax.plot([X(1)] * 2, [py0, py1], color=GREY, lw=1, ls='--')
ax.plot([px0, px0], [py0, py1], color=NAVY, lw=1.4); ax.plot([px0, px1], [py0, py0], color=NAVY, lw=1.4)
for k, v in D.items():
    xs = [X(a) for a, _ in v]; ys = [Y(b) for _, b in v]; ax.plot(xs, ys, color=CAT[k][1], lw=2.4, zorder=3); ax.scatter(xs, ys, s=44, color=CAT[k][1], ec='white', lw=1, zorder=4)
for s in (0.5, 1, 2, 4): ax.plot([X(s)] * 2, [py0, py0 - 0.5], color=NAVY, lw=1.2); T(X(s), py0 - 1.6, f'{s:g}', fontsize=13, ha='center', va='center', color=GREY)
for v in (0, 25, 50): ax.plot([px0 - 0.4, px0], [Y(v)] * 2, color=NAVY, lw=1.2); T(px0 - 0.9, Y(v), f'{v}', fontsize=13, ha='right', va='center', color=GREY)
T(px0 - 4.2, (py0 + py1) / 2 + 2, 'volume bias added by the penalty\n(percentage points, LSTM)', fontsize=13.5, rotation=90, ha='center', va='center')
T((px0 + px1) / 2, py0 - 3.6, 'capacity-to-demand index', fontsize=14, ha='center', va='center'); T((px0 + px1) / 2, py0 - 5.6, '(low: too little evapotranspiration)', fontsize=12.5, ha='center', va='center', color=GREY)
T(X(1.45), Y(55), 'ET too low:\n+9 to +54\npoints', fontsize=15, fontweight='bold', va='center', ha='left', color='#a33a2b')
T(X(1.9), Y(24), 'at or above\nthe calibrated\nlevel: $-$2 to +9', fontsize=13.5, va='center', ha='left', color=GREY)
T(86.5, 39.6, 'one line per catchment (colours as on the left)', fontsize=12.5, ha='center', va='center', color=GREY)
# ---- arrows between columns, bottom bar
for xa in (30.6, 68.6): ax.annotate('', (xa + 2, 24), (xa, 24), arrowprops=dict(arrowstyle='-|>', color=GREY, lw=2.4, mutation_scale=22))
ax.add_patch(Rectangle((1.5, -7.2), 97.0, 4.6, fc=NAVY, ec='none'))
ax.text(3.2, -4.9, 'A water-balance penalty mainly moves volume, mainly when modelled evapotranspiration is too low', color='white', fontsize=22, fontweight='bold', va='center')
T(1.5, -9.4, 'Primary penalty study  \u2022  four catchments  \u2022  a diagnostic index and a correction rule, not an accuracy gain', fontsize=16, va='center', color=GREY)
fig.savefig('graphical_abstract_v2.pdf'); fig.savefig('graphical_abstract_v2.png', dpi=150)
