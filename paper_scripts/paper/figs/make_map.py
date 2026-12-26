"""Four-catchment locator figure (T1). Inputs: local us-states.json (SwiftCatch), basin polygons for Neversink/Reddies (newgauges), Sligo basin (data/.../provenance/basin.geojson). Little River location is approximate (no coordinates in project files)."""
import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, geopandas as gpd
from matplotlib.gridspec import GridSpec
ROOT = '/home/arash/Dropbox/HydroPINN paper'
st = gpd.read_file('/mnt/3rd900/Projects/SwiftCatch/us-states.json'); st = st[~st['name'].isin(['Alaska', 'Hawaii', 'Puerto Rico'])]
b = {k: gpd.read_file(p).to_crs(4326) for k, p in {'ny': f'{ROOT}/analysis_20261224_misspec/newgauges/basin_01435000.geojson', 'nc': f'{ROOT}/analysis_20261224_misspec/newgauges/basin_02111500.geojson', 'lr': '/mnt/3rd900/Projects/HERON/contrast/data/basin_11481200.geojson', 'md': f'{ROOT}/data/mrms_preissue_rate_development_20261123_screened/provenance/basin.geojson'}.items()}
for k, g in b.items(): print(k, g.total_bounds.round(3), g.crs)
OK = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']          # Okabe-Ito
pts = {'Sligo Creek, MD': (b['md'].geometry.unary_union.centroid.x, b['md'].geometry.unary_union.centroid.y, OK[0]),
       'Little River, CA': (b['lr'].geometry.unary_union.centroid.x, b['lr'].geometry.unary_union.centroid.y, OK[1]),
       'Neversink River, NY': (-74.5898056, 41.88994444, OK[2]),
       'Reddies River, NC': (-81.16888889, 36.175, OK[3])}
fig = plt.figure(figsize=(7.2, 5.6)); gs = GridSpec(2, 4, height_ratios=[1.55, 1], figure=fig, wspace=0.45, hspace=0.28)
ax = fig.add_subplot(gs[0, :]); st.plot(ax=ax, color='#EDEDED', edgecolor='#9A9A9A', linewidth=0.4)
for n, (x, y, c) in pts.items(): ax.plot(x, y, 'o', ms=7, color=c, mec='white', mew=0.8, zorder=5)
dx = {'Sligo Creek, MD': (-68.2, 36.6, 'left'), 'Little River, CA': (-120.5, 45.5, 'left'), 'Neversink River, NY': (-70.0, 44.3, 'left'), 'Reddies River, NC': (-85.5, 30.5, 'right')}
for n, (x, y, c) in pts.items():
    tx, ty, ha = dx[n]; ax.annotate(n, (x, y), xytext=(tx, ty), fontsize=7.5, color='#222', ha=ha, arrowprops=dict(arrowstyle='-', lw=0.5, color='#555'))
ax.set_xlim(-126, -64); ax.set_ylim(24, 50); ax.set_aspect(1.25); ax.set_xticks([-120, -100, -80]); ax.set_yticks([30, 40, 50]); ax.tick_params(labelsize=7); ax.set_title('(a) The four catchments', fontsize=8, loc='left'); ax.set_xlabel('longitude (degrees)', fontsize=7); ax.set_ylabel('latitude (degrees)', fontsize=7)
def panel(col, key, title, gauge=None, c='#444'):
    a = fig.add_subplot(gs[1, col]); b[key].plot(ax=a, color=c, alpha=0.35, edgecolor=c, linewidth=0.9)
    if gauge: a.plot(*gauge, '^', color='black', ms=5)
    x0, y0, x1, y1 = b[key].total_bounds; lat = (y0 + y1) / 2; km = {'md': 1, 'lr': 5, 'ny': 5, 'nc': 5}[key]; L = km / (111.32 * np.cos(np.radians(lat)))
    sx, sy = (x1 - L - 0.05 * (x1 - x0) if key == 'ny' else x0 + 0.05 * (x1 - x0)), y0 + 0.03 * (y1 - y0); a.plot([sx, sx + L], [sy, sy], 'k-', lw=1.6, solid_capstyle='butt'); a.text(sx + L / 2, sy + 0.012 * (y1 - y0), f'{km} km', ha='center', va='bottom', fontsize=5.5)
    a.set_title(title, fontsize=6.5, loc='left'); a.tick_params(labelsize=6); a.set_aspect(1 / np.cos(np.radians(b[key].total_bounds[[1, 3]].mean()))); a.locator_params(axis='x', nbins=2); a.locator_params(axis='y', nbins=3)
panel(0, 'md', '(b) Sligo Creek,\nforcing basin 19.1 km$^2$', c=OK[0])
panel(2, 'ny', '(d) Neversink River,\n183 km$^2$', gauge=(-74.5898056, 41.88994444), c=OK[2])
panel(3, 'nc', '(e) Reddies River,\n233 km$^2$', gauge=(-81.16888889, 36.175), c=OK[3])
panel(1, 'lr', '(c) Little River,\n106.6 km$^2$', c=OK[1])
fig.savefig('fig_map.pdf', bbox_inches='tight'); fig.savefig('fig_map.png', dpi=200, bbox_inches='tight'); print('ok')
