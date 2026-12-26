"""Merged study-site figure (Behzad 2026-12-25: merge old Fig. 3 and Fig. 4): locator map; terrain (3DEP hillshade), NLDI streams, basin outline and USGS gauge; NLCD 2021 land cover with basin shares, for the four catchments.
Inputs: mapdata/ (fetch_mapdata.py), basin polygons as in fetch_mapdata.py, local us-states.json. Run from this folder."""
import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, geopandas as gpd, rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from matplotlib.colors import ListedColormap, LightSource
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
ROOT = '/home/arash/Dropbox/HydroPINN paper'
GDOM = f'{ROOT}/data/hydrofusion_gauge_forcing_2015_2023_20261201/gauge_basin.geojson'  # Sligo gauge domain: basin of the rainfall average and of the discharge-to-depth conversion (16.7375 km2)
NLDI_MD = 'mapdata/md_nldi_basin.geojson'
BASIN = {'md': GDOM, 'lr': 'mapdata/lr_nldi_basin.geojson',
         'ny': f'{ROOT}/analysis_20261224_misspec/newgauges/basin_01435000.geojson', 'nc': f'{ROOT}/analysis_20261224_misspec/newgauges/basin_02111500.geojson'}
NAME = {'md': 'Sligo Creek, MD', 'lr': 'Little River, CA', 'ny': 'Neversink River, NY', 'nc': 'Reddies River, NC'}
KM = {'md': 1, 'lr': 5, 'ny': 5, 'nc': 5}; OK = {'md': '#0072B2', 'lr': '#D55E00', 'ny': '#009E73', 'nc': '#CC79A7'}
CLS = [('Developed', '#5b6770', (21, 22, 23, 24)), ('Forest', '#3d9255', (41, 42, 43)), ('Shrub, grass', '#b4c97f', (52, 71)), ('Cultivated', '#e0c36a', (81, 82)), ('Water, wetland, other', '#5aa7d8', (11, 31, 90, 95))]
lut = np.zeros(256, dtype=np.uint8)
for i, (_, _, codes) in enumerate(CLS):
    for c in codes: lut[c] = i + 1
cmap = ListedColormap(['#ffffff00'] + [c for _, c, _ in CLS])
plt.rcParams.update({'font.size': 7, 'axes.linewidth': 0.6})
st = gpd.read_file('/mnt/3rd900/Projects/SwiftCatch/us-states.json'); st = st[~st['name'].isin(['Alaska', 'Hawaii', 'Puerto Rico'])]
fig = plt.figure(figsize=(7.2, 8.6)); gs = GridSpec(3, 4, height_ratios=[1.25, 1.55, 1.55], hspace=0.38, wspace=0.28, figure=fig)
ax = fig.add_subplot(gs[0, :]); st.plot(ax=ax, color='#EDEDED', edgecolor='#9A9A9A', linewidth=0.4)
share = {}
for col, k in enumerate(BASIN):
    b = gpd.read_file(BASIN[k]).to_crs(4326); g = json.load(open(f'mapdata/{k}_gauge.geojson'))['features'][0]['geometry']['coordinates']
    with rasterio.open(f'mapdata/{k}_dem.tif') as r: dem = r.read(1).astype(float); tr = r.transform; shp = dem.shape; crs = r.crs; bnd = r.bounds
    with rasterio.open(f'mapdata/{k}_nlcd.tif') as r:
        nl = np.zeros(shp, dtype=np.uint8); reproject(r.read(1), nl, src_transform=r.transform, src_crs=r.crs, dst_transform=tr, dst_crs=crs, resampling=Resampling.nearest)
    mask = rasterize([(geom, 1) for geom in b.geometry], out_shape=shp, transform=tr).astype(bool); cl = lut[nl]
    share[k] = [100 * ((cl == i + 1) & mask).sum() / max(1, ((cl > 0) & mask).sum()) for i in range(len(CLS))]
    lat = (bnd.bottom + bnd.top) / 2; mx = 111320 * np.cos(np.radians(lat)) * abs(tr.a); my = 110570 * abs(tr.e)
    ext = [bnd.left, bnd.right, bnd.bottom, bnd.top]; asp = 1 / np.cos(np.radians(lat))
    fl = gpd.read_file(f'mapdata/{k}_flow.geojson'); gd = gpd.read_file(NLDI_MD).to_crs(4326) if k == 'md' else None
    cx, cy = b.geometry.unary_union.centroid.x, b.geometry.unary_union.centroid.y; ax.plot(cx, cy, 'o', ms=6, color=OK[k], mec='white', mew=0.8, zorder=5)
    ax.annotate(NAME[k], (cx, cy), xytext={'md': (-69.5, 35.5), 'lr': (-121, 46.2), 'ny': (-70.5, 44.8), 'nc': (-86, 30.8)}[k], fontsize=7, ha={'md': 'left', 'lr': 'left', 'ny': 'left', 'nc': 'right'}[k], arrowprops=dict(arrowstyle='-', lw=0.5, color='#555'))
    t = fig.add_subplot(gs[1, col]); ls = LightSource(azdeg=315, altdeg=45)
    z = np.ma.masked_invalid(dem); lo, hi = np.nanpercentile(dem[mask], [1, 99]); rgb = ls.shade(dem, cmap=plt.get_cmap('terrain'), blend_mode='overlay', vert_exag=2.0 if k != 'md' else 4.0, dx=mx, dy=my, vmin=lo - 0.15 * (hi - lo), vmax=hi + 0.15 * (hi - lo))
    t.imshow(rgb, extent=ext, aspect=asp, interpolation='bilinear'); fl.plot(ax=t, color='#1f5fa8', lw=0.8); b.boundary.plot(ax=t, color='black', lw=1.1); gd.boundary.plot(ax=t, color='#ffffff', lw=1.0, ls='--') if gd is not None else None; t.plot(*g, '^', color='#d6211f', mec='white', mew=0.6, ms=6, zorder=6)
    t.set_xlim(ext[0], ext[1]); t.set_ylim(ext[2], ext[3]); t.set_title(f'({"bcde"[col]}) {NAME[k]}\n' + (f'gauge domain {b.to_crs(5070).area.sum()/1e6:.1f} km$^2$ (NLDI basin 19.1), ' if k == 'md' else f'{b.to_crs(5070).area.sum()/1e6:.0f} km$^2$, ') + f'{np.nanmin(dem[mask]):.0f}\u2013{np.nanmax(dem[mask]):.0f} m', fontsize=6.0, loc='left')
    t.locator_params(axis='x', nbins=2); t.locator_params(axis='y', nbins=3); t.tick_params(labelsize=5.5)
    L = KM[k] / (111.32 * np.cos(np.radians(lat))); sx, sy = ext[0] + 0.05 * (ext[1] - ext[0]), ext[2] + 0.04 * (ext[3] - ext[2]); t.plot([sx, sx + L], [sy, sy], 'k-', lw=2.0, solid_capstyle='butt', zorder=7); t.text(sx + L / 2, sy + 0.015 * (ext[3] - ext[2]), f'{KM[k]} km', ha='center', va='bottom', fontsize=5.5, zorder=7, bbox=dict(fc='white', ec='none', alpha=0.6, pad=0.5))
    u = fig.add_subplot(gs[2, col]); u.imshow(np.ma.masked_where(cl == 0, cl), cmap=cmap, vmin=0, vmax=len(CLS), extent=ext, aspect=asp, interpolation='nearest'); b.boundary.plot(ax=u, color='black', lw=1.1); gd.boundary.plot(ax=u, color='#ffffff', lw=0.9, ls='--') if gd is not None else None; u.plot(*g, '^', color='#d6211f', mec='white', mew=0.6, ms=6, zorder=6)
    u.set_xlim(ext[0], ext[1]); u.set_ylim(ext[2], ext[3]); u.set_title(f'({"fghi"[col]}) land cover', fontsize=6.6, loc='left'); u.locator_params(axis='x', nbins=2); u.locator_params(axis='y', nbins=3); u.tick_params(labelsize=5.5)
    u.set_xlabel('  '.join(f'{c[0].split(",")[0][:3]} {v:.0f}%' for c, v in zip(CLS, share[k]) if v >= 1), fontsize=5.2, labelpad=2)
ax.set_xlim(-126, -64); ax.set_ylim(24, 50); ax.set_aspect(1.25); ax.set_xticks([-120, -100, -80]); ax.set_yticks([30, 40, 50]); ax.tick_params(labelsize=6.5)
ax.set_xlabel('longitude (degrees)', fontsize=6.5); ax.set_ylabel('latitude (degrees)', fontsize=6.5); ax.set_title('(a) The four catchments', fontsize=7.5, loc='left')
h = [Patch(fc=c, ec='none', label=n) for n, c, _ in CLS] + [plt.Line2D([], [], color='#1f5fa8', lw=1, label='NLDI streams'), plt.Line2D([], [], color='k', lw=1.1, label='basin (Sligo: gauge domain)'), plt.Line2D([], [], color='#888888', lw=0.9, ls='--', label='Sligo NLDI basin'), plt.Line2D([], [], marker='^', color='#d6211f', ls='', label='USGS gauge')]
fig.legend(handles=h, loc='lower center', ncol=4, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.savefig('fig_sites.pdf', bbox_inches='tight'); fig.savefig('fig_sites.png', dpi=200, bbox_inches='tight'); json.dump(share, open('mapdata/landcover_shares.json', 'w')); print({k: [round(x) for x in v] for k, v in share.items()})
