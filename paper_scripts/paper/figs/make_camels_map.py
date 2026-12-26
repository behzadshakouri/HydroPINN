"""Supplement locator for the 30-basin test (B-A1): the selected basins (candidates.json lon/lat, selected.json) and the four catchments of the main study. Geometry and site coordinates only."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, geopandas as gpd, v1style
v1style.setup(8.5)
R = '/home/arash/Dropbox/HydroPINN paper'; A = f'{R}/analysis_20261224_misspec/camels531'
st = gpd.read_file('/mnt/3rd900/Projects/SwiftCatch/us-states.json'); st = st[~st['name'].isin(['Alaska', 'Hawaii', 'Puerto Rico'])]
c = {o['id']: o for o in json.load(open(f'{A}/candidates.json'))}; sel = json.load(open(f'{A}/selected.json'))
four = {}
for k, p in (('Sligo Creek', f'{R}/paper/figs/mapdata/md_nldi_basin.geojson'), ('Little River', f'{R}/paper/figs/mapdata/lr_nldi_basin.geojson')):
    g = gpd.read_file(p).to_crs(4326).geometry.unary_union.centroid; four[k] = (g.x, g.y)
four['Neversink'] = (-74.5898056, 41.88994444); four['Reddies River'] = (-81.16888889, 36.175)
fig, ax = plt.subplots(figsize=(6.6, 3.9)); st.plot(ax=ax, color='#eef1f3', edgecolor='#aab4bc', linewidth=0.4); ax.grid(False)
ax.plot([c[b]['lon'] for b in sel], [c[b]['lat'] for b in sel], 'o', ms=5, color='#8a97a3', mec='white', mew=0.6, zorder=4, label='30 basins of the large-sample test')
STY = {'Sligo Creek': ('#2f80a8', 'o'), 'Little River': ('#1a8a78', 's'), 'Neversink': ('#c9594a', '^'), 'Reddies River': ('#c4903a', 'D')}
for k, (x, y) in four.items(): ax.plot(x, y, STY[k][1], ms=7, color=STY[k][0], mec=v1style.INK, mew=0.7, zorder=5, label=k + ' (main study)')
ax.set_xlim(-126, -66); ax.set_ylim(24, 50); ax.set_aspect(1.25); ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude'); ax.legend(fontsize=6.5, loc='lower left', ncol=1)
fig.savefig('fig_camels_map.pdf', bbox_inches='tight'); fig.savefig('fig_camels_map.png', dpi=170, bbox_inches='tight'); print('ok')
