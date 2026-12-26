"""B-A1: table of the selected basins (id, name, area, rain, flow, runoff ratio, missing-flow share 2015-18) written as LaTeX for the supplement. Data files only; no model output."""
import json, csv, numpy as np
sel = json.load(open('camels531/selected.json')); c = {o['id']: o for o in json.load(open('camels531/candidates.json'))}
rows = []
for b in sel:
    r = list(csv.DictReader(open(f'camels531/work/daily_{b}.csv'))); P = np.array([float(x['rain_mm']) for x in r]); Q = np.array([float(x['q_mm_h']) * 24 if x['q_mm_h'] != '' else np.nan for x in r])
    yr = np.array([int(x['day_start_utc'][:4]) for x in r]); m = (yr >= 2015) & (yr <= 2018)
    nm = c[b]['name'].title().replace(' Nr ', ' near ').replace(' At ', ' at ').replace(' Near ', ' near ').replace(' Ab ', ' above ').replace(' Blw ', ' below ')
    import re; nm = re.sub(r', ([A-Z][a-z])\b', lambda m: ', ' + m.group(1).upper(), nm); nm = re.sub(r' ([A-Z][a-z])$', lambda m: ' ' + m.group(1).upper(), nm); nm = nm.replace('&', '\\&').replace('#', '\\#'); nm = nm[:46] + ('...' if len(nm) > 46 else '')
    rows.append((b, nm, c[b]['area_km2'], P.mean() * 365.25, np.nanmean(Q) * 365.25, 100 * np.isnan(Q[m]).mean(), c[b]['lat'], c[b]['lon']))
t = ['\\begin{tabular}{@{}l l r r r r@{}}', '\\toprule', 'USGS id & Name & Area (km$^2$) & Rain (mm/yr) & Flow (mm/yr) & No flow 2015--18 (\\%) \\\\', '\\midrule']
for b, nm, a, p, q, ms, la, lo in rows: t.append(f'{b} & {nm} & {a:.0f} & {p:.0f} & {q:.0f} & {ms:.1f} \\\\')
t += ['\\bottomrule', '\\end{tabular}']
open('camels_basins_table.tex', 'w').write('\n'.join(t) + '\n'); json.dump(rows, open('camels_basins.json', 'w'))
print(len(rows), 'basins; area %.0f-%.0f km2; rain %.0f-%.0f; flow %.0f-%.0f; missing max %.1f' % (min(r[2] for r in rows), max(r[2] for r in rows), min(r[3] for r in rows), max(r[3] for r in rows), min(r[4] for r in rows), max(r[4] for r in rows), max(r[5] for r in rows)))
