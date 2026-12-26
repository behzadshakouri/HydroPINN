"""Structural integrity check of finished MISSPEC job files. Reads NO scores: only job identity, dates, finiteness, seeds, timing.
usage: check_runs.py STAGE   (STAGE in sligo, lr).  Exit 0 = all finished files structurally fine."""
import os, sys, json, glob, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_misspec as R
stage = sys.argv[1]; c = R.cfg(stage); table = {R.fname(a): a for a in R.jobtable(stage)}
files = sorted(glob.glob(f'{c["out"]}/*.json')); bad = []; secs = []
for f in files:
    if f not in table: bad.append((f, 'file not in job table')); continue
    a = table[f]
    try:
        d = json.load(open(f))
    except Exception as e:
        bad.append((f, f'unreadable {e}')); continue
    if tuple(d['job']) != tuple(a): bad.append((f, 'job id differs from file name'))
    yrs = {x[:4] for x in d['date']}
    if yrs != {str(a[4])}: bad.append((f, f'scored years {yrs} != fold {a[4]}'))
    if max(d['date']) >= '2019-01-01' and a[0] == 'sligo': bad.append((f, 'date >= 2019'))
    if not all(math.isfinite(v) for v in d['pred']): bad.append((f, 'nonfinite prediction'))
    if len(d['pred']) != len(d['obs']) or len(d['pred']) < 300: bad.append((f, 'bad length'))
    if len(d['params']) != 9 or not all(math.isfinite(v) for v in d['params']): bad.append((f, 'bad params'))
    secs.append(d['seconds'])
print(f'{stage}: {len(files)}/{len(table)} job files; structural problems: {len(bad)}')
for b in bad[:10]: print('  ', b)
if secs: print(f'  seconds per job: min {min(secs):.0f} median {sorted(secs)[len(secs)//2]:.0f} max {max(secs):.0f}')
sys.exit(1 if bad else 0)
