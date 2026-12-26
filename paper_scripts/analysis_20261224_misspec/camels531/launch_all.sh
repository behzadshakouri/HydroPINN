#!/bin/bash
# B-A1: acquire the first 36 basins of order.json, 6 at a time
cd "$(dirname "$0")"
python3 -c "import json;print('\n'.join(o['id'] for o in json.load(open('order.json'))[:36]))" | xargs -P 6 -I{} sh -c '/mnt/3rd900/Projects/GIStoOHQ/.venv/bin/python acquire.py {} >> acquire_all.log 2>&1'
echo ALLDONE >> acquire_all.log
