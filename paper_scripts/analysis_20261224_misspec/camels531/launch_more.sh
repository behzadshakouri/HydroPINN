#!/bin/bash
# B-A1: acquire basins 37-80 of order.json (the first 36 are in launch_all.sh), 4 at a time; needed because only about half of the basins pass the record rule
cd "$(dirname "$0")"
python3 -c "import json;print('\n'.join(o['id'] for o in json.load(open('order.json'))[36:80]))" | xargs -P 4 -I{} sh -c '/mnt/3rd900/Projects/GIStoOHQ/.venv/bin/python acquire.py {} >> acquire_more.log 2>&1'
echo ALLDONE >> acquire_more.log
