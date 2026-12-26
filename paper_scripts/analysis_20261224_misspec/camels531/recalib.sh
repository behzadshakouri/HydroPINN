#!/bin/bash
# calibrate any basin that has a daily file but no calibration yet (fixes the first batch, whose empty output dirs the CLI refused)
cd "$(dirname "$0")"; HERE="$PWD"
CLI="/home/arash/Dropbox/HydroPINN paper/results/hydropinn_daily_five_methods_20261208/daily_methods_cli"
for f in work/daily_*.csv; do id=$(basename "$f" .csv); id=${id#daily_}
  for fo in 2016 2017 2018; do d="$HERE/calib/${id}_$fo"
    [ -f "$d/baseline_params.txt" ] && continue
    [ -d "$d" ] && [ -z "$(ls -A "$d")" ] && rmdir "$d"
    "$CLI" physical "$HERE/$f" $((fo-1)) $fo $fo "$d" >> "work/calib_$id.log" 2>&1
  done; done
