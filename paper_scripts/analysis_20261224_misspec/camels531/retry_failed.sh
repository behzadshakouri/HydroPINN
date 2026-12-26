#!/bin/bash
# retry basins whose acquisition ended with FAILED (transient network errors); resumable
cd "$(dirname "$0")"
grep -h "FAILED" acquire_all.log acquire_more.log 2>/dev/null | awk '{print $1}' | sort -u | while read id; do
  [ -f work/daily_$id.csv ] || /mnt/3rd900/Projects/GIStoOHQ/.venv/bin/python acquire.py $id >> acquire_retry.log 2>&1
done
