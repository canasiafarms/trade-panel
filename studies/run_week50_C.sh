#!/bin/bash
# Направление C, досрочный прогон недели 50 (не раньше сб 05.12 05:00 UTC = 12:00 BKK, решение штаба спринта).
set -e
cd /home/user/trade-panel
now=$(date -u +%s); start=$(date -u -d "2026-12-05 05:00" +%s)
[ "$now" -ge "$start" ] || { echo "рано: прогон с 05.12 05:00 UTC"; exit 1; }
L=/home/user/data/week50_C.log
echo "старт $(date -u)" >> $L
python3 -W ignore studies/cn1/cn1_outcomes.py /home/user/data/cn1/cn1_events_run.parquet /home/user/data/cn1 >> $L 2>&1
python3 -W ignore studies/cn1/cn1_outcomes.py /home/user/data/cn1_zonebars.parquet /home/user/data/cn1 --minimal --name=cn1_zonebars_out >> $L 2>&1
python3 -W ignore studies/cn1/cn1_4h.py /home/user/data/cn1 >> $L 2>&1
python3 -W ignore studies/cn1/cn1_report.py /home/user/data/cn1 >> $L 2>&1
echo "CN1 готово $(date -u)" >> $L
python3 -W ignore studies/ap1/ap1_out.py /home/user/data/ap1 >> $L 2>&1
python3 -W ignore studies/ap1/ap1_nz.py /home/user/data/ap1 200 >> $L 2>&1
python3 -W ignore studies/ap1/ap1_report.py /home/user/data/ap1 >> $L 2>&1
echo "AP1 готово $(date -u)" >> $L
