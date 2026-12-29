#!/bin/sh
# Только данные, без стратегий (решение Серёги 15.12.2026: никаких прогонов стратегий, пока тема не изучена и не собран её мозг).
# Свечи/metrics -> метки фазы BTC вперёд (forward_v1, forward_rt2) -> продолжение дневной панели (daily_fwd).
# Не запускает: shadow.engine_day, shadow.engine_outcome, строки правил тени (rows.csv).
set -e
cd "$(dirname "$0")/.."
START=2026-12-01
SYMS=$(grep -v '^ *$' "$(python3 -c 'import panel.config as C; print(C.ROOT)')/shadow_syms.txt" | tr -d ' ' | paste -sd,)
python3 -m panel.download dklines15 funding --symbols "$SYMS" --workers 16 --start $START
python3 -m panel.download dklines metrics --workers 32 --start $START
python3 -m panel.build_raw klines15 klines funding metrics --vault
FW=$(python3 -c 'import panel.config as C, os; print(os.path.join(C.ROOT, "vault", "btc_fwd"))')
python3 tools/btc_fwd_closes.py "$FW" "$FW/closes.csv" "$FW/ohlc.csv"
(cd "$(python3 -c 'import os, shadow.data as d; print(os.path.dirname(d.PHASE_FWD))')" && python3 forward_v1.py "$FW/closes.csv" | tail -1)
(cd "$(python3 -c 'import shadow.data as d; print(d.RT2_DIR)')" && python3 forward_rt2.py "$FW/ohlc.csv" | tail -1)
python3 -W ignore -m shadow.daily_fwd | tail -2   # 2 строки: иначе не видно «неполный день»
