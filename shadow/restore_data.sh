#!/bin/sh
# Восстановление рабочих данных в новом контейнере (02.01.2027: контейнер заменён, /home/user/data пропал). ~30–40 мин.
# После него — shadow/data_day.sh (сейф с 01.12) и сверка: python3 -W ignore -m shadow.daily_fwd --check (30.11 с панелью).
# История: свечи 1h — все месяцы; funding и daily.parquet — копии из общей папки; metrics — с 20.10.2026 (в дневном
# продолжении самый длинный взгляд назад по OI/L-S — 30 дней). premium не качается: в продолжении d_prem пуст всегда.
# shadow_syms.txt: исходный список (111 строк) пропал; 110 монет восстановлены по двум совпавшим источникам —
# монеты с funding за декабрь в daily_fwd/2026-12-31 и монеты engine_signals.
set -e
cd "$(dirname "$0")/.."
ROOT=$(python3 -c 'import panel.config as C; print(C.ROOT)')
DUR=$(python3 -c 'import panel.config as C; print(C.DURABLE)')
mkdir -p "$ROOT/panel" "$ROOT/parquet/funding"
cp "$DUR/daily.parquet" "$ROOT/panel/"
cp "$DUR"/funding/*.parquet "$ROOT/parquet/funding/"
[ -s "$ROOT/shadow_syms.txt" ] || cp shadow/shadow_syms.txt "$ROOT/shadow_syms.txt"
python3 -m panel.download klines --workers 32
python3 -m panel.download metrics --workers 32 --start 2026-10-20
python3 -m panel.build_raw klines metrics
