"""Замороженные правила тени. sha256 — от файла правила; при несовпадении запуск останавливается.
active_from — первый день UTC, за который правило пишет строки (раньше — ничего).
frozen_utc — момент заморозки (обязателен). Правило доски Д1 (штаб 05.12): свежий замер — с дня ПОСЛЕ заморозки,
поэтому строки пишутся с max(active_from, день заморозки + 1)."""
import pandas as pd

RULES = [
    # штаб 05.12.2026 19:35 UTC (правила Fable, папка reports/phase-plan-2026-12-03/shadow-rules/, файлы перенесены без правок)
    dict(rule_id="regime_label_v1", file="shadow/rules/regime_label_v1.py",
         sha256="4045d4232f3436ab50a10a289e00291f1fed8b7102441f72b2b5c6275c561951", frozen_utc="2026-12-05T19:35:00Z", active_from="2026-12-08"),
    dict(rule_id="ash_long_up_v1", file="shadow/rules/ash_long_up_v1.py",
         sha256="a0ba233204c99aca93c3addf8e10deee5a1c2eafd95b8369d903b781e472f2f5", frozen_utc="2026-12-05T19:35:00Z", active_from="2026-12-08"),
    dict(rule_id="ash_long_up_ctrl_v1", file="shadow/rules/ash_long_up_ctrl_v1.py",
         sha256="2b017c017fec4aa3b8fd2238fae0184881397a9ae5b045537b7314f3bbdfea7e", frozen_utc="2026-12-05T19:35:00Z", active_from="2026-12-08"),
]


def first_day(r):
    """Первый день UTC (YYYY-MM-DD), за который правило пишет строки."""
    fz = pd.Timestamp(r["frozen_utc"])
    fz = fz.tz_localize("UTC") if fz.tzinfo is None else fz.tz_convert("UTC")
    nxt = (fz.normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return max(r["active_from"], nxt)
