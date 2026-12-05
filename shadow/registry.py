"""Замороженные правила тени. sha256 — от файла правила; при несовпадении запуск останавливается.
active_from — первый день UTC, за который правило пишет строки (раньше — ничего).
frozen_utc — момент заморозки (обязателен). Правило доски Д1 (штаб 05.12): свежий замер — с дня ПОСЛЕ заморозки,
поэтому строки пишутся с max(active_from, день заморозки + 1)."""
import pandas as pd

RULES = [
    # пример формата; правило «v3-кандидат» штаб заморозит 07.12 и впишет сюда:
    # dict(rule_id="v3_cand_v1", file="shadow/rules/v3_cand_v1.py", sha256="...", frozen_utc="2026-12-07T..", active_from="2026-12-08"),
]


def first_day(r):
    """Первый день UTC (YYYY-MM-DD), за который правило пишет строки."""
    fz = pd.Timestamp(r["frozen_utc"])
    fz = fz.tz_localize("UTC") if fz.tzinfo is None else fz.tz_convert("UTC")
    nxt = (fz.normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return max(r["active_from"], nxt)
