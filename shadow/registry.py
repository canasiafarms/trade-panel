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
    # метка RT2 (принята Серёгой 09.12.2026 08:17 BKK; пакет reports/phase-plan-2026-12-03/shadow-rules-rt2/, файл перенесён без правок
    # 09.12); сигналов нет, ворот нет — rt2_prev/rt2_box_prev пишутся в extra строк контекста рядом с rt30_prev
    dict(rule_id="regime_label_rt2_v1", file="shadow/rules/regime_label_rt2_v1.py",
         sha256="9758ca8d0ea56abde73ceda6ffda60c98eed65ab3d68e296592fc1e227be4b86", frozen_utc="2026-12-09T01:30:00Z", active_from="2026-12-10"),
]


def first_day(r):
    """Первый день UTC (YYYY-MM-DD), за который правило пишет строки."""
    fz = pd.Timestamp(r["frozen_utc"])
    fz = fz.tz_localize("UTC") if fz.tzinfo is None else fz.tz_convert("UTC")
    nxt = (fz.normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return max(r["active_from"], nxt)
