"""Тень, правило regime_label_v1: метка режима BTC по карте v1.0 как строка контекста. Сигналов нет.

Основание: sprint-2026-12-04/v3-regime-half.md §1, §4 (метка rt30_prev карты v1.0, K = 30 дней, W = 35%; вперёд — forward_v1.py).
PH1 H2 и HOLD1 не пройдены: ворот по режиму и дальнего стопа нет, метка остаётся контекстом (v3-regime-half §3).
Строку контекста дня (rt30_prev, rt45_prev, номер эпизода, границы коридора) пишет shadow/run_day.py из ctx.regime();
это правило добавляет в журнал свою строку с хэшем файла, чтобы у метки были sha256 и дата начала. Ничего не считает.
"""
import pandas as pd

RULE_ID = "regime_label_v1"
COLS = ["t_decision_ms", "sym", "side", "entry_type", "entry_px", "stop_px", "tgt_px", "horizon_h", "sel_stage", "sel_score", "extra"]


def signals(day_ms, ctx):
    return pd.DataFrame(columns=COLS)
