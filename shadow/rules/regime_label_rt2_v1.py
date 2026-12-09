"""Тень, правило regime_label_rt2_v1: метка фазы BTC RT2 v1 («коробка с девиациями») как вторая строка контекста рядом с rt30. Сигналов нет.

Основание: ../60-prereg-RT2-v1.0.md, ../61-RT2-result.md; метку принял Серёга по картинке 09.12.2026 08:17 BKK («Да»).
Метка для решений дня D — rt2_prev и rt2_box_prev из btc-rt2-days-forward.csv (фаза на закрытии D−1; считает forward_rt2.py замороженным rt2_v1.py).
Ворот по этой метке нет: она пишется в контекст дня рядом с rt30_prev, правила тени на rt30_prev (regime_label_v1, ash_long_up_v1) не меняются.
Это правило добавляет в журнал свою строку с хэшем файла, чтобы у метки были sha256 и дата начала. Ничего не считает.
"""
import pandas as pd

RULE_ID = "regime_label_rt2_v1"
COLS = ["t_decision_ms", "sym", "side", "entry_type", "entry_px", "stop_px", "tgt_px", "horizon_h", "sel_stage", "sel_score", "extra"]


def signals(day_ms, ctx):
    return pd.DataFrame(columns=COLS)
