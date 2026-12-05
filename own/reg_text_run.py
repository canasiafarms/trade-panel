"""REG v1.0 по тексту записи — поправка, не новая попытка (штаб 05.12): V5 = 0 до 12.2021 («с 12.2021; раньше 0»)
и все окна перцентиля полные (V4, V5 90 дней без пропусков, V7 365) — общее правило штаба п. 1–2. Код оценки — own/reg.py
без изменений; меняется только таблица голосов. Отход реализации v1.0 от текста найден вторым кодом 05.12.

    python3 -m own.reg_text_run      ->  out/reg_text/reg_result.json, reg_votes.csv
"""
import os
import numpy as np, pandas as pd
from own import reg

OUT = "/mnt/project-files/reports/strategies-2026-12-03/out/reg_text"
COLS = ["V1", "V2", "V3", "V4", "V5", "V6", "V7"]
_rp = reg._rank_pct
_votes = reg.votes


def votes_text(shift_days=0):
    reg._rank_pct = lambda s_, win, minp: _rp(s_, win, win)
    try:
        V = _votes(0)
    finally:
        reg._rank_pct = _rp
    V.loc[V.index < pd.Timestamp("2021-12-01"), "V5"] = 0
    if shift_days:
        V[COLS] = V[COLS].shift(shift_days).fillna(0)
    V["S"] = V[["V1", "V2", "V3", "V4", "V5"]].sum(axis=1)
    V["side"] = np.where(V.S >= reg.DIR_TH, 1, np.where(V.S <= -reg.DIR_TH, -1, 0))
    k = np.where(V.side == 1, V.V6 + V.V7, V.V7)
    V["budget"] = np.where(V.side == 0, 0.0, np.where(k == 0, 1.0, np.where(k == 1, 0.5, 0.0)))
    V["side_simple"] = np.where((V.V1 == V.V2) & (V.V1 != 0), V.V1, 0)
    return V


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    reg.OUT = OUT
    reg.votes = votes_text
    reg.run()
