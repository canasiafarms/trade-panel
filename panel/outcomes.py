"""Исходы y_* для каждой строки панели (ARCHITECTURE-v2 §4.3). Смотрят ВПЕРЁД — в признаки и отбор не идут.

Вход: open следующего часа (ts + 1h). Издержки и funding включены (см. nb.tb_kernel).
Колонки:
  y_ret_{h}h            доходность close бара входа+h−1 к цене входа (лонг; для шорта знак минус, без издержек)
  y_mfe_{h}h / y_mae_{h}h  макс. ход вверх / вниз к цене входа за h ч (лонг; шорт: MFE_S = −y_mae, MAE_S = −y_mfe)
  y_tb_{L|S}_s{k}_t{r*10}_h{h}  чистый R тройного барьера: стоп k·ATR4h, цель r·стоп, срок h ч
  y_tbc_...             код выхода: 1 цель, −1 стоп, −2 стоп и цель в одном баре (стоп), 0 время,
                        2 конец данных делистнутой монеты, −9 нет исхода
Строки, чьё окно уходит за CLOSED_FROM или за конец данных, — NaN (цензура), а не подсмотр.
"""
import numpy as np, pandas as pd
from . import config as C, nb

KS = np.array(C.TB_STOPS_ATR, float)
RS = np.array(C.TB_TARGETS_R, float)
HS = np.array(C.TB_HORIZONS_H, np.int64)


def tb_names():
    out = []
    for side in "LS":
        for k in C.TB_STOPS_ATR:
            for r in C.TB_TARGETS_R:
                for h in C.TB_HORIZONS_H:
                    out.append(f"{side}_s{int(k)}_t{int(round(r * 10))}_h{h}")
    return out


def compute(aux, n_valid, delisted):
    o, h, l, c = aux["o"], aux["h"], aux["l"], aux["c"]
    fee_in = C.FEE_TAKER + C.SLIPPAGE
    R, code = nb.tb_kernel(o, h, l, c, aux["atr4"], aux["fcum"], n_valid, delisted, KS, RS, HS,
                           fee_in, C.FEE_TAKER + C.SLIPPAGE, C.FEE_MAKER, C.FEE_TAKER + C.SLIPPAGE)
    Fw, MF, MA = nb.fwd_kernel(o, h, l, c, n_valid, delisted, np.array(C.FWD_H, np.int64), np.array(C.MFE_H, np.int64))
    out = {}
    for q, hh in enumerate(C.FWD_H):
        out[f"y_ret_{hh}h"] = Fw[:, q]
    for q, hh in enumerate(C.MFE_H):
        out[f"y_mfe_{hh}h"] = MF[:, q]
        out[f"y_mae_{hh}h"] = MA[:, q]
    for j, nm in enumerate(tb_names()):
        out[f"y_tb_{nm}"] = R[:, j]
        out[f"y_tbc_{nm}"] = code[:, j]
    return pd.DataFrame(out)
