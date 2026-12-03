"""Общие константы панели. Любое изменение определений = новая PANEL_VERSION.

Решения (03.12.2026, ветка «Построить панель рынка и фабрику проверок», по ARCHITECTURE-v2 §4.1–4.5):
- строка панели = (монета, час); ts = время ОТКРЫТИЯ часовой свечи (UTC); признаки строки считаются
  только по свечам, закрытым к ts + 1h (то есть включая свечу ts). Вход для исходов — open свечи ts + 1h.
- закрытый период: всё, что начинается с CLOSED_FROM, в открытую панель не попадает вовсе (сырые данные
  лежат отдельно, в «сейфе»); исходы строк до CLOSED_FROM обрезаются на CLOSED_FROM (цензура, не подсмотр).
"""
import os

PANEL_VERSION = "panel-v1.0"

START = "2021-01-01"
CLOSED_FROM = "2026-12-01"          # с этого момента данные «вперёд» неприкосновенны (ARCHITECTURE-v2 §4.5)

ROOT = os.environ.get("PANEL_DATA", "/home/user/data")
RAW = os.path.join(ROOT, "raw")             # zip из data.binance.vision (открытый период)
VAULT = os.path.join(ROOT, "vault")         # всё с CLOSED_FROM — только для итоговых проверок
PARQ = os.path.join(ROOT, "parquet")        # сырые ряды по монетам в parquet
PANEL = os.path.join(ROOT, "panel")         # панель (признаки) и исходы
DURABLE = os.environ.get("PANEL_DURABLE", "/mnt/project-files/data/panel")   # копия для других веток

LEDGER = os.environ.get("PANEL_LEDGER", "/mnt/project-files/data/panel/ledger.sqlite")

BASE = "https://data.binance.vision"
S3_LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"

# издержки (из paper/config.py, проверено 24.11.2026 на binance.com/en/fee/futureFee, VIP0 без BNB)
FEE_TAKER = 0.0005
FEE_MAKER = 0.0002
SLIPPAGE = 0.0002          # на каждое рыночное и стоп-исполнение
FUNDING_FALLBACK = 0.0001  # 0.01%/8ч, если по монете нет истории funding (помечается флагом)

# сетка исходов (ARCHITECTURE-v2 §4.3): стоп 1/2/3 ATR, цель 1.5R/3R, срок 1/3/7 дней, обе стороны.
# ATR = ATR(14) по 4h-свечам, закрытым к моменту решения: 1–3 ATR4h ≈ 1–9% — покрывает и внутридневные
# стопы, и 3–8% Серёги для сделок 1–5 дней (решение кода, принято до любых прогонов).
TB_STOPS_ATR = (1.0, 2.0, 3.0)
TB_TARGETS_R = (1.5, 3.0)
TB_HORIZONS_H = (24, 72, 168)
FWD_H = (1, 4, 24, 72, 168)
MFE_H = (24, 72, 168)

# фильтр монет проекта (память: капа ≥$500M, возраст ≥90 дн., оборот ≥$300M); капу история Binance не даёт
UNIV_MIN_TURNOVER_MED30 = 300e6
UNIV_MIN_AGE_D = 90

# TradFi-перпы Binance (акции, ETF, металлы, нефть, газ) — из paper/symbols.py TRADFI (57 шт., 03.12.2026) + PAXG
# (токен золота). В фильтр монет, ширину рынка и ранги не входят; флаг f_tradfi / d_tradfi.
# ANTUSDT в 2021–2023 — криптомонета Aragon (снята), TradFi-тикер с тем же именем позже: считаем TradFi с 2024.
TRADFI = {"AAOIUSDT", "AAPLUSDT", "AMDUSDT", "AMZNUSDT", "ANTUSDT", "AVGOUSDT", "BEUSDT", "BZUSDT", "CBRSUSDT", "CLUSDT",
          "COINUSDT", "COSTUSDT", "CRCLUSDT", "CRWVUSDT", "CSOPSKHYNIX2LUSDT", "DELLUSDT", "DRAMUSDT", "EWYUSDT",
          "GOOGLUSDT", "HOODUSDT", "INTCUSDT", "INTWUSDT", "KORUUSDT", "LITEUSDT", "METAUSDT", "MRVLUSDT", "MSFTUSDT",
          "MSTRUSDT", "MUUSDT", "MUUUSDT", "MVLLUSDT", "NATGASUSDT", "NBISUSDT", "NVDAUSDT", "NVDLUSDT", "ORCLUSDT",
          "PLTRUSDT", "QQQUSDT", "SAMSUNGUSDT", "SKHYNIXUSDT", "SKHYUSDT", "SNDKUSDT", "SNXXUSDT", "SOXLUSDT",
          "SOXSUSDT", "SPCXUSDT", "SPYUSDT", "SQQQUSDT", "TQQQUSDT", "TSLAUSDT", "TSMUSDT", "UNITREEUSDT", "UVXYUSDT",
          "XAGUSDT", "XAUUSDT", "ZHIPUUSDT", "ZHONGJIUSDT", "PAXGUSDT"}
TRADFI_FROM = {"ANTUSDT": "2024-01-01"}


def tradfi_mask(sym, ts_ms):
    import numpy as np, pandas as pd
    if sym not in TRADFI:
        return np.zeros(len(ts_ms), np.int8)
    fr = TRADFI_FROM.get(sym)
    if fr is None:
        return np.ones(len(ts_ms), np.int8)
    return (np.asarray(ts_ms) >= int(pd.Timestamp(fr, tz="UTC").value // 10**6)).astype(np.int8)
