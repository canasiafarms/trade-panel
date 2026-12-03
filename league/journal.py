"""Журнал лиги (SQLite). Одна база на сезон; версии лиги в каждой строке.

slots      — слот: время, статус (ok / skipped / partial), хеш снимка, список монет, режим BTC, время сборки
calls      — вызов агента: школа, хеш промпта, модель, токены, стоимость (по прайсу API, для учёта расхода), ошибка
forecasts  — прогноз агента по монете (как сдан) + проверка (valid, reason)
trades     — сделки к счёту: агентские, базовые линии (code_trend, committee, long_all, trend_all) и их исходы
"""
import json, os, sqlite3, time
from . import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS slots (
  slot_ms INTEGER PRIMARY KEY, version TEXT, status TEXT, started_ms INTEGER, built_ms INTEGER, finished_ms INTEGER,
  snapshot_hash TEXT, coins TEXT, skipped TEXT, btc_regime INTEGER, source TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS calls (
  slot_ms INTEGER, school TEXT, version TEXT, prompt_hash TEXT, model TEXT, ok INTEGER, error TEXT, duration_s REAL,
  input_tokens INTEGER, cache_write INTEGER, cache_read INTEGER, output_tokens INTEGER, thinking_tokens INTEGER,
  cost_usd REAL, finished_ms INTEGER, market_view TEXT, PRIMARY KEY (slot_ms, school));
CREATE TABLE IF NOT EXISTS forecasts (
  slot_ms INTEGER, school TEXT, sym TEXT, version TEXT, bias_24h INTEGER, action TEXT, entry_type TEXT,
  limit_price REAL, limit_valid_h REAL, stop REAL, target REAL, horizon_h INTEGER, p_win REAL, conviction INTEGER,
  thesis TEXT, invalidation TEXT, concepts TEXT, price_at_slot REAL, decided_ms INTEGER, valid INTEGER, reason TEXT,
  PRIMARY KEY (slot_ms, school, sym));
CREATE TABLE IF NOT EXISTS trades (
  id INTEGER PRIMARY KEY AUTOINCREMENT, slot_ms INTEGER, owner TEXT, sym TEXT, side INTEGER, entry_type TEXT,
  limit_price REAL, valid_until_ms INTEGER, stop_pct REAL, target_pct REAL, stop REAL, target REAL, horizon_h INTEGER,
  decided_ms INTEGER, p_win REAL, conviction INTEGER, src_school TEXT, version TEXT,
  status TEXT DEFAULT 'open', filled INTEGER, entry_ms INTEGER, entry_px REAL, exit_ms INTEGER, exit_px REAL,
  exit_code INTEGER, r_gross REAL, r_net REAL, ret_net_pct REAL, cost_r REAL, funding_pct REAL, funding_flag INTEGER,
  mfe_r REAL, mae_r REAL, r_mirror REAL, r_field REAL, field_n INTEGER, trend_side INTEGER, ret4h_pct REAL, ret24h_pct REAL, ret24h_vs_btc_pct REAL, resolved_ms INTEGER,
  UNIQUE (slot_ms, owner, sym));
CREATE TABLE IF NOT EXISTS moves (
  slot_ms INTEGER, sym TEXT, px0 REAL, ret4h_pct REAL, ret24h_pct REAL, ret24h_vs_btc_pct REAL,
  PRIMARY KEY (slot_ms, sym));
CREATE TABLE IF NOT EXISTS funding (sym TEXT, ts INTEGER, rate REAL, PRIMARY KEY (sym, ts));
CREATE TABLE IF NOT EXISTS feats (slot_ms INTEGER, sym TEXT, trend_side INTEGER, data TEXT, PRIMARY KEY (slot_ms, sym));
CREATE TABLE IF NOT EXISTS universe (week_ms INTEGER PRIMARY KEY, coins TEXT, meta TEXT);
"""


def connect(path=C.DB):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path, timeout=60)
    con.executescript(SCHEMA)
    return con


def now_ms():
    return int(time.time() * 1000)


def upsert(con, table, row):
    keys = list(row)
    con.execute(f"INSERT OR REPLACE INTO {table} ({','.join(keys)}) VALUES ({','.join('?' * len(keys))})",
                [json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for v in row.values()])
