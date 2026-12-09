"""Фаза BTC по карте v1.0 (заморожена 04.12.2026, ветка «математика»): метка «в моменте» как колонки панели.

Источник: reports/phase-plan-2026-12-03/map-v1.0/btc-regime-days-v1.0.csv (sha256 2f564435…), правило в phasemap_v1.py.
В таблице строка дня d = состояние на ЗАКРЫТИИ дня d (rt30[d]); rt30_prev[d] = rt30[d−1].
Колонки панели (без подсмотра):
  дневная строка day = d  -> d_rt30 = rt30[d]   (как все d_*: на закрытии дня d);
  часовая строка ts       -> f_rt30 = rt30[последний день, закрытый к закрытию часа] = rt30[floor((ts+1ч)/сутки) − 1 сутки].
  enrich(t на дне E) даёт и f_rt30, и d_rt30 = rt30[E−1] = rt30_prev[E] — метка «в моменте» для решений дня E.
То же для rt45, rt30_episode (эпизод из строки E−1), box_hi/box_lo (коридор, известный на закрытии E−1).
map30/45/60 (карта задним числом) в панель НЕ кладутся. Дни по 31.01.2021 (разогрев) — пусто.
С 09.12.2026 рядом — метка RT2 v1 (принята Серёгой 09.12; пакет shadow-rules-rt2/, btc-rt2-days-v1.csv sha256 303ddf14…):
  rt2, rt2_box, rt2_episode, rt2_box_lo, rt2_box_hi — те же правила сдвига (enrich на дне E = строка E−1 = rt2_prev[E]).
  История RT2 подогнана под карту Серёги — не доказательство; ворот по ней нет, в новых записях — разрез рядом с rt30."""
import hashlib
import os
import pandas as pd

SRC = "/mnt/project-files/reports/phase-plan-2026-12-03/map-v1.0/btc-regime-days-v1.0.csv"
SHA = "2f5644350991f028e589d91804e611cc1819b15854594db939e3144944d99228"
FNAME = "phase_v1.parquet"
WARMUP_LAST = "2021-01-31"
COLS = {"rt30": "rt30", "rt45": "rt45", "rt30_episode": "rt30_episode", "box_hi": "box_hi", "box_lo": "box_lo",
        "rt2": "rt2", "rt2_box": "rt2_box", "rt2_episode": "rt2_episode", "rt2_box_lo": "rt2_box_lo", "rt2_box_hi": "rt2_box_hi"}
RT2_SRC = "/mnt/project-files/reports/phase-plan-2026-12-03/shadow-rules-rt2/btc-rt2-days-v1.csv"
RT2_SHA = "303ddf141b099c640ea4abb223f6e40e7c408813e864f05f9249ac8eef9da6ad"
D = 86_400_000
H = 3_600_000


def _rt2(src=RT2_SRC):
    assert hashlib.sha256(open(src, "rb").read()).hexdigest() == RT2_SHA, "файл RT2 не тот (sha256)"
    t = pd.read_csv(src)
    t["day"] = pd.to_datetime(t["date"], utc=True).dt.as_unit("ms").astype("int64")
    t = t.sort_values("day").reset_index(drop=True)
    assert (t["day"].diff().dropna() == D).all(), "пропуски дней в RT2"
    for k in ("rt2", "rt2_box"):
        assert (t[f"{k}_prev"].iloc[1:].to_numpy() == t[k].iloc[:-1].to_numpy()).all(), f"{k}_prev ≠ {k} вчера"
    return t.rename(columns={"box_lo": "rt2_box_lo", "box_hi": "rt2_box_hi"})[
        ["day", "rt2", "rt2_box", "rt2_episode", "rt2_box_lo", "rt2_box_hi"]]


def build(src=SRC, out_dirs=(), rt2_src=RT2_SRC):
    raw = open(src, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SHA, "файл карты не тот (sha256)"
    t = pd.read_csv(src)
    t["day"] = pd.to_datetime(t["date"], utc=True).dt.as_unit("ms").astype("int64")
    t = t.sort_values("day").reset_index(drop=True)
    assert (t["day"].diff().dropna() == D).all(), "пропуски дней в карте"
    # самопроверка: rt*_prev[d] == rt*[d−1]
    for k in ("rt30", "rt45"):
        assert (t[f"{k}_prev"].iloc[1:].to_numpy() == t[k].iloc[:-1].to_numpy()).all(), f"{k}_prev ≠ {k} вчера"
    o = t[["day"] + [c for c in COLS if not c.startswith("rt2")]].merge(_rt2(rt2_src), on="day", how="left")
    assert len(o) == len(t)
    warm = o["day"] <= pd.Timestamp(WARMUP_LAST, tz="UTC").value // 10**6
    for c in COLS:
        o[c] = o[c].astype("float64")
        o.loc[warm, c] = float("nan")
    for d in out_dirs:
        o.to_parquet(os.path.join(d, FNAME), index=False)
    return o


def find(*dirs):
    for d in dirs:
        p = os.path.join(d, FNAME)
        if d and os.path.exists(p):
            return p
    return None


def hourly_select(path):
    """SQL-кусок для вида часовой панели: LEFT JOIN по последнему дню, закрытому к закрытию часа."""
    cols = ", ".join(f"ph.{c} AS f_{c}" for c in COLS)
    return (f"SELECT q.*, {cols} FROM ({{inner}}) q LEFT JOIN read_parquet('{path}') ph "
            f"ON ph.day = (q.ts + {H}) // {D} * {D} - {D}")


def daily_select(path):
    cols = ", ".join(f"ph.{c} AS d_{c}" for c in COLS)
    return f"SELECT q.*, {cols} FROM ({{inner}}) q LEFT JOIN read_parquet('{path}') ph ON ph.day = q.day"
