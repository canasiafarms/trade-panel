"""Индекс доллара DXY как колонки панели (просьба Серёги 15.12.2026: «лакмус рынка»). Описание, не сигнал.

Источник: research/liquidity-bg/dxy/data/ (ветка фона): синтетика ICE из часовых курсов OANDA.
  dxy_h1.parquet      — часовые бары, индекс = ОТКРЫТИЕ часа (UTC), значение = закрытие часа -> известно в open + 1 ч;
  dxy_close16.parquet — закрытие 16:00 ET по торговым датам (бар 15:00–16:00 Нью-Йорка) -> известно в 16:00 ET этой даты.
От индекса ICE по Yahoo синтетика отличается в среднем на 0.045 пункта (783 даты, сверка ветки фона 15.12).

Колонки (без подсмотра; изменения в долях, 0.01 = +1%):
  часовая строка ts (известно на закрытии часа ts + 1 ч):
    f_dxy        — последнее закрытие часа DXY, закрытого к ts + 1 ч;
    f_dxy_1h     — изменение этого часа к предыдущему часовому бару ряда;
    f_dxy_age_h  — сколько часов назад закрыт этот бар (выходные и праздники: растёт, значение старое);
    f_dxy_1d / f_dxy_5d / f_dxy_20d — изменение закрытия 16:00 ET за 1/5/20 торговых дней, последнее известное к ts + 1 ч.
  дневная строка day (известно на закрытии дня, day + 24 ч):
    d_dxy, d_dxy_1d / d_dxy_5d / d_dxy_20d — то же по последнему закрытию 16:00 ET, известному к закрытию дня;
    d_dxy_age_d  — сколько суток прошло от этого закрытия до закрытия дня.
enrich() берёт как всегда: f_ — последний закрытый час до решения, d_ — вчерашний день.
Связь DXY–BTC одновременная, опережения нет (research/liquidity-bg/dxy/README.md; research/cross-asset/REPORT.md)."""
import os
import numpy as np
import pandas as pd

SRC_DIR = "/mnt/project-files/research/liquidity-bg/dxy/data"
FH, FD = "dxy_v1_h.parquet", "dxy_v1_d.parquet"
HCOLS = ["dxy", "dxy_1h", "dxy_age_h", "dxy_1d", "dxy_5d", "dxy_20d"]
DCOLS = ["dxy", "dxy_1d", "dxy_5d", "dxy_20d", "dxy_age_d"]
H = 3_600_000
D = 86_400_000


def _ms(idx):
    return pd.DatetimeIndex(idx).as_unit("ms").asi8


def _close16(src_dir):
    c = pd.read_parquet(os.path.join(src_dir, "dxy_close16.parquet"))["DXY"].dropna()
    t16 = pd.DatetimeIndex(c.index).tz_localize("America/New_York") + pd.Timedelta(hours=16)
    t = pd.DataFrame({"t_known": _ms(t16.tz_convert("UTC")), "dxy": c.to_numpy()}).sort_values("t_known")
    for k in (1, 5, 20):
        t[f"dxy_{k}d"] = t["dxy"] / t["dxy"].shift(k) - 1
    return t.reset_index(drop=True)


def build(src_dir=SRC_DIR, out_dirs=()):
    h1 = pd.read_parquet(os.path.join(src_dir, "dxy_h1.parquet"))["DXY"].dropna().sort_index()
    bars = pd.DataFrame({"t_known": _ms(h1.index) + H, "dxy": h1.to_numpy()})
    bars["dxy_1h"] = bars["dxy"] / bars["dxy"].shift(1) - 1
    c16 = _close16(src_dir)
    # часовая сетка: каждый час от первого бара до последнего известного
    ts = np.arange((bars["t_known"].iloc[0] - H) // H * H, bars["t_known"].iloc[-1] // H * H, H, dtype="int64")
    g = pd.DataFrame({"ts": ts, "t_close": ts + H})
    a = pd.merge_asof(g, bars.rename(columns={"t_known": "t_bar"}), left_on="t_close", right_on="t_bar")
    a["dxy_age_h"] = (a["t_close"] - a["t_bar"]) / H
    a = pd.merge_asof(a, c16[["t_known", "dxy_1d", "dxy_5d", "dxy_20d"]], left_on="t_close", right_on="t_known")
    hour = a[["ts"] + HCOLS].astype({c: "float64" for c in HCOLS})
    # дневная сетка: каждый календарный день UTC
    days = np.arange(c16["t_known"].iloc[0] // D * D, bars["t_known"].iloc[-1] // D * D, D, dtype="int64")
    dd = pd.DataFrame({"day": days, "t_close": days + D})
    dd = pd.merge_asof(dd, c16, left_on="t_close", right_on="t_known")
    dd["dxy_age_d"] = (dd["t_close"] - dd["t_known"]) / D
    day = dd[["day"] + DCOLS].astype({c: "float64" for c in DCOLS})
    # самопроверки «без подсмотра»
    assert (a["t_bar"].dropna() <= a.loc[a["t_bar"].notna(), "t_close"]).all()
    assert (dd["t_known"].dropna() <= dd.loc[dd["t_known"].notna(), "t_close"]).all()
    for d in out_dirs:
        hour.to_parquet(os.path.join(d, FH), index=False)
        day.to_parquet(os.path.join(d, FD), index=False)
    return hour, day


def find(*dirs):
    for d in dirs:
        if d and os.path.exists(os.path.join(d, FH)) and os.path.exists(os.path.join(d, FD)):
            return d
    return None


def hourly_select(d):
    cols = ", ".join(f"dx.{c} AS f_{c}" for c in HCOLS)
    return f"SELECT q.*, {cols} FROM ({{inner}}) q LEFT JOIN read_parquet('{os.path.join(d, FH)}') dx ON dx.ts = q.ts"


def daily_select(d):
    cols = ", ".join(f"dx.{c} AS d_{c}" for c in DCOLS)
    return f"SELECT q.*, {cols} FROM ({{inner}}) q LEFT JOIN read_parquet('{os.path.join(d, FD)}') dx ON dx.day = q.day"


if __name__ == "__main__":
    from . import config as C
    outs = [d for d in (C.PANEL, C.DURABLE) if d and os.path.isdir(d)]
    hh, dd = build(out_dirs=outs)
    print("DXY в панель:", len(hh), "часов,", len(dd), "дней ->", outs)
