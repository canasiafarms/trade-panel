"""Общее для записей REG/T1/F1/CS/RV1/ST1: загрузка дневной панели, статистика по дням/неделям, МРЭ,
месячный отчёт в % депо. Единица статистики — день или ISO-неделя (UTC), см. запись §0.5."""
import math, os
import numpy as np, pandas as pd
import pyarrow.parquet as pq

DAILY = os.environ.get("OWN_DAILY", "/mnt/project-files/data/panel/daily.parquet")
P1 = ("2021-01-01", "2023-12-31")
P2 = ("2024-01-01", "2026-11-30")
DAY_MS = 86_400_000
COST_SIDE = 0.0007          # тейкер 0.05% + проскальзывание 0.02% на сторону
COST_MAKER = 0.0002


def tradfi():
    """TradFi-перпы (акции, металлы, нефть) и токены золота — не крипта, из вселенной исключаются."""
    import sys
    sys.path.insert(0, "/mnt/project-files/paper")
    from symbols import TRADFI
    return set(TRADFI) | {"PAXGUSDT", "XAUTUSDT", "USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "BUSDUSDT"}


def load_daily(cols, where_univ=False, crypto_only=True):
    names = pq.ParquetFile(DAILY).schema_arrow.names
    extra = ["d_tradfi"] if (crypto_only and "d_tradfi" in names) else []
    cols = list(dict.fromkeys(["sym", "day"] + list(cols) + extra))
    t = pq.read_table(DAILY, columns=cols).to_pandas()
    if crypto_only:      # флаг панели d_tradfi (ANTUSDT крипта до 2024); запасной вариант — список paper/symbols.py
        t = t[t["d_tradfi"] != 1] if "d_tradfi" in t else t[~t["sym"].isin(tradfi())]
    t["date"] = pd.to_datetime(t["day"], unit="ms", utc=True).dt.tz_localize(None)
    if where_univ:
        t = t[(t["d_univ"] == 1) & (t["d_tradable"] == 1)]
    return t


def period_of(dates):
    d = pd.to_datetime(dates)
    return np.where(d < pd.Timestamp(P2[0]), "P1", "P2")


def week_key(dates):
    d = pd.to_datetime(dates)
    iso = d.isocalendar()
    return (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()


def block_t(values, blocks):
    """Среднее блоков (день или неделя) = одно наблюдение. Возвращает (среднее блоков, n блоков, sd, t)."""
    s = pd.Series(np.asarray(values, float)).groupby(np.asarray(blocks)).mean().dropna()
    n = len(s)
    if n < 3:
        return float(s.mean()) if n else float("nan"), n, float("nan"), float("nan")
    sd = float(s.std(ddof=1))
    return float(s.mean()), n, sd, float(s.mean() / (sd / math.sqrt(n))) if sd > 0 else float("nan")


def mde(sd_block, n_blocks, t=3.0):
    return t * sd_block / math.sqrt(max(n_blocks, 1))


def sharpe_daily(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * math.sqrt(365)) if len(x) > 20 and x.std() > 0 else float("nan")


def max_dd(eq_ret):
    """Максимальная просадка по ряду доходностей в долях (простое сложение, % депо)."""
    eq = np.cumsum(np.nan_to_num(np.asarray(eq_ret, float)))
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    return float((eq - peak).min()) if len(eq) else float("nan")


def monthly(pnl_by_date):
    """Месячный отчёт (единица Серёги, R32): результат месяца в % депо, просадка внутри месяца от начала месяца
    и от пика внутри месяца, год = сумма месяцев. pnl_by_date: Series дата -> доход дня в долях депо."""
    s = pd.Series(pnl_by_date).sort_index()
    s.index = pd.to_datetime(s.index)
    rows = []
    for m, g in s.groupby(s.index.to_period("M")):
        eq = np.cumsum(g.to_numpy())
        peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
        rows.append(dict(month=str(m), pnl_pct=100 * eq[-1], dd_pct=100 * float((eq - peak).min()),
                         worst_from_start_pct=100 * float(min(0.0, eq.min()))))
    M = pd.DataFrame(rows)
    if len(M):
        M["year"] = M["month"].str[:4]
    return M


def monthly_summary(M):
    if not len(M):
        return {}
    Y = M.groupby("year")["pnl_pct"].sum().round(2).to_dict()
    return dict(months=len(M), months_neg=int((M.pnl_pct < 0).sum()),
                share_dd_gt10=float((M.dd_pct < -10).mean()), share_dd_gt15=float((M.dd_pct < -15).mean()),
                worst_month_pct=float(M.pnl_pct.min()), best_month_pct=float(M.pnl_pct.max()),
                mean_month_pct=float(M.pnl_pct.mean()), year_sum_pct=Y)
