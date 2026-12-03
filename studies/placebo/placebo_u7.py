"""Плацебо без привязки к сигналу для сетапов движка paper (data/panel/setups), 03.12.2026.

Правило (общее с веткой движка бумаги, там placebo_u): на каждый реальный сигнал с исполненным входом 3 розыгрыша.
Кандидаты — 15m-свечи той же монеты внутри периода её прогона (A: 2021-01-01…2024-01-01, B: 2024-01-01…2026-12-01),
только настоящие торги: OHLC есть, оборот > 0, замороженный хвост отрезан (cut_frozen), не раньше 100-й свечи монеты,
и 7-дневный срок помещается до закрытого периода (01.12.2026).
  u7: свеча равномерно из всех кандидатов;  m7: кандидаты того же календарного месяца UTC, что закрытие сигнальной
  свечи (t_decision), и не ближе 7 суток к нему с обеих сторон; кандидатов нет — строки нет.
Вход по рынку по close свечи j (время входа = закрытие j), выходы со свечи j+1, срок 672 свечи (7 дней).
Стоп = вход·(1 ∓ stop_pct), цель = вход ± tgt_R·риск, tgt_R = (target1 − plan_entry)·d / |plan_entry − stop_original|.
Только исходный стоп и первая цель; стоп и цель в одной свече = стоп; гэп за стоп — по open.
Издержки как в движке (sim.py): вход и стоп тейкер 0.05% + 0.02%, цель мейкер 0.02%, выход по времени тейкер + 0.02%;
funding фактический. R_net_tgt_taker — то же с тейкером + 0.02% на цели.
"""
import os, sys, hashlib
import numpy as np, pandas as pd, duckdb
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/user/trade-panel")
from panel.custom import bar_path
from panel import nb

PARQ = "/home/user/data/parquet"
SETUPS = "/mnt/project-files/data/panel/setups/setups/*.parquet"
M15, D = 900_000, 86_400_000
HZ = 672
K = 3
CLOSED = int(pd.Timestamp("2026-12-01", tz="UTC").value // 10**6)
RUNS = {"A": (int(pd.Timestamp("2021-01-01", tz="UTC").value // 10**6), int(pd.Timestamp("2024-01-01", tz="UTC").value // 10**6)),
        "B": (int(pd.Timestamp("2024-01-01", tz="UTC").value // 10**6), CLOSED)}
FT, FM = 0.0005 + 0.0002, 0.0002


def seed(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")


def one(args):
    sym, g = args
    P = bar_path(sym, "15m", PARQ)
    ts, o, h, l, c, q = P["ts"], P["o"], P["h"], P["l"], P["c"], P["qv"]
    n = len(ts)
    close_t = ts + M15
    valid = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & (np.nan_to_num(q) > 0)
    valid[:100] = False
    valid &= close_t + HZ * M15 <= CLOSED                   # срок до закрытого периода
    rows = []
    for r in g.itertuples(index=False):
        a, b = RUNS[r.run[0]]
        base = valid & (close_t >= a) & (close_t < b)
        mon = pd.Timestamp(r.t_decision, unit="ms", tz="UTC")
        m0 = int(pd.Timestamp(mon.year, mon.month, 1, tz="UTC").value // 10**6)
        m1 = int((pd.Timestamp(mon.year, mon.month, 1, tz="UTC") + pd.offsets.MonthBegin(1)).value // 10**6)
        cm = base & (close_t >= m0) & (close_t < m1) & (np.abs(close_t - r.t_decision) >= 7 * D)
        for row, cand in (("u7", np.flatnonzero(base)), ("m7", np.flatnonzero(cm))):
            if not len(cand):
                continue
            rng = np.random.default_rng(seed(f"{r.uid}|{row}"))
            for k, j in enumerate(rng.choice(cand, K)):
                rows.append((r.uid, row, k, int(j)))
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["uid", "row", "draw", "j"]).merge(g, on="uid")
    d = df["side"].to_numpy(np.int64)
    j = df["j"].to_numpy(np.int64)
    en = c[j]
    sp = df["stop_pct"].to_numpy(float) / 100
    stop = en * (1 - d * sp)
    tR = df["tgt_R"].to_numpy(float)
    tgt = np.where(tR > 0, en * (1 + d * tR * sp), np.nan)
    hz = np.full(len(df), HZ, np.int64)
    R, G, CST, cd, tx, mf, ma = nb.tb_custom_px(o, h, l, c, P["fcum"], n, P["delisted"], j + 1, en, d, stop, tgt, hz, FT, FT, FM, FT)
    df["t_entry"] = close_t[j]
    df["t_exit"] = np.where(tx >= 0, close_t[np.maximum(tx, 0)], -1)
    df["exit_code"] = cd
    df["R_gross"], df["R_net"] = G, R
    df["R_net_tgt_taker"] = np.where(cd == 1, R - (FT - FM) / sp, R)
    df["closed_by_stop"] = np.isin(cd, (-1, -2))
    df["stop_time"] = np.where(df["closed_by_stop"], df["t_exit"], -1)
    df["mfe_R"], df["mae_R"] = mf, ma
    df["entry_px"], df["stop_px"], df["tgt_px"] = en, stop, tgt
    return df.drop(columns=["j"])


def main(outp):
    con = duckdb.connect()
    g = con.execute(f"""SELECT uid, run, strategy, symbol, CASE WHEN direction='long' THEN 1 ELSE -1 END AS side, t_decision,
        stop_pct, (target1 - plan_entry) * (CASE WHEN direction='long' THEN 1 ELSE -1 END) / abs(plan_entry - stop_original) AS tgt_R
        FROM '{SETUPS}' WHERE kind='real' AND avg_entry IS NOT NULL""").df()
    jobs = [(s, x.drop(columns=["symbol"]).assign(symbol=s)) for s, x in g.groupby("symbol")]
    with ProcessPoolExecutor(3) as ex:
        parts = [p for p in ex.map(one, jobs) if p is not None]
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(outp, index=False)
    print(len(g), "сигналов;", len(out), "строк плацебо;", out.groupby("row").size().to_dict())


if __name__ == "__main__":
    main(sys.argv[1])
