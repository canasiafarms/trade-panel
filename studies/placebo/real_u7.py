"""Ряд «подобное с подобным» для PH1 (просьба ветки «математика», 04.12.2026): настоящие входы сигналов движка paper,
оценённые ТЕМ ЖЕ упрощённым выходом, что плацебо u7 (studies/placebo/placebo_u7.py).

Сигналы: data/panel/setups/setups, kind IN ('real','rejected'), author_mode = 0 (все, с исполнением и без).
Вход по рынку по close 15m-свечи, закрывающейся в t_decision (t_entry = t_decision), выходы со следующей свечи,
срок 672 свечи (7 дней). Стоп = вход·(1 ∓ stop_pct), цель = вход ± tgt_R·риск,
tgt_R = (target1 − plan_entry)·d / |plan_entry − stop_original|; только исходный стоп и первая цель;
стоп и цель в одной свече = стоп; гэп за стоп — по open. Издержки как в u7: вход/стоп/время 0.07%, цель 0.02%, funding факт.
hz_fits = 1, если 7-дневный срок помещается до 01.12.2026 (в u7 кандидаты брались только такие; для сравнения фильтровать).
Нет свечи входа или свеча неторговая (нет OHLC / оборот 0 / после делистинга) -> exit_code −7, R пусто.
"""
import sys
import numpy as np, pandas as pd, duckdb
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/user/trade-panel")
from panel.custom import bar_path
from panel import nb
from studies.placebo.placebo_u7 import PARQ, SETUPS, M15, HZ, CLOSED, FT, FM


def one(args):
    sym, g = args
    P = bar_path(sym, "15m", PARQ)
    ts, o, h, l, c, q = P["ts"], P["o"], P["h"], P["l"], P["c"], P["qv"]
    n = len(ts)
    valid = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & (np.nan_to_num(q) > 0)
    df = g.reset_index(drop=True).copy()
    td = df["t_decision"].to_numpy(np.int64)
    j = np.searchsorted(ts, td - M15)
    ok = (j < n) & (ts[np.minimum(j, n - 1)] == td - M15)
    ok &= valid[np.minimum(j, n - 1)] & (j + 1 < P["n_valid"])
    df["hz_fits"] = (td + HZ * M15 <= CLOSED).astype(int)
    for k in ("t_entry", "t_exit", "exit_code"):
        df[k] = -7 if k == "exit_code" else -1
    for k in ("R_gross", "R_net", "R_net_tgt_taker", "mfe_R", "mae_R", "entry_px", "stop_px", "tgt_px"):
        df[k] = np.nan
    df["closed_by_stop"] = False
    df["stop_time"] = -1
    if ok.any():
        x = df[ok]
        jj = j[ok].astype(np.int64)
        d = x["side"].to_numpy(np.int64)
        en = c[jj]
        sp = x["stop_pct"].to_numpy(float) / 100
        stop = en * (1 - d * sp)
        tR = x["tgt_R"].to_numpy(float)
        tgt = np.where(tR > 0, en * (1 + d * tR * sp), np.nan)
        hz = np.full(len(x), HZ, np.int64)
        R, G, CST, cd, tx, mf, ma = nb.tb_custom_px(o, h, l, c, P["fcum"], n, P["delisted"], jj + 1, en, d, stop, tgt, hz,
                                                    FT, FT, FM, FT)
        close_t = ts + M15
        idx = np.flatnonzero(ok)
        df.loc[idx, "t_entry"] = close_t[jj]
        df.loc[idx, "t_exit"] = np.where(tx >= 0, close_t[np.maximum(tx, 0)], -1)
        df.loc[idx, "exit_code"] = cd
        df.loc[idx, "R_gross"], df.loc[idx, "R_net"] = G, R
        df.loc[idx, "R_net_tgt_taker"] = np.where(cd == 1, R - (FT - FM) / sp, R)
        cbs = np.isin(cd, (-1, -2))
        df.loc[idx, "closed_by_stop"] = cbs
        df.loc[idx, "stop_time"] = np.where(cbs, df.loc[idx, "t_exit"].to_numpy(), -1)
        df.loc[idx, "mfe_R"], df.loc[idx, "mae_R"] = mf, ma
        df.loc[idx, "entry_px"], df.loc[idx, "stop_px"], df.loc[idx, "tgt_px"] = en, stop, tgt
    df["row"] = "real_u7exit"
    return df


def main(outp):
    con = duckdb.connect()
    g = con.execute(f"""SELECT uid, run, kind, strategy, direction, symbol, CASE WHEN direction='long' THEN 1 ELSE -1 END AS side,
        t_decision, stop_pct, (target1 - plan_entry) * (CASE WHEN direction='long' THEN 1 ELSE -1 END) / abs(plan_entry - stop_original) AS tgt_R,
        (avg_entry IS NOT NULL) AS engine_filled
        FROM '{SETUPS}' WHERE kind IN ('real','rejected') AND author_mode = 0""").df()
    jobs = [(s, x) for s, x in g.groupby("symbol")]
    with ProcessPoolExecutor(3) as ex:
        out = pd.concat(list(ex.map(one, jobs)), ignore_index=True)
    out.to_parquet(outp, index=False)
    print(len(g), "сигналов;", len(out), "строк;", out.groupby(["kind", "hz_fits"]).size().to_dict(),
          "нет входа:", int((out.exit_code == -7).sum()))


if __name__ == "__main__":
    main(sys.argv[1])
