"""Ряд «подобное с подобным» для PH1 (просьба ветки «математика», 04.12.2026): настоящие входы сигналов движка paper,
оценённые ТЕМ ЖЕ упрощённым выходом, что плацебо u7 (studies/placebo/placebo_u7.py).

Сигналы: data/panel/setups/setups, kind IN ('real','rejected'), author_mode = 0 (все, с исполнением и без).
Вход по рынку по close 15m-свечи, закрывающейся в t_decision (t_entry = t_decision), выходы со следующей свечи,
срок 672 свечи (7 дней). Стоп = вход·(1 ∓ stop_pct), цель = вход ± tgt_R·риск,
tgt_R = (target1 − plan_entry)·d / |plan_entry − stop_original|; только исходный стоп и первая цель;
стоп и цель в одной свече = стоп; гэп за стоп — по open. Издержки как в u7: вход/стоп/время 0.07%, цель 0.02%, funding факт.
hz_fits = 1, если 7-дневный срок помещается до 01.12.2026 (в u7 кандидаты брались только такие; для сравнения фильтровать).
row = 'dec': вход по рынку по close сигнальной свечи (t_entry = t_decision), все сигналы.
row = 'fill' (по букве записи PH1 §2): только engine_filled = 1; вход в момент первого исполнения движка — fill_t (закрытие
15m-бара исполнения) по цене fill_px из fills_detail (у рыночных — close бара: fill_px движка включает
проскальзывание 0.02%, которое уже есть в издержках u7) (ступень с наименьшим fill_t, при равенстве первая по записи); дальше
как в 'dec': стоп stop_pct и цель tgt_R от этой цены, срок 7 дней, выходы со следующего бара; одна ступень, без добора.
Лимитные 'fill' (правка 04.12 по просьбе ветки математики, до исходов): если бар исполнения дошёл до стопа (лонг low ≤ стоп,
шорт high ≥ стоп) — стоп в этом же баре, exit_code −3, издержки стопа u7, funding 0; цель в баре исполнения не засчитывается.
Нет свечи входа или свеча неторговая (нет OHLC / оборот 0 / после делистинга) -> exit_code −7, R пусто.
"""
import sys
import numpy as np, pandas as pd, duckdb
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/user/trade-panel")
from panel.custom import bar_path
from panel import nb
from studies.placebo.placebo_u7 import PARQ, SETUPS, M15, HZ, CLOSED, FT, FM


def first_fill(fd):
    """Первое исполнение из fills_detail («цена×доля@fill_t:fill_px;…», неисполненные «…@cancel:t»):
    ступень с наименьшим fill_t; при равенстве — первая по порядку записи. Возвращает (fill_t, fill_px, n_at_first)."""
    best = None
    n_same = 0
    for part in (fd or "").split(";"):
        if "@" not in part:
            continue
        tail = part.split("@", 1)[1]
        if tail.startswith("cancel"):
            continue
        t, px = tail.split(":", 1)
        t, px = int(float(t)), float(px)
        if best is None or t < best[0]:
            best, n_same = (t, px), 1
        elif t == best[0]:
            n_same += 1
    return (best[0], best[1], n_same) if best else (-1, float("nan"), 0)


def _eval(P, df, t_close, px_given, same_bar_stop=None):
    """Вход в момент t_close (закрытие 15m-бара) по цене px_given (NaN -> close этого бара); выходы со следующего бара."""
    ts, o, h, l, c, q = P["ts"], P["o"], P["h"], P["l"], P["c"], P["qv"]
    n = len(ts)
    valid = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & (np.nan_to_num(q) > 0)
    df = df.reset_index(drop=True).copy()
    td = np.asarray(t_close, np.int64)
    j = np.searchsorted(ts, td - M15)
    jc = np.minimum(j, n - 1)
    ok = (td > 0) & (j < n) & (ts[jc] == td - M15) & valid[jc] & (j + 1 < P["n_valid"])
    df["hz_fits"] = ((td > 0) & (td + HZ * M15 <= CLOSED)).astype(int)
    df["t_entry"], df["t_exit"], df["exit_code"], df["stop_time"] = -1, -1, -7, -1
    for k in ("R_gross", "R_net", "R_net_tgt_taker", "mfe_R", "mae_R", "entry_px", "stop_px", "tgt_px"):
        df[k] = np.nan
    df["closed_by_stop"] = False
    if ok.any():
        idx = np.flatnonzero(ok)
        x = df.iloc[idx]
        jj = j[ok].astype(np.int64)
        d = x["side"].to_numpy(np.int64)
        pg = np.asarray(px_given, float)[ok]
        en = np.where(np.isfinite(pg), pg, c[jj])
        sp = x["stop_pct"].to_numpy(float) / 100
        stop = en * (1 - d * sp)
        tR = x["tgt_R"].to_numpy(float)
        tgt = np.where(tR > 0, en * (1 + d * tR * sp), np.nan)
        hz = np.full(len(x), HZ, np.int64)
        R, G, CST, cd, tx, mf, ma = nb.tb_custom_px(o, h, l, c, P["fcum"], n, P["delisted"], jj + 1, en, d, stop, tgt, hz,
                                                    FT, FT, FM, FT)
        close_t = ts + M15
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
        if same_bar_stop is not None:
            # лимитный вход: если бар исполнения дошёл до стопа — стоп в этом же баре (код −3); цель в баре исполнения
            # не засчитывается никогда (порядок внутри бара неизвестен). Издержки как у стопа u7; funding внутри бара 0.
            sb = np.asarray(same_bar_stop, bool)[ok]
            hit = sb & np.where(d == 1, l[jj] <= stop, h[jj] >= stop)
            if hit.any():
                k = idx[hit]
                df.loc[k, "exit_code"] = -3
                df.loc[k, "t_exit"] = close_t[jj[hit]]
                df.loc[k, "R_gross"] = -1.0
                df.loc[k, "R_net"] = -1.0 - 2 * FT / sp[hit]
                df.loc[k, "R_net_tgt_taker"] = df.loc[k, "R_net"].to_numpy()
                df.loc[k, "closed_by_stop"] = True
                df.loc[k, "stop_time"] = close_t[jj[hit]]
                dd = d[hit]; e_ = en[hit]
                df.loc[k, "mfe_R"] = np.where(dd == 1, h[jj[hit]] / e_ - 1, 1 - l[jj[hit]] / e_) / sp[hit]
                df.loc[k, "mae_R"] = np.where(dd == 1, l[jj[hit]] / e_ - 1, 1 - h[jj[hit]] / e_) / sp[hit]
    return df


def one(args):
    sym, g = args
    P = bar_path(sym, "15m", PARQ)
    a = _eval(P, g, g["t_decision"].to_numpy(np.int64), np.full(len(g), np.nan)).assign(row="dec")
    f = g[g["engine_filled"].astype(bool)]
    # у рыночных входов fill_px движка уже содержит проскальзывание 0.02%, а издержки u7 (FT) его тоже содержат:
    # чтобы не считать дважды, рыночный вход берём по close бара (как в 'dec'); лимитные — по fill_px
    px = np.where(f["entry_type"].to_numpy() == "market", np.nan, f["fill_px"].to_numpy(float))
    b = _eval(P, f, f["fill_t"].to_numpy(np.int64), px, same_bar_stop=f["entry_type"].to_numpy() != "market").assign(row="fill")
    return pd.concat([a, b], ignore_index=True)


def main(outp):
    con = duckdb.connect()
    g = con.execute(f"""SELECT uid, run, kind, strategy, direction, symbol, CASE WHEN direction='long' THEN 1 ELSE -1 END AS side,
        t_decision, stop_pct, (target1 - plan_entry) * (CASE WHEN direction='long' THEN 1 ELSE -1 END) / abs(plan_entry - stop_original) AS tgt_R,
        (avg_entry IS NOT NULL) AS engine_filled, entry_type, fills_detail
        FROM '{SETUPS}' WHERE kind IN ('real','rejected') AND author_mode = 0""").df()
    ff = [first_fill(x) for x in g["fills_detail"]]
    g["fill_t"] = [x[0] for x in ff]
    g["fill_px"] = [x[1] for x in ff]
    g["fill_n_at_first"] = [x[2] for x in ff]
    bad = g["engine_filled"] & (g["fill_t"] < 0)
    print("исполнены, но первая ступень не прочитана:", int(bad.sum()))
    g = g.drop(columns=["fills_detail"])
    jobs = [(s, x) for s, x in g.groupby("symbol")]
    with ProcessPoolExecutor(3) as ex:
        out = pd.concat(list(ex.map(one, jobs)), ignore_index=True)
    out.to_parquet(outp, index=False)
    print(len(g), "сигналов;", len(out), "строк;", out.groupby(["row", "kind", "hz_fits"]).size().to_dict(),
          "нет входа:", out[out.exit_code == -7].groupby("row").size().to_dict())


if __name__ == "__main__":
    main(sys.argv[1])
