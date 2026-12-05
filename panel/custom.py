"""Исходы по записи до прогона с заданными стопом и целью на событие (стоп за свечой, цель в R или уровнем).
Часовой путь, те же договорённости, что у y_tb_*: вход = open бара t_entry, гэп за стоп = выход по open,
стоп и цель в одном часе = стоп, делистинг = выход по последнему close, funding фактический (лонг платит).
Данные только открытого периода (< CLOSED_FROM): исход, не поместившийся до 01.12.2026, = NaN (код −9).

    ev: DataFrame sym, t_entry (мс, открытие часа входа), side (+1/−1), stop_px, и tgt_px ИЛИ tgt_R, horizon_h
    out = outcomes(ev, fee_tgt=C.FEE_TAKER + C.SLIPPAGE)     # если цель тоже исполняется по рынку
"""
import os
import numpy as np, pandas as pd
from . import config as C, nb

H = 3_600_000


def hourly_path(sym, parq=C.PARQ):
    return bar_path(sym, "1h", parq)


def bar_path(sym, tf="1h", parq=C.PARQ):
    """Путь цены монеты на сетке ТФ (1h: klines, 15m: klines15), без замороженного хвоста, с накопленным funding."""
    from .features import cut_frozen
    step = {"1h": H, "15m": H // 4}[tf]
    folder = {"1h": "klines", "15m": "klines15"}[tf]
    k = cut_frozen(pd.read_parquet(os.path.join(parq, folder, f"{sym}.parquet"), columns=["ts", "o", "h", "l", "c", "qv"]))
    k = k.sort_values("ts").drop_duplicates("ts")
    ts = np.arange(k.ts.iloc[0], k.ts.iloc[-1] + step, step, dtype=np.int64)
    g = k.set_index("ts").reindex(ts)
    o, h, l, c = (g[x].to_numpy(float) for x in "ohlc")
    fp = os.path.join(parq, "funding", f"{sym}.parquet")
    if os.path.exists(fp):
        f = pd.read_parquet(fp).sort_values("ts")
        ft, fr = f["ts"].to_numpy(np.int64), f["rate"].to_numpy(float)
        cum = np.r_[0.0, np.cumsum(np.nan_to_num(fr))]
        fcum = cum[np.searchsorted(ft, ts, side="right")]
        fb = 0
    else:
        fcum = np.floor((ts - ts[0]) / (8 * H)) * C.FUNDING_FALLBACK
        fb = 1
    closed = int(pd.Timestamp(C.CLOSED_FROM, tz="UTC").value // 10**6)
    assert ts[-1] < closed, f"{sym}: в открытых данных бар закрытого периода ({C.CLOSED_FROM}) — расчёт остановлен"
    delisted = bool(ts[-1] < closed - 48 * H)
    return dict(ts=ts, o=o, h=h, l=l, c=c, qv=g["qv"].to_numpy(float), fcum=fcum, n_valid=len(ts), delisted=delisted,
                fund_fallback=fb, step=step)


def outcomes(ev, fee_in=C.FEE_TAKER + C.SLIPPAGE, fee_stop=C.FEE_TAKER + C.SLIPPAGE, fee_tgt=C.FEE_MAKER,
             fee_time=C.FEE_TAKER + C.SLIPPAGE, parq=C.PARQ, tf="1h"):
    """tf: "1h" (klines) или "15m" (klines15). t_entry — открытие бара входа на сетке tf. Срок — horizon_h (часы).
    Необязательная колонка entry_px_given: вход по этой цене (например close предыдущего бара = вход по рынку
    на закрытии сигнального бара); иначе вход по open бара t_entry."""
    ev = ev.reset_index(drop=True)
    cols = ["R_net", "R_gross", "cost_R", "exit_code", "exit_ts", "mfe_R", "mae_R", "entry_px", "risk_pct", "tgt_px_used", "fund_fallback"]
    out = pd.DataFrame(np.nan, index=ev.index, columns=cols)
    for sym, g in ev.groupby("sym", sort=False):
        P = bar_path(sym, tf, parq)
        e = np.searchsorted(P["ts"], g["t_entry"].to_numpy(np.int64))
        ok = (e < len(P["ts"])) & (P["ts"][np.minimum(e, len(P["ts"]) - 1)] == g["t_entry"].to_numpy(np.int64))
        e = np.where(ok, e, -1)
        sd = g["side"].to_numpy(np.int64)
        sp = g["stop_px"].to_numpy(float)
        given = g["entry_px_given"].to_numpy(float) if "entry_px_given" in g else None
        en = np.where(e >= 0, P["o"][np.maximum(e, 0)], np.nan)
        if given is not None:
            en = np.where(np.isfinite(given) & (e >= 0), given, en)
        if "tgt_px" in g:
            tp = g["tgt_px"].to_numpy(float)
        elif "tgt_R" in g:
            tp = en + sd * g["tgt_R"].to_numpy(float) * np.abs(en - sp)
        else:
            tp = np.full(len(g), np.nan)
        hz = (g["horizon_h"].to_numpy(float) * (H / P["step"])).round().astype(np.int64)
        if given is not None:
            R, G, CS, cd, tx, mf, ma = nb.tb_custom_px(P["o"], P["h"], P["l"], P["c"], P["fcum"], P["n_valid"], P["delisted"],
                                                      e.astype(np.int64), en, sd, sp, tp, hz, fee_in, fee_stop, fee_tgt, fee_time)
        else:
            R, G, CS, cd, tx, mf, ma = nb.tb_custom(P["o"], P["h"], P["l"], P["c"], P["fcum"], P["n_valid"], P["delisted"],
                                                   e.astype(np.int64), sd, sp, tp, hz, fee_in, fee_stop, fee_tgt, fee_time)
        idx = g.index
        out.loc[idx, "R_net"], out.loc[idx, "R_gross"], out.loc[idx, "cost_R"] = R, G, CS
        out.loc[idx, "exit_code"] = cd
        out.loc[idx, "exit_ts"] = np.where(tx >= 0, P["ts"][np.maximum(tx, 0)], np.nan)
        out.loc[idx, "mfe_R"], out.loc[idx, "mae_R"] = mf, ma
        out.loc[idx, "entry_px"] = en
        out.loc[idx, "risk_pct"] = np.abs(en - sp) / en
        out.loc[idx, "tgt_px_used"] = tp
        out.loc[idx, "fund_fallback"] = P["fund_fallback"]
    return pd.concat([ev, out], axis=1)
