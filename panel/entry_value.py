"""Метрика «выигрыш в цене входа» для сетапов Lexx (ARCHITECTURE-v2.1, поправка 4) на реестре v04.

Сравниваем на каждом сигнале с лимитным входом две политики с ОДНИМ моментом выхода (через H часов после решения):
  A «по сетапу»: ждём лимитку; исполнилась до момента выхода — держим до выхода; не исполнилась — сделки нет (0).
  B «по рынку»: входим сразу в ту же сторону по open 15-минутки после свечи сигнала.
Выход у обеих — по open 15-минутки в момент t_решения + H. Издержки: A — maker на вход, taker + проскальзывание на выход;
B — taker + проскальзывание на вход и выход. Funding не учитываем (одинаковый порядок у обеих, H ≤ 3 дней).
Единица — R = доля движения / расстояние до стопа сетапа от рыночной цены в момент решения.
Ключ: разница A − B по ВСЕМ сигналам (неисполненные лимитки входят нулём у A), т.е. «лимитка чаще исполняется,
когда цена идёт против» учтено. Отдельно: выигрыш в цене у исполненных (bp) и B у неисполненных («ушла без нас»).
Запуск: python -m panel.entry_value [--registry path] [--out dir]
"""
import argparse, json, os
import numpy as np, pandas as pd
import sqlite3
from . import config as C, factory as FX, ledger as L

M15 = 900_000
HS = (4, 24, 72)
KINDS = ("real", "rejected", "shadow_rr")


def load_registry(path):
    con = sqlite3.connect(path)
    q = ("SELECT id, kind, strategy, variant, symbol, direction, entry_type, stop, t_signal, entry_time, "
         "status, avg_entry, fill_share FROM trades WHERE entry_type = 'limit' AND status IN ('closed', 'not_filled') "
         f"AND kind IN {KINDS}")
    return pd.read_sql(q, con)


def price_table(sym, parq):
    p = os.path.join(parq, "klines15", f"{sym}.parquet")
    if not os.path.exists(p):
        return None
    k = pd.read_parquet(p, columns=["ts", "o"]).drop_duplicates("ts").set_index("ts")["o"]
    return k


def compute(reg, parq=C.PARQ):
    fin = C.FEE_TAKER + C.SLIPPAGE
    rows = []
    for sym, g in reg.groupby("symbol"):
        px = price_table(sym, parq)
        if px is None:
            continue
        td = g["t_signal"].to_numpy(np.int64) + M15
        pm = px.reindex(td).to_numpy()
        d = np.where(g["direction"].to_numpy() == "long", 1.0, -1.0)
        stop = g["stop"].to_numpy(float)
        s = np.abs(pm - stop) / pm
        fs = np.nan_to_num(g["fill_share"].to_numpy(float))
        ae = g["avg_entry"].to_numpy(float)
        et = g["entry_time"].to_numpy(float)
        base = dict(id=g["id"].to_numpy(), kind=g["kind"].to_numpy(), strategy=g["strategy"].to_numpy(),
                    variant=g["variant"].to_numpy(), sym=sym, ts=td, s=s,
                    gain_bp=np.where(fs > 0, d * (pm - ae) / pm * 1e4, np.nan))
        out = pd.DataFrame(base)
        for H in HS:
            pe = px.reindex(td + H * 3_600_000).to_numpy()
            filled = (fs > 0) & (et <= td + H * 3_600_000)
            a = np.where(filled, fs * (d * (pe / ae - 1) - C.FEE_MAKER - fin), 0.0)
            b = d * (pe / pm - 1) - 2 * fin
            out[f"A_{H}h"] = a / s
            out[f"B_{H}h"] = b / s
            out[f"filled_{H}h"] = filled
        rows.append(out)
    df = pd.concat(rows, ignore_index=True)
    ok = np.isfinite(df["s"]) & (df["s"] > 0) & np.isfinite(df[[f"B_{H}h" for H in HS]]).all(axis=1)
    return df[ok].reset_index(drop=True), int((~ok).sum())


def summarize(df):
    res = []
    for (strat), g in [("ВСЕ", df)] + list(df.groupby("strategy")):
        r = dict(strategy=strat, n=len(g), days=int(g.ts.floordiv(86_400_000).nunique()),
                 stop_pct_med=float(g.s.median() * 100), gain_bp_filled_med=float(g.gain_bp.median()))
        for H in HS:
            A, B, f = g[f"A_{H}h"], g[f"B_{H}h"], g[f"filled_{H}h"]
            m, nd, t = FX.day_t((A - B).to_numpy(), g.ts.to_numpy())
            r.update({f"fill_{H}h": float(f.mean()), f"A_{H}h": float(A.mean()), f"B_{H}h": float(B.mean()),
                      f"AminusB_{H}h": float((A - B).mean()), f"t_day_{H}h": t,
                      f"B_unfilled_{H}h": float(B[~f].mean()) if (~f).any() else None,
                      f"B_filled_{H}h": float(B[f].mean()) if f.any() else None,
                      f"A_filled_{H}h": float(A[f].mean()) if f.any() else None})
        res.append(r)
    return pd.DataFrame(res)


def report(S, n_bad, n_total, path):
    L_ = ["# Выигрыш в цене входа: сетапы Lexx на реестре v04", "",
          "Ветка «Построить панель рынка и фабрику проверок», 03.12.2026. Код: `trade-panel/panel/entry_value.py`.", "",
          "**Что меряем.** На каждом сигнале с лимитным входом: A = «ждём вход по сетапу, не исполнилось — пропуск» "
          "против B = «вход по рынку сразу в ту же сторону». Выход у обеих в один момент: через H часов после решения. "
          "Издержки включены (A: maker на вход; B: taker + проскальзывание). Funding не учтён. "
          "R = доля хода / расстояние до стопа сетапа от рыночной цены в момент решения.", "",
          f"**Данные.** Реестр `paper/out/v04` (24.11.2026): сигналы kind ∈ {KINDS}, лимитный вход, закрыты или не исполнены; "
          f"всего {n_total:,}, без цены на 15m или со стопом 0 — {n_bad:,}. Период 2024-03…2026-11, уже просмотренный: "
          "это измерение, не приём стратегии. Цены — 15m свечи архива Binance.", "",
          "**Как читать.** A−B > 0: ждать вход по сетапу выгоднее, чем входить сразу, с учётом пропущенных. "
          "«B у неисполненных» — что дал бы рынок в сделках, которые ушли без нас (обычно плюс: лимитка не исполнилась, "
          "потому что цена сразу пошла в нашу сторону). t — по дням.", ""]
    for H in HS:
        L_ += [f"## Выход через {H} ч", "",
               "| стратегия | сигналов | дней | исполнено | A, R | B, R | A − B, R | t по дням | B у неисполн. | B у исполн. | A у исполн. |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in S.iterrows():
            f = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.3f}"
            L_.append(f"| {r.strategy} | {r.n:,} | {r.days} | {r[f'fill_{H}h']*100:.0f}% | {f(r[f'A_{H}h'])} | "
                      f"{f(r[f'B_{H}h'])} | **{f(r[f'AminusB_{H}h'])}** | {r[f't_day_{H}h']:.1f} | "
                      f"{f(r[f'B_unfilled_{H}h'])} | {f(r[f'B_filled_{H}h'])} | {f(r[f'A_filled_{H}h'])} |")
        L_.append("")
    L_ += ["## Выигрыш в цене у исполненных", "", "| стратегия | медиана стопа, % | медиана выигрыша в цене, б.п. |", "|---|---|---|"]
    for _, r in S.iterrows():
        L_.append(f"| {r.strategy} | {r.stop_pct_med:.2f} | {r.gain_bp_filled_med:+.1f} |")
    L_ += ["", "## Оговорки", "",
           "- Период уже просмотрен, сигналы отобраны детекторами v04; это мера ценности входа, а не проверка стратегии.",
           "- Частичные исполнения учитываются долей (fill_share), выход один на всё.",
           "- Внутри 15 минут исполнения не моделируем: рыночный вход по open следующей 15-минутки.",
           "- Сигналы одной монеты пересекаются; t по дням частично это учитывает, но не полностью."]
    with open(path, "w") as f:
        f.write("\n".join(L_) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="/home/user/data/v04.sqlite")
    ap.add_argument("--out", default="/mnt/project-files/reports/panel-2026-12-03")
    a = ap.parse_args()
    reg = load_registry(a.registry)
    df, bad = compute(reg)
    S = summarize(df)
    os.makedirs(a.out, exist_ok=True)
    S.to_csv(os.path.join(a.out, "entry_value_summary.csv"), index=False)
    report(S, bad, len(reg), os.path.join(a.out, "entry_value.md"))
    rid = L.log_trial("explore", dict(task="entry_value_v04", horizons=HS, kinds=KINDS),
                      json.loads(S.to_json(orient="records")), who="ветка панели",
                      hypothesis="v2.1-поправка-4", note=f"{len(S)-1} стратегий × {len(HS)} сроков; измерение на просмотренном периоде")
    print(S.to_string())
    print("trial", rid)
