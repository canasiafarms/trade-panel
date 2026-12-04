"""AP1: исходы веток B0–B3 (запись v1.0 §5). Запуск только с сб 05.12 05:00 UTC (решение штаба: досрочный прогон недели 50).
python ap1_out.py OUT_DIR  ->  OUT_DIR/ap1_outcomes.parquet (по событию из ap1_events.parquet)

Договорённости реализации (текст записи не меняют, уточняют; записаны ДО первого исхода):
- ATR(1h) для всех веток — ATR события на Т2 (14 закрытых часов до бара Т2); цель в цене одна для всех: L ± 3·ATR.
- Выход по времени: конец 72-го часа от открытия бара Т2 (288 баров 15m: последний учитываемый бар i2+287).
- B0/B1 (лимитка на L в баре Т2): цена входа L, при гэпе через L на открытии бара Т2 — open (лучше L).
  Бар Т2: стоп засчитывается, если бар дошёл до стопа (порядок внутри бара неизвестен — в худшую сторону);
  цель в баре Т2 не засчитывается. Дальше — со следующего бара: стоп и цель в одной свече = стоп, гэп за стоп — по open.
- B2: вход по close бара Т3, стоп = минимум (лонг) / максимум (шорт) бара Т3 ∓ 0.25·ATR («бар снятия» = бар Т3,
  он по определению снимает L и закрывается за ним); выходы со следующего бара. Нет Т3 — сделки нет, результат 0.
  Если цель уже не дальше входа (вход за целью) — сделки нет (код −8), результат 0, число печатается.
- B3: вход по close бара Т1, стоп L ∓ 1·ATR; выходы со следующего бара. Нет Т1 — сделки нет, 0.
  Оговорка: событие существует только при касании Т2, поэтому B3 условно на «цена дошла до L» — сравнение с B0 вторичное.
- Издержки: лимитный вход 0.02%; вход по рынку 0.05% + 0.02%; выход по стопу и по времени 0.05% + 0.02%;
  цель — лимитка 0.02%; funding по архиву (накопленный, по барам удержания).
- Результат: R (на риск ветки) и % депо при риске 1% (= R·1). cost_R — издержки в R. Срок за 30.11 — код −9, в зачёт не идёт.
"""
import os, sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/user/trade-panel"); sys.path.insert(0, os.path.dirname(__file__))
from panel.custom import bar_path
from panel import nb

PARQ = "/home/user/data/parquet"
M15 = 900_000
HZB = 288
F_LIM, F_MKT = 0.0002, 0.0005 + 0.0002
CLOSED = int(pd.Timestamp("2026-12-01", tz="UTC").value // 10**6)
BR = ("B0", "B1", "B2", "B3")


def _run(P, e_idx, en, side, stop, tgt, end_idx, fee_in):
    hz = np.maximum(end_idx - e_idx, 0).astype(np.int64)
    R, G, CST, cd, tx, mf, ma = nb.tb_custom_px(P["o"], P["h"], P["l"], P["c"], P["fcum"], P["n_valid"], P["delisted"],
                                                e_idx.astype(np.int64), en, side.astype(np.int64), stop, tgt, hz,
                                                fee_in, F_MKT, F_LIM, F_MKT)
    return R, G, CST, cd


def branches(P, ev):
    """ev: события одной монеты (колонки side, t2, L, atr1h, t1, t3). Возвращает DataFrame исходов по веткам."""
    ts, o, h, l, c = P["ts"], P["o"], P["h"], P["l"], P["c"]
    n = len(ts)
    assert ts[-1] < CLOSED
    side = ev["side"].to_numpy(np.int64)
    L = ev["L"].to_numpy(float)
    A = ev["atr1h"].to_numpy(float)
    i2 = np.searchsorted(ts, ev["t2"].to_numpy(np.int64))
    assert (ts[np.minimum(i2, n - 1)] == ev["t2"].to_numpy(np.int64)).all(), "сетка 15m не совпала"
    end = i2 + HZB
    cens = end > P["n_valid"]
    tgt = L + side * 3 * A
    out = {"cens": cens.astype(int)}
    # --- B0, B1: лимитка на L в баре Т2
    en0 = np.where(side == 1, np.minimum(o[i2], L), np.maximum(o[i2], L))
    for b, k in (("B0", 1.0), ("B1", 2.5)):
        st = L - side * k * A
        R, G, CST, cd = _run(P, i2 + 1, en0, side, st, tgt, end, F_LIM)
        # бар Т2: стоп в нём — стоп (по open, если открылся за стопом)
        hit = np.where(side == 1, l[i2] <= st, h[i2] >= st)
        px = np.where(side == 1, np.where(o[i2] < st, o[i2], st), np.where(o[i2] > st, o[i2], st))
        risk = np.abs(en0 - st) / en0
        g_hit = (px / en0 - 1) * side / risk
        c_hit = (F_LIM + F_MKT) / risk
        R = np.where(hit, g_hit - c_hit, R); G = np.where(hit, g_hit, G); CST = np.where(hit, c_hit, CST)
        cd = np.where(hit, -3, cd)
        out.update({f"R_{b}": R, f"G_{b}": G, f"cost_{b}": CST, f"code_{b}": cd, f"rr_{b}": np.abs(tgt - en0) / np.abs(en0 - st)})
    # --- вторичное: отскок на 1 ATR раньше провала на 1 ATR (от L, с бара Т2; провал в баре Т2 — провал; без издержек)
    up1, dn1 = L + side * A, L - side * A
    _, G1, _, c1 = _run(P, i2 + 1, L, side, dn1, up1, end, 0.0)
    fail_t2 = np.where(side == 1, l[i2] <= dn1, h[i2] >= dn1)
    out["bounce_first"] = np.where(fail_t2, 0, np.where(c1 == 1, 1, np.where(np.isin(c1, (-1, -2)), 0, -1)))   # −1 ни то ни другое за 72 ч
    # --- B2: по реакции (close бара Т3)
    t3 = ev["t3"].to_numpy(np.int64)
    has3 = t3 > 0
    j3 = np.where(has3, np.searchsorted(ts, np.maximum(t3, 0)), 0)
    en2 = np.where(has3, c[j3], np.nan)
    st2 = np.where(side == 1, l[j3] - 0.25 * A, h[j3] + 0.25 * A)
    ok2 = has3 & ((tgt - en2) * side > 0) & ((en2 - st2) * side > 0)
    R = np.zeros(len(ev)); G = np.zeros(len(ev)); CST = np.zeros(len(ev)); cd = np.where(has3, -8, -6)
    if ok2.any():
        r_ = _run(P, j3[ok2] + 1, en2[ok2], side[ok2], st2[ok2], tgt[ok2], end[ok2], F_MKT)
        R[ok2], G[ok2], CST[ok2], cd[ok2] = r_
    out.update({"R_B2": R, "G_B2": G, "cost_B2": CST, "code_B2": cd, "rr_B2": np.where(ok2, np.abs(tgt - en2) / np.abs(en2 - st2), np.nan),
                "trade_B2": ok2.astype(int)})
    # --- B3: по рынку на Т1
    t1 = ev["t1"].to_numpy(np.int64)
    has1 = t1 > 0
    j1 = np.where(has1, np.searchsorted(ts, np.maximum(t1, 0)), 0)
    en3 = np.where(has1, c[j1], np.nan)
    st3 = L - side * A
    ok3 = has1 & ((tgt - en3) * side > 0) & ((en3 - st3) * side > 0)
    R = np.zeros(len(ev)); G = np.zeros(len(ev)); CST = np.zeros(len(ev)); cd = np.where(has1, -8, -6)
    if ok3.any():
        r_ = _run(P, j1[ok3] + 1, en3[ok3], side[ok3], st3[ok3], tgt[ok3], end[ok3], F_MKT)
        R[ok3], G[ok3], CST[ok3], cd[ok3] = r_
    out.update({"R_B3": R, "G_B3": G, "cost_B3": CST, "code_B3": cd, "rr_B3": np.where(ok3, np.abs(tgt - en3) / np.abs(en3 - st3), np.nan),
                "trade_B3": ok3.astype(int)})
    df = pd.DataFrame(out, index=ev.index)
    # где ветка торговала, но код −9 (срок за данными) — цензура; NaN в R
    for b in BR:
        bad = df[f"code_{b}"].isin([-9, -7]) | (df.cens == 1)
        df.loc[bad, f"R_{b}"] = np.nan
        df[f"pct_{b}"] = df[f"R_{b}"] * 1.0          # % депо при риске 1%
    return df


def one(args):
    sym, ev = args
    P = bar_path(sym, "15m", PARQ)
    return branches(P, ev).assign(sym=sym, t2=ev["t2"].to_numpy(), side=ev["side"].to_numpy())


def main(out):
    e = pd.read_parquet(os.path.join(out, "ap1_events.parquet"))
    e = e[e.bad == 0]
    jobs = [(s, g) for s, g in e.groupby("sym")]
    with ProcessPoolExecutor(3) as ex:
        res = pd.concat(list(ex.map(one, jobs)))
    res.to_parquet(os.path.join(out, "ap1_outcomes.parquet"), index=False)
    print(len(res), "событий;", {b: res[f"code_{b}"].value_counts().to_dict() for b in BR})


if __name__ == "__main__":
    main(sys.argv[1])
