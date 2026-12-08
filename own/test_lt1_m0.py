"""LT1 §8: ведение M0 в own/lt1.py против paper/sim.py (V06_EXIT) на 20 путях реальных 5m-баров (без исходов записи:
входы — случайные бары, не события LT1). Сравниваются бар выхода и R до издержек; у бумаги комиссии, проскальзывание и
funding обнулены (у LT1 они добавляются отдельно и в сравнение не входят).

    PYTHONDONTWRITEBYTECODE=1 python3 own/test_lt1_m0.py

Соответствие: бумага — рыночный вход на закрытии бара sig.i = e (цена o[e]), ведение с бара e+1; LT1 — вход по открытию бара e
с проверкой стопа в баре e. Поэтому берутся пути, где бар e не задевает стоп и не проходит тейк."""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, "/mnt/project-files/paper")
import numpy as np, pandas as pd
import lt1
import config as PC          # paper/config.py — только чтение
import sim as PS             # paper/sim.py — только чтение

PC.SLIPPAGE = 0.0
PC.FUNDING_FALLBACK = 0.0
PS.fee_rates = lambda sym: (0.0, 0.0)


class Sig:
    pass


class Ctx:
    pass


def paper_run(P, sd, e, en, st):
    ts = P["ts"]
    ctx = Ctx()
    ctx.o, ctx.h, ctx.l, ctx.c = P["o"], P["h"], P["l"], P["c"]
    ctx.t, ctx.ct = ts, ts + lt1.M5
    ctx.sym, ctx.funding = "X", None
    a = pd.DataFrame(dict(g=ts // lt1.H, h=P["h"], l=P["l"])).groupby("g").agg(h=("h", "max"), l=("l", "min"))
    a = a.reindex(pd.RangeIndex(a.index.min(), a.index.max() + 1))
    ctx.tf = {"1h": pd.DataFrame(dict(h=a.h.to_numpy(), l=a.l.to_numpy(), ct=(a.index.to_numpy() + 1) * lt1.H))}
    s = Sig()
    s.direction, s.sym, s.entry_type, s.i = sd, "X", "market", e
    s.orders, s.stop = [(en, 1.0)], st
    s.tps = [dict(frac=PC.V06_EXIT["first_frac"], r=PC.V06_EXIT["first_r"], keep_rest=True)]
    s.mgmt = dict(be_after_tp1=True, trail=dict(kind="htf", tf="1h", k=2), max_hold_h=168)
    r = PS.simulate(s, ctx, dict(Q=1.0, risk_usd=abs(en - st)), end_i=min(e + 2100, len(ts)))
    xi = int(np.searchsorted(ctx.ct, r["exit_time"])) if r.get("exit_time") else -1
    return r.get("R_gross"), xi, r.get("exit_reason")


def main():
    rng = np.random.default_rng(20261208)
    syms = sorted(f[:-8] for f in os.listdir(os.path.join(lt1.DATA.ROOT, "k5")) if f != "BTCUSDT.parquet")
    rows, tried = [], 0
    while len(rows) < 20 and tried < 400:
        tried += 1
        sym = syms[rng.integers(len(syms))]
        P = lt1.path5(sym)
        n = len(P["ts"])
        sd = int(rng.choice([1, -1]))
        e = int(rng.integers(5000, n - 3000))
        S = lt1.Side(P, sd)
        if not np.all(np.isfinite(S.c[e:e + 2100])):
            continue
        en = S.o[e]
        w = float(rng.uniform(0.008, 0.03))
        st = en - w * abs(en)
        tp = en + 1.1 * (en - st)
        if S.l[e] <= st or S.h[e] >= tp:
            continue
        q = lt1.simulate(S.o, S.h, S.l, S.c, P["fcum"], P["al15"], S.trail, np.zeros(0), float(sd), e, en, st, lt1.F_MKT, 0, n, np.nan, n)
        mine_R, mine_x = q[0] + q[1], int(q[3])
        st_real, en_real = sd * st, sd * en
        pr, px, why = paper_run(P, sd, e, en_real, st_real)
        rows.append(dict(sym=sym, side=sd, e=e, w=round(w, 4), lt1_R=round(mine_R, 4), paper_R=round(pr, 4) if pr is not None else None,
                         lt1_exit=mine_x, paper_exit=px, paper_reason=why, code=int(q[2])))
    df = pd.DataFrame(rows)
    df["same_exit"] = df.lt1_exit == df.paper_exit
    df["dR"] = (df.lt1_R - df.paper_R).abs()
    print(df.to_string())
    ok = df.same_exit.all() and (df.dR < 1e-6).all()
    print("СОВПАДАЕТ" if ok else "РАСХОЖДЕНИЕ", f"{int(df.same_exit.sum())}/{len(df)} по бару выхода, max |dR| = {df.dR.max():.2e}")


if __name__ == "__main__":
    main()
