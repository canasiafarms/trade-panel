"""RR1 — все стратегии с целью 2R/3R/5R при том же стопе (запись 02-prereg-SR1-EQ1-RR1-v1.0.md, раздел RR1).

    RR1_SYNTH=<seed> python3 -m own.rr1 run    # проверка кода: 15m-путь перемешан, исходы НЕ читаются
    OWN_EXIT_FEE_BASE=entry RR1_RUN=journal python3 -m own.rr1 run    # реальные исходы: неделя 51, после строки trials_ledger

Подготовка к неделе 51 (05.12, до исходов):
- Данные: setups ветки панели (A00…B04), author_mode = 0, t_decision < 01.12.2026; сигналы — real / rejected / shadow_rr,
  контроль — placebo; модули — FAM из rv1 (9). Неисполненные — сделки нет.
- Вход: одиночный — бар исполнения по entry_time (fill_start, цена входа обязана лежать в баре; аудит F1/F2), лесенка —
  ступени по fills_detail (own/ladder.py); R от плановой средней цены ступеней. Цель: T0 — target1 сетапа; Tk — k × риск
  от цены входа (лесенка — от плановой средней). Срок 7 дней, стоп и цель в одном баре = стоп. T3_S4 — вторичная ячейка.
- Без настоящего выхода (правило штаба п. 1): код 2 с выходом на последнем баре данных (30.11.2026 23:45) — срок не
  поместился; главная строка без таких сигналов (пара выбрасывается целиком), строка «с ними» рядом, слово по строгой.
  Код 2 раньше конца данных (делистинг) — настоящий выход.
- Слова: H-RR-1 (Tk − T0) и H-RR-2 (свой EV(T3) > 0, t > 2) — отдельно по модулю; «прошло по записи» — все условия;
  Holm записи — по числу модулей (печать); p в семью спринта — одностороннее p зачётного t (Holm считает штаб).
- Синтетика: 15m-путь монеты перемешан (own/hold1.shuffled, тени свои); вход — close бара исполнения синтетики, стоп и цели —
  те же доли от входа; проверки «цена в баре» и лесенка в синтетике не применяются (лесенка — одним входом в первом
  исполнении), её код проверен тестами own/test_ladder.py.
"""
import json, os, sys, hashlib, datetime as dt
import numpy as np, pandas as pd
from scipy import stats
from . import common as K
from . import sim15 as Z
from .rv1 import Sym, holm, has15, FAM
from .st1 import fill_start, one_fill, one, swing_beyond
from .ladder import parse_fills, ladder_trade

OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out") + "/rr1"
SET = "/mnt/project-files/data/panel/setups/setups"
PREREG = "/mnt/project-files/reports/strategies-2026-12-03/02-prereg-SR1-EQ1-RR1-v1.0.md"
LEDGER = "/mnt/project-files/paper/out/trials_ledger.csv"
RUN_FROM = dt.datetime.fromisoformat(os.environ.get("RR1_RUN_FROM", "2026-12-14T00:00:00+00:00"))   # неделя 51
CLOSED_MS = 1796083200000
DATA_END_MS = CLOSED_MS - 900_000                     # последний бар 30.11.2026 23:45
HOLD = 7 * 96
TARGETS = {"T0": None, "T2": 2.0, "T3": 3.0, "T5": 5.0}
LAG = 12
SYNTH = os.environ.get("RR1_SYNTH")
COLS = ["uid", "kind", "strategy", "symbol", "direction", "t_decision", "entry_time", "entry_type", "avg_entry",
        "stop_original", "target1", "fills_detail", "author_mode"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load():
    import pyarrow.dataset as ds
    t = ds.dataset(SET).to_table(columns=COLS, filter=(ds.field("t_decision") < CLOSED_MS) & (ds.field("author_mode") == 0)
                                 & ds.field("kind").isin(["real", "rejected", "shadow_rr", "placebo"])).to_pandas()
    t = t[t.strategy.isin(FAM)]
    t["d"] = np.where(t.direction == "long", 1, -1)
    t["fam"] = t.strategy.map(FAM)
    t["e_ms"] = t.entry_time.astype("float").fillna(-1).astype("int64")
    n_closed_entry = int((t.e_ms >= CLOSED_MS).sum())
    t = t[t.e_ms < CLOSED_MS]                                    # вход в закрытом периоде — вне расчёта всегда
    return t.rename(columns={"uid": "id", "stop_original": "stop"}), n_closed_entry


def shuffled_sym(Y, seed):
    from .hold1 import shuffled
    o, h, l, c = shuffled(Y.o, Y.h, Y.l, Y.c, seed)
    Y.o, Y.h, Y.l, Y.c = o, h, l, c
    return Y


def _row(base, v, d, e, st, px, jx, code, fs, Y, market, tgt_R):
    Rg, Rn, cR = Z.trade_R(d, e, st, px, code, fs, market)
    t_exit = int(Y.t[jx])
    return dict(base, var=v, R=Rn, R_g=Rg, cost_R=cR, code=int(code), win=int(code == 1), time_exit=int(code in (0, 2)),
                noexit=int(code == 2 and t_exit >= DATA_END_MS), t_exit=t_exit, tgt_R=tgt_R)


def simulate(S):
    rows, stat = [], dict(no_bar=0, price_outside=0, ladder_ok=0, ladder_bad={}, single=0, synth_ladder_as_single=0)
    for sym, g in S.groupby("symbol"):
        if not has15(sym):
            continue
        Y = Sym(sym)
        if SYNTH is not None:
            Y = shuffled_sym(Y, int(SYNTH) * 1000 + (abs(hash(sym)) % 997))
        for r in g.itertuples():
            if not (r.e_ms > 0):
                continue                                          # не исполнена
            d, s0 = r.d, r.stop
            base = dict(id=r.id, kind=r.kind, strategy=r.strategy, fam=r.fam, symbol=sym, d=d, t=int(r.t_decision))
            steps = parse_fills(r.fills_detail) if isinstance(r.fills_detail, str) and r.fills_detail else []
            lad = str(r.entry_type) != "market" and len(steps) > 0
            if SYNTH is not None:
                # синтетика: вход по close бара исполнения синтетического пути, те же доли стопа и целей
                k = int(np.searchsorted(Y.t, r.e_ms, side="left"))
                if k <= 0 or k >= len(Y.t) - 2 or Y.t[k] != r.e_ms or not np.isfinite(Y.c[k - 1]):
                    stat["no_bar"] += 1
                    continue
                e0 = r.avg_entry if not lad else sum(s["q"] * s["p"] for s in steps) / sum(s["q"] for s in steps)
                if not (e0 == e0 and abs(e0 - s0) > 0):
                    continue
                f = Y.c[k - 1] / e0
                e, st, t1 = Y.c[k - 1], s0 * f, r.target1 * f
                stat["synth_ladder_as_single" if lad else "single"] += 1
                dist = abs(e - st)
                base["stop_pct"] = dist / e
                for v, kk in TARGETS.items():
                    tg = t1 if kk is None else e + d * kk * dist
                    if tg != tg:
                        continue
                    x = one(Y, k, d, e, st, tg, HOLD)
                    if x is None:
                        continue
                    px, jx, code, fs = x
                    rows.append(_row(base, v, d, e, st, px, jx, code, fs, Y, True, abs(tg - e) / dist))
                continue
            if lad:
                qs = sum(s["q"] for s in steps)
                pbar = sum(s["q"] * s["p"] for s in steps) / qs
                dist = abs(pbar - s0)
                if not any(s["filled"] for s in steps):
                    continue
                if not dist > 0 or any(d * (s["p"] - s0) <= 0 for s in steps):
                    stat["ladder_bad"]["stop_inside_ladder"] = stat["ladder_bad"].get("stop_inside_ladder", 0) + 1
                    continue
                base["stop_pct"] = dist / pbar
                out, bad = [], None
                for v, kk in TARGETS.items():
                    tg = r.target1 if kk is None else pbar + d * kk * dist
                    if tg != tg:
                        continue
                    x = ladder_trade(Y, d, steps, s0, tg, HOLD, Z.COST_SIDE, Z.COST_MAKER)
                    if x is None:
                        bad = "none"
                        break
                    if x["bad"]:
                        bad = x["bad"]
                        break
                    t_exit = int(Y.t[x["j_exit"]])
                    out.append(dict(base, var=v, R=x["R_net"], R_g=x["R_g"], cost_R=np.nan, code=int(x["code"]),
                                    win=int(x["code"] == 1), time_exit=int(x["code"] in (0, 2)),
                                    noexit=int(x["code"] == 2 and t_exit >= DATA_END_MS), t_exit=t_exit,
                                    tgt_R=abs(tg - pbar) / dist, ladder=1))
                if bad:
                    stat["ladder_bad"][bad] = stat["ladder_bad"].get(bad, 0) + 1
                    continue
                stat["ladder_ok"] += 1
                rows += out
                continue
            e = r.avg_entry
            if not (e == e):
                continue
            lim = str(r.entry_type) != "market"
            fs_ = fill_start(Y, r.e_ms, e, lim)
            if fs_ is None:
                stat["price_outside"] += 1
                continue
            j0, kf = fs_
            dist = abs(e - s0)
            if not dist > 0:
                continue
            stat["single"] += 1
            base["stop_pct"] = dist / e
            for v, kk in TARGETS.items():
                tg = r.target1 if kk is None else e + d * kk * dist
                if tg != tg:
                    continue
                x = one_fill(Y, j0, kf, d, e, s0, tg, HOLD, lim)
                if x is None:
                    continue
                px, jx, code, fs = x
                rows.append(_row(base, v, d, e, s0, px, jx, code, fs, Y, not lim, abs(tg - e) / dist))
            s4 = swing_beyond(Y, kf if lim else j0, d, s0, e)          # вторичная ячейка T3 при стопе S4
            d4 = abs(e - s4)
            if d4 > 0:
                x = one_fill(Y, j0, kf, d, e, s4, e + d * 3 * d4, HOLD, lim)
                if x is not None:
                    px, jx, code, fs = x
                    rows.append(_row(base, "T3_S4", d, e, s4, px, jx, code, fs, Y, not lim, 3.0))
    T = pd.DataFrame(rows)
    if len(T):
        T["date"] = pd.to_datetime(T.t, unit="ms")
        T["per"] = K.period_of(T.date)
        T["day"] = T.date.dt.normalize()
    return T, stat


PU7 = "/mnt/project-files/data/panel/setups/placebo_u7/placebo_u7.parquet"


def load_m7():
    """Плацебо m7 (placebo_u7): та же стратегия, монета, месяц, сторона; вход по close свечи (entry_px), стоп и первая цель
    — те же уровни (stop_px, tgt_px). Второй ряд контроля (штаб 05.12): слово по строгому из двух плацебо."""
    P = pd.read_parquet(PU7, columns=["uid", "row", "strategy", "side", "symbol", "t_entry", "exit_code", "entry_px", "stop_px", "tgt_px"])
    P = P[(P.row == "m7") & (P.exit_code != -7) & (P.t_entry < CLOSED_MS) & P.strategy.isin(FAM)].copy()
    P["fam"] = P.strategy.map(FAM)
    return P


def simulate_m7(P):
    rows, stat = [], dict(no_bar=0)
    for sym, g in P.groupby("symbol"):
        if not has15(sym):
            continue
        Y = Sym(sym)
        if SYNTH is not None:
            Y = shuffled_sym(Y, int(SYNTH) * 1000 + (abs(hash(sym)) % 997))
        for r in g.itertuples():
            k = int(np.searchsorted(Y.t, r.t_entry, side="left"))
            if k <= 0 or k >= len(Y.t) - 2 or Y.t[k] != r.t_entry or not np.isfinite(Y.c[k - 1]):
                stat["no_bar"] += 1
                continue
            d = int(r.side)
            e = Y.c[k - 1]
            st, t1 = e * r.stop_px / r.entry_px, e * r.tgt_px / r.entry_px
            dist = abs(e - st)
            if not dist > 0:
                continue
            base = dict(id=f"m7:{r.uid}:{r.t_entry}", kind="placebo_m7", strategy=r.strategy, fam=r.fam, symbol=sym, d=d,
                        t=int(r.t_entry), stop_pct=dist / e)
            for v, kk in TARGETS.items():
                tg = t1 if kk is None else e + d * kk * dist
                x = one(Y, k, d, e, st, tg, HOLD)
                if x is None:
                    continue
                px, jx, code, fs = x
                rows.append(_row(base, v, d, e, st, px, jx, code, fs, Y, True, abs(tg - e) / dist))
    T = pd.DataFrame(rows)
    if len(T):
        T["date"] = pd.to_datetime(T.t, unit="ms")
        T["per"] = K.period_of(T.date)
        T["day"] = T.date.dt.normalize()
    return T, stat


def table(T):
    """Стратегия × цель: доля выигрышей, порог p* = (1 + c) / (1 + k) с фактическими издержками, EV до/после."""
    out = {}
    for (st, v), g in T.groupby(["strategy", "var"]):
        k = float(g.tgt_R.median())
        c = float(np.nanmean(g.R_g - g.R)) if len(g) else float("nan")      # издержки и funding в R (у лесенки тоже)
        p_star = (1 + c) / (1 + k)
        w = float(g.win.mean())
        se = np.sqrt(w * (1 - w) / max(len(g), 1))
        R = g.R.to_numpy()
        lose = (R < 0).astype(int)
        streak = cur = 0
        for x in lose:
            cur = cur + 1 if x else 0
            streak = max(streak, cur)
        out.setdefault(st, {})[v] = dict(n=int(len(g)), win=w, win_ci95=(w - 1.96 * se, w + 1.96 * se), p_star=p_star,
                                         gap_pp=100 * (w - p_star), time_exits=float(g.time_exit.mean()),
                                         EV_R=float(g.R.mean()), EV_R_gross=float(g.R_g.mean()), EV_pct_depo=float(g.R.mean()),
                                         tgt_R_med=k, cost_R=c, worst_losing_streak=int(streak))
    return out


def p_one(t):
    return float(1 - stats.norm.cdf(t)) if t == t else 1.0


def paired(T, Ps, drop_noexit=True):
    """H-RR-1: EV(Tk) − EV(T0) парно по сигналу (t_main по дням, NW 12); минус то же у плацебо (по дням).
    H-RR-2: свой EV(T3) > 0, t_main > 2. Главный период P1, P2 — знак."""
    def wide(X):
        W = X.pivot_table(index="id", columns="var", values="R", aggfunc="first")
        if drop_noexit:
            bad = X[X.noexit == 1].id.unique()
            W = W.drop(index=[i for i in bad if i in W.index])
        return W.join(X.drop_duplicates("id").set_index("id")[["strategy", "per", "day"]])
    W = wide(T)
    WPs = {lab: wide(P) for lab, P in Ps.items() if len(P)}
    res, pv = {}, {}
    for st, g0 in W.groupby("strategy"):
        for v in ("T3", "T5"):
            if v not in g0 or "T0" not in g0:
                continue
            r = {}
            for nm in ("P1", "P2"):
                g = g0[(g0.per == nm) & g0[v].notna() & g0["T0"].notna()]
                if len(g) < 3:
                    r[nm] = dict(n=int(len(g)))
                    continue
                diff = g[v] - g["T0"]
                m, n, sd, t = K.block_t(diff, g.day, lag=LAG)
                mo, no, sdo, to = K.block_t(g[v], g.day, lag=LAG)
                rr = dict(n=int(len(g)), days=int(n), diff_R=m, t_diff=t, own_R=mo, t_own=to,
                          mde_diff=K.mde(sd, n) if n > 2 else None, mde_own=K.mde(sdo, no) if no > 2 else None)
                for lab, WP in WPs.items():
                    if v not in WP:
                        continue
                    gp = WP[(WP.strategy == st) & (WP.per == nm) & WP[v].notna() & WP["T0"].notna()]
                    ds = diff.groupby(g.day).mean()
                    dp = (gp[v] - gp["T0"]).groupby(gp.day).mean()
                    j = pd.concat([ds.rename("s"), dp.rename("p")], axis=1, sort=True).dropna()
                    if len(j) > 2:
                        mx, nx, _, tx = K.block_t((j.s - j.p).to_numpy(), j.index.to_numpy(), lag=LAG)
                        rr[f"placebo_{lab}"] = dict(diff_R=float(dp.mean()), excess=mx, t_excess=tx, days_both=int(nx))
                r[nm] = rr
            p1, p2 = r.get("P1", {}), r.get("P2", {})
            c1 = dict(diff_ge_005=(p1.get("diff_R", -9) >= 0.05), t_gt3=(p1.get("t_diff") or 0) > 3,
                      P2_same_sign=p2.get("diff_R", -9) > 0)
            for lab in Ps:                                  # слово по строгому: эффект больше, чем у каждого плацебо
                c1[f"excess_vs_placebo_{lab}_ge_005"] = (p1.get(f"placebo_{lab}", {}).get("excess", -9) >= 0.05)
            r["H_RR_1"] = dict(conditions=c1, passed_by_record=bool(all(c1.values())), p=p_one(p1.get("t_diff", float("nan"))))
            if v == "T3":
                c2 = dict(own_gt0=p1.get("own_R", -9) > 0, t_own_gt2=(p1.get("t_own") or 0) > 2)
                r["H_RR_2"] = dict(conditions=c2, passed_by_record=bool(all(c2.values())), p=p_one(p1.get("t_own", float("nan"))))
                pv[f"H_RR_2|{st}"] = r["H_RR_2"]["p"]
            res[f"{st}_{v}"] = r
            pv[f"H_RR_1_{v}|{st}"] = r["H_RR_1"]["p"]
    return res, pv


def run():
    assert os.path.exists(PREREG), "запись RR1 не заморожена"
    if SYNTH is None:
        assert os.environ.get("RR1_RUN") == "journal", "исходы только с RR1_RUN=journal"
        assert Z.EXIT_BASE == "entry", "неделя 51: OWN_EXIT_FEE_BASE=entry (штаб 05.12: база комиссии выхода — цена входа)"
        assert dt.datetime.now(dt.timezone.utc) >= RUN_FROM, "RR1: прогон не раньше недели 51"
        assert sha(PREREG) in open(LEDGER, encoding="utf-8").read() and "RR1" in open(LEDGER, encoding="utf-8").read(), \
            "нет строки RR1 в trials_ledger с sha256 записи"
    os.makedirs(OUT, exist_ok=True)
    S, n_closed = load()
    T, stat = simulate(S)
    tag = f"_synth{SYNTH}" if SYNTH is not None else ""
    T.to_parquet(f"{OUT}/rr1_trades{tag}.parquet", index=False)
    sig, plc = T[T.kind != "placebo"], T[T.kind == "placebo"]
    res = dict(mode="synthetic" if SYNTH is not None else "real", record_sha256=sha(PREREG), entry_in_closed_dropped=n_closed,
               sim_stats=stat, noexit=dict(signal_rows=int(sig.noexit.sum()), placebo_rows=int(plc.noexit.sum()),
                                           signals=int(sig[sig.noexit == 1].id.nunique())))
    res["table_P1"], res["table_P2"] = table(sig[sig.per == "P1"]), table(sig[sig.per == "P2"])
    M7, stat7 = simulate_m7(load_m7())
    res["sim_stats_m7"] = stat7
    res["noexit"]["placebo_m7_rows"] = int(M7.noexit.sum()) if len(M7) else 0
    Ps = {"engine": plc, "m7": M7}
    o, pv = paired(sig, Ps, drop_noexit=True)
    o2, pv2 = paired(sig, Ps, drop_noexit=False)
    res["first_line_mde"] = {k: dict(diff=v.get("P1", {}).get("mde_diff"), own=v.get("P1", {}).get("mde_own"))
                             for k, v in o.items()}
    res["paired"], res["paired_with_noexit_print"] = o, o2
    words = {}
    for k in pv:
        h, st = k.split("|")
        key = f"{st}_{'T5' if h.endswith('T5') else 'T3'}"
        hh = "H_RR_2" if h == "H_RR_2" else "H_RR_1"
        a, b = o[key][hh]["passed_by_record"], o2.get(key, {}).get(hh, {}).get("passed_by_record", False)
        words[k] = dict(word="прошло по записи" if (a and b) else "не прошло",
                        unstable=bool(a != b), p_family=max(pv[k], pv2.get(k, 1.0)))
    res["words"] = words
    res["holm_record_T3"] = holm({k: v["p_family"] for k, v in words.items() if k.startswith("H_RR_1_T3")})
    res["holm_record_T5"] = holm({k: v["p_family"] for k, v in words.items() if k.startswith("H_RR_1_T5")})
    res["header"] = ["Главная строка — без сигналов без настоящего выхода (срок не поместился до 30.11.2026); строка с ними — "
                     "paired_with_noexit_print; слово по строгой, p в семью — наибольшее.",
                     "H-RR-2 — t > 2 по записи; p в семью — от того же t.",
                     "Holm записи по числу модулей — печать; Holm по семье спринта (неделя 51) считает штаб.",
                     "Плацебо — два ряда: движка (смещено выбором окна, README) и m7 из placebo_u7 (штаб 05.12); условие «больше плацебо на 0.05R» — для обоих."]
    fn = f"{OUT}/rr1_result{tag}.json"
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=float)
    print(fn, json.dumps(stat, ensure_ascii=False))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
