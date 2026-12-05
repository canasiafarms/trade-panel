"""EQ1 — включать стратегию, пока она зарабатывает (запись 02-prereg-SR1-EQ1-RR1-v1.0.md, раздел EQ1).

    EQ1_SYNTH=<seed> python3 -m own.eq1 run    # проверка кода: R_net НЕ читается, вместо него синтетика
    EQ1_RUN=journal  python3 -m own.eq1 run    # реальные исходы: неделя 51, после строки trials_ledger

Прочтения исполнителя (05.12, до исходов):
- Сигналы: setups ветки панели, author_mode = 0, kinds real / rejected / shadow_rr с исполненным входом и R_net, 9 модулей
  (FAM); t_decision < 01.12.2026. Плацебо — kind placebo, те же правила на своём ряду.
- Без настоящего выхода (правило штаба п. 1): вход без exit_time (обрыв P1 движка 12.2023 и открытые на конец данных) —
  вне главной строки; строка «с ними» рядом (время закрытия у них — время оценки движка, если есть, иначе 30.11.2026),
  слово по строгой. Вход в закрытом периоде — вне расчёта всегда.
- Ряд стратегии: средний R_net сделок, закрытых за день UTC (по exit_time), все kinds вместе. Состояние на день d — по
  закрытым дням до d − 1 включительно (задержка один день). Окна Q1–Q4 — 14/28/56/182 календарных дня: среднее дневных
  средних за дни окна, где были закрытия; нет ни одного закрытия в окне или истории меньше окна — «вкл».
- Сигнал относится к состоянию своей стратегии на день решения (t_decision). «Вкл − выкл»: на день — среднее R сигналов
  «вкл» минус среднее «выкл» по всем стратегиям (дни, где есть обе группы); t_main — NW лаг 12 по дням (срок 7 дней + 5).
- Фаза: простое правило BTC D+4H из колонки btc_d4h сигнала (относительно стороны): both_with лонга / both_against шорта —
  ВВЕРХ; зеркально — ВНИЗ; mixed — НЕЙТРАЛЬНО. Второй ряд — сторона REG v1.0 (out/reg_votes.csv, день d действует на d + 1).
  Правило фазы учится на одном периоде (стратегия × фаза «вкл», если средний R на нём > 0 и n ≥ 200) и применяется к другому.
- Полосы: недели (пн–вс), где средний R стратегии > 0; длина полос — медиана и распределение по стратегиям.
- Перемешивание: порядок дневных средних внутри стратегии блоками по 28 дней, 200 розыгрышей, зерно 20261207; печать
  среднего и 95-го перцентиля «вкл − выкл» по Q3.
- Портфель H-EQ-3: st1.portfolio (риск 0.5%, до 3 в сторону, лимиты), сделка = сигнал «вкл» по правилу; «последние 50»:
  средний R последних 50 закрытых сделок стратегии до дня решения > 0.
"""
import json, os, sys, hashlib, datetime as dt
import numpy as np, pandas as pd
from scipy import stats
from . import common as K
from .rv1 import FAM, holm

OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out") + "/eq1"
SET = "/mnt/project-files/data/panel/setups/setups"
PREREG = "/mnt/project-files/reports/strategies-2026-12-03/02-prereg-SR1-EQ1-RR1-v1.0.md"
LEDGER = "/mnt/project-files/paper/out/trials_ledger.csv"
REGV = "/mnt/project-files/reports/strategies-2026-12-03/out/reg_votes.csv"
RUN_FROM = dt.datetime.fromisoformat(os.environ.get("EQ1_RUN_FROM", "2026-12-14T00:00:00+00:00"))   # неделя 51
CLOSED_MS = 1796083200000
WIN = {"Q1": 14, "Q2": 28, "Q3": 56, "Q4": 182}
LAG = 12
SYNTH = os.environ.get("EQ1_SYNTH")
SEED = 20261207
NSHUF = 200
D_START, D_END = pd.Timestamp("2021-01-01"), pd.Timestamp("2026-12-01")   # последний день — состояние на 01.12 (по закрытым до 30.11)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def p_one(t):
    return float(1 - stats.norm.cdf(t)) if t == t else 1.0


def load():
    import pyarrow.dataset as ds
    cols = ["uid", "kind", "strategy", "symbol", "direction", "t_decision", "entry_time", "exit_time", "btc_d4h",
            "closed_by_stop", "author_mode"] + ([] if SYNTH is not None else ["R_net"])
    t = ds.dataset(SET).to_table(columns=cols, filter=(ds.field("t_decision") < CLOSED_MS) & (ds.field("author_mode") == 0)
                                 & ds.field("kind").isin(["real", "rejected", "shadow_rr", "placebo"])).to_pandas()
    t = t[t.strategy.isin(FAM) & t.entry_time.notna()]
    n_closed = int((t.entry_time >= CLOSED_MS).sum())
    t = t[t.entry_time < CLOSED_MS]
    if SYNTH is not None:
        t["R_net"] = np.random.default_rng(int(SYNTH)).normal(-0.05, 1.6, len(t))
    t = t[t.R_net.notna()].copy()
    t["noexit"] = t.exit_time.isna()
    t["x_ms"] = t.exit_time.fillna(CLOSED_MS - 1).astype("int64")
    t["d"] = np.where(t.direction == "long", 1, -1)
    t["fam"] = t.strategy.map(FAM)
    t["date"] = pd.to_datetime(t.t_decision, unit="ms").dt.normalize()
    t["xday"] = pd.to_datetime(t.x_ms, unit="ms").dt.normalize()
    t["per"] = K.period_of(t.date)
    ph = np.select([(t.btc_d4h == "both_with") & (t.d == 1), (t.btc_d4h == "both_against") & (t.d == -1),
                    (t.btc_d4h == "both_with") & (t.d == -1), (t.btc_d4h == "both_against") & (t.d == 1)],
                   ["UP", "UP", "DOWN", "DOWN"], "NEUTRAL")
    t["phase"] = np.where(t.btc_d4h.isna(), "NA", ph)
    if os.path.exists(REGV):
        V = pd.read_csv(REGV, index_col=0, parse_dates=True)["side"].astype(int)
        V.index = V.index + pd.Timedelta(days=1)
        t["reg"] = t.date.map(V).fillna(0).astype(int).map({1: "LONG", -1: "SHORT", 0: "OUT"})
    else:
        t["reg"] = "NA"
    return t, n_closed


PU7 = "/mnt/project-files/data/panel/setups/placebo_u7/placebo_u7.parquet"


def load_m7():
    """Плацебо m7 (placebo_u7): та же стратегия, монета, месяц, сторона, вход по close случайной свечи, 7 дней (второй ряд
    контроля, штаб 05.12). Без настоящего выхода — срок не поместился до 01.12 (выход по времени при t_entry + 7 дн > 01.12)."""
    cols = ["uid", "row", "strategy", "side", "symbol", "t_entry", "t_exit", "exit_code"] + ([] if SYNTH is not None else ["R_net"])
    P = pd.read_parquet(PU7, columns=cols)
    P = P[(P.row == "m7") & (P.exit_code != -7) & (P.t_entry < CLOSED_MS) & P.strategy.isin(FAM)].copy()
    if SYNTH is not None:
        P["R_net"] = np.random.default_rng(int(SYNTH) + 7).normal(-0.05, 1.6, len(P))
    P["noexit"] = (P.exit_code == 0) & (P.t_entry + 7 * 86_400_000 > CLOSED_MS)
    P["x_ms"] = P.t_exit.astype("int64")
    P["d"] = P.side.astype(int)
    P["fam"] = P.strategy.map(FAM)
    P["date"] = pd.to_datetime(P.t_entry, unit="ms").dt.normalize()
    P["xday"] = pd.to_datetime(P.x_ms, unit="ms").dt.normalize()
    P["per"] = K.period_of(P.date)
    return P


# ---------------------------------------------------------------- состояния вкл/выкл
def daily_series(X):
    """strategy × день закрытия → средний R."""
    return X.groupby(["strategy", "xday"]).R_net.mean()


def states_window(ser, days, cal):
    """Состояние на день d по дням закрытия ≤ d − 1: среднее дневных средних за [d − days, d − 1] > 0; пусто или истории
    меньше окна — вкл. Возвращает DataFrame cal × strategy (bool)."""
    out = {}
    for st, s in ser.groupby(level=0):
        s = s.droplevel(0).reindex(cal)
        first = s.first_valid_index()
        m = s.rolling(days, min_periods=1).mean().shift(1)       # окно до d − 1 включительно
        on = (m > 0) | m.isna()
        if first is not None:
            on[cal < first + pd.Timedelta(days=days)] = True     # истории меньше окна — вкл
        out[st] = on
    return pd.DataFrame(out)


def states_last_n(X, n, cal):
    out = {}
    for st, g in X.sort_values("x_ms").groupby("strategy"):
        r = g.R_net.rolling(n, min_periods=n).mean()
        by_day = pd.Series(r.to_numpy(), index=g.xday.to_numpy()).groupby(level=0).last()
        m = by_day.reindex(cal).ffill().shift(1)
        out[st] = (m > 0) | m.isna()
    return pd.DataFrame(out)


def assign(X, S):
    st = S.stack()
    st.index.names = ["date", "strategy"]
    return pd.Series(X.set_index(["date", "strategy"]).index.map(st).to_numpy(), index=X.index).fillna(True).astype(bool)


def on_off(X, on, lag=LAG):
    """На день: среднее «вкл» минус среднее «выкл» (дни с обеими группами); t по дням NW; P1, P2."""
    a = X[on].groupby("date").R_net.mean()
    b = X[~on].groupby("date").R_net.mean()
    j = pd.concat([a.rename("on"), b.rename("off")], axis=1, sort=True).dropna()
    j["diff"] = j.on - j.off
    r = {}
    for nm, sl in (("all", j), ("P1", j[K.period_of(j.index) == "P1"]), ("P2", j[K.period_of(j.index) == "P2"])):
        m, n, sd, t = K.block_t(sl["diff"].to_numpy(), sl.index.to_numpy(), lag=lag)
        r[nm] = dict(diff_R=m, days=int(n), t=t, mde=K.mde(sd, n) if n > 2 else None)
    r["share_on"] = float(on.mean())
    r["R_on"], r["R_off"] = float(X[on].R_net.mean()), float(X[~on].R_net.mean()) if (~on).any() else float("nan")
    return r


def streaks(ser):
    out = {}
    for st, s in ser.groupby(level=0):
        s = s.droplevel(0)
        w = s.groupby(s.index.to_period("W")).mean()
        pos = (w > 0).to_numpy()
        runs, cur = [], 0
        for x in pos:
            if x:
                cur += 1
            elif cur:
                runs.append(cur); cur = 0
        if cur:
            runs.append(cur)
        out[st] = dict(n=len(runs), median=float(np.median(runs)) if runs else 0.0,
                       p75=float(np.percentile(runs, 75)) if runs else 0.0, max=int(max(runs)) if runs else 0)
    return out


def switches(S):
    return {st: int((S[st].astype(int).diff().abs() > 0).sum()) for st in S}


def phase_rule(X, col, learn, apply_):
    L = X[X.per == learn].groupby(["strategy", col]).R_net.agg(["mean", "size"])
    ok = set(L[(L["mean"] > 0) & (L["size"] >= 200)].index)
    Y = X[X.per == apply_]
    on = pd.Series([(s, p) in ok for s, p in zip(Y.strategy, Y[col])], index=Y.index)
    return Y, on, sorted(f"{s}|{p}" for s, p in ok)


def shuffle_ctl(X, cal, rng, days=56, block=28):
    """Порядок дневных средних внутри стратегии перемешан блоками по 28 дней → состояния Q3 → «вкл − выкл»."""
    ser = daily_series(X)
    res = []
    for _ in range(NSHUF):
        parts = []
        for st, s in ser.groupby(level=0):
            s = s.droplevel(0).reindex(cal)
            blocks = [s.iloc[i:i + block].to_numpy() for i in range(0, len(s), block)]
            perm = rng.permutation(len(blocks))
            v = np.concatenate([blocks[i] for i in perm])[:len(cal)]
            parts.append(pd.Series(v, index=pd.MultiIndex.from_product([[st], cal])))
        S = states_window(pd.concat(parts).dropna(), days, cal)
        on = assign(X, S)
        a, b = X[on].groupby("date").R_net.mean(), X[~on].groupby("date").R_net.mean()
        j = (a - b).dropna()
        res.append(float(j.mean()) if len(j) else np.nan)
    r = np.array(res)
    return dict(draws=NSHUF, mean=float(np.nanmean(r)), p95=float(np.nanpercentile(r, 95)), p05=float(np.nanpercentile(r, 5)))


def portfolio_rows(X, on):
    from .st1 import portfolio
    T = X[on].copy()
    T["var"] = "x"
    T["t"] = T.entry_time.astype("int64")
    T["e_ms"] = T.t
    T["t_exit"] = T.x_ms.astype("int64") - 900_000
    T["pct"] = 0.01 * T.R_net
    T["code"] = np.where(T.closed_by_stop.fillna(False).astype(bool), -1, 0)
    T["liq"] = 0
    out = portfolio(T, "x", risk=0.005, max_side=3, limits=True)
    if not out:
        return {}
    res, M = out
    res["share_months_dd_gt10"] = float((M.dd_pct <= -10).mean()) if len(M) else None
    res["share_months_dd_gt15"] = float((M.dd_pct <= -15).mean()) if len(M) else None
    return res


def block(X, cal, label):
    ser = daily_series(X)
    S = {q: states_window(ser, w, cal) for q, w in WIN.items()}
    r = {q: on_off(X, assign(X, S[q])) for q in WIN}
    return r, S, ser


def run():
    assert os.path.exists(PREREG), "запись EQ1 не заморожена"
    if SYNTH is None:
        assert os.environ.get("EQ1_RUN") == "journal", "исходы только с EQ1_RUN=journal"
        assert dt.datetime.now(dt.timezone.utc) >= RUN_FROM, "EQ1: прогон не раньше недели 51"
        assert sha(PREREG) in open(LEDGER, encoding="utf-8").read() and "EQ1" in open(LEDGER, encoding="utf-8").read(), \
            "нет строки EQ1 в trials_ledger с sha256 записи"
    T, n_closed = load()
    cal = pd.date_range(D_START, D_END, freq="D")
    sig_all, pla = T[T.kind != "placebo"], T[T.kind == "placebo"]
    sig = sig_all[~sig_all.noexit]
    res = dict(mode="synthetic" if SYNTH is not None else "real", record_sha256=sha(PREREG), entry_in_closed_dropped=n_closed,
               n=dict(signals=int(len(sig)), signals_with_noexit=int(len(sig_all)), noexit=int(sig_all.noexit.sum()),
                      placebo=int(len(pla))))
    main, S, ser = block(sig, cal, "main")
    withn, _, _ = block(sig_all, cal, "with_noexit")
    plc, _, _ = block(pla[~pla.noexit], cal, "placebo")
    M7 = load_m7()
    plc7, _, _ = block(M7[~M7.noexit], cal, "placebo_m7")
    res["n"]["placebo_m7"] = int((~M7.noexit).sum())
    res["first_line_mde"] = {q: main[q]["all"]["mde"] for q in WIN}
    res["H_EQ_1"] = main
    res["H_EQ_1_with_noexit_print"] = withn
    res["H_EQ_1_placebo"] = plc
    res["H_EQ_1_placebo_m7"] = plc7
    res["H_EQ_1_by_family_desc"] = {f: {q: on_off(g, assign(g, S[q]))["all"] for q in WIN} for f, g in sig.groupby("fam")}
    words, pv = {}, {}
    for q in WIN:
        def ok(r):
            return bool(r["all"]["diff_R"] >= 0.05 and (r["all"]["t"] or 0) > 3 and np.sign(r["P1"]["diff_R"]) == np.sign(r["P2"]["diff_R"])
                        and r["P1"]["diff_R"] == r["P1"]["diff_R"])
        a, b = ok(main[q]), ok(withn[q])
        pv[q] = max(p_one(main[q]["all"]["t"]), p_one(withn[q]["all"]["t"]))
        ps_e = bool(abs(plc[q]["all"]["diff_R"] - main[q]["all"]["diff_R"]) < 0.05)
        ps_7 = bool(abs(plc7[q]["all"]["diff_R"] - main[q]["all"]["diff_R"]) < 0.05)
        # запись: «вкл − выкл» у плацебо такая же — свойство рынка, не стратегии; слово по строгому из двух рядов плацебо
        words[f"H_EQ_1_{q}"] = dict(passed_by_record=bool(a and b and not ps_e and not ps_7), unstable=bool(a != b),
                                    p_family=pv[q], placebo_same=ps_e, placebo_m7_same=ps_7)
    res["holm_record_Q"] = holm(pv)
    # без топ-3 монет и без лучшей стратегии (по Q3)
    on3 = assign(sig, S["Q3"])
    top3 = sig.groupby("symbol").R_net.sum().nlargest(3).index.tolist()
    best = sig.groupby("strategy").R_net.mean().idxmax()
    m1 = ~sig.symbol.isin(top3)
    m2 = sig.strategy != best
    res["robust_Q3"] = dict(top3=top3, best_strategy=best, without_top3=on_off(sig[m1], on3[m1])["all"],
                            without_best=on_off(sig[m2], on3[m2])["all"])
    # фаза (H-EQ-2), два направления, два ряда
    res["H_EQ_2"] = {}
    for col in ("phase", "reg"):
        rr = {}
        for learn, ap in (("P1", "P2"), ("P2", "P1")):
            Y, on, cells = phase_rule(sig, col, learn, ap)
            a = Y[on].groupby("date").R_net.mean()
            b = Y[~on].groupby("date").R_net.mean()
            j = (a - b).dropna()
            m, n, sd, t = K.block_t(j.to_numpy(), j.index.to_numpy(), lag=LAG)
            rr[f"{learn}->{ap}"] = dict(diff_R=m, days=int(n), t=t, share_on=float(on.mean()) if len(on) else None,
                                        cells_on=cells, mde=K.mde(sd, n) if n > 2 else None)
        ok2 = all(v["diff_R"] >= 0.05 and (v["t"] or 0) > 3 for v in rr.values())
        rr["passed_by_record"] = bool(ok2)
        rr["p_family"] = max(p_one(v["t"]) for k, v in rr.items() if "->" in k)
        res["H_EQ_2"][col] = rr
    words["H_EQ_2_phase"] = dict(passed_by_record=res["H_EQ_2"]["phase"]["passed_by_record"], p_family=res["H_EQ_2"]["phase"]["p_family"])
    res["words"] = words
    # полосы, переключения, доля «вкл» по стратегиям
    res["streaks_weeks"] = streaks(ser)
    res["switches"] = {q: switches(S[q]) for q in WIN}
    res["share_on_by_strategy"] = {q: {st: float(S[q][st].mean()) for st in S[q]} for q in WIN}
    res["by_strategy_Q3"] = {st: dict(R_on=float(g[on3[g.index]].R_net.mean()) if on3[g.index].any() else None,
                                      R_off=float(g[~on3[g.index]].R_net.mean()) if (~on3[g.index]).any() else None,
                                      n=int(len(g))) for st, g in sig.groupby("strategy")}
    # контроль перемешиванием
    res["shuffle_Q3"] = shuffle_ctl(sig, cal, np.random.default_rng(SEED))
    # портфель H-EQ-3 (описание)
    last50 = states_last_n(sig, 50, cal)
    Yp1, onp1, _ = phase_rule(sig, "phase", "P2", "P1")
    Yp2, onp2, _ = phase_rule(sig, "phase", "P1", "P2")
    on_phase = pd.concat([onp1, onp2]).reindex(sig.index).fillna(False).astype(bool)
    res["H_EQ_3_portfolio"] = dict(always=portfolio_rows(sig, pd.Series(True, index=sig.index)),
                                   Q3=portfolio_rows(sig, on3), phase=portfolio_rows(sig, on_phase),
                                   last50=portfolio_rows(sig, assign(sig, last50)),
                                   combo_Q3_and_phase=portfolio_rows(sig, on3 & on_phase))
    # состояния на 01.12.2026 (до первого расчёта на C)
    res["states_2026_12_01"] = dict(Q3={st: bool(S["Q3"][st].iloc[-1]) for st in S["Q3"]},
                                    phase_learned_on_P2=sorted(phase_rule(sig, "phase", "P2", "P1")[2]))
    os.makedirs(OUT, exist_ok=True)
    tag = f"_synth{SYNTH}" if SYNTH is not None else ""
    fn = f"{OUT}/eq1_result{tag}.json"
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=float)
    print(fn)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
