"""SR1 — три правила Серёги из разборов (запись 02-prereg-SR1-EQ1-RR1-v1.0.md, раздел SR1; неделя 51).

    python3 -m own.sr1 pre                       # счёт без исходов: согласие меток, доли режимов, сроки лимиток, сверка детектора
    SR1_SYNTH=<seed> python3 -m own.sr1 run all  # проверка кода: R движка не читается (синтетика), путь 15m перемешан
    OWN_EXIT_FEE_BASE=entry SR1_RUN=journal python3 -m own.sr1 run all  # реальные исходы: неделя 51, после строки trials_ledger и счёта второго кода

Прочтения исполнителя до исходов (ответы штаба 05.12 05:56Z) — файл reports/strategies-2026-12-03/24-readings-week51.md.
Коротко:
- Общее: setups ветки панели, author_mode = 0, kinds real / rejected / shadow_rr, t_decision < 01.12.2026; вход в закрытом
  периоде — вне всегда; сигнал без настоящего выхода — вне главной строки, строка «с ними» рядом, слово по строгой,
  p в семью — наибольшее из обязательных строк. Главный период P1, P2 — знак (в зачёт не идёт). t_main — NW по дням.
- SR1-a: метка dir-v0.1 в двух чтениях: Б (текст записи) — d_struct и f_struct_4h панели из снимка по uid; А (как на бумаге)
  — coin_d_trend и htf_4h_trend движка. 'n/a' и пусто — нет голоса. Режим «диапазон» — f_rng_status = 2 и 0 ≤ f_rng_pos ≤ 1
  (снимок); вторичные — d-компонента 0 и объединение. Кларенс вне критериев (печать). Holm по 2 при α = p(t = 3).
  Контроль — m7 из placebo_u7 с метками Б на момент входа плацебо (часовая и дневная панели); плацебо движка рядом (А и Б).
- SR1-b: B0 — исполнения движка (лесенка по fills_detail), цель target1, стоп S0, 7 дней; неисполненный = 0. B1, B2, B3 —
  свои лимитки; жизнь: движок не исполнил ни одной ступени — до момента его отмены; иначе expire стратегии от t_decision;
  рыночные — 72 ч. B3 только ob_nf: дальний край тела опорного бара (лонг min(open, close) = min(пятка, close опорника)).
  storyline — дальний край POI, вне зачёта. Плацебо — m7 (та же геометрия в долях пути к стопу), плацебо движка рядом.
- SR1-c: детектор own/sr1_rng.py (фрактал = range_lexx v1.1 без изменений, тело — уровни по телам якорных баров); вход по
  close часа возврата, стоп за экстремумом прокола + 0.1 ATR1h, цель — противоположная граница, 72 ч по 15m.
"""
import json, os, sys, re, hashlib, datetime as dt
import numpy as np, pandas as pd
from scipy import stats
from . import common as K
from . import sim15 as Z
from .rv1 import Sym, holm, has15, FAM
from .st1 import fill_start, one_fill, one
from .ladder import parse_fills, ladder_trade

OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out") + "/sr1"
SETR = "/mnt/project-files/data/panel/setups"
SET, SNAP = f"{SETR}/setups", f"{SETR}/snapshot"
PU7 = f"{SETR}/placebo_u7/placebo_u7.parquet"
SLIM = "/mnt/project-files/data/panel/hourly_slim/slim_*.parquet"   # только вселенная: для сверки входов детектора
DAILY = "/mnt/project-files/data/panel/daily.parquet"
UNIV = {"A": f"{SETR}/universe_A_2021_2023.txt", "B": f"{SETR}/universe_B_2024_2026.txt"}
PREREG = "/mnt/project-files/reports/strategies-2026-12-03/02-prereg-SR1-EQ1-RR1-v1.0.md"
LEDGER = "/mnt/project-files/paper/out/trials_ledger.csv"
RUN_FROM = dt.datetime.fromisoformat(os.environ.get("SR1_RUN_FROM", "2026-12-14T00:00:00+00:00"))
CLOSED_MS = 1796083200000
DATA_END_MS = CLOSED_MS - 900_000
H, DAY, BAR = 3_600_000, 86_400_000, 900_000
HOLD = 7 * 96
HOLD_C = 72 * 4
LAG_AB, LAG_C = 12, 8
ALPHA = 0.00135                      # p(t = 3), одностороннее
SYNTH = os.environ.get("SR1_SYNTH")
# срок лимитки стратегии, ч (expire движка: мода «время отмены − t_decision» у неисполненных минус один бар, счёт 05.12)
EXPIRE_H = {("ash", "1h"): 120, ("ash", "4h"): 120, ("clarence", "1h"): 72, ("clarence", "4h"): 72,
            ("ict_fvg", "A"): 4, ("ict_ote", "A"): 4, ("ob_nf_vgt2", "1h"): 120, ("ob_nf_vgt2", "4h"): 120,
            ("ob_nf_vmax", "1h"): 120, ("ob_nf_vmax", "4h"): 120, ("storyline_v2", "1D"): 72, ("storyline_v2", "4h"): 24}
MARKET_LIFE_H = 72


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def p_one(t):
    return float(1 - stats.norm.cdf(t)) if t == t else 1.0


def guard():
    assert os.path.exists(PREREG), "запись SR1 не заморожена"
    if SYNTH is None:
        assert os.environ.get("SR1_RUN") == "journal", "исходы только с SR1_RUN=journal"
        assert Z.EXIT_BASE == "entry", "неделя 51: OWN_EXIT_FEE_BASE=entry (штаб 05.12: база комиссии выхода — цена входа)"
        assert dt.datetime.now(dt.timezone.utc) >= RUN_FROM, "SR1: прогон не раньше недели 51"
        led = open(LEDGER, encoding="utf-8").read()
        assert sha(PREREG) in led and "SR1" in led, "нет строки SR1 в trials_ledger с sha256 записи"


def universe():
    return {k: set(open(p).read().split()) for k, p in UNIV.items()}


# ───────────────────────────── SR1-a ─────────────────────────────
TR = {"up": 1.0, "down": -1.0, "range": 0.0}


def comb(a, b):
    """dir-v0.1 «trend»: совпали → это направление; одна 0 → другая; противоречат → 0; пусто в любой → нет голоса."""
    out = np.where((a != 0) & (b != 0), np.where(a == b, a, 0.0), a + b)
    return np.where(np.isnan(a) | np.isnan(b), np.nan, out)


def regime_cols(X, rs, rp, d0):
    rng = (rs == 2) & (rp >= 0) & (rp <= 1)
    X["reg_main"] = np.where(np.isnan(rs), np.nan, rng.astype(float))
    X["reg_s0"] = np.where(np.isnan(d0), np.nan, (d0 == 0).astype(float))
    X["reg_union"] = np.where(np.isnan(X.reg_main) | np.isnan(X.reg_s0), np.nan,
                              ((X.reg_main == 1) | (X.reg_s0 == 1)).astype(float))
    return X


def load_a():
    import pyarrow.dataset as ds
    cols = ["uid", "kind", "strategy", "symbol", "direction", "t_decision", "entry_time", "exit_time",
            "coin_d_trend", "htf_4h_trend", "author_mode"] + ([] if SYNTH is not None else ["R_net"])
    t = ds.dataset(SET).to_table(columns=cols, filter=(ds.field("t_decision") < CLOSED_MS) & (ds.field("author_mode") == 0)
                                 & ds.field("kind").isin(["real", "rejected", "shadow_rr", "placebo"])).to_pandas()
    t = t[t.strategy.isin(FAM) & t.entry_time.notna()]
    n_closed = int((t.entry_time >= CLOSED_MS).sum())
    t = t[t.entry_time < CLOSED_MS].copy()
    if SYNTH is not None:
        t["R_net"] = np.random.default_rng(int(SYNTH)).normal(-0.05, 1.6, len(t))
    t = t[t.R_net.notna()].copy()
    sn = ds.dataset(SNAP).to_table(columns=["uid", "f_rng_status", "f_rng_pos", "d_struct", "f_struct_4h"]).to_pandas()
    t = t.merge(sn, on="uid", how="left")
    t["noexit"] = t.exit_time.isna()
    t["d"] = np.where(t.direction == "long", 1, -1)
    t["R"] = t.R_net
    t["date"] = pd.to_datetime(t.t_decision, unit="ms")
    t["day"] = t.date.dt.normalize()
    t["per"] = K.period_of(t.day)
    a = t.coin_d_trend.map(TR).astype(float).to_numpy()
    b = t.htf_4h_trend.map(TR).astype(float).to_numpy()
    t["dirA"], t["d0A"] = comb(a, b), a
    ds_, f4 = np.sign(t.d_struct.to_numpy(float)), np.sign(t.f_struct_4h.to_numpy(float))
    t["dirB"], t["d0B"] = comb(ds_, f4), ds_
    return t, n_closed


def _lab_one(args):
    sym, hts = args
    from . import sr1_rng as RG
    if not has15(sym):
        return None
    L = RG.labels_hourly(sym)
    return L[L.ts.isin(hts)].assign(symbol=sym)


def label_m7(P):
    """Метки Б и режим на момент входа плацебо: последний закрытый час (ts = floor(t/1ч)·1ч − 1ч) и день, как
    factory.enrich. Часовые метки — кодом панели по монете (own/sr1_rng.labels_hourly; сверено со снимком: статус
    диапазона 100%, структура 4h 99.9% на ETH/SOL/DOGE); дневная d_struct — из daily.parquet."""
    import duckdb
    from multiprocessing import get_context
    P = P.copy()
    P["hts"] = P.t_entry // H * H - H
    P["dd"] = P.t_entry // DAY * DAY - DAY
    items = [(s, set(g.hts)) for s, g in P.groupby("symbol")]
    with get_context("fork").Pool(int(os.environ.get("SR1_PROCS", "4"))) as pl:
        parts = [x for x in pl.map(_lab_one, items, chunksize=1) if x is not None]
    hh = pd.concat(parts, ignore_index=True).rename(columns={"ts": "hts"}) if parts else \
        pd.DataFrame(columns=["symbol", "hts", "f_rng_status", "f_rng_pos", "f_struct_4h"])
    con = duckdb.connect()
    con.register("qd", P[["symbol", "dd"]].drop_duplicates())
    dd = con.execute(f"SELECT qd.symbol, qd.dd, d.d_struct FROM qd JOIN read_parquet('{DAILY}') d "
                     f"ON d.sym = qd.symbol AND d.day = qd.dd").df()
    return P.merge(hh, on=["symbol", "hts"], how="left").merge(dd, on=["symbol", "dd"], how="left")


def load_m7(meta):
    """placebo_u7, ряд m7: та же стратегия, монета, месяц, сторона. Без настоящего выхода — срок 7 дней не поместился."""
    cols = ["uid", "row", "strategy", "side", "symbol", "t_entry", "t_exit", "exit_code", "entry_px", "stop_px", "tgt_px",
            "stop_pct", "tgt_R"] + ([] if SYNTH is not None else ["R_net"])
    P = pd.read_parquet(PU7, columns=cols)
    P = P[(P.row == "m7") & (P.exit_code != -7) & (P.t_entry < CLOSED_MS) & P.strategy.isin(FAM)].copy()
    if SYNTH is not None:
        P["R_net"] = np.random.default_rng(int(SYNTH) + 7).normal(-0.05, 1.6, len(P))
    P["noexit"] = (P.exit_code == 0) & (P.t_entry + 7 * DAY > CLOSED_MS)
    P["d"] = P.side.astype(int)
    P = P.merge(meta[["uid", "kind", "variant"]], on="uid", how="left")
    return P


def a_stats(X, regcol, dircol):
    X = X[X[regcol].notna() & X[dircol].notna()].copy()
    X["grp"] = np.select([X[dircol] == 0, X[dircol] * X.d > 0], ["none", "with"], "against")
    X["rg"] = np.where(X[regcol] == 1, "range", "trend")
    out = {}
    for nm in ("P1", "P2"):
        g = X[X.per == nm]
        cells = {f"{r}|{gr}": dict(n=int(len(x)), R=float(x.R.mean()) if len(x) else None)
                 for (r, gr), x in g.groupby(["rg", "grp"])}
        D = g[g.grp != "none"].groupby(["day", "rg", "grp"]).R.mean().unstack(["rg", "grp"])
        r = dict(cells=cells)
        if ("trend", "against") in D and ("trend", "with") in D:
            a1 = (D[("trend", "against")] - D[("trend", "with")]).dropna()
            m, n, sd, t = K.block_t(a1.to_numpy(), a1.index.to_numpy(), lag=LAG_AB)
            r["H_a1"] = dict(est=m, days=n, t=t, mde=K.mde(sd, n) if n > 2 else None)
            if ("range", "against") in D and ("range", "with") in D:
                a2 = ((D[("range", "against")] - D[("range", "with")]) - (D[("trend", "against")] - D[("trend", "with")])).dropna()
                m, n, sd, t = K.block_t(a2.to_numpy(), a2.index.to_numpy(), lag=LAG_AB)
                r["H_a2"] = dict(est=m, days=n, t=t, mde=K.mde(sd, n) if n > 2 else None)
        out[nm] = r
    return out


def a_conditions(s):
    p1, p2 = s["P1"], s["P2"]
    a1, a2 = p1.get("H_a1", {}), p1.get("H_a2", {})
    c1 = dict(est_le_m005=a1.get("est", 9) <= -0.05, t_le_m3=(a1.get("t") if a1.get("t") == a1.get("t") else 0) <= -3)
    c2 = dict(est_ge_005=a2.get("est", -9) >= 0.05, t_ge_3=(a2.get("t") if a2.get("t") == a2.get("t") else 0) >= 3)
    p = {"H_a1": p_one(-a1["t"]) if a1.get("t") == a1.get("t") and "t" in a1 else 1.0,
         "H_a2": p_one(a2["t"]) if a2.get("t") == a2.get("t") and "t" in a2 else 1.0}
    hm = holm(p, alpha=ALPHA)
    ok = {"H_a1": all(c1.values()) and hm["H_a1"]["pass_holm"], "H_a2": all(c2.values()) and hm["H_a2"]["pass_holm"]}
    sign_p2 = dict(H_a1=(p2.get("H_a1", {}).get("est", 0) or 0) < 0, H_a2=(p2.get("H_a2", {}).get("est", 0) or 0) > 0)
    return dict(c_a1=c1, c_a2=c2, p=p, holm=hm, passed=ok, P2_sign_same=sign_p2)


def verdict_a(ok1, ok2):
    if ok1 and ok2:
        return "R35 подтверждён: метку в диапазоне снять"
    if ok1:
        return "метка работает в тренде, про диапазон не доказано"
    return "метка dir-v0.1 не несёт информации нигде (вопрос R35 снимается); проверка слабая: «не доказано» ≠ «неверно»"


def run_a():
    T, n_closed = load_a()
    sig_all = T[(T.kind != "placebo") & (T.strategy != "clarence")].copy()
    sig = sig_all[~sig_all.noexit].copy()
    eng = T[(T.kind == "placebo") & (T.strategy != "clarence") & ~T.noexit].copy()
    clar = T[(T.kind != "placebo") & (T.strategy == "clarence") & ~T.noexit].copy()
    res = dict(n=dict(signals=int(len(sig)), signals_with_noexit=int(len(sig_all)), noexit=int(sig_all.noexit.sum()),
                      entry_in_closed_dropped=n_closed, engine_placebo=int(len(eng)), clarence=int(len(clar))))
    rows, cond = {}, {}
    for rd in ("B", "A"):
        regime_cols(sig, sig.f_rng_status.to_numpy(float), sig.f_rng_pos.to_numpy(float), sig[f"d0{rd}"].to_numpy(float))
        regime_cols(sig_all, sig_all.f_rng_status.to_numpy(float), sig_all.f_rng_pos.to_numpy(float),
                    sig_all[f"d0{rd}"].to_numpy(float))
        rows[f"{rd}_main"] = a_stats(sig, "reg_main", f"dir{rd}")
        rows[f"{rd}_with_noexit"] = a_stats(sig_all, "reg_main", f"dir{rd}")
        cond[f"{rd}_main"] = a_conditions(rows[f"{rd}_main"])
        cond[f"{rd}_with_noexit"] = a_conditions(rows[f"{rd}_with_noexit"])
        res[f"secondary_{rd}"] = {rg: a_stats(sig, rg, f"dir{rd}") for rg in ("reg_s0", "reg_union")}
        res[f"by_strategy_{rd}_P1"] = {s: a_stats(g, "reg_main", f"dir{rd}")["P1"].get("H_a1") for s, g in sig.groupby("strategy")}
        regime_cols(clar, clar.f_rng_status.to_numpy(float), clar.f_rng_pos.to_numpy(float), clar[f"d0{rd}"].to_numpy(float))
        res[f"clarence_{rd}"] = a_stats(clar, "reg_main", f"dir{rd}")
        regime_cols(eng, eng.f_rng_status.to_numpy(float), eng.f_rng_pos.to_numpy(float), eng[f"d0{rd}"].to_numpy(float))
        res[f"placebo_engine_{rd}"] = a_stats(eng, "reg_main", f"dir{rd}")
    meta = T[["uid", "kind"]].assign(variant=None)
    M = load_m7(meta)
    M = label_m7(M[M.strategy != "clarence"].copy())
    M["R"] = M.R_net
    M["day"] = pd.to_datetime(M.t_entry, unit="ms").dt.normalize()
    M["per"] = K.period_of(M.day)
    ds_, f4 = np.sign(M.d_struct.to_numpy(float)), np.sign(M.f_struct_4h.to_numpy(float))
    M["dirB"] = comb(ds_, f4)
    regime_cols(M, M.f_rng_status.to_numpy(float), M.f_rng_pos.to_numpy(float), ds_)
    Mm = M[~M.noexit].copy()
    res["placebo_m7_B"] = a_stats(Mm, "reg_main", "dirB")
    res["placebo_m7_n"] = dict(rows=int(len(Mm)), no_label=int((Mm.dirB.isna() | Mm.reg_main.isna()).sum()))
    res["rows"], res["conditions"] = rows, cond
    words = {}
    for h in ("H_a1", "H_a2"):
        oks = [cond[k]["passed"][h] for k in cond]
        words[h] = dict(passed_by_record=bool(all(oks)), unstable=bool(any(oks) and not all(oks)),
                        p_family=max(cond[k]["p"][h] for k in cond),
                        placebo_m7_t=res["placebo_m7_B"]["P1"].get(h, {}).get("t"),
                        placebo_engine_B_t=res["placebo_engine_B"]["P1"].get(h, {}).get("t"))
    res["words"] = words
    res["verdict"] = verdict_a(words["H_a1"]["passed_by_record"], words["H_a2"]["passed_by_record"])
    res["header"] = ["Обязательные строки: Б и А × главная (без сигналов без выхода) и «с ними»; слово по строгой, p в семью — наибольшее.",
                     "Holm записи по 2 при α = p(t = 3); P2 — знак, вне зачёта. Контроль m7 и плацебо движка — печать."]
    return res


# ───────────────────────────── SR1-b ─────────────────────────────
def cancel_t(fd):
    m = re.findall(r"@cancel:(\d+)", str(fd))
    return max(map(int, m)) if m else None


def lim_trade(Y, t0, t_end, d, L, s0, tg, n=HOLD):
    """Одна лимитка на L в барах с открытием ≥ t0 и закрытием ≤ t_end. Исполнена — касание L; стоп в баре исполнения = стоп;
    цель в баре исполнения не считается. → None (не исполнена) или (px, jx, code, fs, j_fill)."""
    k0 = int(np.searchsorted(Y.t, t0, side="left"))
    k1 = int(np.searchsorted(Y.t, t_end - BAR, side="right"))
    if k0 >= k1:
        return None
    seg = Y.l[k0:k1] if d == 1 else Y.h[k0:k1]
    hit = np.where(seg <= L)[0] if d == 1 else np.where(seg >= L)[0]
    if not len(hit):
        return None
    jf = k0 + int(hit[0])
    if (Y.l[jf] <= s0) if d == 1 else (Y.h[jf] >= s0):
        return s0, jf, -1, 0.0, jf
    if jf + 1 >= len(Y.t):
        return None
    x = one(Y, jf + 1, d, L, s0, tg, n)
    if x is None:
        return None
    return x + (jf,)


def two_buckets(Y, j1, e1, d, L2, s0, tg, market1, n=HOLD):
    """B2: ковш 1 на E0 исполнен в баре j1 (рынок: j1 — первый бар пути); ковш 2 — лимитка на L2 до выхода.
    Общий стоп S0 и цель; равное количество в ковшах; результат в долях риска при обоих исполненных."""
    if market1:
        px, jx, code = Z.run_trade(Y.o, Y.h, Y.l, Y.c, j1, n, d, e1, s0, tg)
        jf1 = j1
    else:
        if (Y.l[j1] <= s0) if d == 1 else (Y.h[j1] >= s0):
            px, jx, code = s0, j1, -1
        else:
            if j1 + 1 >= len(Y.t):
                return None
            px, jx, code = Z.run_trade(Y.o, Y.h, Y.l, Y.c, j1 + 1, n, d, e1, s0, tg)
        jf1 = j1
    if px != px:
        return None
    seg = Y.l[jf1:jx + 1] if d == 1 else Y.h[jf1:jx + 1]
    hit = np.where(seg <= L2)[0] if d == 1 else np.where(seg >= L2)[0]
    filled2 = bool(len(hit))
    j2 = jf1 + int(hit[0]) if filled2 else None
    risk_full = abs(e1 - s0) + abs(L2 - s0)
    c_out = Z.COST_MAKER if code == 1 else Z.COST_SIDE
    ob1 = e1 if Z.EXIT_BASE == "entry" else px            # база комиссии выхода (см. sim15.EXIT_BASE)
    c1 = (Z.COST_SIDE if market1 else Z.COST_MAKER) * e1 + c_out * ob1
    pnl = d * (px - e1) - c1 - d * e1 * Y.fund(Y.t[jf1], Y.t[jx])
    gross = d * (px - e1)
    if filled2:
        pnl += d * (px - L2) - Z.COST_MAKER * L2 - c_out * (L2 if Z.EXIT_BASE == "entry" else px) - d * L2 * Y.fund(Y.t[j2], Y.t[jx])
        gross += d * (px - L2)
    return dict(R=pnl / risk_full, R_g=gross / risk_full, code=int(code), jx=int(jx), filled2=filled2,
                noexit=int(code == 2 and Y.t[jx] >= DATA_END_MS))


def load_b():
    import pyarrow.dataset as ds
    cols = ["uid", "kind", "strategy", "variant", "symbol", "direction", "t_decision", "entry_type", "plan_entry",
            "stop_original", "target1", "fills_detail", "entry_time", "avg_entry", "m_ob_heel", "m_ob_lob_body",
            "m_sl_poi_bot", "m_sl_poi_top", "author_mode"]
    t = ds.dataset(SET).to_table(columns=cols, filter=(ds.field("t_decision") < CLOSED_MS) & (ds.field("author_mode") == 0)
                                 & ds.field("kind").isin(["real", "rejected", "shadow_rr", "placebo"])).to_pandas()
    t = t[t.strategy.isin(FAM)].copy()
    if os.environ.get("SR1_SYMS"):                        # отладка кода на нескольких монетах (только синтетика)
        assert SYNTH is not None
        t = t[t.symbol.isin(os.environ["SR1_SYMS"].split(","))]
    t["e_ms"] = t.entry_time.astype("float").fillna(-1).astype("int64")
    n_closed = int((t.e_ms >= CLOSED_MS).sum())
    t = t[t.e_ms < CLOSED_MS].copy()
    t["d"] = np.where(t.direction == "long", 1, -1)
    t["fam"] = t.strategy.map(FAM)
    return t, n_closed


def life_end(r):
    """→ (t_end, случай). Рыночный вход — 72 ч; движок не исполнил ни одной ступени — момент его отмены; иначе expire."""
    if str(r.entry_type) == "market":
        return r.t_decision + MARKET_LIFE_H * H, "market_72h"
    if not (r.e_ms > 0):
        c = cancel_t(r.fills_detail)
        if c is not None:
            return c, "unfilled_engine_cancel"
        return None, "unfilled_no_cancel_time"
    eh = EXPIRE_H.get((r.strategy, str(r.variant)))
    if eh is None:
        return None, "filled_no_expire"
    return r.t_decision + eh * H, "filled_expire"


def b3_level(r):
    if not r.strategy.startswith("ob_nf"):
        return np.nan
    a, b = r.m_ob_heel, r.m_ob_lob_body
    if not (a == a and b == b):
        return np.nan
    return min(a, b) if r.d == 1 else max(a, b)


def poi_level(r):
    if r.strategy != "storyline_v2":
        return np.nan
    return r.m_sl_poi_bot if r.d == 1 else r.m_sl_poi_top


def sim_b_sym(args):
    """Все варианты по сигналам одной монеты. → строки (uid, var, pct, filled, code, cost_R, noexit, ...)."""
    sym, g, synth = args
    if not has15(sym):
        return [], dict(no15=len(g))
    Y = Sym(sym)
    creal = Y.c.copy()
    if synth is not None:
        from .hold1 import shuffled
        Y.o, Y.h, Y.l, Y.c = shuffled(Y.o, Y.h, Y.l, Y.c, int(synth) * 1000 + (abs(hash(sym)) % 997))
    rows, st = [], {}

    def bump(k):
        st[k] = st.get(k, 0) + 1

    for r in g.itertuples():
        d, s0, tg = r.d, r.stop_original, r.target1
        base = dict(uid=r.uid, kind=r.kind, strategy=r.strategy, fam=r.fam, t=int(r.t_decision))
        e0 = r.plan_entry if str(r.entry_type) != "market" else r.avg_entry
        if not (e0 == e0 and s0 == s0 and tg == tg) or d * (e0 - s0) <= 0 or d * (tg - e0) <= 0:
            bump("bad_geometry")
            continue
        t_end, case = life_end(r)
        bump("life_" + case)
        market = str(r.entry_type) == "market"
        k0 = int(np.searchsorted(Y.t, r.t_decision, side="left"))
        if k0 <= 0 or k0 >= len(Y.t) - 2 or Y.t[k0] != r.t_decision:
            bump("no_bar_at_decision")
            continue
        f = 1.0
        if synth is not None:                       # синтетика: все уровни в долях от цены на решении
            f = Y.c[k0 - 1] / creal[k0 - 1]
            if not np.isfinite(f):
                bump("synth_no_price")
                continue
        E0, S0, TG = e0 * f, s0 * f, tg * f
        dist0 = abs(E0 - S0)
        # B0 — исполнения движка (в синтетике — одна лимитка/рынок на E0 с той же жизнью)
        b0 = None
        if synth is None:
            if r.e_ms > 0:
                steps = parse_fills(r.fills_detail) if isinstance(r.fills_detail, str) and r.fills_detail else []
                if not market and len(steps) > 1:
                    x = ladder_trade(Y, d, steps, s0, tg, HOLD, Z.COST_SIDE, Z.COST_MAKER)
                    if x is None or x.get("bad"):
                        bump("b0_ladder_bad")
                        continue
                    b0 = dict(pct=x["R_net"], R_g=x["R_g"], filled=1, code=int(x["code"]),
                              noexit=int(x["code"] == 2 and Y.t[x["j_exit"]] >= DATA_END_MS), cost_R=np.nan)
                else:
                    e = r.avg_entry
                    fs_ = fill_start(Y, r.e_ms, e, not market)
                    if fs_ is None or not (e == e):
                        bump("b0_price_outside")
                        continue
                    j0, kf = fs_
                    x = one_fill(Y, j0, kf, d, e, s0, tg, HOLD, not market)
                    if x is None:
                        bump("b0_none")
                        continue
                    px, jx, code, fs = x
                    Rg, Rn, cR = Z.trade_R(d, e, s0, px, code, fs, market)
                    b0 = dict(pct=Rn, R_g=Rg, filled=1, code=int(code), noexit=int(code == 2 and Y.t[jx] >= DATA_END_MS), cost_R=cR)
            else:
                b0 = dict(pct=0.0, R_g=0.0, filled=0, code=99, noexit=0, cost_R=np.nan)
        else:
            if market:
                x = one(Y, k0, d, E0, S0, TG, HOLD)
                px, jx, code, fs = x
                Rg, Rn, cR = Z.trade_R(d, E0, S0, px, code, fs, True)
                b0 = dict(pct=Rn, R_g=Rg, filled=1, code=int(code), noexit=int(code == 2 and Y.t[jx] >= DATA_END_MS), cost_R=cR)
            else:
                x = lim_trade(Y, r.t_decision, t_end, d, E0, S0, TG) if t_end is not None else None
                if x is None:
                    b0 = dict(pct=0.0, R_g=0.0, filled=0, code=99, noexit=0, cost_R=np.nan)
                else:
                    px, jx, code, fs, jf = x
                    Rg, Rn, cR = Z.trade_R(d, E0, S0, px, code, fs, False)
                    b0 = dict(pct=Rn, R_g=Rg, filled=1, code=int(code), noexit=int(code == 2 and Y.t[jx] >= DATA_END_MS), cost_R=cR)
        rows.append(dict(base, var="B0", **b0))
        if t_end is None:
            bump("variants_no_life")
            continue
        levels = {"B1": E0 - d * 0.5 * dist0}
        L3 = b3_level(r)
        if L3 == L3:
            L3 *= f
            if d * (E0 - L3) >= 0 and d * (L3 - S0) > 0:
                levels["B3"] = L3
            else:
                bump("b3_level_not_between_E0_S0")
        Lp = poi_level(r)
        if Lp == Lp:
            Lp *= f
            if d * (Lp - S0) > 0 and d * (E0 - Lp) >= 0:
                levels["POI_desc"] = Lp
        for v, L in levels.items():
            x = lim_trade(Y, r.t_decision, t_end, d, L, S0, TG)
            if x is None:
                rows.append(dict(base, var=v, pct=0.0, R_g=0.0, filled=0, code=99, noexit=0, cost_R=np.nan, eqnot=0.0))
                continue
            px, jx, code, fs, jf = x
            Rg, Rn, cR = Z.trade_R(d, L, S0, px, code, fs, False)
            eq = Rn * (abs(L - S0) / L) / (dist0 / E0)
            rows.append(dict(base, var=v, pct=Rn, R_g=Rg, filled=1, code=int(code),
                             noexit=int(code == 2 and Y.t[jx] >= DATA_END_MS), cost_R=cR, eqnot=eq))
        # B2: ковш 1 на E0 (рынок — сразу), ковш 2 на B1
        L2 = levels["B1"]
        if market:
            x = two_buckets(Y, k0, E0, d, L2, S0, TG, True)
        else:
            y = lim_trade(Y, r.t_decision, t_end, d, E0, S0, TG)
            x = None if y is None else two_buckets(Y, y[4], E0, d, L2, S0, TG, False)
        if x is None:
            rows.append(dict(base, var="B2", pct=0.0, R_g=0.0, filled=0, code=99, noexit=0, cost_R=np.nan))
        else:
            rows.append(dict(base, var="B2", pct=x["R"], R_g=x["R_g"], filled=1 + int(x["filled2"]), code=x["code"],
                             noexit=x["noexit"], cost_R=np.nan))
    return rows, st


def sim_m7_sym(args):
    """Плацебо m7: вход по рынку на entry_px (B0); B1, B2 — те же доли пути к стопу; B3 — доля пути к стопу у сигнала."""
    sym, g, synth = args
    if not has15(sym):
        return [], dict(no15=len(g))
    Y = Sym(sym)
    if synth is not None:
        from .hold1 import shuffled
        Y.o, Y.h, Y.l, Y.c = shuffled(Y.o, Y.h, Y.l, Y.c, int(synth) * 1000 + (abs(hash(sym)) % 997))
    rows, st = [], {}
    for r in g.itertuples():
        k = int(np.searchsorted(Y.t, r.t_entry, side="left"))
        if k <= 0 or k >= len(Y.t) - 2 or Y.t[k] != r.t_entry:
            st["no_bar"] = st.get("no_bar", 0) + 1
            continue
        d = r.d
        E0 = Y.c[k - 1]
        S0, TG = E0 * r.stop_px / r.entry_px, E0 * r.tgt_px / r.entry_px     # реальный режим: E0 = entry_px
        dist0 = abs(E0 - S0)
        if not (dist0 > 0 and d * (TG - E0) > 0):
            continue
        base = dict(uid=r.uid, kind="placebo_m7", strategy=r.strategy, fam=r.fam, t=int(r.t_entry))
        x = one(Y, k, d, E0, S0, TG, HOLD)
        if x is None:
            continue
        px, jx, code, fs = x
        Rg, Rn, cR = Z.trade_R(d, E0, S0, px, code, fs, True)
        rows.append(dict(base, var="B0", pct=Rn, R_g=Rg, filled=1, code=int(code), noexit=int(code == 2 and Y.t[jx] >= DATA_END_MS), cost_R=cR))
        t_end = r.t_entry + MARKET_LIFE_H * H
        levels = {"B1": E0 - d * 0.5 * dist0}
        if r.b3_frac == r.b3_frac:
            levels["B3"] = E0 - d * r.b3_frac * dist0
        for v, L in levels.items():
            y = lim_trade(Y, r.t_entry, t_end, d, L, S0, TG)
            if y is None:
                rows.append(dict(base, var=v, pct=0.0, R_g=0.0, filled=0, code=99, noexit=0, cost_R=np.nan))
                continue
            px, jx, code, fs, jf = y
            Rg, Rn, cR = Z.trade_R(d, L, S0, px, code, fs, False)
            rows.append(dict(base, var=v, pct=Rn, R_g=Rg, filled=1, code=int(code), noexit=int(code == 2 and Y.t[jx] >= DATA_END_MS), cost_R=cR))
        y = two_buckets(Y, k, E0, d, levels["B1"], S0, TG, True)
        if y is not None:
            rows.append(dict(base, var="B2", pct=y["R"], R_g=y["R_g"], filled=1 + int(y["filled2"]), code=y["code"],
                             noexit=y["noexit"], cost_R=np.nan))
    return rows, st


def pool_map(fn, items):
    from multiprocessing import get_context
    rows, st = [], {}
    with get_context("fork").Pool(int(os.environ.get("SR1_PROCS", "4"))) as pl:
        for rr, s in pl.imap_unordered(fn, items, chunksize=1):
            rows += rr
            for k, v in s.items():
                st[k] = st.get(k, 0) + v
    return pd.DataFrame(rows), st


def b_wide(T, drop_noexit):
    W = T.pivot_table(index="uid", columns="var", values="pct", aggfunc="first")
    if drop_noexit:
        bad = T[T.noexit == 1].uid.unique()
        W = W.drop(index=[i for i in bad if i in W.index])
    m = T.drop_duplicates("uid").set_index("uid")[["strategy", "fam", "t"]]
    W = W.join(m)
    W["day"] = pd.to_datetime(W.t, unit="ms").dt.normalize()
    W["per"] = K.period_of(W.day)
    return W


def b_paired(W, WP, WE):
    res, pv = {}, {}
    for v in ("B1", "B2", "B3"):
        for fam in ("L", "M"):
            key = f"{v}|{fam}"
            g0 = W[(W.fam == fam)]
            if v not in g0 or g0[v].notna().sum() < 3:
                res[key] = dict(cell="нет ячейки (нет опорного бара в выходе генератора)" if v == "B3" else "нет данных")
                pv[key] = 1.0
                continue
            r = {}
            for nm in ("P1", "P2"):
                g = g0[(g0.per == nm) & g0[v].notna() & g0["B0"].notna()]
                if len(g) < 3:
                    r[nm] = dict(n=int(len(g)))
                    continue
                diff = g[v] - g["B0"]
                m, n, sd, t = K.block_t(diff, g.day, lag=LAG_AB)
                rr = dict(n=int(len(g)), days=int(n), diff_pct=m, t=t, mde=K.mde(sd, n) if n > 2 else None,
                          B0_pct=float(g["B0"].mean()), var_pct=float(g[v].mean()))
                for lab, WW in (("m7", WP), ("engine", WE)):
                    if WW is None or v not in WW:
                        continue
                    gp = WW[(WW.fam == fam) & (WW.per == nm) & WW[v].notna() & WW["B0"].notna()]
                    if len(gp) < 3:
                        continue
                    ds_ = diff.groupby(g.day).mean()
                    dp = (gp[v] - gp["B0"]).groupby(gp.day).mean()
                    j = pd.concat([ds_.rename("s"), dp.rename("p")], axis=1, sort=True).dropna()
                    if len(j) > 2:
                        mx, nx, _, tx = K.block_t((j.s - j.p).to_numpy(), j.index.to_numpy(), lag=LAG_AB)
                        rr[f"placebo_{lab}"] = dict(diff_pct=float(dp.mean()), excess=mx, t_excess=tx, days_both=int(nx))
                r[nm] = rr
            p1, p2 = r.get("P1", {}), r.get("P2", {})
            c = dict(diff_ge_005=p1.get("diff_pct", -9) >= 0.05, t_gt3=(p1.get("t") if p1.get("t") == p1.get("t") else 0) > 3,
                     P2_same_sign=(p2.get("diff_pct", -9) or -9) > 0,
                     above_placebo_m7=(p1.get("placebo_m7", {}).get("excess", -9) or -9) > 0)
            r["conditions"] = c
            r["p"] = p_one(p1["t"]) if p1.get("t") == p1.get("t") and "t" in p1 else 1.0
            res[key] = r
            pv[key] = r["p"]
    hm = holm(pv, alpha=ALPHA)
    for k in res:
        if "conditions" in res[k]:
            res[k]["passed_by_record"] = bool(all(res[k]["conditions"].values()) and hm[k]["pass_holm"])
        else:
            res[k]["passed_by_record"] = False
    return res, pv, hm


def b_describe(T):
    out = {}
    for (v, fam, per), g in T.assign(per=K.period_of(pd.to_datetime(T.t, unit="ms"))).groupby(["var", "fam", "per"]):
        f = g[g.filled > 0]
        hi = f[f.cost_R > 0.15]
        out[f"{v}|{fam}|{per}"] = dict(n=int(len(g)), fill_share=float((g.filled > 0).mean()),
                                       per_signal_pct=float(g.pct.mean()), per_filled_pct=float(f.pct.mean()) if len(f) else None,
                                       share_cost_gt015=float((f.cost_R > 0.15).mean()) if f.cost_R.notna().any() else None,
                                       per_filled_without_cost_gt015=float(f[~(f.cost_R > 0.15)].pct.mean()) if len(f) else None,
                                       n_cost_gt015=int(len(hi)),
                                       eqnot_per_signal=float(g.eqnot.fillna(0).mean()) if "eqnot" in g and v == "B1" else None,
                                       both_buckets_share=float((g.filled == 2).mean()) if v == "B2" else None)
    return out


def missed_winners(T):
    W = T.pivot_table(index="uid", columns="var", values="code", aggfunc="first")
    F = T.pivot_table(index="uid", columns="var", values="filled", aggfunc="first")
    fam = T.drop_duplicates("uid").set_index("uid").fam
    out = {}
    for v in ("B1", "B2", "B3"):
        if v not in W:
            continue
        ok = W["B0"].notna() & W[v].notna()
        for f in ("L", "M"):
            m = ok & (fam.reindex(W.index) == f)
            if m.sum():
                out[f"{v}|{f}"] = float(((W.loc[m, "B0"] == 1) & (F.loc[m, v] == 0)).mean())
    return out


def run_b():
    S, n_closed = load_b()
    sig = S[S.kind != "placebo"]
    eng = S[S.kind == "placebo"]
    items = [(s, g, SYNTH) for s, g in sig.groupby("symbol")]
    T, st = pool_map(sim_b_sym, items)
    E, ste = pool_map(sim_b_sym, [(s, g, SYNTH) for s, g in eng.groupby("symbol")])
    # m7: доля пути к стопу у B3 переносится с сигнала
    meta = S[["uid", "kind", "variant"]]
    M = load_m7(meta)
    if os.environ.get("SR1_SYMS"):
        M = M[M.symbol.isin(os.environ["SR1_SYMS"].split(","))]
    sg = sig.set_index("uid")
    fr = {}
    for r in sg[sg.strategy.str.startswith("ob_nf")].itertuples():
        e0 = r.plan_entry
        a_, b_ = r.m_ob_heel, r.m_ob_lob_body
        L3 = (min(a_, b_) if r.d == 1 else max(a_, b_)) if (a_ == a_ and b_ == b_) else np.nan
        if L3 == L3 and e0 == e0 and abs(e0 - r.stop_original) > 0:
            fr[r.Index] = (e0 - L3) / (e0 - r.stop_original)
    M["b3_frac"] = M.uid.map(fr)
    M["fam"] = M.strategy.map(FAM)
    P7, st7 = pool_map(sim_m7_sym, [(s, g, SYNTH) for s, g in M.groupby("symbol")])
    tag = f"_synth{SYNTH}" if SYNTH is not None else ""
    os.makedirs(OUT, exist_ok=True)
    T.to_parquet(f"{OUT}/sr1b_trades{tag}.parquet", index=False)
    res = dict(n_closed_entry_dropped=n_closed, sim_stats=st, sim_stats_engine_placebo=ste, sim_stats_m7=st7,
               n=dict(signals=int(T.uid.nunique()), rows=int(len(T)), noexit_signals=int(T[T.noexit == 1].uid.nunique())))
    main_T = T[T["var"] != "POI_desc"]
    W, Wn = b_wide(main_T, True), b_wide(main_T, False)
    WP = b_wide(P7, True) if len(P7) else None
    WE = b_wide(E[E["var"] != "POI_desc"], True) if len(E) else None
    r1, pv1, hm1 = b_paired(W, WP, WE)
    r2, pv2, hm2 = b_paired(Wn, WP, WE)
    res["paired"], res["paired_with_noexit_print"], res["holm_record"] = r1, r2, hm1
    res["describe"] = b_describe(T)
    res["describe_m7"] = b_describe(P7) if len(P7) else {}
    res["missed_winners"] = missed_winners(main_T)
    if "POI_desc" in set(T["var"]):
        Wd = b_wide(T[T["var"].isin(["B0", "POI_desc"])], True)
        g = Wd[Wd.POI_desc.notna() & Wd.B0.notna() & (Wd.per == "P1")]
        if len(g) > 2:
            m, n, sd, t = K.block_t(g.POI_desc - g.B0, g.day, lag=LAG_AB)
            res["POI_desc_storyline_P1"] = dict(n=int(len(g)), diff_pct=m, t=t, note="описание, вне зачёта (новое определение)")
    res["words"] = {k: dict(passed_by_record=bool(r1[k]["passed_by_record"] and r2.get(k, {}).get("passed_by_record", False)),
                            unstable=bool(r1[k]["passed_by_record"] != r2.get(k, {}).get("passed_by_record", False)),
                            p_family=max(pv1[k], pv2.get(k, 1.0))) for k in r1}
    res["verdict"] = {k: ("вариант лучше B0 по записи" if w["passed_by_record"] else "вход глубже не лучше после неисполненных")
                      for k, w in res["words"].items()}
    return res


# ───────────────────────────── SR1-c ─────────────────────────────
def sim_c_sym(args):
    sym, uA, uB, synth = args
    from . import sr1_rng as RG
    if not has15(sym):
        return [], {"no15": 1}
    try:
        r = RG.coin(sym)
    except Exception as e:                      # noqa: BLE001
        return [], {"detector_error": 1}
    if r is None:
        return [], {"short_history": 1}
    Y = Sym(sym)
    if synth is not None:
        from .hold1 import shuffled
        Y.o, Y.h, Y.l, Y.c = shuffled(Y.o, Y.h, Y.l, Y.c, int(synth) * 1000 + (abs(hash(sym)) % 997))
    rows, st = [], {}
    ts, a, c1h = r["ts"], r["atr"], r["c"]
    for var in ("wick", "body"):
        for (t, d, ext, bot, top) in r[var]:
            t_close = int(ts[t]) + H
            if t_close >= CLOSED_MS:
                continue
            in_u = (sym in uA) if t_close < 1704067200000 else (sym in uB)
            if not in_u:
                st["not_in_universe"] = st.get("not_in_universe", 0) + 1
                continue
            k = int(np.searchsorted(Y.t, t_close, side="left"))
            if k <= 0 or k >= len(Y.t) - 2 or Y.t[k] != t_close or not np.isfinite(a[t]):
                st["no_bar"] = st.get("no_bar", 0) + 1
                continue
            e_real = c1h[t]
            st_real = ext - d * 0.1 * a[t]
            tg_real = top if d == 1 else bot
            if not (d * (e_real - st_real) > 0 and d * (tg_real - e_real) > 0):
                st[f"bad_geometry_{var}"] = st.get(f"bad_geometry_{var}", 0) + 1
                continue
            f = Y.c[k - 1] / e_real if synth is not None else 1.0
            e, s0, tg = (Y.c[k - 1] if synth is not None else e_real), st_real * f, tg_real * f
            own = (bot if d == 1 else top) * f
            x = one(Y, k, d, e, s0, tg, HOLD_C)
            if x is None:
                continue
            px, jx, code, fs = x
            Rg, Rn, cR = Z.trade_R(d, e, s0, px, code, fs, True)
            # R16: противоположная граница раньше закрытия 15m за своей границей (в пределах 72 ч)
            j_end = min(len(Y.t), k + HOLD_C)
            hh, ll, cc = Y.h[k:j_end], Y.l[k:j_end], Y.c[k:j_end]
            hit_t = np.where(hh >= tg)[0] if d == 1 else np.where(ll <= tg)[0]
            out_c = np.where(cc < own)[0] if d == 1 else np.where(cc > own)[0]
            r16 = int(len(hit_t) > 0 and (len(out_c) == 0 or hit_t[0] <= out_c[0]))
            rows.append(dict(sym=sym, var=var, d=int(d), t=t_close, R=Rn, R_g=Rg, cost_R=cR, code=int(code), r16=r16,
                             noexit=int(code == 2 and Y.t[jx] >= DATA_END_MS)))
    return rows, st


def c_stats(T):
    out = {}
    T = T.copy()
    T["day"] = pd.to_datetime(T.t, unit="ms").dt.normalize()
    T["per"] = K.period_of(T.day)
    for nm in ("P1", "P2"):
        g = T[T.per == nm]
        D = g.groupby(["day", "var"]).R.mean().unstack("var")
        r = {v: dict(n=int((g["var"] == v).sum()), R=float(g[g["var"] == v].R.mean()) if (g["var"] == v).any() else None,
                     r16=float(g[g["var"] == v].r16.mean()) if (g["var"] == v).any() else None) for v in ("wick", "body")}
        for v in ("wick", "body"):
            x = g[g["var"] == v]
            if len(x) > 2:
                m, n, sd, t = K.block_t(x.R.to_numpy(), x.day.to_numpy(), lag=LAG_C)
                r[v].update(own_day_mean=m, own_t=t, days=n)
            for side in (1, -1):
                y = x[x.d == side]
                r[v][f"R_{'long' if side == 1 else 'short'}"] = float(y.R.mean()) if len(y) else None
        if "wick" in D and "body" in D:
            dd = (D["wick"] - D["body"]).dropna()
            m, n, sd, t = K.block_t(dd.to_numpy(), dd.index.to_numpy(), lag=LAG_C)
            r["frac_minus_body"] = dict(est=m, days_both=n, t=t, mde=K.mde(sd, n) if n > 2 else None)
        out[nm] = r
    p1, p2 = out["P1"].get("frac_minus_body", {}), out["P2"].get("frac_minus_body", {})
    c = dict(est_ge_005=p1.get("est", -9) >= 0.05, t_gt3=(p1.get("t") if p1.get("t") == p1.get("t") else 0) > 3,
             P2_same_sign=(p2.get("est", -9) or -9) > 0)
    out["conditions"] = c
    out["p"] = p_one(p1["t"]) if p1.get("t") == p1.get("t") and "t" in p1 else 1.0
    out["passed_by_record"] = bool(all(c.values()))
    return out


def run_c():
    U = universe()
    syms = sorted((U["A"] | U["B"]))
    if os.environ.get("SR1_SYMS"):
        assert SYNTH is not None
        syms = [x for x in syms if x in os.environ["SR1_SYMS"].split(",")]
    T, st = pool_map(sim_c_sym, [(s, U["A"], U["B"], SYNTH) for s in syms])
    tag = f"_synth{SYNTH}" if SYNTH is not None else ""
    os.makedirs(OUT, exist_ok=True)
    T.to_parquet(f"{OUT}/sr1c_trades{tag}.parquet", index=False)
    main, withn = c_stats(T[T.noexit == 0]), c_stats(T)
    res = dict(sim_stats=st, n=dict(rows=int(len(T)), noexit=int(T.noexit.sum()),
                                     by_var={v: int(n) for v, n in T["var"].value_counts().items()}),
               main=main, with_noexit_print=withn)
    ok = main["passed_by_record"] and withn["passed_by_record"]
    res["words"] = {"H_c": dict(passed_by_record=bool(ok), unstable=bool(main["passed_by_record"] != withn["passed_by_record"]),
                                p_family=max(main["p"], withn["p"]))}
    res["verdict"] = "R38 подтверждён" if ok else "не доказано"
    own = main["P1"].get("wick", {}).get("R")
    res["own_result_wick_P1_gt0"] = None if own is None else bool(own > 0)
    return res


# ───────────────────────────── pre (без исходов) ─────────────────────────────
def pre():
    import pyarrow.dataset as ds
    os.makedirs(OUT, exist_ok=True)
    res = {}
    t = ds.dataset(SET).to_table(columns=["uid", "kind", "strategy", "direction", "t_decision", "entry_time", "exit_time",
                                          "coin_d_trend", "htf_4h_trend", "author_mode"],
                                 filter=(ds.field("t_decision") < CLOSED_MS) & (ds.field("author_mode") == 0)
                                 & ds.field("kind").isin(["real", "rejected", "shadow_rr"])).to_pandas()
    t = t[t.strategy.isin(FAM) & (t.strategy != "clarence") & t.entry_time.notna() & (t.entry_time < CLOSED_MS)]
    sn = ds.dataset(SNAP).to_table(columns=["uid", "f_rng_status", "f_rng_pos", "d_struct", "f_struct_4h"]).to_pandas()
    t = t.merge(sn, on="uid", how="left")
    t["per"] = K.period_of(pd.to_datetime(t.t_decision, unit="ms"))
    a = t.coin_d_trend.map(TR).astype(float).to_numpy()
    b = t.htf_4h_trend.map(TR).astype(float).to_numpy()
    dA = comb(a, b)
    dB = comb(np.sign(t.d_struct.to_numpy(float)), np.sign(t.f_struct_4h.to_numpy(float)))
    ct = pd.crosstab(pd.Series(dA).fillna(9).to_numpy(), pd.Series(dB).fillna(9).to_numpy())
    res["a_label_crosstab_A_rows_B_cols"] = {str(k): {str(kk): int(vv) for kk, vv in v.items()} for k, v in ct.to_dict("index").items()}
    ok = ~np.isnan(dA) & ~np.isnan(dB)
    res["a_label_agree_share"] = float((dA[ok] == dB[ok]).mean())
    res["a_coin_d_trend_eq_d_struct_share"] = float((a[~np.isnan(a) & t.d_struct.notna().to_numpy()] ==
                                                     np.sign(t.d_struct.to_numpy(float))[~np.isnan(a) & t.d_struct.notna().to_numpy()]).mean())
    regime_cols(t, t.f_rng_status.to_numpy(float), t.f_rng_pos.to_numpy(float), np.sign(t.d_struct.to_numpy(float)))
    res["a_regime_share_P1"] = {c: float(t[t.per == "P1"][c].mean()) for c in ("reg_main", "reg_s0", "reg_union")}
    res["a_regime_na"] = int(t.reg_main.isna().sum())
    t["d"] = np.where(t.direction == "long", 1, -1)
    for rd, dd in (("A", dA), ("B", dB)):
        g = np.select([dd == 0, dd * t.d.to_numpy() > 0, dd * t.d.to_numpy() < 0], ["none", "with", "against"], "na")
        res[f"a_cells_P1_{rd}"] = {f"{int(r) if r == r else 'na'}|{k}": int(n) for (r, k), n in
                                   pd.Series(1, index=pd.MultiIndex.from_arrays([t.reg_main.to_numpy(), g]))[t.per.to_numpy() == "P1"]
                                   .groupby(level=[0, 1]).sum().items()}
    res["a_noexit_signals"] = int(t.exit_time.isna().sum())
    # SR1-b: сроки жизни, уровни
    S, n_closed = load_b()
    sig = S[S.kind != "placebo"]
    cases = sig.apply(lambda r: life_end(r)[1], axis=1)
    res["b_life_cases"] = {k: int(v) for k, v in cases.value_counts().items()}
    res["b_life_cases_by_strategy"] = {f"{s}|{k}": int(v) for (s, k), v in pd.Series(1, index=pd.MultiIndex.from_arrays(
        [sig.strategy.to_numpy(), cases.to_numpy()])).groupby(level=[0, 1]).sum().items()}
    ob = sig[sig.strategy.str.startswith("ob_nf")]
    lo = ob.d == 1
    res["b3_heel_is_far_body_edge_share"] = float(np.where(lo, ob.m_ob_heel <= ob.m_ob_lob_body, ob.m_ob_heel >= ob.m_ob_lob_body).mean())
    L3 = np.where(lo, np.minimum(ob.m_ob_heel, ob.m_ob_lob_body), np.maximum(ob.m_ob_heel, ob.m_ob_lob_body))
    res["b3_between_E0_S0_share"] = float(((ob.d * (ob.plan_entry - L3) >= 0) & (ob.d * (L3 - ob.stop_original) > 0)).mean())
    res["b_n_signals"] = int(len(sig))
    res["b_closed_entry_dropped"] = n_closed
    return res


def pre_c_reconcile(n_coins=None):
    """Сверка «фрактала» с f_rng_entry панели по счёту входов (с 01.04.2021 — начало часовой выкладки)."""
    import duckdb
    from . import sr1_rng as RG
    U = universe()
    syms = sorted(U["A"] | U["B"])[:n_coins] if n_coins else sorted(U["A"] | U["B"])
    allp = duckdb.sql(f"SELECT sym, ts, f_rng_entry FROM read_parquet('{SLIM}')").df()
    pres = {s: set(g.ts.astype("int64")) for s, g in allp.groupby("sym")}            # выкладка держит только вселенную
    allp = allp[allp.f_rng_entry.fillna(0) != 0]
    pan = {s: set(zip(g.ts.astype("int64"), g.f_rng_entry.astype(int))) for s, g in allp.groupby("sym")}
    from multiprocessing import get_context
    with get_context("fork").Pool(int(os.environ.get("SR1_PROCS", "4"))) as pl:
        outs = pl.map(_rec_one, syms, chunksize=1)
    tot = dict(coins=0, same_as_source=0, mine=0, panel=0, both=0, only_mine=0, only_panel=0, body=0, no_data=0)
    diff = []
    T0 = 1617235200000                                   # 01.04.2021
    for sym, o in zip(syms, outs):
        if o is None:
            tot["no_data"] += 1
            continue
        tot["coins"] += 1
        tot["same_as_source"] += int(o["same"])
        pr = pres.get(sym, set())
        mine = {(t, s) for t, s in o["wick"] if T0 <= t < CLOSED_MS and t in pr}
        p = {(t, s) for t, s in pan.get(sym, set()) if T0 <= t < CLOSED_MS}
        tot["mine_all_hours"] = tot.get("mine_all_hours", 0) + sum(1 for t, s in o["wick"] if t < CLOSED_MS)
        tot["mine"] += len(mine)
        tot["panel"] += len(p)
        tot["both"] += len(mine & p)
        tot["only_mine"] += len(mine - p)
        tot["only_panel"] += len(p - mine)
        tot["body"] += sum(1 for t, s in o["body"] if T0 <= t < CLOSED_MS and t in pr)
        tot["body_all_hours"] = tot.get("body_all_hours", 0) + sum(1 for t, s in o["body"] if t < CLOSED_MS)
        if mine != p:
            diff.append((sym, len(mine - p), len(p - mine)))
    return dict(total=tot, coins_with_diff=sorted(diff, key=lambda x: -(x[1] + x[2]))[:30], n_coins_with_diff=len(diff))


def _rec_one(sym):
    from . import sr1_rng as RG
    if not has15(sym):
        return None
    r = RG.coin(sym, check=True)
    if r is None:
        return None
    ts = r["ts"]
    return dict(same=r["same_as_source"], wick=[(int(ts[t]), s) for t, s, *_ in r["wick"]],
                body=[(int(ts[t]), s) for t, s, *_ in r["body"]])


def run(parts):
    guard()
    os.makedirs(OUT, exist_ok=True)
    tag = f"_synth{SYNTH}" if SYNTH is not None else ""
    res = dict(mode="synthetic" if SYNTH is not None else "real", record_sha256=sha(PREREG))
    if "a" in parts:
        res["SR1_a"] = run_a()
    if "c" in parts:
        res["SR1_c"] = run_c()
    if "b" in parts:
        res["SR1_b"] = run_b()
    fn = f"{OUT}/sr1_result{tag}_{''.join(parts)}.json"
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=float)
    print(fn)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "pre":
        os.makedirs(OUT, exist_ok=True)
        r = pre()
        r["c_reconcile"] = pre_c_reconcile()
        fn = f"{OUT}/sr1_pre.json"
        json.dump(r, open(fn, "w"), ensure_ascii=False, indent=1, default=float)
        print(fn)
    elif sys.argv[1] == "run":
        p = sys.argv[2] if len(sys.argv) > 2 else "all"
        run(["a", "b", "c"] if p == "all" else list(p))
