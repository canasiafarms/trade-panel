"""RV1 — что делать после стопа (запись до прогона, раздел RV1). 15m, счёт с бара стопа.

    python -m own.rv1 run     # только после заморозки v1.0
"""
import glob, json, math, os, sys
import numpy as np, pandas as pd
from scipy import stats
from . import common as K
from . import sim15 as Z

K15 = os.environ.get("PAPER_CACHE", "/home/user/paper_cache")
OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out")
SETUPS = os.environ.get("OWN_SETUPS", "/mnt/project-files/data/panel/setups")
FAM = {"ash": "L", "clarence": "L", "ob_nf_vgt2": "L", "ob_nf_vmax": "L", "storyline_v2": "L",
       "ict_fvg": "M", "ict_ote": "M", "pa_breakout": "M", "range": "M"}
TYPE = {k: ("ob_nf" if k.startswith("ob_nf") else k) for k in FAM}   # v1.0 [F: B3]: vgt2 и vmax — один тип, 8 типов
PRED_FLIP_SIGN = {"ash": -1, "clarence": -1, "ob_nf": -1, "storyline_v2": -1,
                  "ict_fvg": 1, "ict_ote": 1, "pa_breakout": 1, "range": 1}
BAR = 900_000
K_ACT, V_ACT = 1.5, 1.5
REENTRY_WIN = 8
HOLD = 192                 # 48 ч
TGT_R = 2.0
COST_SKIP_R = 0.15
PAUSE_MS = 3_600_000


def load_setups():
    f = os.path.join(SETUPS, "setups.parquet")          # прогон ветки панели; setups_snapshot.parquet — признаки, не сделки
    fs = [f] if os.path.exists(f) else sorted(x for x in glob.glob(os.path.join(SETUPS, "*.parquet")) if "snapshot" not in x)
    cols = os.environ.get("OWN_SETUP_COLS")                 # экономия памяти: только нужные колонки
    if cols:
        import pyarrow.parquet as pq
        have = set(pq.read_schema(fs[0]).names)
        cols = [c for c in cols.split(",") if c in have]
        S = pd.concat([pd.read_parquet(x, columns=cols) for x in fs], ignore_index=True)
    else:
        S = pd.concat([pd.read_parquet(x) for x in fs], ignore_index=True)
    S = S[S["kind"].isin(["real", "rejected", "shadow_rr", "placebo"])]
    if "uid" in S:                       # id движка не уникален (190 случаев в A), ключ — uid ветки панели
        S["id_engine"] = S["id"]
        S["id"] = S["uid"]
    if "stop_original" in S:
        S["stop"] = S["stop_original"]
    # время в мс: t_decision (закрытие сигнального 15m бара); у pandas ≥ 2 to_datetime может дать секунды, поэтому as_unit
    if "t_decision" in S:
        S["t_ms"] = S["t_decision"].astype("int64")
    else:
        S["t_ms"] = pd.to_datetime(S["time_utc"], utc=True).dt.as_unit("ms").astype("int64")
    S["x_ms"] = (S["exit_time"].astype("float").fillna(-1).astype("int64") if np.issubdtype(S["exit_time"].dtype, np.number)
                 else pd.to_datetime(S["exit_time"], utc=True).dt.as_unit("ms").astype("int64"))
    S["e_ms"] = (S["entry_time"].astype("float").fillna(-1).astype("int64") if "entry_time" in S and
                 np.issubdtype(S["entry_time"].dtype, np.number) else S["t_ms"])   # время входа (у лимиток позже сигнала)
    S["fam"] = S.strategy.map(FAM)
    S["type"] = S.strategy.map(TYPE)
    S["d"] = np.where(S.direction == "long", 1, -1)
    return S[S.fam.notna()]


KL15 = os.environ.get("OWN_KL15", "/mnt/project-files/data/panel/klines15")
FUND = os.environ.get("OWN_FUND", "/mnt/project-files/data/panel/funding")


def has15(sym):
    return os.path.exists(f"{KL15}/{sym}.parquet") or os.path.exists(f"{K15}/k15/{sym}.pkl")


def load15(sym):
    """15m свечи: копия ветки панели (parquet, ts = открытие бара, мс) или кэш paper (pkl, индекс t)."""
    p = f"{KL15}/{sym}.parquet"
    if os.path.exists(p):
        k = pd.read_parquet(p)
        k = k.set_index("ts") if "ts" in k else k
        return k.sort_index()
    return pd.read_pickle(f"{K15}/k15/{sym}.pkl")


def load_fund(sym):
    for p in (f"{FUND}/{sym}.parquet", f"{K15}/funding/{sym}.pkl"):
        if os.path.exists(p):
            f = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_pickle(p)
            if isinstance(f, pd.DataFrame):
                f = f.set_index("ts")["rate"] if {"ts", "rate"} <= set(f.columns) else f.iloc[:, 0]
            return f
    return None


class Sym:
    def __init__(self, sym):
        k = load15(sym)
        self.t = k.index.to_numpy(np.int64)
        self.o, self.h, self.l, self.c = (k[x].to_numpy(float) for x in "ohlc")
        self.v = k["v"].to_numpy(float) if "v" in k else k["qv"].to_numpy(float)
        self.atr = Z.atr(self.h, self.l, self.c, 14)
        self.vs = Z.sma(self.v, 20)
        f = load_fund(sym)
        self.no_fund = f is None                         # нет истории funding — 0.01%/8ч (как FUNDING_FALLBACK панели)
        if f is None:
            self.ft = np.arange(self.t[0], self.t[-1], 8 * 3_600_000, dtype=np.int64)
            self.fr = np.full(len(self.ft), 0.0001)
        else:
            self.ft, self.fr = f.index.to_numpy(np.int64), f.to_numpy(float)

    def fund(self, a, b):
        m = (self.ft > a) & (self.ft < b)                # расчёты строго внутри удержания (конвенция панели)
        return float(self.fr[m].sum())


def _trade(Y, j_from, d, e, st, n=HOLD, market=True, tgt_r=TGT_R, tg=None):
    risk = abs(e - st)
    if tg is None:
        tg = e + d * tgt_r * risk
    px, jx, code = Z.run_trade(Y.o, Y.h, Y.l, Y.c, j_from, n, d, e, st, tg)
    if np.isnan(px):
        return None
    fs = Y.fund(Y.t[min(j_from, len(Y.t) - 1)], Y.t[jx])
    Rg, Rn, cR = Z.trade_R(d, e, st, px, code, fs, market)
    return dict(R_g=Rg, R=Rn, cost_R=cR, code=int(code))


def stop_bar(Y, r):
    """Первый бар 15m после входа, где цена дошла до исходного стопа."""
    j0 = np.searchsorted(Y.t, r.t_ms, side="right") - 1
    j1 = np.searchsorted(Y.t, r.x_ms + 3_600_000, side="right")
    if j0 < 0:
        return None
    seg = Y.l[j0:j1] <= r.stop if r.d == 1 else Y.h[j0:j1] >= r.stop
    w = np.flatnonzero(seg)
    return int(j0 + w[0]) if len(w) else None


def events(S):
    """Для каждой сделки, закрытой по стопу: A2, A3, часть Б (переворот и повторный вход сразу)."""
    rows = []
    stopped = S[S.exit_reason.astype(str) == "stop"]          # закрыта по исходному стопу (не trail_stop / be)
    for sym, g in stopped.groupby("symbol"):
        if not has15(sym):
            continue
        Y = Sym(sym)
        for r in g.itertuples():
            j = stop_bar(Y, r)
            if j is None or j + 2 >= len(Y.t) or j < 21:
                continue
            d, E, S0 = r.d, r.avg_entry, r.stop
            a_prev = Y.atr[j - 1]
            ev = dict(id=r.id, kind=r.kind, strategy=r.strategy, type=r.type, fam=r.fam, symbol=sym, d=d,
                      t_stop=int(Y.t[j]), regime=getattr(r, "regime_d4h", np.nan), stop_pct=abs(E - S0) / E)
            tg1 = getattr(r, "target1", np.nan)
            # A2 повторный вход после возврата за уровень стопа
            a2, a2b = None, None
            for k in range(j + 1, min(j + 1 + REENTRY_WIN, len(Y.t) - 1)):
                if (d == 1 and Y.c[k] > S0) or (d == -1 and Y.c[k] < S0):
                    ext = Y.l[j:k + 1].min() if d == 1 else Y.h[j:k + 1].max()
                    st = ext - d * 0.1 * Y.atr[k]
                    e = Y.c[k]
                    if (e - st) * d <= 0:
                        break
                    cr = 2 * Z.COST_SIDE * e / abs(e - st)
                    if cr > COST_SKIP_R:
                        a2 = a2b = {"skip": 1}
                    else:
                        # основное v1.0: цель — первая цель исходного сетапа в цене; уже пройдена ценой входа → 0
                        if tg1 == tg1 and (tg1 - e) * d > 0:
                            a2 = _trade(Y, k + 1, d, e, st, tg=tg1)
                        a2b = _trade(Y, k + 1, d, e, st)                    # вторичное: 2R
                    break
            ev["A2"] = a2
            ev["A2_2R"] = a2b
            # A3 переворот при активном баре стопа
            rng = Y.h[j] - Y.l[j]
            active = (rng >= K_ACT * a_prev) and (Y.v[j] >= V_ACT * Y.vs[j - 1]) and \
                     ((d == 1 and Y.c[j] < S0) or (d == -1 and Y.c[j] > S0))
            a3 = None
            if active:
                e = Y.c[j]
                st = (Y.h[j] if d == 1 else Y.l[j]) + d * 0.1 * a_prev      # переворот: сторона −d
                if (st - e) * d > 0:
                    cr = 2 * Z.COST_SIDE * e / abs(e - st)
                    a3 = {"skip": 1} if cr > COST_SKIP_R else _trade(Y, j + 1, -d, e, st)
            ev["A3_active"] = bool(active)
            ev["A3"] = a3
            # часть Б: переворот сразу по цене стопа (стоп = цена входа), повторный вход сразу (стоп 1R дальше)
            risk = abs(E - S0)
            amb = (d == 1 and Y.h[j] >= E and Y.c[j] > S0) or (d == -1 and Y.l[j] <= E and Y.c[j] < S0)
            if amb:
                cr = 2 * Z.COST_SIDE * S0 / risk
                ev["B_flip"] = dict(R_g=-1.0, R=-1.0 - cr, cost_R=cr, code=-1, amb=1)
            else:
                ev["B_flip"] = _trade(Y, j + 1, -d, S0, E)
            nst = S0 - d * risk
            if (d == 1 and Y.l[j] <= nst) or (d == -1 and Y.h[j] >= nst):
                cr = 2 * Z.COST_SIDE * S0 / risk
                ev["B_reentry"] = dict(R_g=-1.0, R=-1.0 - cr, cost_R=cr, code=-1, amb=1)
            else:
                ev["B_reentry"] = _trade(Y, j + 1, d, S0, nst)
            rows.append(ev)
    return rows


def control_a3(S, period=K.P1):
    """Контроль A3: активный бар 15m, пробивший экстремум 24 ч, без стопа наших сделок ±4 ч, вход по close
    в сторону пробоя, стоп за экстремумом бара, цель 2R, 48 ч. Не чаще раза в 4 ч на монету."""
    a, b = (pd.Timestamp(x).value // 10 ** 6 for x in period)
    stops = S[S.exit_reason.astype(str).str.contains("stop")].groupby("symbol")["x_ms"].apply(np.sort).to_dict()
    out = []
    for sym in S.symbol.unique():
        if not has15(sym):
            continue
        Y = Sym(sym)
        st_t = stops.get(sym, np.array([], np.int64))
        lo96 = pd.Series(Y.l).rolling(96).min().shift(1).to_numpy()
        hi96 = pd.Series(Y.h).rolling(96).max().shift(1).to_numpy()
        last = -10 ** 18
        for j in range(97, len(Y.t) - 2):
            if Y.t[j] < a or Y.t[j] > b + 86_400_000:
                continue
            if Y.t[j] - last < 4 * 3_600_000:
                continue
            ap = Y.atr[j - 1]
            if not (Y.h[j] - Y.l[j] >= K_ACT * ap and Y.v[j] >= V_ACT * Y.vs[j - 1]):
                continue
            dn, up = Y.c[j] < lo96[j], Y.c[j] > hi96[j]
            if not (dn or up):
                continue
            if len(st_t):
                p = np.searchsorted(st_t, Y.t[j])
                near = any(abs(st_t[q] - Y.t[j]) <= 4 * 3_600_000 for q in (p - 1, p) if 0 <= q < len(st_t))
                if near:
                    continue
            dd = -1 if dn else 1
            e = Y.c[j]
            stp = (Y.h[j] if dd == -1 else Y.l[j]) - dd * 0.1 * ap
            cr = 2 * Z.COST_SIDE * e / abs(e - stp)
            if cr > COST_SKIP_R:
                continue
            tr = _trade(Y, j + 1, dd, e, stp)
            if tr:
                out.append(dict(symbol=sym, t=int(Y.t[j]), **tr))
                last = Y.t[j]
    return pd.DataFrame(out)


def _flat(E, key):
    rows = []
    for e in E:
        x = e.get(key)
        base = {k: e[k] for k in ("id", "kind", "strategy", "type", "fam", "symbol", "d", "t_stop", "regime", "stop_pct")}
        if x is None:
            rows.append(dict(base, executed=0, skip=0, R=0.0, R_g=0.0, cost_R=np.nan))
        elif x.get("skip"):
            rows.append(dict(base, executed=0, skip=1, R=0.0, R_g=0.0, cost_R=np.nan))
        else:
            rows.append(dict(base, executed=1, skip=0, R=x["R"], R_g=x["R_g"], cost_R=x["cost_R"]))
    F = pd.DataFrame(rows)
    F["date"] = pd.to_datetime(F.t_stop, unit="ms")
    F["per"] = K.period_of(F.date)
    F["day"] = F.date.dt.normalize()
    return F


def cell(F, sig_kinds=("real", "rejected", "shadow_rr")):
    out = {}
    for nm in ("P1", "P2"):
        g = F[F.per == nm]
        s, p = g[g.kind.isin(sig_kinds)], g[g.kind == "placebo"]
        ex = s[s.executed == 1]
        m_ev, n_ev, sd_ev, t_ev = K.block_t(s.R, s.day, lag=7)
        m_x, n_x, sd_x, t_x = K.block_t(ex.R, ex.day, lag=7)
        mp = p[p.executed == 1].R.mean() if len(p) else np.nan
        out[nm] = dict(events=int(len(s)), executed=int(len(ex)), skipped=int(s.skip.sum()),
                       per_event=m_ev, t_event=t_ev, per_exec=m_x, t_exec=t_x,
                       per_exec_gross=float(ex.groupby("day").R_g.mean().mean()) if len(ex) else np.nan,   # по дням, как per_exec
                       per_exec_trade=float(ex.R.mean()), per_exec_gross_trade=float(ex.R_g.mean()),       # по сделкам
                       n_exec_max_day=int(ex.groupby("day").size().max()) if len(ex) else 0,
                       mde_exec=K.mde(sd_x, n_x) if n_x > 2 else None, placebo_per_exec=float(mp),
                       n_days=n_x)
    return out


def _atr_tercile(sig):
    """Треть процентиля d_atr_pct монеты за 365 прошлых дней на последний закрытый день до сигнала."""
    D = K.load_daily(["d_atr_pct"], crypto_only=False).sort_values(["sym", "date"])
    D["p"] = D.groupby("sym")["d_atr_pct"].transform(lambda s: s.rolling(365, min_periods=90).rank(pct=True))
    D["k"] = np.clip((D.p * 3).fillna(-1).astype(int), -1, 2)
    m = D.set_index(["sym", "date"])["k"]
    key = list(zip(sig.symbol, sig.date.dt.normalize() - pd.Timedelta(days=1)))
    return pd.Series(m.reindex(key).to_numpy(), index=sig.index).fillna(-1).astype(int)


def m_minus_l(F):
    """Контраст «M − L» по перевороту до издержек на исполненных (P1): в R (t_main) и в % цены (R_g × стоп%),
    и внутри каждой трети размера стопа (v1.0 [F: B3]: проверка эффекта единиц)."""
    X = F[(F.executed == 1) & (F.per == "P1") & F.kind.isin(["real", "rejected", "shadow_rr"])].copy()
    X["pct_g"] = X.R_g * X.stop_pct
    X["st3"] = pd.qcut(X.stop_pct.rank(method="first"), 3, labels=False) if len(X) >= 3 else 0
    out = {}

    def contrast(g, y):
        dm = g[g.fam == "M"].groupby("day")[y].mean()
        dl = g[g.fam == "L"].groupby("day")[y].mean()
        j = pd.concat([dm.rename("m"), dl.rename("l")], axis=1).dropna()
        m, n, sd, t = K.block_t((j.m - j.l).to_numpy(), j.index.to_numpy(), lag=7)
        return dict(diff=m, t_main=t, n_days=n)
    out["R_gross"] = contrast(X, "R_g")
    out["pct_price_gross"] = contrast(X, "pct_g")
    out["by_stop_tercile"] = {str(int(k)): dict(R_gross=contrast(g, "R_g"), pct_price_gross=contrast(g, "pct_g"),
                                                stop_pct_med=float(g.stop_pct.median()))
                              for k, g in X.groupby("st3")}
    out["pass"] = bool(out["R_gross"]["diff"] >= 0.10 and (out["R_gross"]["t_main"] or 0) > 3
                       and out["pct_price_gross"]["diff"] > 0
                       and all(v["R_gross"]["diff"] > 0 for v in out["by_stop_tercile"].values()))
    return out


def holm(pvals, alpha=0.05):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, res, ok = len(items), {}, True
    for i, (k, p) in enumerate(items):
        thr = alpha / (m - i)
        ok = ok and p <= thr
        res[k] = dict(p=p, thr=thr, pass_holm=bool(ok))
    return res


def run():
    assert os.path.exists("/mnt/project-files/reports/strategies-2026-12-03/00-prereg-v1.0.md"), "запись не заморожена"
    os.makedirs(OUT, exist_ok=True)
    S = load_setups()            # основная вселенная — монеты прогона панели (v1.0 [F: B3])
    if os.environ.get("OWN_RV1_UNIV") == "prereg150" and "in_prereg150" in S:
        S = S[S.in_prereg150 == 1]
    E = events(S)
    res, pv = {}, {}
    Fb = {}
    for act in ("A2", "A2_2R", "A3", "B_flip", "B_reentry"):
        F = _flat(E, act)
        F.to_csv(os.path.join(OUT, f"rv1_{act}.csv.gz"), index=False)
        for fam in ("L", "M"):
            res[f"{act}_{fam}"] = cell(F[F.fam == fam])
            if act in ("A2", "A3"):
                t = res[f"{act}_{fam}"]["P1"]["t_exec"]
                pv[f"{act}_{fam}"] = float(1 - stats.norm.cdf(t)) if t == t else 1.0
        if act.startswith("B_"):
            res[f"{act}_by_type"] = {st: cell(F[F.type == st]) for st in PRED_FLIP_SIGN}
            Fb[act] = F
    # A4 пауза: сигналы с входом ≤ 60 мин после стопа той же монеты против остальных (семейство × режим)
    sig = S[S.kind.isin(["real", "rejected", "shadow_rr"])].copy()
    sig["date"] = pd.to_datetime(sig.t_ms, unit="ms")
    sig["per"] = K.period_of(sig.date)
    sig["atr3"] = _atr_tercile(sig)                     # v1.0 [F: B3]: та же треть ATR-процентиля монеты
    rc = "regime_d4h" if "regime_d4h" in sig else "btc_d_trend"
    for src, kinds in (("", ("real", "rejected", "shadow_rr")), ("_after_placebo_stop", ("placebo",))):
        st_src = S[S.kind.isin(kinds) & S.exit_reason.astype(str).str.contains("stop")]
        stops = st_src.groupby("symbol")["x_ms"].apply(np.sort).to_dict()

        def after_stop(r):
            st = stops.get(r.symbol)
            if st is None:
                return False
            p = np.searchsorted(st, r.t_ms, side="right") - 1
            return p >= 0 and 0 < r.t_ms - st[p] <= PAUSE_MS
        sig["after"] = [after_stop(r) for r in sig.itertuples()]
        for fam in ("L", "M"):
            g = sig[sig.fam == fam]
            keys = ["per", rc, "atr3"]
            base = g[~g.after].groupby(keys)["R"].mean().rename("base")
            h = g[g.after].join(base, on=keys)
            h["ex"] = h.R - h.base
            r = {}
            for nm in ("P1", "P2"):
                hh = h[(h.per == nm) & h.ex.notna()]
                m, n, sd, t = K.block_t(hh.ex, hh.date.dt.normalize(), lag=7)
                r[nm] = dict(n=int(len(hh)), excess_R=m, t_day=t, mde=K.mde(sd, n) if n > 2 else None)
            res[f"A4{src}_{fam}"] = r
            if not src:
                t = r["P1"]["t_day"]
                pv[f"A4_{fam}"] = float(stats.norm.cdf(t)) if t == t else 1.0      # гипотеза: хуже (t < 0)
    res["holm_P1"] = holm(pv)
    C = control_a3(S)
    if len(C):
        C["day"] = pd.to_datetime(C.t, unit="ms").dt.normalize()
        m, n, sd, t = K.block_t(C.R, C.day, lag=7)
        res["A3_control_P1"] = dict(n=int(len(C)), per_exec=m, t=t, per_exec_gross=float(C.R_g.mean()))
    # часть Б: совпадение знаков переворота до издержек (8 типов, порог 7 из 8) и контраст M − L
    agree = {st: (np.sign(res["B_flip_by_type"][st]["P1"]["per_exec_gross"]) == PRED_FLIP_SIGN[st])
             for st in PRED_FLIP_SIGN if res["B_flip_by_type"][st]["P1"]["executed"] > 0}
    res["B_sign_agree"] = dict(n_agree=int(sum(agree.values())), of=len(agree), need=7,
                               detail={k: bool(v) for k, v in agree.items()})
    res["B_flip_M_minus_L"] = m_minus_l(Fb["B_flip"])
    with open(os.path.join(OUT, "rv1_result.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
