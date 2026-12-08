"""TF4H — «те же места на 4h со стопом 3–8%» (запись reports/tf4h-2026-12-08/01-prereg-TF4H-*.md).

Этапы:
  geometry  — события, подтверждение, стоп, d; только цены до момента решения t4 (шаги до исходов §9).
  outcomes  — исходы: фиксированная цель 3R, трейлинг, случайный вход (7 зёрен × 3), ряд 15m–1h из real_u7.
Исходы считаются только после заморозки записи (флаг --outcomes и файл заморозки).

Договорённости (по тексту записи):
- 4h-сетка 00/04/…/20 UTC, 4h-свеча полная, если все 16 15m-свечей есть.
- t4 = закрытие 4h-свечи B, в которой закрылась сигнальная 15m-свеча: B_open = ((t_decision − 1) // 4h) · 4h.
- Вход по close(B); путь исхода — 15m-свечи с открытия в t4; стоп и цель в одной свече = стоп; выход по закрытию.
"""
import os, sys, json, math, argparse, hashlib
import numpy as np, pandas as pd
import numba

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from panel import config as C, nb                      # noqa: E402
from panel.custom import bar_path                     # noqa: E402

H = 3_600_000
H4 = 4 * H
M15 = H // 4
DAY = 24 * H
P1_END = 1704067200000          # 2024-01-01 UTC
CLOSED = 1796083200000          # 2026-12-01 UTC (граница закрытого периода)
HZ15 = 480                      # 120 ч в 15m-свечах
STOP_MIN, STOP_MAX = 0.03, 0.08
ATR_K_BUF = 0.25
TGT_R = 3.0
BE_PAD = 0.0014                 # круг издержек для переноса в безубыток
TRAIL_ATR = 2.0
SETUPS = os.path.join(C.DURABLE, "setups")
FEE_MKT = C.FEE_TAKER + C.SLIPPAGE
MODULES = ("ash", "clarence", "ob_nf_vgt2", "ob_nf_vmax", "storyline_v2", "ict_fvg", "ict_ote", "pa_breakout", "range")


# ---------------------------------------------------------------- сигналы и события
def load_signals(path=SETUPS):
    import duckdb
    q = f"""select uid, strategy, symbol, direction, t_decision, m_key_level as L, kind, regime_d4h, run
            from '{path}/setups/*.parquet'
            where author_mode = 0 and kind in ('real','rejected')"""
    s = duckdb.connect().sql(q).df()
    s = s[s.strategy.isin(MODULES)].copy()
    s["side"] = np.where(s.direction == "long", 1, -1).astype(np.int64)
    s["t_decision"] = s.t_decision.astype(np.int64)
    tf = np.zeros(len(s), np.int8)
    for sym, idx in s.groupby("symbol").groups.items():
        tf[s.index.get_indexer(idx)] = C.tradfi_mask(sym, s.loc[idx, "t_decision"].to_numpy())
    s["tradfi"] = tf
    s = s[(s.tradfi == 0) & np.isfinite(s.L) & (s.L > 0) & (s.t_decision < CLOSED)]
    # v1.1: момент «цена дошла до места» — первое исполнение движка (real_u7, ряд fill: fill_t = закрытие 15m-свечи
    # первой ступени); у рыночных модулей он равен t_decision. Неисполненные лимитки — место не достигнуто, события нет.
    f = duckdb.connect().sql(f"""select uid, t_entry as t_place from '{path}/real_u7/real_u7.parquet'
                                where row = 'fill' and t_entry is not null""").df()
    s = s.merge(f, on="uid", how="left")
    s["filled"] = s.t_place.notna()
    s = s[s.filled & (s.t_place < CLOSED)].copy()
    s["t_place"] = s.t_place.astype(np.int64)
    return s.reset_index(drop=True)


def merge_events(s):
    """Все сигналы монеты и стороны в одной 4h-свече = одно событие; L — у самого раннего (при равенстве — первый uid)."""
    s = s.copy()
    s["b4"] = (s.t_place - 1) // H4 * H4
    s = s.sort_values(["symbol", "side", "b4", "t_place", "uid"])
    g = s.groupby(["symbol", "side", "b4"], sort=False)
    ev = g.agg(uid_first=("uid", "first"), L=("L", "first"), t_first=("t_place", "first"),
               strat_first=("strategy", "first"), n_sig=("uid", "size"),
               modules=("strategy", lambda x: ",".join(sorted(set(x)))),
               regime_d4h=("regime_d4h", "first")).reset_index()
    ev["t4"] = ev.b4 + H4
    ev["period"] = np.where(ev.t4 < P1_END, "P1", "P2")
    members = s[["uid", "symbol", "side", "b4", "kind", "strategy", "t_place"]]
    return ev.sort_values(["t4", "symbol", "side"]).reset_index(drop=True), members


# ---------------------------------------------------------------- 4h из 15m
def bars4h(P):
    ts, o, h, l, c = P["ts"], P["o"], P["h"], P["l"], P["c"]
    t0 = -(-int(ts[0]) // H4) * H4                       # первая граница 4h не раньше начала данных
    k0 = (t0 - int(ts[0])) // M15
    n4 = (len(ts) - k0) // 16
    if n4 <= 0:
        return None
    sl = slice(k0, k0 + n4 * 16)
    O, Hh, Ll, Cc = (x[sl].reshape(n4, 16) for x in (o, h, l, c))
    complete = ~(np.isnan(O).any(1) | np.isnan(Hh).any(1) | np.isnan(Ll).any(1) | np.isnan(Cc).any(1))
    o4, h4, l4, c4 = O[:, 0].copy(), np.nanmax(np.where(np.isnan(Hh), -np.inf, Hh), 1), \
        np.nanmin(np.where(np.isnan(Ll), np.inf, Ll), 1), Cc[:, -1].copy()
    o4[~complete] = h4[~complete] = l4[~complete] = c4[~complete] = np.nan
    pc = np.r_[np.nan, c4[:-1]]
    with np.errstate(invalid="ignore"):
        tr = np.fmax(np.fmax(h4 - l4, np.abs(h4 - pc)), np.abs(l4 - pc))
    tr[~complete | np.isnan(pc)] = np.nan
    atr = pd.Series(tr).rolling(14, min_periods=14).mean().to_numpy()   # NaN, если в окне есть неполная свеча
    t_open = t0 + np.arange(n4, dtype=np.int64) * H4
    i15_first = k0 + np.arange(n4, dtype=np.int64) * 16     # индекс первой 15m-свечи 4h-бара
    return dict(t_open=t_open, o=o4, h=h4, l=l4, c=c4, complete=complete, atr=atr, i15_first=i15_first, t0=t0)


def geometry_symbol(evs, P, B):
    """Подтверждение и стоп по §4.2 для событий одной монеты. Только данные до t4 включительно."""
    n = len(evs)
    out = {k: np.full(n, np.nan) for k in ("entry", "S_struct", "d_raw", "d", "stop", "tgt", "atr4", "closeL_atr")}
    st = np.array(["ok"] * n, dtype=object)
    e15 = np.full(n, -1, np.int64)
    i = ((evs.b4.to_numpy(np.int64) - B["t0"]) // H4).astype(np.int64)
    sd = evs.side.to_numpy(np.int64)
    L = evs.L.to_numpy(float)
    for j in range(n):
        k = i[j]
        if k < 2 or k >= len(B["t_open"]) or not (B["complete"][k] and B["complete"][k - 1] and B["complete"][k - 2]):
            st[j] = "no_bar"; continue
        a = B["atr"][k]
        if not np.isfinite(a):
            st[j] = "no_atr"; continue
        en = B["c"][k]
        out["closeL_atr"][j] = sd[j] * (en - L[j]) / a
        if not sd[j] * (en - L[j]) > 0:
            st[j] = "no_confirm"; continue
        if sd[j] == 1:
            S = min(L[j], B["l"][k], B["l"][k - 1], B["l"][k - 2]) - ATR_K_BUF * a
        else:
            S = max(L[j], B["h"][k], B["h"][k - 1], B["h"][k - 2]) + ATR_K_BUF * a
        dr = sd[j] * (en - S) / en
        out["entry"][j], out["S_struct"][j], out["d_raw"][j], out["atr4"][j] = en, S, dr, a
        if dr > STOP_MAX:
            st[j] = "stop_gt_8"; continue
        d = max(dr, STOP_MIN)
        stop = S if dr >= STOP_MIN else en * (1 - sd[j] * STOP_MIN)
        out["d"][j], out["stop"][j] = d, stop
        out["tgt"][j] = en + sd[j] * TGT_R * d * en
        e = B["i15_first"][k] + 16
        assert e >= len(P["ts"]) or P["ts"][e] == B["t_open"][k] + H4
        e15[j] = e
        # вход внутри бара: close 4h = close последней 15m-свечи бара
        assert P["c"][e - 1] == en
    r = evs.copy()
    for k_, v in out.items():
        r[k_] = v
    r["status"] = st
    r["e15"] = e15
    r["clamped3"] = (r.d_raw < STOP_MIN) & (r.status == "ok")
    return r


def geometry(ev, parq=C.DURABLE, log=print):
    parts = []
    for n_, (sym, g) in enumerate(ev.groupby("symbol", sort=True)):
        try:
            P = bar_path(sym, "15m", parq)
        except FileNotFoundError:
            r = g.copy(); r["status"] = "no_data"; parts.append(r); continue
        B = bars4h(P)
        if B is None:
            r = g.copy(); r["status"] = "no_data"; parts.append(r); continue
        parts.append(geometry_symbol(g, P, B))
        if n_ % 50 == 0:
            log(f"geometry {n_} {sym}")
    return pd.concat(parts).sort_values(["t4", "symbol", "side"]).reset_index(drop=True)


# ---------------------------------------------------------------- трейлинг
@numba.njit(cache=True)
def trail_kernel(o, h, l, c, fcum, n_valid, delisted, is4end, atr4end, e_idx, en_px, side, stop0, hz,
                 fee_in, fee_stop, fee_time, be_pad, trail_k):
    """§4.4: старт как у фиксированной схемы, без цели. На закрытии 4h: при close ≥ вход + 1R — стоп в безубыток
    (один раз); после переноса (начиная с этого же закрытия) стоп = max(стоп, max close 4h с входа − k·ATR4h).
    Новый стоп действует со следующей 15m-свечи. Гэп за стоп — по open. Коды: −1 стоп, 0 время, 2 делистинг,
    −7 нет входа, −9 срок не поместился."""
    m = len(e_idx)
    R = np.full(m, np.nan); G = np.full(m, np.nan); CST = np.full(m, np.nan)
    code = np.full(m, -9, np.int8); tex = np.full(m, -1, np.int64); maxstop_R = np.full(m, np.nan)
    for j in range(m):
        e = e_idx[j]
        if e < 0 or e >= n_valid or np.isnan(en_px[j]):
            code[j] = -7
            continue
        en = en_px[j]; sd = side[j]; sp = stop0[j]
        risk = (en - sp) / en if sd == 1 else (sp - en) / en
        if not risk > 0:
            code[j] = -8
            continue
        end = e + hz[j]
        stop_end = min(end, n_valid)
        be = False
        ext = -1e300 if sd == 1 else 1e300
        cd = -9; texit = -1; gross = np.nan; fee = 0.0
        for t in range(e, stop_end):
            if np.isnan(h[t]):
                continue
            hit = l[t] <= sp if sd == 1 else h[t] >= sp
            if hit:
                px = sp
                if (sd == 1 and o[t] < sp) or (sd == -1 and o[t] > sp):
                    px = o[t]
                gross = (px / en - 1.0) * sd
                fee = fee_in + fee_stop
                cd = -1; texit = t
                break
            if is4end[t] and not np.isnan(c[t]):
                cl = c[t]
                if sd == 1:
                    ext = max(ext, cl)
                else:
                    ext = min(ext, cl)
                if (not be) and sd * (cl - en) >= risk * en:
                    be = True
                    if sd == 1:
                        sp = max(sp, en * (1.0 + be_pad))
                    else:
                        sp = min(sp, en * (1.0 - be_pad))
                if be and not np.isnan(atr4end[t]):
                    cand = ext - sd * trail_k * atr4end[t]
                    if sd == 1:
                        sp = max(sp, cand)
                    else:
                        sp = min(sp, cand)
        if cd == -9:
            if end <= n_valid:
                t = end - 1
                while t >= e and np.isnan(c[t]):
                    t -= 1
                if t >= e:
                    gross = (c[t] / en - 1.0) * sd; fee = fee_in + fee_time; cd = 0; texit = t
            elif delisted:
                t = n_valid - 1
                while t >= e and np.isnan(c[t]):
                    t -= 1
                if t >= e:
                    gross = (c[t] / en - 1.0) * sd; fee = fee_in + fee_time; cd = 2; texit = t
        if cd != -9:
            fund = (fcum[texit] - fcum[e]) * sd
            R[j] = (gross - fee - fund) / risk
            G[j] = gross / risk
            CST[j] = (fee + fund) / risk
            code[j] = cd
            tex[j] = texit
            maxstop_R[j] = sd * (sp - en) / en / risk
    return R, G, CST, code, tex, maxstop_R


def fourh_end_arrays(P, B):
    n = len(P["ts"])
    is4end = np.zeros(n, np.bool_)
    atr4end = np.full(n, np.nan)
    last = B["i15_first"] + 15
    okk = (last < n) & B["complete"]
    is4end[last[okk]] = True
    atr4end[last[okk]] = B["atr"][okk]
    return is4end, atr4end


# ---------------------------------------------------------------- исходы
def run_fixed(P, e15, en, side, stop, tgt):
    hz = np.full(len(e15), HZ15, np.int64)
    # пропуск 15m-свечей без данных сразу после t4 (сбой биржи): путь начинается с первой свечи с данными,
    # конец срока по времени тот же (сверка со вторым кодом 08.12: 8 событий P1 получали −7)
    e15 = e15.astype(np.int64).copy()
    o = P["o"]; nv = P["n_valid"]
    for j in range(len(e15)):
        e = e15[j]
        if e < 0:
            continue
        e0 = e
        while e < nv and e < e0 + HZ15 and np.isnan(o[e]):
            e += 1
        e15[j] = e; hz[j] = HZ15 - (e - e0)
    # §4.2: цель засчитана, только если цена строго за ней; без допуска high == цель из-за округления
    # float засчитывалось (сверка 08.12: 4 сделки)
    tgt = tgt.astype(float) * (1.0 + side.astype(np.int64) * 1e-9)
    R, G, CS, cd, tx, mf, ma = nb.tb_custom_px(P["o"], P["h"], P["l"], P["c"], P["fcum"], P["n_valid"], P["delisted"],
                                              e15.astype(np.int64), en.astype(float), side.astype(np.int64),
                                              stop.astype(float), tgt.astype(float), hz,
                                              FEE_MKT, FEE_MKT, C.FEE_MAKER, FEE_MKT)
    return R, G, CS, cd, tx, mf, ma


def run_trail(P, is4end, atr4end, e15, en, side, stop):
    hz = np.full(len(e15), HZ15, np.int64)
    return trail_kernel(P["o"], P["h"], P["l"], P["c"], P["fcum"], P["n_valid"], P["delisted"], is4end, atr4end,
                        e15.astype(np.int64), en.astype(float), side.astype(np.int64), stop.astype(float), hz,
                        FEE_MKT, FEE_MKT, FEE_MKT, BE_PAD, TRAIL_ATR)


def dedupe(r):
    """§4.2 п.7: одна позиция на монету и сторону; выход (закрытие 15m-свечи выхода) раньше входа при равенстве."""
    r = r.sort_values(["t4", "symbol", "side"]).copy()
    taken = np.zeros(len(r), bool)
    last_exit = {}
    xs = r.exit_close.to_numpy(float)
    for j, (sym, sd, t4, ok) in enumerate(zip(r.symbol.to_numpy(), r.side.to_numpy(), r.t4.to_numpy(), r.fits.to_numpy())):
        if not ok:
            continue
        k = (sym, sd)
        if k in last_exit and last_exit[k] > t4:
            continue
        taken[j] = True
        last_exit[k] = xs[j]
    r["taken"] = taken
    return r


def random_candidates(B, P):
    """Допустимые закрытия 4h для случайного входа: полная свеча, ATR есть, срок помещается."""
    n = len(P["ts"])
    e = B["i15_first"] + 16
    ok = B["complete"] & np.isfinite(B["atr"]) & (e + HZ15 <= P["n_valid"]) & (e < n)
    t4 = B["t_open"] + H4
    return t4[ok], np.nonzero(ok)[0]


def month_key(t_ms):
    d = pd.to_datetime(np.asarray(t_ms), unit="ms", utc=True)
    return (d.year * 12 + d.month - 1).to_numpy()


def outcomes(geo, parq=C.DURABLE, seeds=range(1, 8), n_draw=3, log=print):
    """Исходы всех событий со статусом ok (до правила «монета занята») + случайный вход для каждого события."""
    rows, rnd = [], []
    g_ok = geo[geo.status == "ok"]
    for n_, (sym, g) in enumerate(g_ok.groupby("symbol", sort=True)):
        P = bar_path(sym, "15m", parq)
        B = bars4h(P)
        is4end, atr4end = fourh_end_arrays(P, B)
        e15 = g.e15.to_numpy(np.int64); en = g.entry.to_numpy(float); sd = g.side.to_numpy(np.int64)
        stop = g.stop.to_numpy(float); tgt = g.tgt.to_numpy(float)
        R, G, CS, cd, tx, mf, ma = run_fixed(P, e15, en, sd, stop, tgt)
        Rt, Gt, CSt, cdt, txt, mst = run_trail(P, is4end, atr4end, e15, en, sd, stop)
        r = g[["symbol", "side", "b4", "t4", "period", "uid_first", "modules", "strat_first", "n_sig", "regime_d4h",
               "d", "d_raw", "clamped3", "entry", "stop", "tgt", "e15"]].copy()
        r["R_net"], r["R_gross"], r["cost_R"], r["exit_code"] = R, G, CS, cd
        r["exit_close"] = np.where(tx >= 0, P["ts"][np.maximum(tx, 0)] + M15, np.nan)
        r["mfe_R"], r["mae_R"] = mf, ma
        r["Rt_net"], r["Rt_gross"], r["Rt_cost"], r["exit_code_t"] = Rt, Gt, CSt, cdt
        r["exit_close_t"] = np.where(txt >= 0, P["ts"][np.maximum(txt, 0)] + M15, np.nan)
        # §3: сделка, срок которой (120 ч от t4) не помещается до закрытого периода, не идёт (−9) независимо
        # от исхода (сверка со вторым кодом 08.12: раньше брались ранние выходы у конца данных, 519 сделок P2)
        hz_ok = g.t4.to_numpy(np.int64) + HZ15 * M15 <= CLOSED
        r["fits"] = ~np.isin(cd, (-9, -8, -7)) & hz_ok
        rows.append(r)
        # случайный вход
        cand_t4, cand_i = random_candidates(B, P)
        mk_c = month_key(cand_t4)
        mk_e = month_key(g.t4.to_numpy())
        t4e = g.t4.to_numpy(np.int64)
        d = g.d.to_numpy(float)
        for seed in seeds:
            rng = np.random.Generator(np.random.PCG64(seed * 1_000_003 + _sym_seed(sym)))
            pick_i = np.full((len(g), n_draw), -1, np.int64)
            for j in range(len(g)):
                okc = (mk_c == mk_e[j]) & (np.abs(cand_t4 - t4e[j]) >= 7 * DAY)
                idx = cand_i[okc]
                if len(idx):
                    pick_i[j] = rng.choice(idx, size=n_draw, replace=True)
            flat = pick_i.ravel()
            has = flat >= 0
            k = np.where(has, flat, 0)
            e_r = np.where(has, B["i15_first"][k] + 16, -1)
            en_r = np.where(has, B["c"][k], np.nan)
            sd_r = np.repeat(sd, n_draw)
            d_r = np.repeat(d, n_draw)
            stop_r = en_r * (1 - sd_r * d_r)
            tgt_r = en_r + sd_r * TGT_R * d_r * en_r
            Rr, Gr, CSr, cdr, _, _, _ = run_fixed(P, e_r, en_r, sd_r, stop_r, tgt_r)
            Rrt, Grt, _, cdrt, _, _ = run_trail(P, is4end, atr4end, e_r, en_r, sd_r, stop_r)
            rnd.append(pd.DataFrame(dict(symbol=sym, side=sd_r, t4_event=np.repeat(t4e, n_draw), seed=seed,
                                         draw=np.tile(np.arange(n_draw), len(g)), has=has,
                                         t4_rand=np.where(has, B["t_open"][k] + H4, -1),
                                         R_net=np.where(has, Rr, np.nan), R_gross=np.where(has, Gr, np.nan),
                                         code=cdr, Rt_net=np.where(has, Rrt, np.nan), Rt_gross=np.where(has, Grt, np.nan),
                                         code_t=cdrt)))
        if n_ % 50 == 0:
            log(f"outcomes {n_} {sym}")
    res = pd.concat(rows).sort_values(["t4", "symbol", "side"]).reset_index(drop=True)
    return res, pd.concat(rnd, ignore_index=True)


def _sym_seed(sym):
    return int(hashlib.sha256(sym.encode()).hexdigest()[:8], 16)


def u15_row(members, taken, path=SETUPS, row="fill"):
    """§4.3 (v1.1): среднее R_net real_u7 (ряд fill — вход при первом исполнении; dec — вторичный), hz_fits = 1, код > −7."""
    import duckdb
    u = duckdb.connect().sql(f"""select uid, R_net, R_gross, stop_pct from '{path}/real_u7/real_u7.parquet'
                                 where row = '{row}' and hz_fits = 1 and exit_code > -7""").df()
    m = members.merge(u, on="uid", how="inner")
    agg = m.groupby(["symbol", "side", "b4"]).agg(u15_R_net=("R_net", "mean"), u15_R_gross=("R_gross", "mean"),
                                                  u15_stop_pct=("stop_pct", "median"), u15_n=("uid", "size")).reset_index()
    return taken.merge(agg, on=["symbol", "side", "b4"], how="left")


# ---------------------------------------------------------------- статистика
def nw_t(x, lag=10):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean(); v = (e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def day_stat(val, t4, lag=10):
    s = pd.Series(np.asarray(val, float)).groupby(np.asarray(t4) // DAY).mean().dropna()
    return dict(mean_day=float(s.mean()) if len(s) else float("nan"), n_days=int(len(s)), t_main=nw_t(s.to_numpy(), lag),
                sd_day=float(s.std(ddof=1)) if len(s) > 2 else float("nan"))


def wo_top3(df, col):
    by = df.groupby("symbol")[col].sum().sort_values(ascending=False)
    top = by.head(3).index.tolist()
    rest = df[~df.symbol.isin(top)]
    return top, day_stat(rest[col], rest.t4)
