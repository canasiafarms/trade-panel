"""Модуль структуры рынка v0.2 в колонках панели (перенос эталона v0.1.2, Fable 04.12.2026).

Эталон: reports/phase-plan-2026-12-03/variants-v0.3/structure_v012.py; спецификация 04-structure-module-v0.1.md §2–4, §9–10.
Определения не менялись; порт сверяется с эталоном до значения (tests/test_structure.py).

Что нового против эталона (только добавлено, логика событий та же):
  - события названы нейтрально: event = 1 «по ходу» (break_with, было bos_*), 2 «против» (break_against, было choch_*),
    направление события = trend на том же баре;
  - sweep (прокол): тень за уровнем структуры без закрытия за ним, на баре без события. +1 — прокол верхнего уровня
    (ref в структуре вверх, prot в структуре вниз), −1 — нижнего, 2 — оба;
  - ctrend (подтверждение, вариант E2 из 05-break-rule-variants-v0.3.md): направление меняется после слома, когда
    закрытие ушло за экстремум бара слома (ниже его лоя при сломе вниз) или было событие по ходу; обратный слом до
    этого отменяет. Сам trend это поле не меняет;
  - atr: ATR(14) этого ТФ в долях цены на закрытии бара (для расстояний в ATR).

ТФ и размер свинга (спецификация §2): W — N = 2, D / 4h / 1h — N = 5; break_by = close, одно закрытие.
Варианты: A (prot_mode = extreme, основной, колонки без суффикса) и F (last_swing, суффикс _f).
Неделя — с понедельника 00:00 UTC (как W-MON эталона).

Хранение: по таблице на ТФ (struct_v02_{tf}.parquet: sym, bar = открытие бара мс UTC, поля) — строка бара = состояние
на ЗАКРЫТИИ бара. В вид панели присоединяется по последнему бару, закрытому к закрытию строки (явный сдвиг):
  часовая строка ts (признаки на ts + 1ч):  bar_tf = floor((ts + 1ч − off) / P) · P + off − P;
  дневная строка day (на закрытии дня):      bar_tf = floor((day + 1д − off) / P) · P + off − P,
  off = 4 суток для недели (понедельник), иначе 0. Сделке с решением внутри часа t нужна строка t − 1ч (enrich так и делает).
Старые поля d_struct / f_struct_* / f_bos_* не тронуты (на них записаны прежние проверки)."""
import os
import numpy as np, pandas as pd
from numba import njit

from . import config as C
from .features import atr_pct, cut_frozen

VERSION = "structure-v0.2"
H = 3_600_000
D = 24 * H
W = 7 * D
W_OFF = 4 * D                                   # 1970-01-01 — четверг; понедельник = +4 суток
TFS = {"1h": (H, 0, 5), "4h": (4 * H, 0, 5), "d": (D, 0, 5), "w": (W, W_OFF, 2)}   # tf: (период, сдвиг, N)
HIGHER = {"1h": "4h", "4h": "d", "d": "w"}
FNAME = "struct_v02_{tf}.parquet"
FIELDS_A = ("trend", "ctrend", "event", "sweep", "bars", "swing", "prot", "ref")
FIELDS_F = ("trend", "ctrend", "event", "prot")
BTC = "BTCUSDT"
SWING_CODE = {0: "", 1: "HH", 2: "LH", 3: "HL", 4: "LL"}


@njit(cache=True)
def _fractals(h, l, N):
    n = len(h)
    sh = np.zeros(n, np.bool_)
    sl = np.zeros(n, np.bool_)
    for i in range(N, n - N):
        lm = h[i - N]
        ln = l[i - N]
        for k in range(i - N, i):
            lm = max(lm, h[k])
            ln = min(ln, l[k])
        rm = h[i + 1]
        rn = l[i + 1]
        for k in range(i + 1, i + N + 1):
            rm = max(rm, h[k])
            rn = min(rn, l[k])
        if h[i] > lm and h[i] >= rm:
            sh[i] = True
        if l[i] < ln and l[i] <= rn:
            sl[i] = True
    return sh, sl


@njit(cache=True)
def _same(a, b):
    return a == b or (np.isnan(a) and np.isnan(b))


@njit(cache=True)
def _cnt(cnt, lvl_prev, lvl_now, hit):
    if not _same(lvl_prev, lvl_now):
        cnt = 0
    return cnt + 1 if hit else 0


@njit(cache=True)
def _prot_up(l, i_from, t, last_swing, lsl_v, lsl_i):
    a = max(i_from, 0)
    if last_swing and lsl_i >= a:
        return lsl_v
    m = l[a]
    for k in range(a, t + 1):
        m = min(m, l[k])
    return m


@njit(cache=True)
def _prot_dn(h, i_from, t, last_swing, lsh_v, lsh_i):
    a = max(i_from, 0)
    if last_swing and lsh_i >= a:
        return lsh_v
    m = h[a]
    for k in range(a, t + 1):
        m = max(m, h[k])
    return m


@njit(cache=True)
def core(h, l, c, N, last_swing, by_close, closes_needed, closes_bos):
    """Порт structure_v012.structure по одному ряду закрытых баров без пропусков.
    Возвращает trend, event (0/1 по ходу/2 против), prot, ref, sh, sl (свинг, подтверждённый на баре), swing (код
    HH=1 LH=2 HL=3 LL=4), since (баров с события, −1 до первого), sweep, ctrend."""
    n = len(h)
    is_sh, is_sl = _fractals(h, l, N)
    up_px = c if by_close else h
    dn_px = c if by_close else l
    trend = np.zeros(n, np.int8)
    event = np.zeros(n, np.int8)
    prot = np.full(n, np.nan)
    ref = np.full(n, np.nan)
    shc = np.full(n, np.nan)
    slc = np.full(n, np.nan)
    swing = np.zeros(n, np.int8)
    since = np.full(n, -1, np.int64)
    sweep = np.zeros(n, np.int8)
    ctrend = np.zeros(n, np.int8)
    tr = 0
    prot_lvl = np.nan
    ref_hi = np.nan
    ref_hi_i = -1
    ref_lo = np.nan
    ref_lo_i = -1
    last_i = -1
    up_cnt = 0
    dn_cnt = 0
    up_lvl = np.nan
    dn_lvl = np.nan
    lsh_v = np.nan
    lsh_i = -1
    lsl_v = np.nan
    lsl_i = -1
    kept = 0            # 0 нет, 1 H, 2 L
    lastH = np.nan
    prevH = np.nan
    lastL = np.nan
    prevL = np.nan
    lab = 0
    cur = 0             # подтверждённое направление (E2)
    ext = np.nan
    for t in range(n):
        ev = 0
        # уровни до бара (для прокола)
        if tr == 1:
            hi_l = ref_hi
            lo_l = prot_lvl
        elif tr == -1:
            hi_l = prot_lvl
            lo_l = ref_lo
        else:
            hi_l = ref_hi
            lo_l = ref_lo
        # ---- 1. события по уровням, стоявшим до бара
        if tr == 0:
            if (not np.isnan(ref_hi)) and up_px[t] > ref_hi:
                tr = 1
                ev = 2
                prot_lvl = _prot_up(l, ref_hi_i, t, last_swing, lsl_v, lsl_i)
            elif (not np.isnan(ref_lo)) and dn_px[t] < ref_lo:
                tr = -1
                ev = 2
                prot_lvl = _prot_dn(h, ref_lo_i, t, last_swing, lsh_v, lsh_i)
        elif tr == 1:
            dn_cnt = _cnt(dn_cnt, dn_lvl, prot_lvl, dn_px[t] < prot_lvl)
            dn_lvl = prot_lvl
            up_cnt = _cnt(up_cnt, up_lvl, ref_hi, (not np.isnan(ref_hi)) and up_px[t] > ref_hi)
            up_lvl = ref_hi
            if dn_cnt >= closes_needed:
                tr = -1
                ev = 2
                prot_lvl = _prot_dn(h, last_i, t, last_swing, lsh_v, lsh_i)
            elif up_cnt >= closes_bos:
                ev = 1
                prot_lvl = _prot_up(l, ref_hi_i, t, last_swing, lsl_v, lsl_i)
        else:
            up_cnt = _cnt(up_cnt, up_lvl, prot_lvl, up_px[t] > prot_lvl)
            up_lvl = prot_lvl
            dn_cnt = _cnt(dn_cnt, dn_lvl, ref_lo, (not np.isnan(ref_lo)) and dn_px[t] < ref_lo)
            dn_lvl = ref_lo
            if up_cnt >= closes_needed:
                tr = 1
                ev = 2
                prot_lvl = _prot_up(l, last_i, t, last_swing, lsl_v, lsl_i)
            elif dn_cnt >= closes_bos:
                ev = 1
                prot_lvl = _prot_dn(h, ref_lo_i, t, last_swing, lsh_v, lsh_i)
        if ev != 0:
            last_i = t
            ref_hi = np.nan
            ref_lo = np.nan
            ref_hi_i = -1
            ref_lo_i = -1
            up_cnt = 0
            dn_cnt = 0
            up_lvl = np.nan
            dn_lvl = np.nan
        elif by_close:
            s_hi = (not np.isnan(hi_l)) and h[t] > hi_l and c[t] <= hi_l
            s_lo = (not np.isnan(lo_l)) and l[t] < lo_l and c[t] >= lo_l
            sweep[t] = 2 if (s_hi and s_lo) else (1 if s_hi else (-1 if s_lo else 0))
        # ---- подтверждение (E2) по событиям этого бара
        if cur == 0 and tr != 0:
            cur = tr
        elif tr != cur:
            if ev == 2:
                ext = l[t] if tr == -1 else h[t]
            elif (tr == -1 and (c[t] < ext or ev == 1)) or (tr == 1 and (c[t] > ext or ev == 1)):
                cur = tr
        # ---- 2. свинги, подтверждённые на баре t (экстремум на t − N)
        j = t - N
        if j >= 0:
            if is_sh[j]:
                v = h[j]
                shc[t] = v
                lsh_v = v
                lsh_i = j
                if np.isnan(ref_hi) or v > ref_hi:
                    ref_hi = v
                    ref_hi_i = j
                if kept == 1:
                    if v > lastH:
                        lastH = v
                        lab = 0 if np.isnan(prevH) else (1 if v > prevH else 2)
                else:
                    prevH = lastH
                    lastH = v
                    kept = 1
                    lab = 0 if np.isnan(prevH) else (1 if v > prevH else 2)
            if is_sl[j]:
                v = l[j]
                slc[t] = v
                lsl_v = v
                lsl_i = j
                if np.isnan(ref_lo) or v < ref_lo:
                    ref_lo = v
                    ref_lo_i = j
                if kept == 2:
                    if v < lastL:
                        lastL = v
                        lab = 0 if np.isnan(prevL) else (3 if v > prevL else 4)
                else:
                    prevL = lastL
                    lastL = v
                    kept = 2
                    lab = 0 if np.isnan(prevL) else (3 if v > prevL else 4)
        trend[t] = tr
        event[t] = ev
        prot[t] = prot_lvl
        ref[t] = ref_hi if tr == 1 else (ref_lo if tr == -1 else np.nan)
        since[t] = (t - last_i) if last_i >= 0 else -1
        swing[t] = lab
        ctrend[t] = cur
    return trend, event, prot, ref, shc, slc, swing, since, sweep, ctrend


def bars(g, tf):
    """1h-сетка (ts, o, h, l, c с NaN на пропусках) -> закрытые бары ТФ без пропусков + ATR(14) этого ТФ в долях цены."""
    P, off, _ = TFS[tf]
    b = (g["ts"].to_numpy(np.int64) - off) // P * P + off
    agg = g.assign(b=b).groupby("b").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"),
                                          nbar=("c", "count"))
    full = np.arange(agg.index.min(), agg.index.max() + P, P, dtype=np.int64)
    agg = agg.reindex(full)
    agg["atr"] = atr_pct(*(agg[x].to_numpy(float) for x in "hlc"), 14)
    agg.index.name = "bar"
    return agg[agg["c"].notna() & (agg["nbar"] > 0)]


def run_tf(b, tf):
    """Обе версии (A, F) по барам ТФ -> DataFrame с колонками таблицы."""
    N = TFS[tf][2]
    h, l, c = (b[x].to_numpy(np.float64) for x in "hlc")
    out = pd.DataFrame({"bar": b.index.to_numpy(np.int64)})
    for suf, ls in (("", False), ("_f", True)):
        tr, ev, pr, rf, _, _, sw, si, swp, ct = core(h, l, c, N, ls, True, 1, 1)
        out["trend" + suf] = tr
        out["ctrend" + suf] = ct
        out["event" + suf] = ev
        out["prot" + suf] = pr
        if not suf:
            out["sweep"] = swp
            out["bars"] = np.where(si >= 0, si, np.nan).astype(np.float32)
            out["swing"] = sw
            out["ref"] = rf
    out["atr"] = b["atr"].to_numpy(np.float32)
    out["c"] = c
    return out


def grid_1h(k):
    k = k.sort_values("ts").drop_duplicates("ts")
    grid = np.arange(k.ts.iloc[0], k.ts.iloc[-1] + H, H, dtype=np.int64)
    g = k.set_index("ts").reindex(grid)
    g.index.name = "ts"
    return g.reset_index()


def symbol(sym, parq=C.PARQ, closed=None):
    """Таблицы по ТФ для одной монеты (только открытый период: бары, закрытые до CLOSED_FROM)."""
    closed = closed if closed is not None else int(pd.Timestamp(C.CLOSED_FROM, tz="UTC").value // 10**6)
    p = os.path.join(parq, "klines", f"{sym}.parquet")
    if not os.path.exists(p):
        return None
    k = cut_frozen(pd.read_parquet(p, columns=["ts", "o", "h", "l", "c", "qv"]))
    if k is None or len(k) < 24 * 30:
        return None
    k = k[k["ts"] < closed]
    g = grid_1h(k)
    res = {}
    for tf in TFS:
        P = TFS[tf][0]
        b = bars(g, tf)
        b = b[b.index.to_numpy(np.int64) + P <= closed]       # только бары, закрытые до закрытого периода
        if len(b) < 2 * TFS[tf][2] + 2:
            continue
        t = run_tf(b, tf)
        t.insert(0, "sym", sym)
        res[tf] = t
    return res


def _one(args):
    sym, parq = args
    try:
        return symbol(sym, parq)
    except Exception as e:                      # монета с битым рядом не должна валить сборку
        return ("ERR", sym, repr(e))


def build(out_dir=C.PANEL, parq=C.PARQ, syms=None, procs=4):
    import glob
    from multiprocessing import Pool
    syms = syms or sorted(os.path.basename(p)[:-8] for p in glob.glob(os.path.join(parq, "klines", "*.parquet")))
    acc = {tf: [] for tf in TFS}
    errs = []
    with Pool(procs) as pool:
        for r in pool.imap_unordered(_one, [(s, parq) for s in syms], chunksize=4):
            if r is None:
                continue
            if isinstance(r, tuple):
                errs.append(r[1:])
                continue
            for tf, t in r.items():
                acc[tf].append(t)
    closed = int(pd.Timestamp(C.CLOSED_FROM, tz="UTC").value // 10**6)
    paths = {}
    for tf, lst in acc.items():
        t = pd.concat(lst, ignore_index=True).sort_values(["sym", "bar"]).reset_index(drop=True)
        assert (t["bar"] + TFS[tf][0]).max() <= closed, "бар закрытого периода в таблице структуры"
        p = os.path.join(out_dir, FNAME.format(tf=tf))
        t.to_parquet(p, index=False, compression="zstd")
        paths[tf] = p
    return paths, errs


# ---------------- вид панели (SQL)

def find(*dirs):
    for d in dirs:
        if d and all(os.path.exists(os.path.join(d, FNAME.format(tf=tf))) for tf in TFS):
            return d
    return None


def _key(tf, t_close):
    """SQL-выражение: открытие последнего бара ТФ, закрытого к моменту t_close (мс)."""
    P, off, _ = TFS[tf]
    return f"(({t_close}) - {off}) // {P} * {P} + {off} - {P}"


def _cols(pfx, tf, a, close_expr, btc=False):
    """Колонки одного ТФ. Расстояния — от текущего close строки, в ATR(14) этого ТФ, со знаком по trend:
    dprot > 0 — структура цела с запасом; dref > 0 — до продолжения ещё столько ATR."""
    p = f"{pfx}_st_{'btc_' if btc else ''}{tf}"
    out = [f"{a}.trend AS {p}_trend", f"{a}.ctrend AS {p}_ctrend", f"{a}.event AS {p}_event",
           f"{a}.bars AS {p}_bars",
           f"CASE WHEN {a}.trend <> 0 THEN ({close_expr} - {a}.prot) * {a}.trend / ({a}.atr * {close_expr}) END AS {p}_dprot",
           f"{a}.trend_f AS {p}_trend_f", f"{a}.ctrend_f AS {p}_ctrend_f"]
    if not btc:
        out += [f"{a}.sweep AS {p}_sweep", f"{a}.swing AS {p}_swing", f"{a}.prot AS {p}_prot", f"{a}.ref AS {p}_ref",
                f"CASE WHEN {a}.trend <> 0 THEN ({a}.ref - {close_expr}) * {a}.trend / ({a}.atr * {close_expr}) END AS {p}_dref",
                f"{a}.event_f AS {p}_event_f", f"{a}.prot_f AS {p}_prot_f",
                f"CASE WHEN {a}.trend_f <> 0 THEN ({close_expr} - {a}.prot_f) * {a}.trend_f / ({a}.atr * {close_expr}) END AS {p}_dprot_f"]
    return out


def _select(d, pfx, t_close, close_expr, row_sym="q.sym"):
    cols, joins = [], []
    for tf in TFS:
        path = os.path.join(d, FNAME.format(tf=tf))
        a, b = f"s_{tf}", f"sb_{tf}"
        joins.append(f"LEFT JOIN read_parquet('{path}') {a} ON {a}.sym = {row_sym} AND {a}.bar = {_key(tf, t_close)}")
        joins.append(f"LEFT JOIN (SELECT * FROM read_parquet('{path}') WHERE sym = '{BTC}') {b} "
                     f"ON {b}.bar = {_key(tf, t_close)}")
        cols += _cols(pfx, tf, a, close_expr)
    # BTC: расстояние от close BTC последнего закрытого часа (close строки — цена монеты, не BTC)
    for tf in TFS:
        cols += _cols(pfx, tf, f"sb_{tf}", "sb_1h.c", btc=True)
    for lo, hi in HIGHER.items():
        for who, a, b in (("", f"s_{lo}", f"s_{hi}"), ("btc_", f"sb_{lo}", f"sb_{hi}")):
            cols.append(f"CASE WHEN {a}.trend <> 0 AND {b}.trend <> 0 THEN CAST({a}.trend = {b}.trend AS TINYINT) END "
                        f"AS {pfx}_st_{who}align_{lo}_{hi}")
    return f"SELECT q.*, {', '.join(cols)} FROM ({{inner}}) q " + " ".join(joins)


def hourly_select(d):
    """Часовая строка ts: признаки на закрытии часа ts + 1ч."""
    return _select(d, "f", f"q.ts + {H}", "q.close")


def daily_select(d):
    """Дневная строка day: на закрытии дня day + 1д."""
    return _select(d, "d", f"q.day + {D}", "q.close")


def columns(pfx):
    """Список новых колонок (для документации и проверок)."""
    out = []
    for tf in TFS:
        p = f"{pfx}_st_{tf}"
        out += [f"{p}_{x}" for x in ("trend", "ctrend", "event", "bars", "dprot", "trend_f", "ctrend_f",
                                    "sweep", "swing", "prot", "ref", "dref", "event_f", "prot_f", "dprot_f")]
    for tf in TFS:
        p = f"{pfx}_st_btc_{tf}"
        out += [f"{p}_{x}" for x in ("trend", "ctrend", "event", "bars", "dprot", "trend_f", "ctrend_f")]
    for lo, hi in HIGHER.items():
        out += [f"{pfx}_st_align_{lo}_{hi}", f"{pfx}_st_btc_align_{lo}_{hi}"]
    return out


if __name__ == "__main__":
    import sys, time
    t0 = time.time()
    out = sys.argv[1] if len(sys.argv) > 1 else C.PANEL
    paths, errs = build(out)
    print(paths, "ошибок:", len(errs), errs[:5], f"{time.time() - t0:.0f} c")
