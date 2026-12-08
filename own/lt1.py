"""LT1 — вход «слом → BOS → конфирм» на 5m в зоне Z1 (запись reports/strategies-2026-12-03/27-prereg-LT1-v1.0.md,
sha256 bfb4f6a9…, журнал PR-20261208-48283888; ревью 27r-fable-review-LT1.md).

    python3 own/lt1.py pre                        # шаги до исходов (§8): цепочка, входы, стопы, пулы — без R
    python3 own/lt1.py test_m0                    # ведение M0 против paper/sim.py на 20 путях
    LT1_RUN=journal python3 own/lt1.py run        # исходы: ночью по BKK, из замороженного коммита
    LT1_SYNTH=1|2 python3 own/lt1.py run          # синтетика: 1 — как AP1b (с гэпами), 2 — без гэпов (§10а), 3 — без гэпов по всей истории, 4 — то же с центрированием тел

Шорт считается как лонг на «перевёрнутых» ценах x' = −x (h' = −l, l' = −h): пивоты, поглощение и молот зеркалятся сами.

Прочтения исполнителя (текст записи их не задаёт; записаны до исходов):
- ATR14(15m) на баре решения — простое среднее TR 14 последних закрытых 15m-баров (собраны из 5m по сетке UTC).
- Голос события: есть k0 и 5m-сетка до k0 + 2305 (вход до k0 + 288, удержание 2016 баров, открытие следующего бара).
- Пустой 5m-бар (NaN) пропускается во всех правилах; выход «по открытию следующего бара» — по первому непустому.
- Издержки как доля от цены входа (решение штаба 05.12): вход рынком 0.07%, лимиткой 0.02%; стоп, срок, ручные выходы 0.07%;
  тейк 0.02%. Funding: доля позиции × сторона × (fcum на открытии бара после выхода − fcum на открытии бара входа).
- Тейк M0 — лимитка: исполнена, если максимум ≥ тейк + 0.02% (LIMIT_PEN); не в баре входа. BE и трейлинг — со следующего бара.
- Трейлинг: минимум последнего подтверждённого свинг-лоя 1h (k = 2), 1h-бар подтверждения закрыт к закрытию 5m-бара.
- «Лимитка»: вход по min(L, открытие бара исполнения); в баре исполнения стоп проверяется (как в бумаге), тейк — нет.
- M-NR: проверка один раз — на закрытии 8-го бара (5m) или 8-го закрытия 15m после входа.
- M-BTC: BTC (5m close) против сделки на 1% от закрытия бара входа — выход по закрытию бара; у BTCUSDT правила нет.
- Контроль «после BOS»: стоп той же ширины, что у E2 касания, нет E2 — как у E1.
- Контроль без отбора: ширина E2, нет — E1, нет — 1.00%.
"""
import os, sys, json, hashlib, subprocess, datetime as dt
from concurrent.futures import ProcessPoolExecutor
TPM = "/home/user/tp-main"
sys.path.insert(0, TPM)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import numba
from scipy import stats
from panel.factory import nw_t                    # noqa: E402
import ap1b_data as DATA                          # noqa: E402

REC = "/mnt/project-files/reports/strategies-2026-12-03/27-prereg-LT1-v1.2.md"
REC_SHA = "1efb9b19d1f0031782e9aab72665030fc3d37f663b13e77b4e5cfdae41749757"
EV = DATA.EV
EV_SHA = "b1269b1ddde52eea68c60c1d91bf9ab26cd2dfdba5b6c09a9ecb532c0a8c0860"
PRJ = "/mnt/project-files/data/panel/ledger/prereg/PR-20261208-03cddd77.json"
FUND = "/mnt/project-files/data/panel/funding"
OUT = os.environ.get("LT1_OUT", "/home/user/out_local/lt1")
M5, M15, H, D = 300_000, 900_000, 3_600_000, 86_400_000
WIN = 24            # окно слома: k0 … k0+23
SIGMAX = 287        # сигнальный бар не позже k0+287 (24 ч)
HOLD = 2016         # 168 ч
VOTE_N = 2305
MED = 288
LB = 96
F_MKT, F_LIM, PEN, BE_OFF = 0.0007, 0.0002, 0.0002, 0.001
P1_END = 1704067200000
NDRAW, NSEED, SEED0 = 5, 7, 20261208
SYNTH = os.environ.get("LT1_SYNTH", "")       # "1" — как AP1b (с гэпами), "2" — без гэпов (§10а)
LAG = 8
PROCS = int(os.environ.get("LT1_PROCS", 4))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def gates(run=False):
    assert sha(REC) == REC_SHA, "запись LT1 изменилась"
    assert sha(EV) == EV_SHA, "ap1_events не тот"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    head = subprocess.check_output(["git", "-C", TPM, "rev-parse", "--short", "HEAD"]).decode().strip()
    me = subprocess.check_output(["git", "-C", root, "log", "-1", "--format=%h %cI"]).decode().strip()
    st = subprocess.check_output(["git", "-C", root, "status", "--porcelain"]).decode().strip()
    if run and not SYNTH:
        assert os.environ.get("LT1_RUN") == "journal", "исходы только с LT1_RUN=journal"
        assert st == "", "дерево не чистое"
        assert json.load(open(PRJ))["spec"]["sha256"] == REC_SHA, "строка журнала не про эту запись"
    return dict(main=head, code=me, git_status_empty=(st == ""), numpy=np.__version__, numba=numba.__version__)


# ---------------------------------------------------------------- данные монеты
def path5(sym):
    k = DATA.load5(sym)
    ts = np.arange(k.ts.iloc[0], k.ts.iloc[-1] + M5, M5, dtype=np.int64)
    g = k.set_index("ts").reindex(ts)
    o, h, l, c, v = (g[x].to_numpy(float) for x in ("o", "h", "l", "c", "v"))
    if SYNTH == "1":
        from ap1b import shuffle
        o, h, l, c = shuffle(sym, ts, o, h, l, c)
    elif SYNTH == "2":
        o, h, l, c = shuffle_nogap(sym, ts, o, h, l, c)
    elif SYNTH == "3":
        o, h, l, c = shuffle_nogap(sym, ts, o, h, l, c, whole=True)
    elif SYNTH == "4":
        o, h, l, c = shuffle_nogap(sym, ts, o, h, l, c, whole=True, center=True)
    fp = os.path.join(FUND, f"{sym}.parquet")
    if os.path.exists(fp):
        f = pd.read_parquet(fp).sort_values("ts")
        ft, fr = f["ts"].to_numpy(np.int64), f["rate"].to_numpy(float)
        cum = np.r_[0.0, np.cumsum(np.nan_to_num(fr))]
        fcum = cum[np.searchsorted(ft, ts, side="right")]
    else:
        fcum = np.floor((ts - ts[0]) / (8 * H)) * 0.0001
    med = pd.Series(v).rolling(MED, min_periods=MED).median().shift(1).to_numpy()
    al15 = ((ts + M5) % M15 == 0)
    atr15 = atr15_of(ts, h, l, c)
    return dict(ts=ts, o=o, h=h, l=l, c=c, v=v, med=med, fcum=fcum, al15=al15, atr15=atr15)


def shuffle_nogap(sym, ts, o, h, l, c, whole=False, center=False):
    """§10а: тела баров log(c/o) с тенями переставлены внутри суток (или по всей истории); открытие = прошлое закрытие (гэпов нет).
    Тени — множители того же бара: h = max(o,c)·(H/max(O,C)), l = min(o,c)·(L/min(O,C))."""
    import zlib
    rng = np.random.default_rng(zlib.crc32(sym.encode()) + 7 + 1000 * int(os.environ.get("LT1_PERM", "0")))   # LT1_PERM — другая реализация пути
    ok = np.isfinite(c) & np.isfinite(o)
    body = np.log(c / o)
    if center:      # синтетика 4: снос пути снят, r' = r − ln(mean(exp(r))) по монете
        okb = np.isfinite(body)
        body = body - np.log(np.mean(np.exp(body[okb])))
    top, bot = np.maximum(o, c), np.minimum(o, c)
    uw, lw = np.log(h / top), np.log(bot / l)
    idx = np.flatnonzero(ok)
    day = ts[idx] // D if not whole else np.zeros(len(idx), np.int64)     # whole — по всей истории монеты (дрейф дня снят)
    perm = idx.copy()
    for dd in np.unique(day):
        q = np.flatnonzero(day == dd)
        perm[q] = idx[q][rng.permutation(len(q))]
    src = np.arange(len(c)); src[idx] = perm
    no, nh, nl, nc = (np.full(len(c), np.nan) for _ in range(4))
    prev = c[idx[0]] / np.exp(body[idx[0]])
    for i in idx:
        j = src[i]
        oo = prev; cc = oo * np.exp(body[j])
        no[i], nc[i] = oo, cc
        nh[i] = max(oo, cc) * np.exp(uw[j]); nl[i] = min(oo, cc) / np.exp(lw[j])
        prev = cc
    return no, nh, nl, nc


def agg(ts, h, l, c, step):
    g = ts // step
    df = pd.DataFrame(dict(g=g, h=h, l=l, c=c))
    a = df.groupby("g").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("c", "count"))
    return a


def atr15_of(ts, h, l, c):
    """ATR14(15m) на закрытии каждого 5m-бара: 14 последних закрытых 15m-баров (последний — если бар закрывает 15m)."""
    a = agg(ts, h, l, c, M15)
    pc = a.c.shift(1)
    tr = np.maximum(a.h, pc) - np.minimum(a.l, pc)
    at = tr.rolling(14, min_periods=14).mean()
    g = ts // M15
    closes = ((ts + M5) % M15 == 0)
    last_closed = np.where(closes, g, g - 1)
    return at.reindex(last_closed).to_numpy(float)


def pivots(h, l, k=2):
    """core.pivots бумаги: ph[i] — h[i] ≥ максимума k слева и > максимума k справа; подтверждение на закрытии i+k."""
    H_, L_ = pd.Series(h), pd.Series(l)
    lm = H_.shift(1).rolling(k, min_periods=k).max().to_numpy()
    rm = H_[::-1].shift(1).rolling(k, min_periods=k).max().to_numpy()[::-1]
    ln = L_.shift(1).rolling(k, min_periods=k).min().to_numpy()
    rn = L_[::-1].shift(1).rolling(k, min_periods=k).min().to_numpy()[::-1]
    return (h >= lm) & (h > rm), (l <= ln) & (l < rn)


def candles(o, h, l, c):
    """panel/candles.py: hammer = +1, engulf = +1 (на переданных ценах)."""
    rng = h - l
    with np.errstate(invalid="ignore", divide="ignore"):
        r_ = np.where(rng > 0, rng, np.nan)
        body = np.abs(c - o)
        top, bot = np.maximum(o, c), np.minimum(o, c)
        b_, lw, uw = body / r_, (bot - l) / r_, (h - top) / r_
        ham = (lw >= 2 * b_) & (uw <= 0.1) & (b_ >= 0.05)
        col = np.sign(c - o)
        po, pc_, pt, pb = (np.r_[np.nan, x[:-1]] for x in (o, c, top, bot))
        pcol = np.sign(pc_ - po)
        pbody = np.abs(pc_ - po)
        eng = (col == 1) & (pcol == -1) & (top >= pt) & (bot <= pb) & (body > pbody)
    return np.nan_to_num(ham).astype(np.bool_), np.nan_to_num(eng).astype(np.bool_)


def trail_arr(ts, h, l):
    """Кандидат трейлинга на закрытии каждого 5m-бара: low последнего подтверждённого пивота-лоя 1h (k=2)."""
    a = agg(ts, h, l, h, H)
    g = a.index.to_numpy()
    full = pd.RangeIndex(g.min(), g.max() + 1)
    a = a.reindex(full)
    hh, ll = a.h.to_numpy(float), a.l.to_numpy(float)
    _, pl = pivots(hh, ll, 2)
    n = len(ll)
    val = np.full(n, np.nan)          # на закрытии 1h-бара jc: low пивота j ≤ jc−2
    last = np.nan
    for jc in range(n):
        j = jc - 2
        if j >= 0 and pl[j]:
            last = ll[j]
        val[jc] = last
    gi = ts // H - g.min()
    closes = ((ts + M5) % H == 0)
    jc = np.where(closes, gi, gi - 1)
    out = np.full(len(ts), np.nan)
    ok = jc >= 0
    out[ok] = val[jc[ok]]
    return out


class Side:
    """Массивы монеты в «лонговой» системе для стороны sd."""
    def __init__(self, P, sd):
        s = float(sd)
        self.o = s * P["o"]
        if sd == 1:
            self.h, self.l = P["h"], P["l"]
        else:
            self.h, self.l = -P["l"], -P["h"]
        self.c = s * P["c"]
        self.v = P["v"]
        self.med = P["med"]
        ph, pl = pivots(self.h, self.l, 2)
        self.ph, self.pl = ph, pl
        self.ham, self.eng = candles(self.o, self.h, self.l, self.c)
        self.trail = trail_arr(P["ts"], self.h, self.l)
        # предыдущий пивот-хай для «нисходящего хая»
        prevh = np.full(len(ph), np.nan)
        last = np.nan
        for j in np.flatnonzero(ph):
            prevh[j] = last
            last = self.h[j]
        self.lh = ph & (self.h < prevh)
        self.k1 = np.nan_to_num(self.v >= 2 * self.med).astype(np.bool_) & np.isfinite(self.med)
        a = agg(P["ts"], self.h, self.l, self.c, M15)
        _, pl15 = pivots(a.h.to_numpy(float), a.l.to_numpy(float), 2)
        self.g15p = a.index.to_numpy()[pl15]
        self.l15p = a.l.to_numpy(float)[pl15]


# ---------------------------------------------------------------- цепочка входа (§3), numba
@numba.njit(cache=True)
def _ref(ph, lh, h, jr, i, oldref):
    """Опора слома v1.2: последний свинг-хай с пивотом < jr в 96 барах до jr, подтверждённый к i; тип 1 — lh, 2 — sh (признак).
    oldref (печать, правило v1.1): последний нисходящий хай в 96 барах, иначе последний свинг-хай без ограничения."""
    top = min(jr - 1, i - 2)
    lo = max(jr - LB, 0)
    if not oldref:
        for j in range(top, lo - 1, -1):
            if ph[j]:
                return h[j], (1 if lh[j] else 2)
        return np.nan, 0
    for j in range(top, lo - 1, -1):
        if lh[j]:
            return h[j], 1
    for j in range(top, -1, -1):
        if ph[j]:
            return h[j], 2
    return np.nan, 0


@numba.njit(cache=True)
def chain(o, h, l, c, v, ph, pl, lh, k1, ham, eng, k0, n, restart, oldref):
    """Возвращает массив float64[32] (−1 — нет):
    0 ic, 1 C, 2 Lr при сломе, 3 jr0, 4 cref, 5 сбросов слома, 6 s1, 7 Lr у E1, 8 s2, 9 флаги K (1 K1, 2 K2, 4 K3), 10 прокол HL,
    11 H1 у E2, 12 HL у E2, 13 бар BOS цепочки E2, 14 ушла без нас, 15 s3, 16 Lr стопа E3, 17 s4b, 18 Lr стопа K4b,
    19 Lr у E2, 20 сбросов BOS, 21 H1 у E1, 22 HL у E1, 23 первый ic, 24 первый C, 25 первый Lr при сломе,
    26 мин. low после Т2 до конца окна слома."""
    out = np.full(32, -1.0)
    out[5] = 0; out[20] = 0; out[14] = 0
    lastbar = min(k0 + SIGMAX, n - 2)
    Lr = np.inf; jr = k0
    choch = False; ic = -1; C = np.nan; jr0 = -1
    resetbar = k0
    H1 = -np.inf; jH1 = -1; lowconf = False
    bos_on = False; bos_b = -1; H1b = np.nan; HLb = np.nan
    e1 = False; e2done = False; e3 = False; e4 = False
    t3a = np.full(3, -1); t4a = np.full(3, -1)
    minlow_c = np.inf; jmin_c = -1
    min_win = np.inf
    for i in range(k0, lastbar + 1):
        if not np.isfinite(c[i]):
            continue
        if i <= k0 + WIN - 1 and l[i] < min_win:
            min_win = l[i]
        if not choch:
            if l[i] < Lr:
                Lr = l[i]; jr = i
            dl = k0 + WIN - 1
            if restart:
                dl = min(resetbar + WIN - 1, k0 + SIGMAX)
            if i > dl:
                break
            lvl, typ = _ref(ph, lh, h, jr, i, oldref)
            if typ > 0 and c[i] > lvl:
                choch = True; ic = i; C = lvl; jr0 = jr
                if out[23] < 0:
                    out[23] = ic; out[24] = C; out[25] = Lr
                out[0] = ic; out[1] = C; out[2] = Lr; out[3] = jr0; out[4] = typ
                H1 = -np.inf; jH1 = -1; lowconf = False; bos_on = False
                t3a[:] = -1; t4a[:] = -1
                minlow_c = np.inf; jmin_c = -1
            continue
        # --- после слома
        if c[i] < Lr:
            choch = False; out[5] += 1; resetbar = i
            # v1.2: новый L_r — минимум от k0 до бара сброса с проколами тенью после слома
            if minlow_c < l[i]:
                Lr = minlow_c; jr = jmin_c
            else:
                Lr = l[i]; jr = i
            bos_on = False
            continue
        if l[i] < minlow_c:
            minlow_c = l[i]; jmin_c = i
        mid = (Lr + C) / 2.0
        upper = (h[i] > l[i]) and (c[i] - l[i] >= 0.5 * (h[i] - l[i]))
        kf = (1 if k1[i] else 0) + (2 if eng[i] else 0) + (4 if ham[i] else 0)
        # второй тест: подтверждения
        if not e3:
            for q in range(3):
                t = t3a[q]
                if t >= 0 and 1 <= i - t <= 3 and c[i] > h[t]:
                    e3 = True; out[15] = i; out[16] = min(Lr, minlow_c); break
        if not e4:
            for q in range(3):
                t = t4a[q]
                if t >= 0 and 1 <= i - t <= 3 and c[i] > h[t]:
                    e4 = True; out[17] = i; out[18] = min(Lr, minlow_c); break
        if l[i] <= mid and c[i] >= Lr and upper:
            if not e3 and v[i] < v[jr0] and (h[i] - l[i]) < (h[jr0] - l[jr0]):
                t3a[0] = t3a[1]; t3a[1] = t3a[2]; t3a[2] = i
            if not e4 and c[i] > o[i] and kf > 0:
                t4a[0] = t4a[1]; t4a[1] = t4a[2]; t4a[2] = i
        # BOS и конфирм
        j = i - 2
        if j >= ic and ph[j] and h[j] > H1:
            H1 = h[j]; jH1 = j; lowconf = False
        if jH1 >= 0 and j > jH1 and pl[j]:
            lowconf = True
        if not (e1 and e2done):
            if bos_on:
                if c[i] < HLb:
                    bos_on = False; out[20] += 1
                elif i > bos_b + 24:
                    bos_on = False; e2done = True; out[14] = 1; out[13] = bos_b; out[11] = H1b; out[12] = HLb
                elif l[i] <= H1b and c[i] > o[i] and kf > 0:
                    e2done = True; bos_on = False
                    out[8] = i; out[9] = kf; out[10] = 1.0 if l[i] < HLb else 0.0
                    out[11] = H1b; out[12] = HLb; out[13] = bos_b; out[19] = Lr
            elif jH1 >= 0 and lowconf and c[i] > H1 and i - 1 >= jH1 + 1:
                HL = np.inf
                for q in range(jH1 + 1, i):
                    if l[q] < HL:
                        HL = l[q]
                if HL > Lr:
                    if not e1:
                        e1 = True; out[6] = i; out[7] = Lr; out[21] = H1; out[22] = HL
                    if not e2done:
                        bos_on = True; bos_b = i; H1b = H1; HLb = HL
        if e1 and e2done and e3 and e4:
            break
    if bos_on and not e2done:
        out[13] = bos_b; out[11] = H1b; out[12] = HLb
    out[26] = min_win
    return out


# ---------------------------------------------------------------- ведение (§5), numba
@numba.njit(cache=True)
def simulate(o, h, l, c, fcum, al15, trail, btc, side, e, en, st, fee_in, mode, hold_end, Lr, n):
    """Код 4 — стоп гэпом (открытие за стопом). mode: 0 M0, 1 M-LV 5m, 2 M-LV 15m, 3 M-NR 5m, 4 M-NR 15m, 5 M-H50, 6 M-BTC 100%, 7 M-BTC 50%.
    Возврат float64[8]: 0 R, 1 издержки в R, 2 код (1 стоп, 2 срок, 3 правило, 9 нет данных), 3 бар выхода,
    4 макс. R по максимумам, 5 сработало правило, 6 funding в R, 7 R с потолком +3R."""
    res = np.zeros(8)
    W = en - st
    if not (W > 0) or not np.isfinite(en):
        res[2] = -1
        return res
    a = abs(en)
    frac1 = 0.5 if mode == 5 else 0.10
    r1 = 1.0 if mode == 5 else 1.1
    tp = en + r1 * W
    pos = 1.0; pnl = 0.0; fees = fee_in; fund = 0.0
    stop = st; pend = np.nan; tpd = False; maxh = -np.inf
    fired = 0.0; code = 9.0; xb = -1
    n15 = 0; btc_done = False
    b0 = btc[e] if btc.shape[0] > 0 else np.nan
    end = min(e + HOLD, hold_end, n - 2)
    i = e
    while i <= end:
        if not np.isfinite(c[i]):
            i += 1
            continue
        if np.isfinite(pend):
            stop = pend; pend = np.nan
        if l[i] <= stop:
            px = min(stop, o[i]) if (i > e and np.isfinite(o[i])) else stop
            pnl += pos * (px - en) / a; fees += pos * F_MKT
            fund += pos * side * (fcum[i + 1] - fcum[e]); pos = 0.0
            code = 4.0 if px < stop else 1.0; xb = i
            break
        if (not tpd) and i > e and (h[i] >= tp + PEN * abs(tp) or o[i] >= tp):      # limit_hit бумаги
            q = min(pos, frac1)
            pnl += q * (tp - en) / a; fees += q * F_LIM
            fund += q * side * (fcum[i + 1] - fcum[e]); pos -= q
            tpd = True
            pend = en + BE_OFF * a
        if h[i] > maxh:
            maxh = h[i]
        if tpd:
            cand = trail[i]
            cur = pend if np.isfinite(pend) else stop
            if np.isfinite(cand) and cand > cur and c[i] > cand:
                pend = cand
        if al15[i]:
            n15 += 1
        ex_next = False
        if mode == 1 or mode == 2:
            chk = (mode == 1) or al15[i]
            if chk and maxh < en + W and c[i] < Lr:
                ex_next = True
        elif mode == 3:
            if i == e + 7 and maxh < en + 0.5 * W and c[i] < en:
                ex_next = True
        elif mode == 4:
            if al15[i] and n15 == 8 and maxh < en + 0.5 * W and c[i] < en:
                ex_next = True
        elif (mode == 6 or mode == 7) and not btc_done and np.isfinite(b0) and np.isfinite(btc[i]):
            if side * (btc[i] / b0 - 1.0) <= -0.01:
                btc_done = True; fired = 1.0
                q = pos if mode == 6 else 0.5 * pos
                pnl += q * (c[i] - en) / a; fees += q * F_MKT
                fund += q * side * (fcum[i + 1] - fcum[e]); pos -= q
                if pos <= 1e-12:
                    code = 3.0; xb = i
                    break
        if ex_next:
            k = i + 1
            while k < n - 1 and not np.isfinite(o[k]):
                k += 1
            pnl += pos * (o[k] - en) / a; fees += pos * F_MKT
            fund += pos * side * (fcum[k] - fcum[e]); pos = 0.0
            code = 3.0; xb = k; fired = 1.0
            break
        if i >= e + HOLD or i >= hold_end:
            pnl += pos * (c[i] - en) / a; fees += pos * F_MKT
            fund += pos * side * (fcum[i + 1] - fcum[e]); pos = 0.0
            code = 2.0; xb = i
            break
        i += 1
    Wf = W / a
    res[0] = (pnl - fees - fund) / Wf
    res[1] = (fees + fund) / Wf
    res[2] = code
    res[3] = xb
    res[4] = (maxh - en) / W if np.isfinite(maxh) else 0.0
    res[5] = fired
    res[6] = fund / Wf
    res[7] = min(res[0], 3.0)
    return res


# ---------------------------------------------------------------- проход 1: цепочка и свои сделки
def stop_of(S, P, s, Lr, en, minw):
    """§4: стоп за L_r с буфером; не уже minw; открытие на/под стопом — нет сделки. Возврат (st, ширина сырая, отодвинут)."""
    buf = max(0.002 * abs(Lr), 0.25 * P["atr15"][s]) if np.isfinite(P["atr15"][s]) else 0.002 * abs(Lr)
    st = Lr - buf
    if not np.isfinite(en) or en <= st:
        return np.nan, np.nan, 0
    w = (en - st) / abs(en)
    if w < minw:
        return en - minw * abs(en), w, 1
    return st, w, 0


def nxt(o, i, n):
    k = i + 1
    while k < n - 1 and not np.isfinite(o[k]):
        k += 1
    return k


def swept_flag(S, t1, Lr_win):
    """Снятие: минимум окна слома ниже последнего подтверждённого свинг-лоя 15m (k=2), подтверждённого до Т1."""
    gt1 = t1 // M15
    j = int(np.searchsorted(S.g15p, gt1 - 2)) - 1      # пивот g: подтверждён закрытием бара g+2, то есть g + 2 < gt1
    if j < 0:
        return -1
    return int(Lr_win < S.l15p[j])


def btc_path(ts):
    k = DATA.load5("BTCUSDT").set_index("ts").c
    return k.reindex(ts).to_numpy(float)


def side_run(P, S, sd, g, btc, outcomes):
    rows = []
    n = len(P["ts"])
    ts = P["ts"]
    for r in g.itertuples(index=False):
        L, A, t2 = float(r.L) * sd, float(r.atr1h), int(r.t2)
        row = dict(uid=int(r.uid), vote=0, reason="")
        i2 = int(np.searchsorted(ts, t2))
        if i2 >= n or ts[i2] != t2:
            row["reason"] = "нет 5m-бара Т2"; rows.append(row); continue
        sub = np.arange(i2, min(i2 + 3, n))
        hit = (S.l[sub] < L) & np.isfinite(S.l[sub])
        if not hit.any():
            row["reason"] = "нет k0 в баре Т2"; rows.append(row); continue
        k0 = int(sub[np.argmax(hit)])
        if k0 + VOTE_N >= n:
            row["reason"] = "срок за данными"; rows.append(row); continue
        ch = chain(S.o, S.h, S.l, S.c, S.v, S.ph, S.pl, S.lh, S.k1, S.ham, S.eng, k0, n, False, False)
        chr_ = chain(S.o, S.h, S.l, S.c, S.v, S.ph, S.pl, S.lh, S.k1, S.ham, S.eng, k0, n, True, False)
        cho = chain(S.o, S.h, S.l, S.c, S.v, S.ph, S.pl, S.lh, S.k1, S.ham, S.eng, k0, n, False, True)
        row.update(vote=1, k0=k0, ic=int(ch[0]), C=ch[1], Lr=ch[2], jr0=int(ch[3]), cref=int(ch[4]), n_reset=int(ch[5]),
                   s1=int(ch[6]), s2=int(ch[8]), s2_oldref=int(cho[8]), ic_oldref=int(cho[23]), kf=int(ch[9]), pierce=int(ch[10]), H1=ch[11], HL=ch[12], bos2=int(ch[13]),
                   away=int(ch[14]), s3=int(ch[15]), s4b=int(ch[17]), n_bos_reset=int(ch[20]), s2_restart=int(chr_[8]),
                   ic_first=int(ch[23]), C_first=ch[24], Lr_first=ch[25], A=A, L5=L,
                   swept=swept_flag(S, int(r.t1), ch[26]) if ch[23] >= 0 else -1,
                   kpos=(S.l[int(ch[8])] - ch[12]) / (ch[11] - ch[12]) if ch[8] >= 0 and ch[11] > ch[12] else np.nan)
        lv = {"E1": (ch[6], ch[7], F_MKT), "E2": (ch[8], ch[19], F_MKT), "E3": (ch[15], ch[16], F_MKT),
              "K4b": (ch[17], ch[18], F_MKT), "E2r": (chr_[8], chr_[19], F_MKT), "E2o": (cho[8], cho[19], F_MKT)}
        for nm, (s, Lr, fee) in lv.items():
            s = int(s)
            if s < 0:
                row[f"st_{nm}"] = -1; continue
            e = nxt(S.o, s, n)
            en = S.o[e]
            st, w, wid = stop_of(S, P, s, Lr, en, 0.01)
            row.update({f"e_{nm}": e, f"en_{nm}": en, f"stp_{nm}": st, f"w_{nm}": (en - st) / abs(en) if np.isfinite(st) else np.nan,
                        f"wraw_{nm}": w, f"wid_{nm}": wid, f"LrS_{nm}": Lr, f"st_{nm}": 1 if np.isfinite(st) else 0})
            if outcomes and np.isfinite(st):
                modes = (0, 1, 2, 3, 4, 5, 6, 7) if nm == "E2" else (0,)
                for m in modes:
                    q = simulate(S.o, S.h, S.l, S.c, P["fcum"], P["al15"], S.trail, btc, float(sd), e, en, st, fee, m, n, Lr, n)
                    tag = f"{nm}_m{m}"
                    row.update({f"R_{tag}": q[0], f"cost_{tag}": q[1], f"code_{tag}": q[2], f"fund_{tag}": q[6],
                                f"maxR_{tag}": q[4], f"fired_{tag}": q[5], f"xb_{tag}": q[3]})
                if nm == "E2":   # срок Т2 + 72 ч (печать D1)
                    q = simulate(S.o, S.h, S.l, S.c, P["fcum"], P["al15"], S.trail, btc, float(sd), e, en, st, fee, 0, i2 + 864, Lr, n)
                    row["R_E2_m0_72"] = q[0]
        # «лимитка» на L
        fill = -1
        for j in range(k0, k0 + WIN):
            if np.isfinite(S.l[j]) and S.l[j] <= L - PEN * abs(L):
                fill = j; break
        row["lim_fill"] = fill
        if fill >= 0:
            en = min(L, S.o[fill]) if np.isfinite(S.o[fill]) else L
            st = L - A
            if (en - st) / abs(en) < 0.0067:
                st = en - 0.0067 * abs(en)
            row.update(lim_en=en, lim_w=(en - st) / abs(en))
            if outcomes:
                q = simulate(S.o, S.h, S.l, S.c, P["fcum"], P["al15"], S.trail, btc, float(sd), fill, en, st, F_LIM, 0, n, np.nan, n)
                row.update(R_lim=q[0], cost_lim=q[1], fund_lim=q[6], code_lim=q[2], maxR_lim=q[4])
                q = simulate(S.o, S.h, S.l, S.c, P["fcum"], P["al15"], S.trail, btc, float(sd), fill, en, st, F_LIM, 0, i2 + 864, np.nan, n)
                row["R_lim_72"] = q[0]
        # лимитка на H1 после BOS (печать)
        b = int(ch[13]) if ch[13] >= 0 else int(ch[6])
        if b >= 0:
            H1 = ch[11] if ch[13] >= 0 else ch[21]
            fl = -1
            for j in range(b + 1, min(b + 25, k0 + SIGMAX + 1)):
                if np.isfinite(S.l[j]) and S.l[j] <= H1 - PEN * abs(H1):
                    fl = j; break
            row["h1_fill"] = fl
            if fl >= 0 and outcomes:
                en = min(H1, S.o[fl]) if np.isfinite(S.o[fl]) else H1
                st, w, wid = stop_of(S, P, fl, ch[7], en, 0.0067)
                if np.isfinite(st):
                    q = simulate(S.o, S.h, S.l, S.c, P["fcum"], P["al15"], S.trail, btc, float(sd), fl, en, st, F_LIM, 0, n, np.nan, n)
                    row["R_h1lim"] = q[0]
        rows.append(row)
    return rows


def pass1(args):
    sym, ev, outcomes = args
    P = path5(sym)
    btc = btc_path(P["ts"]) if sym != "BTCUSDT" else np.full(len(P["ts"]), np.nan)
    rows = []
    for sd in (1, -1):
        g = ev[ev.side == sd]
        if not len(g):
            continue
        S = Side(P, sd)
        rows += side_run(P, S, sd, g, btc, outcomes)
    return pd.DataFrame(rows)


def load_events():
    e = pd.read_parquet(EV)
    e = e[e.bad == 0].copy()
    e = e.sort_values(["sym", "side", "t2"], ascending=[True, False, True]).reset_index(drop=True)
    e["uid"] = np.arange(len(e))
    e["day"] = e.t2 // D * D
    e["per"] = np.where(e.t2 < P1_END, "P1", "P2")
    e["month"] = pd.to_datetime(e.t2, unit="ms").dt.strftime("%Y-%m")
    return e


def run_pass1(e, outcomes):
    have = set(f[:-8] for f in os.listdir(os.path.join(DATA.ROOT, "k5")))
    jobs = [(s, g, outcomes) for s, g in e.groupby("sym") if s in have]
    with ProcessPoolExecutor(PROCS) as ex:
        G = pd.concat(list(ex.map(pass1, jobs)), ignore_index=True)
    x = e.drop(columns=["i2"]).merge(G, on="uid", how="left")
    x["vote"] = x.vote.fillna(0).astype(int)
    x.loc[x.reason.isna() & (x.vote == 0), "reason"] = "нет 5m монеты"
    ints = ["k0", "ic", "jr0", "cref", "n_reset", "s1", "s2", "s2_oldref", "ic_oldref", "kf", "pierce", "bos2", "away", "s3", "s4b", "n_bos_reset",
            "s2_restart", "ic_first", "swept", "lim_fill", "h1_fill"]
    ints += [f"{p}_{nm}" for p in ("st", "e", "wid") for nm in ("E1", "E2", "E3", "K4b", "E2r", "E2o")]
    for col in ints:
        if col in x:
            x[col] = x[col].fillna(-1).astype(np.int64)
    return x


# ---------------------------------------------------------------- контроли (генераторы дословно по §6, §7)
def draws(x):
    """Задания контролей: (sym, side, uid_owner, uid_where, kind, seed, entry_bar_signal, width)."""
    v = x[x.vote == 1]
    e2 = v[v.st_E2 == 1]                                 # x уже в порядке тикер ↑, лонг раньше шорта, t2 ↑
    J = []
    pools = {}
    for key, g in v.groupby(["side", "month", "u_main"]):
        pools[key] = g.sort_values(["sym", "t2"])[["uid", "k0", "sym"]].to_numpy()
    psize = []
    for k in range(NSEED):
        gen = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED0, 200 + k])))
        for r in e2.itertuples(index=False):
            pool = pools[(r.side, r.month, r.u_main)]
            nP = len(pool)
            if k == 0:
                psize.append(nP)
            if nP <= 1:
                continue
            idx = gen.integers(0, nP, size=NDRAW)
            tau = int(r.s2) - int(r.k0)
            for q in range(NDRAW):
                while int(pool[idx[q], 0]) == int(r.uid):
                    idx[q] = gen.integers(0, nP)
                f = pool[idx[q]]
                J.append((f[2], int(r.side), int(r.uid), int(f[0]), "K", k, int(f[1]) + tau, float(r.w_E2)))
    for k in range(NSEED):        # прежний контроль (печать)
        gen = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED0, 400 + k])))
        for r in e2.itertuples(index=False):
            for d in gen.integers(0, WIN, size=NDRAW):
                J.append((r.sym, int(r.side), int(r.uid), int(r.uid), "old", k, int(r.k0) + int(d), float(r.w_E2)))
    bos = v[v.bos2 >= 0]
    for k in range(NSEED):        # после BOS (печать)
        gen = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED0, 500 + k])))
        for r in bos.itertuples(index=False):
            w = r.w_E2 if r.st_E2 == 1 else r.w_E1
            for d in gen.integers(0, WIN, size=NDRAW):
                J.append((r.sym, int(r.side), int(r.uid), int(r.uid), "bos", k, int(r.bos2) + 1 + int(d), float(w)))
    for k in range(NSEED):        # без отбора (печать)
        gen = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED0, 300 + k])))
        for r in v.itertuples(index=False):
            w = r.w_E2 if r.st_E2 == 1 else (r.w_E1 if r.st_E1 == 1 else 0.01)
            for d in gen.integers(0, WIN, size=NDRAW):
                J.append((r.sym, int(r.side), int(r.uid), int(r.uid), "all", k, int(r.k0) + int(d), float(w)))
    J = pd.DataFrame(J, columns=["sym", "side", "owner", "where", "kind", "seed", "sig", "w"])
    return J, psize


def pass2(args):
    sym, jobs = args
    P = path5(sym)
    n = len(P["ts"])
    out = np.full(len(jobs), np.nan)
    cost = np.full(len(jobs), np.nan)
    code = np.full(len(jobs), np.nan)
    for sd in (1, -1):
        m = np.flatnonzero(jobs.side.to_numpy() == sd)
        if not len(m):
            continue
        S = Side(P, sd)
        empty = np.zeros(0)
        sig, w = jobs.sig.to_numpy()[m], jobs.w.to_numpy()[m]
        for t, s, ww in zip(m, sig, w):
            e = nxt(S.o, s, n)
            en = S.o[e]
            q = simulate(S.o, S.h, S.l, S.c, P["fcum"], P["al15"], S.trail, empty, float(sd), e, en, en - ww * abs(en), F_MKT, 0, n, np.nan, n)
            out[t], cost[t], code[t] = q[0], q[1], q[2]
    return jobs.assign(R=out, cost=cost, code=code)


# ---------------------------------------------------------------- статистика
def series(df, col):
    u = df.groupby(["sym", "side", "day"])[col].mean().reset_index()
    return u.groupby("day")[col].mean().sort_index()


def stat(df, col):
    df = df[np.isfinite(df[col])]
    if len(df) < 3:
        return dict(n=int(len(df)))
    s = series(df, col)
    t = nw_t(s.to_numpy(), LAG)
    return dict(n=int(len(df)), days=int(len(s)), est=float(df[col].mean()), est_daily=float(s.mean()), t=float(t),
                p=float(stats.norm.sf(t)) if np.isfinite(t) else None)


def stat_month(df, col):
    df = df[np.isfinite(df[col])]
    m = df.groupby("month")[col].mean()
    if len(m) < 3:
        return dict(months=int(len(m)))
    t = float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m))))
    return dict(months=int(len(m)), est=float(m.mean()), t=t, p=float(stats.t.sf(t, len(m) - 1)))


def d1(g, ce, cl, low=False):
    """H-LT1-1 v1.1: z = E2 − f·Лимитка на касание, f = сделок E2 / сделок лимитки в выборке; порог 0.05·(сделок E2/касаний).
    Для строки «без издержек > 0.15R» такие сделки исключаются (касание с исключённой сделкой выпадает)."""
    g = g.copy()
    if low:
        g = g[np.isfinite(g[ce]) & np.isfinite(g[cl])]
        ne, nl = int(((g.st_E2 == 1)).sum()), int((g.lim_fill >= 0).sum())
    else:
        ne, nl = int((g.st_E2 == 1).sum()), int((g.lim_fill >= 0).sum())
    if ne == 0 or nl == 0:
        return dict(n=int(len(g)))
    f = ne / nl
    g["_z"] = g[ce].fillna(0.0) - f * g[cl].fillna(0.0)
    r = stat(g, "_z")
    r.update(f=f, n_e2=ne, n_lim=nl, threshold=0.05 * ne / len(g),
             per_trade_e2=float(g.loc[g.st_E2 == 1, ce].mean()), per_trade_lim=float(g.loc[g.lim_fill >= 0, cl].mean()))
    return r


def top3(df, col):
    v = df[col].dropna().sort_values(ascending=False)
    return dict(sum=float(v.sum()), top3=float(v.head(3).sum()), n=int(len(v)))


# ---------------------------------------------------------------- шаги до исходов
def pre():
    head = gates()
    e = load_events()
    x = run_pass1(e, False)
    os.makedirs(OUT, exist_ok=True)
    x.to_parquet(os.path.join(OUT, "lt1_geometry.parquet"), index=False)
    J, psize = draws(x)
    res = dict(head=head, events=int(len(x)), vote=int(x.vote.sum()), reasons=x[x.vote == 0].reason.value_counts().to_dict())
    v = x[x.vote == 1]
    rows = {}
    for nm, m in (("all", np.ones(len(v), bool)), ("u_main_P1", (v.u_main == 1) & (v.per == "P1")),
                  ("u_main_P2", (v.u_main == 1) & (v.per == "P2")), ("d_univ_P1", (v.d_univ == 1) & (v.per == "P1"))):
        g = v[m]
        q = lambda s: s.quantile([.1, .25, .5, .75, .9]).round(4).tolist() if len(s.dropna()) else []
        R = dict(events=int(len(g)), days=int(g.day.nunique()), units=int(g.groupby(["sym", "side", "day"]).ngroups),
                 choch_in_window=float((g.ic_first >= 0).mean()), choch_resets_share=float((g.n_reset > 0).mean()),
                 choch_ref=g[g.ic_first >= 0].cref.value_counts().to_dict(),
                 bos_e1=int((g.s1 >= 0).sum()), bos_resets_share=float((g.n_bos_reset > 0).mean()),
                 e2_signals=int((g.s2 >= 0).sum()), went_away=int((g.away == 1).sum()),
                 e3=int((g.s3 >= 0).sum()), k4b=int((g.s4b >= 0).sum()), e2_restart=int((g.s2_restart >= 0).sum()), e2_oldref=int((g.s2_oldref >= 0).sum()),
                 choch_oldref_in_window=float((g.ic_oldref >= 0).mean()),
                 swept=g[g.ic_first >= 0].swept.value_counts().to_dict(),
                 C_minus_Lr_atr=q(((g.C_first - g.Lr_first) / g.A)[g.ic_first >= 0]),
                 Lr_below_L_atr=q(((g.L5 - g.Lr_first) / g.A)[g.ic_first >= 0]),
                 lim_fill_share=float((g.lim_fill >= 0).mean()), lim_w_pct=q(g.lim_w * 100))
        for nm2 in ("E1", "E2", "E3", "K4b"):
            ok = g[f"st_{nm2}"] == 1
            R[f"trades_{nm2}"] = int(ok.sum())
            R[f"no_trade_gap_{nm2}"] = int((g[f"st_{nm2}"] == 0).sum())
            R[f"stop_pct_{nm2}"] = q(g.loc[ok, f"w_{nm2}"] * 100)
            R[f"stop_raw_pct_{nm2}"] = q(g.loc[ok, f"wraw_{nm2}"] * 100)
            R[f"widened_share_{nm2}"] = float(g.loc[ok, f"wid_{nm2}"].mean()) if ok.any() else None
            R[f"minutes_k0_to_entry_{nm2}"] = q((g.loc[ok, f"e_{nm2}"] - g.loc[ok, "k0"]) * 5)
        e2 = g[g.st_E2 == 1]
        R["e2_days"] = int(e2.day.nunique())
        R["K_flags"] = dict(K1=float((e2.kf & 1 > 0).mean()), K2=float((e2.kf & 2 > 0).mean()), K3=float((e2.kf & 4 > 0).mean()),
                            two_plus=float((((e2.kf & 1) > 0).astype(int) + ((e2.kf & 2) > 0).astype(int) + ((e2.kf & 4) > 0).astype(int) >= 2).mean()),
                            pierce_HL=float(e2.pierce.mean())) if len(e2) else {}
        R["ret_zone"] = dict(ret_break=float((e2.kpos >= 2 / 3).mean()), ret_origin=float((e2.kpos <= 1 / 3).mean())) if len(e2) else {}
        R["A2_share_e2"] = float((e2.A2 == 1).mean()) if len(e2) else None
        rows[nm] = R
    res["rows"] = rows
    m = rows["u_main_P1"]
    res["low_data_gate"] = dict(e2_trades=m["trades_E2"], days=m["e2_days"], threshold="≥500 сделок и ≥150 дней",
                                enough=bool(m["trades_E2"] >= 500 and m["e2_days"] >= 150))
    res["control_pool_size"] = dict(q=np.quantile(psize, [0, .1, .5, .9]).tolist() if psize else [], single=int(sum(p <= 1 for p in psize)))
    res["control_jobs"] = J.groupby("kind").size().to_dict()
    fn = os.path.join(OUT, "lt1_pre.json")
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# ---------------------------------------------------------------- исходы
def run():
    head = gates(run=True)
    t0 = dt.datetime.now(dt.timezone.utc).isoformat()
    print("код:", head, "старт", t0, flush=True)
    e = load_events()
    x = run_pass1(e, True)
    J, psize = draws(x)
    with ProcessPoolExecutor(PROCS) as ex:
        CJ = pd.concat(list(ex.map(pass2, [(s, g.reset_index(drop=True)) for s, g in J.groupby("sym")])), ignore_index=True)
    v = x[x.vote == 1].copy()
    tag = (f"_synth{SYNTH}" + (f"p{os.environ['LT1_PERM']}" if os.environ.get("LT1_PERM") else "")) if SYNTH else ""
    os.makedirs(OUT, exist_ok=True)
    v.to_parquet(os.path.join(OUT, f"lt1_trades{tag}.parquet"), index=False)
    CJ.to_parquet(os.path.join(OUT, f"lt1_controls{tag}.parquet"), index=False)
    z = lambda col: v[col].fillna(0.0) if col in v else pd.Series(0.0, index=v.index)
    has2 = v.st_E2 == 1
    cap = lambda s: np.minimum(s, 3.0)
    v["D1t"] = z("R_E2_m0") - z("R_lim")                      # прежний D1 на касание — печать
    v["D1t_72"] = z("R_E2_m0_72") - z("R_lim_72")
    hi1 = (z("cost_E2_m0") > 0.15) | (z("cost_lim") > 0.15)
    v["_e2"], v["_lm"] = z("R_E2_m0"), z("R_lim")
    v["_e2c"], v["_lmc"] = cap(z("R_E2_m0")), cap(z("R_lim"))
    v["_e2l"] = np.where(z("cost_E2_m0") > 0.15, np.nan, z("R_E2_m0"))
    v["_lml"] = np.where(z("cost_lim") > 0.15, np.nan, z("R_lim"))
    v["_n2"] = (v.st_E2 == 1).astype(float)
    v["_nl"] = (v.lim_fill >= 0).astype(float)
    v["D3"] = np.where(has2, v.get("R_E2_m1", np.nan) - v.get("R_E2_m0", np.nan), np.nan)
    v["D3_cap"] = np.where(has2, cap(v.get("R_E2_m1", np.nan)) - cap(v.get("R_E2_m0", np.nan)), np.nan)
    v["D3_low"] = np.where(has2 & (z("cost_E2_m0") <= 0.15) & (z("cost_E2_m1") <= 0.15), v.D3, np.nan)
    # контроли: среднее пяти на сделку и зерно
    K = CJ.groupby(["kind", "seed", "owner"]).agg(R=("R", "mean"), Rc=("R", lambda s: np.minimum(s, 3).mean()),
                                                   hic=("cost", lambda s: (s > 0.15).any())).reset_index()
    for k in range(NSEED):
        kk = K[(K.kind == "K") & (K.seed == k)].set_index("owner")
        v[f"D2_{k}"] = np.where(has2, v.R_E2_m0 - v.uid.map(kk.R), np.nan)
        v[f"D2cap_{k}"] = np.where(has2, cap(v.R_E2_m0) - v.uid.map(kk.Rc), np.nan)
        v[f"D2low_{k}"] = np.where(has2 & (z("cost_E2_m0") <= 0.15) & ~v.uid.map(kk.hic).fillna(True).astype(bool), v[f"D2_{k}"], np.nan)
        for kind in ("old", "bos", "all"):
            kk = K[(K.kind == kind) & (K.seed == k)].set_index("owner")
            base = v.R_E2_m0 if kind == "old" else z("R_E2_m0")
            v[f"C_{kind}_{k}"] = np.where(v.uid.isin(kk.index), base - v.uid.map(kk.R), np.nan)
    v.to_parquet(os.path.join(OUT, f"lt1_trades{tag}.parquet"), index=False)
    rows = dict(u_main_P1=(v.u_main == 1) & (v.per == "P1"), u_main_P2=(v.u_main == 1) & (v.per == "P2"),
                d_univ_P1=(v.d_univ == 1) & (v.per == "P1"), d_univ_P2=(v.d_univ == 1) & (v.per == "P2"))
    HR = {}
    for nm, m in rows.items():
        g = v[m]
        R = dict(D1=d1(g, "_e2", "_lm"), D1_cap=d1(g, "_e2c", "_lmc"), D1_low=d1(g, "_e2l", "_lml", low=True),
                 D1_per_touch=stat(g, "D1t"), D1_per_touch_72=stat(g, "D1t_72"),
                 D3=stat(g, "D3"), D3_cap=stat(g, "D3_cap"), D3_low=stat(g, "D3_low"),
                 D2=[stat(g, f"D2_{k}") for k in range(NSEED)], D2_month=[stat_month(g, f"D2_{k}") for k in range(NSEED)],
                 D2_cap=[stat(g, f"D2cap_{k}") for k in range(NSEED)], D2_low=[stat(g, f"D2low_{k}") for k in range(NSEED)])
        for kind in ("old", "bos", "all"):
            R[f"C_{kind}"] = [stat(g, f"C_{kind}_{k}") for k in range(NSEED)]
        books = {}
        for col in [c for c in g.columns if c.startswith("R_")]:
            books[col] = dict(per_touch=stat(g.assign(_z=g[col].fillna(0.0)), "_z"), per_trade=stat(g, col), tails=top3(g, col))
        R["books"] = books
        e2 = g[g.st_E2 == 1]
        if len(e2):
            R["funding_R_per_trade_E2"] = float(e2.fund_E2_m0.mean())
            R["cost_gt015_share_E2"] = float((e2.cost_E2_m0 > 0.15).mean())
            R["lv_cut_tails"] = int(((e2.fired_E2_m1 == 1) & (e2.R_E2_m0 >= 3)).sum())
            R["gap_stop_share_E2"] = float((e2.code_E2_m0 == 4).mean())
            kk = CJ[(CJ.kind == "K") & CJ.owner.isin(e2.uid)]
            R["gap_stop_share_K"] = float((kk.code == 4).mean()) if len(kk) else None
            R["gap_stop_share_lim"] = float((g.loc[g.lim_fill >= 0, "code_lim"] == 4).mean())
            cls = (e2.kf & 1 > 0).astype(int) + (e2.kf & 2 > 0).astype(int) + (e2.kf & 4 > 0).astype(int)
            R["class_A_E2"] = stat(e2[cls >= 2], "R_E2_m0")
            R["class_B_E2_one_flag"] = stat(e2[cls == 1], "R_E2_m0")
            R["E2_A2_slide"] = stat(e2[e2.A2 == 1], "R_E2_m0")
        HR[nm] = R
    g = v[rows["u_main_P1"]]
    e2 = g[g.st_E2 == 1]
    HR["cuts_u_main_P1_E2"] = dict(
        side={int(s_): stat(e2[e2.side == s_], "R_E2_m0") for s_ in (1, -1)},
        year={int(y): stat(e2[pd.to_datetime(e2.t2, unit="ms").dt.year == y], "R_E2_m0") for y in (2021, 2022, 2023)},
        swept={int(s_): stat(e2[e2.swept == s_], "R_E2_m0") for s_ in (0, 1)},
        choch_ref={int(s_): stat(e2[e2.cref == s_], "R_E2_m0") for s_ in (1, 2)},
        window_serega=dict(in_=stat(e2[((e2.t2 % D) / H >= 2) & ((e2.t2 % D) / H < 14)], "R_E2_m0"),
                           out=stat(e2[((e2.t2 % D) / H < 2) | ((e2.t2 % D) / H >= 14)], "R_E2_m0")),
        pierce_HL={int(s_): stat(e2[e2.pierce == s_], "R_E2_m0") for s_ in (0, 1)},
        widened={int(s_): stat(e2[e2.wid_E2 == s_], "R_E2_m0") for s_ in (0, 1)})
    res = dict(record=REC, record_sha256=REC_SHA, ledger="PR-20261208-03cddd77", head=head, synthetic=SYNTH, started_utc=t0,
               events_vote=int(len(v)), rows=HR)
    # слова
    m, p2, du = HR["u_main_P1"], HR["u_main_P2"], HR["d_univ_P1"]
    pos = lambda d: (d.get("est") is not None) and d["est"] > 0
    lo = lambda d: min(d.get("est", -9), d.get("est_daily", -9))     # порог — по строгому из двух средних
    ne2, nd = int(len(e2)), int(e2.day.nunique())
    low = not (ne2 >= 500 and nd >= 150)
    c1 = (lo(m["D1"]) >= m["D1"].get("threshold", 9) and (m["D1"].get("t") or -9) > 3, pos(p2["D1"]) and pos(du["D1"]),
          pos(m["D1_cap"]) and pos(m["D1_low"]))
    c2 = (all(lo(d) >= 0.05 and (d.get("t") or -9) > 3 for d in m["D2"]) and
          all((d.get("t") or -9) > 3 for d in m["D2_month"]),
          all(pos(d) for d in p2["D2"]) and all(pos(d) for d in du["D2"]),
          all(pos(d) for d in m["D2_cap"]) and all(pos(d) for d in m["D2_low"]))
    c3 = (lo(m["D3"]) >= 0.05 and (m["D3"].get("t") or -9) > 3, pos(p2["D3"]) and pos(du["D3"]),
          pos(m["D3_cap"]) and pos(m["D3_low"]))
    e2b, e2b2 = m["books"]["R_E2_m0"]["per_trade"], p2["books"]["R_E2_m0"]["per_trade"]
    minus = (e2b.get("est") or -9) <= 0
    w = lambda c: "не знаем (мало данных)" if low else (("прошло по записи" + (" — лучшая из минусовых (правилом входа не становится)" if minus else ""))
                                                        if all(c) else "не прошло")
    words = {"H-LT1-1": w(c1), "H-LT1-2": w(c2), "H-LT1-3": w(c3)}
    res["conditions"] = {"H-LT1-1": list(c1), "H-LT1-2": list(c2), "H-LT1-3": list(c3), "low_data": low, "e2_trades": ne2, "e2_days": nd}
    res["words"] = words
    res["level1"] = bool((e2b.get("t") or -9) > 2 and (e2b2.get("t") or -9) > 2 and words["H-LT1-2"].startswith("прошло по записи"))
    res["E2_book_per_trade"] = dict(u_main_P1=e2b, u_main_P2=e2b2)
    ps = sorted([(m["D1"].get("p") or 1), max((d.get("p") or 1) for d in m["D2"]), (m["D3"].get("p") or 1)])
    res["holm_p_sorted"] = ps
    res["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    fn = os.path.join(OUT, f"lt1_result{tag}.json")
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(dict(words=words, conditions=res["conditions"]), ensure_ascii=False, default=str))
    print("записано", fn)


# ---------------------------------------------------------------- тест M0 против paper/sim.py
def test_m0():
    """20 путей: синтетическая сделка на реальной 5m-монете; ведение paper/sim.py (simulate с V06_EXIT) против simulate() здесь.
    Сравниваются бар выхода и доходность до издержек (у бумаги свои комиссии/funding — сверяются отдельно)."""
    sys.path.insert(0, "/mnt/project-files/paper")
    raise SystemExit("тест M0 — см. own/test_lt1_m0.py")


if __name__ == "__main__":
    {"pre": pre, "run": run, "test_m0": test_m0}[sys.argv[1]]()
