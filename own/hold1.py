"""HOLD1 — «пересидеть» при ясном направлении (запись phase-plan-2026-12-03/11-prereg-HOLD1-v1.0.md, sha256 f6fb08ff…).

    python3 -m own.hold1 pre                       # до исходов: тест обрезки d_liq_up, число входов, пропуски
    HOLD1_SYNTH=<seed> python3 -m own.hold1 run    # проверка кода: 15m-путь заменён перемешанными приращениями
    HOLD1_RUN=journal python3 -m own.hold1 run     # реальные исходы: после строки trials_ledger и не раньше 05.12 12:00 BKK

Прочтения исполнителя (exec/30, Н1–Н8) и ответы автора v2 (exec/33-author-answers-v2.md, sha256 6faac528…;
заменяет exec/31), до исходов:
- Контекст C (лонг): rt30_prev строки E = +1 и d_ema200_dist BTCUSDT строки E−1 > 0.05; шорт зеркально.
- Монета, строка E−1: d_univ = 1 (главная строка), d_struct = сторона.
- ATR (Н1 v2): d_atr_pct панели (сборка 03.12 16:25) = Wilder-среднее TR_t / close_{t−1} (features.atr_pct в main) —
  не совпадает ни с ATR14 Уайлдера / close, ни с простым средним (проверка atr_check, журнал до исходов), поэтому
  ATR14 считается здесь: дневные бары UTC из 15m, TR, классический Уайлдер (затравка — среднее 14 TR).
- Магнит (Н2): уровень = close E−1 · (1 + d_liq_up · d_atr_pct) (шорт: 1 − d_liq_dn · d_atr_pct) — так панель
  хранит расстояние (panel/daily.py: (up − cs) / a, a = d_atr_pct · cs); расстояние для «от 1 до 4» = (уровень − close)/ATR14.
  Цель = уровень, лимитка, исполнена только при high > цели.
- Вход по open первой 15m-свечи дня E. Пропуск: 2 ATR > 20% open; нет 15m-свечи на 00:00 E.
  Open E на цели или за ней (v2): сделка открывается и сразу закрывается по open с издержками входа и выхода
  (код 3): в H1 и H2 у сигналов и розыгрышей одинаково, в H3 не идёт (отдельная печать, как выходы по сроку).
- Стопы 2 ATR (главный) и 1 ATR (сравнение) от open E; касание = стоп; гэп за стоп = выход по open;
  стоп и цель в одной свече = стоп. Срок (v2): выход по close последней 15m-свечи дня E+29 (до E + 30 суток).
  Данные кончаются 30.11.2026 23:45: сделка, не дошедшая до срока, закрывается по последнему close (код 2).
- Издержки: тейкер 0.07%/сторона (вход, стоп, срок), мейкер 0.02% (цель), funding строго внутри удержания.
- Одна сделка на монету: новый вход ≥ 10 дней после прежнего входа и не раньше выхода прежней (по 2 ATR).
- Случайные входы (v2): 5 на сигнал без возврата, монета из d_univ = 1 на E−1 кроме монеты сигнала, зерно 20261204;
  негодный (2 ATR > 20%, нет 15m-свечи 00:00 E, нет ATR) заменяется следующим из того же потока; порог 20% и для них.
- Зачёт (v2, Н4): гипотеза пройдена, только если проходит на главной строке (d_univ) и на второй (входы главной
  строки с u_main = 1 на E−1 и их розыгрыши); расходятся — «не пройдено, строки расходятся».
- Единица — день E; ψ на календаре 01.01.2021–30.11.2026, NW лаг 35; рядом t кластеров по эпизодам rt30.
"""
import json, math, os, sys, hashlib, zlib, datetime as dt
import numpy as np, pandas as pd
from numba import njit
from scipy import stats
from . import common as K
from .rv1 import load15, load_fund
from panel import nb

PP = "/mnt/project-files/reports/phase-plan-2026-12-03"
REC = f"{PP}/11-prereg-HOLD1-v1.0.md"
REC_SHA = "f6fb08ff"            # префикс; полный sha256 проверяется в run()
ANS = f"{PP}/exec/33-author-answers-v2.md"
ANS_SHA = "6faac528fced93a8bc24f65b2f457cced147712166af864594d4194d8545171e"
MAP = f"{PP}/map-v1.0/btc-regime-days-v1.0.csv"
MAP_SHA = "2f5644350991f028e589d91804e611cc1819b15854594db939e3144944d99228"
LEDGER = "/mnt/project-files/paper/out/trials_ledger.csv"
OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out") + "/hold1"
RUN_FROM = dt.datetime(2026, 12, 5, 5, 0, tzinfo=dt.timezone.utc)
CUT_MS = int(pd.Timestamp("2026-12-01", tz="UTC").value // 10**6)     # закрытый период не читается
D0, D1 = "2021-01-01", "2026-11-30"
DAY = 86_400_000
BAR = 900_000
HOLD_MS = 30 * DAY
LAG = 35
NRAND = 5
SEED = 20261204
EMA_MIN = 0.05
STOP_K, SHORT_K = 2.0, 1.0
MAXSTOP = 0.20
SPACING = 10
LEV, MMR = 3.0, 0.02


def sha(fn):
    return hashlib.sha256(open(fn, "rb").read()).hexdigest()


# ---------------------------------------------------------------- признаки (всё по закрытию E−1)
def load_panel():
    cols = ["close", "d_atr_pct", "d_liq_up", "d_liq_dn", "d_struct", "d_univ", "d_ema200_dist", "d_btc_ema200_dist", "d_btc_struct_W",
            "d_turnover_med30"]
    t = K.load_daily(cols)                       # без TradFi; u_main = топ-40 (OWN_UNIV по умолчанию)
    return t


def load_map():
    m = pd.read_csv(MAP, parse_dates=["date"]).set_index("date")
    m["ep_prev"] = m.rt30_episode.shift(1)
    return m


def wilder_atr(h, l, c, n=14):
    pc = np.roll(c, 1)
    pc[0] = np.nan
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    out = np.full(len(c), np.nan)
    if len(c) < n:
        return out
    a = float(np.mean(tr[:n]))
    out[n - 1] = a
    for i in range(n, len(c)):
        a = (a * (n - 1) + tr[i]) / n
        out[i] = a
    return out


def daily_bars(sym):
    k = load15(sym)
    k = k[(k.index < CUT_MS) & k.c.notna()]
    return k.groupby(k.index // DAY * DAY).agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))


def own_atr(t):
    """ATR14 Уайлдера в цене на дневных барах UTC из 15m, для монет, бывавших в d_univ или u_main."""
    syms = t.loc[(t.d_univ == 1) | (t.u_main == 1), "sym"].unique()
    parts = []
    for s_ in syms:
        try:
            d = daily_bars(s_)
        except Exception:
            continue
        a = wilder_atr(*(d[x].to_numpy(float) for x in "hlc"))
        parts.append(pd.DataFrame({"sym": s_, "date": pd.to_datetime(d.index, unit="ms"), "atr14": a}))
    return pd.concat(parts, ignore_index=True)


def features(t, m):
    """Строка = монета × день E (признаки строки E−1). Колонки по сторонам."""
    btc = t[t.sym == "BTCUSDT"].set_index("date")["d_ema200_dist"]
    f = t.copy()
    f["E"] = f["date"] + pd.Timedelta(days=1)
    f = f[(f.E >= D0) & (f.E <= D1)]
    f["btc_ema"] = btc.reindex(f.date).to_numpy()                       # строка BTCUSDT за E−1
    for lb in ("rt30_prev", "rt45_prev", "ep_prev"):
        f[lb] = m[lb].reindex(f.E).to_numpy()                           # строка E: режим на закрытии E−1
    A = own_atr(t)
    f = f.merge(A, on=["sym", "date"], how="left")
    f["atr_rel"] = f["atr14"] / f["close"]                                 # ATR14 E−1 / close E−1
    lvl_up = f.close * (1 + f.d_liq_up * f.d_atr_pct)
    lvl_dn = f.close * (1 - f.d_liq_dn * f.d_atr_pct)
    f["dist_up"] = (lvl_up - f.close) / f.atr14
    f["dist_dn"] = (f.close - lvl_dn) / f.atr14
    return f.reset_index(drop=True)


def ctx(f, side, label="rt30_prev", ema=True):
    c = f[label] == side
    if ema:
        c &= (side * f.btc_ema) > EMA_MIN
    return c.fillna(False).to_numpy()


def candidates(f, side, context, univ="d_univ", magnet=True, maxstop=True):
    """Кандидаты по признакам (до 15m): контекст, монета, магнит. Возвращает DataFrame."""
    u = (f[univ] == 1).to_numpy()
    st = (f.d_struct == side).to_numpy()
    dist = (f.dist_up if side == 1 else f.dist_dn).to_numpy(float)
    ok = context & u & st & np.isfinite(f.atr_rel.to_numpy(float)) & (f.atr_rel.to_numpy(float) > 0)
    if magnet:
        ok &= (dist >= 1) & (dist <= 4)
    c = f[ok].copy()
    c["side"] = side
    c["dist"] = dist[ok] if magnet else np.nan
    c["magnet"] = magnet
    c["maxstop"] = maxstop
    return c


# ---------------------------------------------------------------- 15m
class Path:
    def __init__(self, sym, synth=None):
        k = load15(sym)
        k = k[k.index < CUT_MS]
        self.t = k.index.to_numpy(np.int64)
        o, h, l, c = (k[x].to_numpy(float) for x in "ohlc")
        if synth is not None:
            o, h, l, c = shuffled(o, h, l, c, int(synth) * 100_003 + zlib.crc32(sym.encode()) % 100_000)
        self.o, self.h, self.l, self.c = o, h, l, c
        f = load_fund(sym)
        self.no_fund = f is None
        if f is None:
            self.ft = np.arange(self.t[0], self.t[-1], 8 * 3_600_000, dtype=np.int64)
            self.fr = np.full(len(self.ft), 0.0001)
        else:
            self.ft, self.fr = f.index.to_numpy(np.int64), f.to_numpy(float)
            m = self.ft < CUT_MS
            self.ft, self.fr = self.ft[m], self.fr[m]

    def j_at(self, ms):
        j = int(np.searchsorted(self.t, ms))
        return j if j < len(self.t) and self.t[j] == ms else -1

    def fund(self, a, b):
        m = (self.ft > a) & (self.ft < b)
        return float(self.fr[m].sum())


def shuffled(o, h, l, c, seed):
    """Синтетика для проверки кода: приращения close перемешаны, тени — свои у каждой свечи. Связь с признаками убита."""
    rng = np.random.default_rng(seed)
    ok = np.isfinite(o) & np.isfinite(c) & (o > 0) & (c > 0)
    r = np.log(c[ok] / o[ok])
    uh = np.log(h[ok] / np.maximum(o[ok], c[ok]))
    ul = np.log(np.minimum(o[ok], c[ok]) / l[ok])
    p = rng.permutation(len(r))
    r, uh, ul = r[p], uh[p], ul[p]
    n = len(o)
    o2, c2, h2, l2 = (np.full(n, np.nan) for _ in range(4))
    px = float(o[ok][0]) if ok.any() else 1.0
    q = 0
    for j in range(n):
        if not ok[j]:
            continue
        o2[j] = px
        c2[j] = px * math.exp(r[q])
        h2[j] = max(o2[j], c2[j]) * math.exp(uh[q])
        l2[j] = min(o2[j], c2[j]) * math.exp(-ul[q])
        px = c2[j]
        q += 1
    return o2, h2, l2, c2


@njit(cache=True)
def walk(o, h, l, c, j0, j_end, d, stop, target, atr):
    """→ (exit_px, j_exit, code, mae_atr, bars_below_1atr, j_last_below_1atr).
    code 1 цель (high > цели, лимитка не лучше цели), −1 стоп (касание; гэп — по open), 0 срок, 2 конец данных.
    Стоп проверяется раньше цели: оба в одной свече = стоп."""
    e = o[j0]
    mae = 0.0
    below = 0
    jlb = -1
    for j in range(j0, j_end):
        if np.isnan(o[j]):
            continue
        adv = (e - l[j]) / atr if d == 1 else (h[j] - e) / atr
        if adv > mae:
            mae = adv
        if adv >= 1.0:
            below += 1
            jlb = j
        if d == 1:
            if o[j] <= stop:
                return o[j], j, -1, mae, below, jlb
            if l[j] <= stop:
                return stop, j, -1, mae, below, jlb
            if not np.isnan(target) and h[j] > target:
                return target, j, 1, mae, below, jlb
        else:
            if o[j] >= stop:
                return o[j], j, -1, mae, below, jlb
            if h[j] >= stop:
                return stop, j, -1, mae, below, jlb
            if not np.isnan(target) and l[j] < target:
                return target, j, 1, mae, below, jlb
    jj = j_end - 1
    while jj > j0 and np.isnan(c[jj]):
        jj -= 1
    return c[jj], jj, 0, mae, below, jlb


def trade(P, j0, d, k_stop, atr, target):
    e = P.o[j0]
    stop = e - d * k_stop * atr
    t_in = int(P.t[j0])
    if d * (e - target) >= 0:                             # v2: open на цели или за ней — открыть и сразу закрыть
        risk = abs(e - stop) / e
        cost = 2 * K.COST_SIDE
        return dict(R=-cost / risk, R_g=0.0, cost_R=cost / risk, fund_R=0.0, code=3, t_in=t_in, t_out=t_in,
                    mae_atr=0.0, days_below_1atr=0.0, recov_days=np.nan, beyond_liq=False, stop_rel=risk)
    j_end = int(np.searchsorted(P.t, t_in + HOLD_MS))     # свечи дней E … E+29
    px, jx, code, mae, below, jlb = walk(P.o, P.h, P.l, P.c, j0, j_end, d, stop, target, atr)
    if code == 0 and t_in + HOLD_MS > int(P.t[-1]) + BAR:
        code = 2                                          # данные кончились до срока (30.11.2026 или делистинг)
    t_out = int(P.t[jx]) + (BAR if code in (0, 2) else 0)
    fs = P.fund(t_in, t_out)
    risk = abs(e - stop) / e
    gross = d * (px / e - 1)
    cost = K.COST_SIDE + (K.COST_MAKER if code == 1 else K.COST_SIDE)
    net = gross - cost - d * fs
    liq = e * (1 - d * (1 / LEV - MMR))
    return dict(R=net / risk, R_g=gross / risk, cost_R=cost / risk, fund_R=-d * fs / risk, code=int(code),
                t_in=t_in, t_out=t_out, mae_atr=float(mae), days_below_1atr=below / 96,
                recov_days=((int(P.t[jlb]) - t_in) / DAY if jlb >= 0 else np.nan),
                beyond_liq=bool(code == -1 and d * (px - liq) < 0), stop_rel=risk)


class Cache:
    def __init__(self, synth):
        self.synth, self.d = synth, {}

    def get(self, sym):
        if sym not in self.d:
            try:
                self.d[sym] = Path(sym, self.synth)
            except Exception:
                self.d[sym] = None
        return self.d[sym]


def prepare(C, r, side, synth, target_dist=None):
    """Вход по open дня E (без пути). Возвращает (P, j0, atr, target, dist, None) или (None, …, причина пропуска)."""
    P = C.get(r.sym)
    if P is None:
        return None, None, None, None, None, "нет 15m"
    E_ms = int(pd.Timestamp(r.E).value // 10**6)
    j0 = P.j_at(E_ms)
    if j0 < 0 or not np.isfinite(P.o[j0]):
        return None, None, None, None, None, "нет 15m-свечи 00:00 E"
    e = P.o[j0]
    base = e if synth is not None else r.close            # синтетика: уровень цены свой, привязка к open
    atr = r.atr_rel * base
    dist = r.dist if target_dist is None else target_dist
    if dist != dist:
        target = e + side * STOP_K * atr                    # печать «без магнита»: цель = 1 × аварийный стоп
    else:
        target = base + side * dist * atr
    if not (atr > 0):
        return None, None, None, None, None, "нет ATR"
    if getattr(r, "maxstop", True) and STOP_K * atr / e > MAXSTOP:
        return None, None, None, None, None, "стоп > 20%"
    return P, j0, atr, target, dist, None


def setup_trade(C, r, side, synth, target_dist=None, simulate=True):
    """Возвращает (dict, None) или (None, причина пропуска). simulate=False — только вход (до исходов)."""
    P, j0, atr, target, dist, why = prepare(C, r, side, synth, target_dist)
    if why:
        return None, why
    e = P.o[j0]
    out = dict(sym=r.sym, E=pd.Timestamp(r.E), side=side, dist=dist, atr_rel=atr / e, T_rel=abs(target - e) / e,
               D_rel=STOP_K * atr / e, no_fund=bool(P.no_fund), open_beyond=bool(side * (e - target) >= 0))
    if not simulate:
        return out, None
    far = trade(P, j0, side, STOP_K, atr, target)
    near = trade(P, j0, side, SHORT_K, atr, target)
    out.update(R_far=far["R"], R_near=near["R"], code_far=far["code"], code_near=near["code"],
               t_out=far["t_out"], R_far_g=far["R_g"], cost_far=far["cost_R"], fund_far=far["fund_R"],
               mae_atr=far["mae_atr"], days_below_1atr=far["days_below_1atr"], recov_days=far["recov_days"],
               beyond_liq=far["beyond_liq"])
    return out, None


def build(C, cand, synth, spacing=True, simulate=True):
    """Сделки по кандидатам с правилом «одна сделка на монету». Пропуски считаются до правила интервала.
    simulate=False (до исходов): интервал только «10 дней от прежнего входа» — выход прежней сделки ещё не известен."""
    rows, skips = [], {}
    cand = cand.sort_values(["E", "sym"])
    last = {}
    for r in cand.itertuples(index=False):
        E_ms = int(pd.Timestamp(r.E).value // 10**6)
        if spacing and r.sym in last:
            pe, pout = last[r.sym]
            if E_ms < pe + SPACING * DAY or E_ms < pout:
                skips["интервал"] = skips.get("интервал", 0) + 1
                continue
        x, why = setup_trade(C, r, r.side, synth, simulate=simulate)
        if x is None:
            skips[why] = skips.get(why, 0) + 1
            continue
        x.update(ep=r.ep_prev, u_main=int(r.u_main), turnover=r.d_turnover_med30, btc_W=r.d_btc_struct_W,
                 date_prev=r.date)
        rows.append(x)
        last[r.sym] = (E_ms, x.get("t_out", 0))
    return pd.DataFrame(rows), skips


def random_entries(C, f, T, synth, simulate=True):
    """v2: 5 розыгрышей на сигнал без возврата; негодный заменяется следующим из того же потока зерна.
    Сигналы идут в порядке (E, сторона, монета); поток один на весь прогон."""
    rng = np.random.default_rng(SEED)
    fu = f[f.d_univ == 1]
    pool = {d: g for d, g in fu.groupby("E")}
    T = T.sort_values(["E", "side", "sym"]).reset_index(drop=True)
    R, skips = [], {}
    repl, short_pool, none_valid = 0, 0, 0
    for i, s in T.iterrows():
        g = pool.get(s.E)
        g = g[g.sym != s.sym].reset_index(drop=True) if g is not None else None
        left = list(range(len(g))) if g is not None else []
        got = 0
        while got < NRAND and left:
            k = left.pop(int(rng.integers(len(left))))
            r = g.iloc[k].copy()
            r["maxstop"] = True
            x, why = setup_trade(C, r, s.side, synth, target_dist=s.dist, simulate=simulate)
            if x is None:
                skips[why] = skips.get(why, 0) + 1
                repl += 1
                continue
            x.update(sig=i, draw=got, sig_sym=s.sym, u_main_sig=int(s.u_main))
            R.append(x)
            got += 1
        short_pool += int(got < NRAND)
        none_valid += int(got == 0)
    info = dict(invalid_replaced=repl, by_reason=skips, signals_fewer_than_5=short_pool, signals_without_valid=none_valid)
    return T, pd.DataFrame(R), info


# ---------------------------------------------------------------- статистика: ψ на календаре, как PH1
def calendar(per="all"):
    if per == "P1":
        return pd.date_range(D0, "2023-12-31")
    if per == "P2":
        return pd.date_range("2024-01-01", D1)
    return pd.date_range(D0, D1)


def day_series(df, col):
    return df.groupby("E")[col].mean()


def est(x, cal, episodes=None):
    """Среднее дневных средних; ψ на календаре, NW лаг 35; t кластеров по эпизодам рядом."""
    x = x[x.index.isin(cal)].dropna()
    N, n = len(cal), len(x)
    if n < 3:
        return dict(est=float(x.mean()) if n else None, se=None, t=None, n_days=n, mde=None)
    xm = float(x.mean())
    psi = np.zeros(N)
    psi[cal.get_indexer(x.index)] = (N / n) * (x.to_numpy() - xm)
    v = psi @ psi / N
    for k in range(1, min(LAG, N - 1) + 1):
        v += 2 * (1 - k / (LAG + 1)) * (psi[k:] @ psi[:-k]) / N
    se = math.sqrt(v / N) if v > 0 else float("nan")
    out = dict(est=xm, se=se, t=xm / se if se == se and se > 0 else None, n_days=n, mde=3.84 * se if se == se else None)
    if episodes is not None:
        ep = episodes.reindex(cal).to_numpy()
        ok = ~pd.isna(ep)
        sums = pd.Series(psi[ok]).groupby(ep[ok]).sum()
        sec = math.sqrt(float(sums @ sums)) / N
        out["t_cluster_ep"] = xm / sec if sec > 0 else None
    return out


def se_only(x, cal):
    e = est(x, cal)
    return dict(se=e["se"], mde=e["mde"], n_days=e["n_days"])


def by_period(x, episodes):
    return {p: est(x, calendar(p), episodes if p == "all" else None) for p in ("all", "P1", "P2")}


def h3_series(T):
    z = T[T.code_far.isin([1, -1])].copy()
    z["y"] = (z.code_far == 1).astype(float) - z.D_rel / (z.T_rel + z.D_rel)
    return z


def holm2(t_long, t_short):
    """Holm по двум сторонам (прочтение исполнителя, вопрос автору): уровень = односторонний p при t = 3."""
    a = stats.norm.sf(3.0)
    ps = {k: (stats.norm.sf(t) if t is not None else 1.0) for k, t in (("long", t_long), ("short", t_short))}
    order = sorted(ps, key=ps.get)
    out, ok = {}, True
    for i, k in enumerate(order):
        thr = a / (2 - i)
        ok = ok and ps[k] <= thr
        out[k] = dict(p=ps[k], threshold=thr, pass_holm=bool(ok))
    return out


def summarize(T, m, col="R_far"):
    if not len(T):
        return dict(n=0)
    x = day_series(T, col)
    eps = m["ep_prev"]
    r = dict(n=int(len(T)), n_days=int(T.E.nunique()), mean_trade=float(T[col].mean()), by_period=by_period(x, eps))
    return r


def portfolio(T, X=0.03, slots=1):
    """Печать: X = 3% на сделку, не больше `slots` позиций; кандидаты дня — по d_turnover_med30 (прочтение)."""
    T = T.sort_values(["E", "turnover"], ascending=[True, False])
    open_until, pnl, picked = [], {}, []
    for E, g in T.groupby("E", sort=True):
        E_ms = int(E.value // 10**6)
        open_until = [u for u in open_until if u > E_ms]
        for r in g.itertuples(index=False):
            if len(open_until) >= slots:
                break
            open_until.append(r.t_out)
            d = pd.to_datetime(r.t_out, unit="ms").normalize()
            pnl[d] = pnl.get(d, 0.0) + X * r.R_far
            picked.append(r)
    s = pd.Series(pnl).sort_index()
    M = K.monthly(s)
    P = pd.DataFrame(picked)
    streak, cur = 0, 0
    for v in P.sort_values("t_out").R_far if len(P) else []:
        cur = cur + 1 if v < 0 else 0
        streak = max(streak, cur)
    out = dict(X=X, slots=slots, n_trades=int(len(P)), total_pct=float(100 * s.sum()) if len(s) else 0.0,
               max_dd_pct=100 * K.max_dd(s.to_numpy()) if len(s) else None,
               worst_month_pct=float(M.pnl_pct.min()) if len(M) else None,
               share_months_below_m10=float((M.pnl_pct < -10).mean()) if len(M) else None,
               share_months_below_m15=float((M.pnl_pct < -15).mean()) if len(M) else None,
               n_emergency_stops=int((P.code_far == -1).sum()) if len(P) else 0, longest_losing_streak=int(streak),
               summary=K.monthly_summary(M), months=M.to_dict("records"))
    return out


# ---------------------------------------------------------------- до исходов
def truncation_test(f, n_sym=40, n_cut=15, seed=7):
    """d_liq_up/d_liq_dn на дне t не меняется от добавления будущих дней: дневные бары из 15m, nb.unswept на
    полном ряду и на обрезанном по t. Плюс сверка уровня с панелью (close·(1 + d_liq·d_atr_pct))."""
    rng = np.random.default_rng(seed)
    syms = [s for s in f.sym.unique() if s != "BTCUSDT"]
    syms = list(rng.choice(syms, size=min(n_sym, len(syms)), replace=False)) + ["BTCUSDT"]
    bad, cmp, n = 0, [], 0
    for s in syms:
        try:
            k = load15(s)
        except Exception:
            continue
        k = k[k.index < CUT_MS]
        d = k.groupby(k.index // DAY * DAY).agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
        h, l, c = (d[x].to_numpy(float) for x in "hlc")
        up, dn = nb.unswept(h, l, c, 2, 365)
        for i in rng.integers(30, len(d), size=min(n_cut, max(len(d) - 30, 0))):
            u2, d2 = nb.unswept(h[:i + 1], l[:i + 1], c[:i + 1], 2, 365)
            for a_, b_ in ((up[i], u2[i]), (dn[i], d2[i])):
                n += 1
                if not ((np.isnan(a_) and np.isnan(b_)) or a_ == b_):
                    bad += 1
        p = f[f.sym == s].set_index("date")
        lvl = p.close * (1 + p.d_liq_up * p.d_atr_pct)
        mine = pd.Series(up, index=pd.to_datetime(d.index, unit="ms")).reindex(lvl.index)
        both = lvl.notna() & mine.notna()
        if both.any():
            cmp.append(float((np.abs(lvl[both] / mine[both] - 1) < 1e-6).mean()))
    return dict(symbols=len(syms), checks=n, mismatches=bad, passed=bad == 0,
                panel_level_match_share_median=float(np.median(cmp)) if cmp else None,
                panel_level_match_share_min=float(np.min(cmp)) if cmp else None)


def atr_check(f):
    """Н1 (v2): d_atr_pct против ATR14/close (Уайлдер и простое среднее TR) на BTCUSDT и четырёх первых по алфавиту
    монетах с d_univ = 1 на 01.01.2024, все дни. Дневные бары — из 15m (UTC). Совпадение до 1e-6."""
    E0 = pd.Timestamp("2024-01-02")                         # строка E = 02.01 несёт признаки 01.01
    u = sorted(f[(f.E == E0) & (f.d_univ == 1) & (f.sym != "BTCUSDT")].sym.unique())[:4]
    out = {}
    for s_ in ["BTCUSDT"] + u:
        k = load15(s_)
        k = k[k.index < CUT_MS]
        d = k.groupby(k.index // DAY * DAY).agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
        h, l, c = (d[x].to_numpy(float) for x in "hlc")
        pc = np.roll(c, 1); pc[0] = np.nan
        tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
        wil = pd.Series(tr).ewm(alpha=1 / 14, min_periods=14, ignore_na=True).mean().to_numpy() / c
        wcl = wilder_atr(h, l, c) / c
        sma = pd.Series(tr).rolling(14).mean().to_numpy() / c
        pcx = np.where(np.isfinite(pc), pc, c)
        apct = pd.Series(tr / pcx).ewm(alpha=1 / 14, min_periods=14, ignore_na=True).mean().to_numpy()
        p = f[f.sym == s_].set_index("date")["d_atr_pct"]
        idx = pd.to_datetime(d.index, unit="ms")
        V = {k_: pd.Series(v_, idx).reindex(p.index) for k_, v_ in
             (("wilder_ewm", wil), ("wilder_classic", wcl), ("sma", sma), ("tr_over_prev_close_ewm", apct))}
        ok = p.notna()
        for v_ in V.values():
            ok &= v_.notna()
        out[s_] = dict(days=int(ok.sum()), **{f"{k_}_match": float((np.abs(p[ok] - v_[ok]) < 1e-6).mean()) for k_, v_ in V.items()})
    allw = all(min(v["wilder_ewm_match"], 1) == 1.0 or v["wilder_classic_match"] == 1.0 for v in out.values())
    alls = all(v["sma_match"] == 1.0 for v in out.values())
    out["verdict"] = ("d_atr_pct = ATR14 Уайлдера / close: берётся d_atr_pct" if allw else
                      "d_atr_pct = простое среднее TR14 / close: берётся d_atr_pct" if alls else
                      "не совпадает ни с одним: ATR14 Уайлдера считать самим")
    return out


def pre(synth=None):
    """До исходов: только признаки и цены открытия E. Путь 15m не читается."""
    t = load_panel()
    m = load_map()
    f = features(t, m)
    res = {"record": REC, "answers": ANS, "stage": "до исходов (признаки и open E, путь не читается)"}
    res["H1_atr_check"] = atr_check(f)
    res["H2_liq_unit"] = ("d_liq_up = (уровень − close)/a, a = d_atr_pct·close (сборка панели, main panel/daily.py) → "
                          "уровень = close·(1 + d_liq_up·d_atr_pct); сверка с nb.unswept на барах из 15m — truncation.panel_level_match")
    res["truncation"] = truncation_test(f)
    btc = t[t.sym == "BTCUSDT"].set_index("date")["d_ema200_dist"]
    x = t[["date", "d_btc_ema200_dist"]].dropna()
    res["H3_btc_ema_mismatch_rows"] = int((np.abs(x.d_btc_ema200_dist.to_numpy() - btc.reindex(x.date).to_numpy()) > 1e-12).sum())
    C = Cache(synth)
    for side, nm in ((1, "long"), (-1, "short")):
        cx = ctx(f, side)
        res[f"context_days_{nm}"] = int(f.loc[cx, "E"].nunique())
        cand = candidates(f, side, cx)
        T_pre, sk = build(C, cand, synth, simulate=False)
        _, Rr, info = random_entries(C, f, T_pre, synth, simulate=False) if len(T_pre) else (None, pd.DataFrame(), {})
        yr = pd.to_datetime(cand.E).dt.year
        stop_wide = (STOP_K * cand.atr_rel > MAXSTOP)        # по close E−1 (до open E): ориентир
        res[nm] = dict(candidates=int(len(cand)),
                       entries_upper_bound_10d_rule_only=int(len(T_pre)),
                       note="точное число входов зависит от выхода прежней сделки (исход) — печатается первой строкой прогона",
                       entry_days=int(T_pre.E.nunique()) if len(T_pre) else 0,
                       entries_u_main=int(T_pre.u_main.sum()) if len(T_pre) else 0, skips=sk,
                       open_beyond_target_signals=int(T_pre.open_beyond.sum()) if len(T_pre) else 0,
                       open_beyond_target_draws=int(Rr.open_beyond.sum()) if len(Rr) else 0,
                       draws_valid=int(len(Rr)), draws_info=info,
                       stop_wide_by_year={int(y): int(v) for y, v in stop_wide.groupby(yr).sum().items()},
                       stop_wide_by_episode={str(int(e)): int(v) for e, v in stop_wide.groupby(cand.ep_prev).sum().items() if v},
                       entries_by_year={int(y): int(v) for y, v in pd.to_datetime(T_pre.E).dt.year.value_counts().sort_index().items()} if len(T_pre) else {})
    return res


# ---------------------------------------------------------------- исходы
def hyp_block(T, Rr, m):
    if not len(T):
        return dict(n=0)
    eps = m["ep_prev"]
    H1 = by_period(day_series(T, "R_far"), eps)
    H2 = by_period(day_series(T.dropna(subset=["pair"]), "pair"), eps) if "pair" in T else None
    z = h3_series(T)
    H3 = by_period(day_series(z, "y"), eps)
    return dict(H1=H1, H2=H2, H3=H3, n=int(len(T)), n_days=int(T.E.nunique()),
                H3_counts=dict(target=int((T.code_far == 1).sum()), stop=int((T.code_far == -1).sum()),
                               time=int((T.code_far == 0).sum()), end_of_data=int((T.code_far == 2).sum()),
                               open_beyond_target=int((T.code_far == 3).sum()),
                               hit_share=float((z.code_far == 1).mean()) if len(z) else None,
                               breakeven_share_mean=float((z.D_rel / (z.T_rel + z.D_rel)).mean()) if len(z) else None),
                time_exits_R=float(T.loc[T.code_far == 0, "R_far"].mean()) if (T.code_far == 0).any() else None,
                end_of_data_R=float(T.loc[T.code_far == 2, "R_far"].mean()) if (T.code_far == 2).any() else None,
                near_stop=summarize(T, m, "R_near"), random_far=summarize(Rr, m, "R_far") if len(Rr) else None,
                random_near=summarize(Rr, m, "R_near") if len(Rr) else None)


def verdict(h_, H, hb):
    if not h_ or not h_.get("all"):
        return dict(word="нет входов")
    a = h_["all"]
    t_ = a.get("t")
    ok = t_ is not None and t_ > 3 and (a.get("est") or 0) > 0
    if H == "H1":
        ok = ok and all((h_[p].get("est") or 0) > 0 for p in ("P1", "P2"))
    se = a.get("se")
    up95 = a["est"] + 1.645 * se if se else None
    if ok and hb["pass_holm"]:
        w = "прошла"
    elif ok:
        w = "t > 3, но не прошла Holm по двум сторонам"
    elif up95 is not None and up95 < 0:
        w = "явный минус"
    else:
        w = "не знаем"
    w0 = "прошла" if ok else ("явный минус" if up95 is not None and up95 < 0 else "не знаем")
    return dict(word=w, word_no_holm=w0, t=t_, est=a.get("est"), up95=up95, holm=hb)


DROP2 = {}


def ledger_ok():
    if not os.path.exists(LEDGER):
        return False
    s = open(LEDGER, encoding="utf-8").read()
    return REC_SHA in s and "HOLD1" in s


def run():
    synth = os.environ.get("HOLD1_SYNTH")
    h = sha(REC)
    assert h.startswith(REC_SHA), "запись HOLD1 изменена после заморозки"
    assert sha(ANS).startswith(ANS_SHA), "ответы автора изменены"
    assert sha(MAP) == MAP_SHA, "метка режима изменена"
    if synth is None:
        assert os.environ.get("HOLD1_RUN") == "journal", "исходы только после строки журнала: HOLD1_RUN=journal"
        assert dt.datetime.now(dt.timezone.utc) >= RUN_FROM, "записи недели 50: не раньше 05.12 12:00 BKK"
        assert ledger_ok(), "нет строки HOLD1 в trials_ledger с sha256 записи — вносится до первой свечи"
    os.makedirs(OUT, exist_ok=True)
    tag = f"_synth{synth}" if synth is not None else ""
    t = load_panel()
    m = load_map()
    f = features(t, m)
    C = Cache(synth)
    eps = m["ep_prev"]
    cal = calendar()
    res = {"mode": "synthetic" if synth is not None else "real", "record_sha256": h, "answers_sha_prefix": ANS_SHA,
           "map_sha256": MAP_SHA, "hypotheses_in_count": 6,
           "header": ["Зачёт: t_main > 3 (NW 35 по ψ на календаре); H1 ещё и плюс в P1 и P2; Holm по двум сторонам "
                      "внутри гипотезы — прочтение исполнителя (holm2, строгое), см. exec/34.",
                      "R = потолок потери X на сделку; короткий стоп — та же X, позиция вдвое больше.",
                      "Случайные входы без правила интервала, 5 без возврата, негодный заменяется (v2).",
                      "Зачёт по двум строкам: d_univ и u_main (v2 Н4).",
                      "ATR не панельный (панель хранит среднее Уайлдера от TR/close прошлого дня), расстояние до магнита "
                      "и стопы пересчитаны: ATR14 Уайлдера на дневных барах UTC из 15m. Тень берёт этот расчёт, не d_atr_pct."]}
    main, rnd = {}, {}
    for side, nm in ((1, "long"), (-1, "short")):
        T, sk = build(C, candidates(f, side, ctx(f, side)), synth)
        T, Rr, skr = random_entries(C, f, T, synth) if len(T) else (T, pd.DataFrame(), {})
        if os.environ.get("HOLD1_DROP_CODE2") == "1" and len(T):
            # штаб 05.12 (правило п. 1): сделки без настоящего выхода — код 2 (данные кончились до срока, выход по
            # последнему close 30.11) — вне строки; сделка сигнала и розыгрыши убираются по отдельности, день остаётся.
            # code_near = 2 влечёт code_far = 2 (тот же путь, стоп шире), поэтому фильтр по code_far.
            DROP2[nm] = dict(signals=int((T.code_far == 2).sum()), draws=int((Rr.code_far == 2).sum()) if len(Rr) else 0)
            T = T[T.code_far != 2]
            Rr = Rr[Rr.code_far != 2] if len(Rr) else Rr
        if len(T):
            T["u_main"] = T["u_main"].astype(int)
        main[nm], rnd[nm] = T, Rr
        # первая строка: число входов и различимый эффект по разбросу, до средних
        pr = dict(entries=int(len(T)), entry_days=int(T.E.nunique()) if len(T) else 0,
                  entries_u_main=int(T.u_main.sum()) if len(T) else 0, skips=sk, random_info=skr,
                  random_valid=int(len(Rr)),
                  open_beyond_target=dict(signals=int(T.open_beyond.sum()) if len(T) else 0,
                                          draws=int(Rr.open_beyond.sum()) if len(Rr) else 0))
        if len(T) and len(Rr):
            T["diff"] = T.R_far - T.R_near
            Rr["diff"] = Rr.R_far - Rr.R_near
            rm = Rr.groupby("sig")["diff"].mean()
            T["pair"] = T["diff"] - rm.reindex(T.index).to_numpy()
            pr["H1_se_mde"] = se_only(day_series(T, "R_far"), cal)
            pr["H2_se_mde"] = se_only(day_series(T.dropna(subset=["pair"]), "pair"), cal)
            pr["H2_signals_without_valid_draw"] = int(T.pair.isna().sum())
        res.setdefault("first_line", {})[nm] = pr
    json.dump(res, open(f"{OUT}/hold1_first_line{tag}.json", "w"), ensure_ascii=False, indent=1, default=str)
    # ----- гипотезы: главная строка (d_univ) и вторая (те же входы с u_main = 1 на E−1, их розыгрыши), v2 Н4
    # прочтения конца данных (до первой свечи, exec/34): A — сделка, не дошедшая до срока к 30.11, закрыта по последнему
    # close; B — без сигналов, чей срок выходит за 30.11 (E + 30 суток > 01.12), и их розыгрышей. Зачёт — по худшему.
    cut_E = pd.Timestamp(CUT_MS, unit="ms") - pd.Timedelta(days=30)
    rows = {}
    for rd in ("A", "B"):
        for rw in ("d_univ", "u_main"):
            rows[(rw, rd)] = {}
            for nm in main:
                T, Rr = main[nm], rnd[nm]
                if not len(T):
                    rows[(rw, rd)][nm] = (T, Rr)
                    continue
                keep = T.index
                if rw == "u_main":
                    keep = keep[T.loc[keep, "u_main"] == 1]
                if rd == "B":
                    keep = keep[T.loc[keep, "E"] <= cut_E]
                rows[(rw, rd)][nm] = (T.loc[keep], Rr[Rr.sig.isin(keep)] if len(Rr) else Rr)
    hyp = {f"{rw}_{rd}": {nm: hyp_block(*rows[(rw, rd)][nm], m) for nm in main} for (rw, rd) in rows}
    res["hypotheses"] = hyp
    res["header"].append("Строки зачёта: d_univ и u_main (v2 Н4); прочтения конца данных A (закрыть по последнему close "
                         "30.11) и B (без входов позже 31.10.2026) — зачёт по худшему (v2 «Общее»), см. exec/34.")
    # ----- вердикты: по каждой строке и прочтению, затем вместе
    V = {}
    for key in hyp:
        V[key] = {}
        for H in ("H1", "H2", "H3"):
            tl = hyp[key]["long"].get(H, {}).get("all", {}).get("t") if hyp[key]["long"].get("n") else None
            ts = hyp[key]["short"].get(H, {}).get("all", {}).get("t") if hyp[key]["short"].get("n") else None
            hb = holm2(tl, ts)
            for nm in ("long", "short"):
                V[key][f"{H}_{nm}"] = verdict(hyp[key][nm].get(H), H, hb[nm])
    fin = {}
    for k in V["d_univ_A"]:
        w = {key: V[key][k]["word"] for key in V}
        ws = set(w.values())
        if len(ws) == 1:
            fin[k] = ws.pop()
            continue
        by_row = {rw: {w[f"{rw}_A"], w[f"{rw}_B"]} for rw in ("d_univ", "u_main")}
        if "прошла" in ws:
            fin[k] = ("не пройдено, строки расходятся" if by_row["d_univ"] != by_row["u_main"]
                      else "не знаем (прочтения конца данных расходятся)")
        else:
            fin[k] = "не знаем (строки или прочтения расходятся)"
    res["verdicts_by_row"] = V
    res["verdicts"] = fin
    # штаб 05.12 п. 3: строка без Holm (шапка записи «внутри записи Holm не считается») — печать; слово по строгой (с Holm)
    fin0 = {}
    for k in V["d_univ_A"]:
        ws = {V[key][k].get("word_no_holm", V[key][k]["word"]) for key in V}
        fin0[k] = ws.pop() if len(ws) == 1 else "не знаем (строки или прочтения расходятся)"
    res["verdicts_no_holm_print"] = fin0
    res["header"].append("Две строки слова (штаб 05.12 п. 3): «verdicts» — с Holm по двум сторонам (§3), по ней «прошло по "
                         "записи»; «verdicts_no_holm_print» — без Holm (шапка записи), печать.")
    # ----- обязательная печать
    P = {}
    for side, nm in ((1, "long"), (-1, "short")):
        T = main[nm]
        cx = ctx(f, side)
        Tout, _ = build(C, candidates(f, side, ~cx & (f.btc_ema.notna().to_numpy())), synth)
        P[f"{nm}_out_of_context"] = summarize(Tout, m)
        if len(T) and len(Tout):
            a_, b_ = day_series(T, "R_far"), day_series(Tout, "R_far")
            e1, e2 = est(a_, cal), est(b_, cal)
            P[f"{nm}_in_minus_out"] = dict(est=(e1["est"] or 0) - (e2["est"] or 0))
        Tnm, _ = build(C, candidates(f, side, cx, magnet=False), synth)
        P[f"{nm}_no_magnet_target_1x_stop"] = summarize(Tnm, m)
        P[f"{nm}_strict_btc_weekly"] = summarize(T[T.btc_W == side], m) if len(T) else None
        Tr45, _ = build(C, candidates(f, side, ctx(f, side, "rt45_prev")), synth)
        P[f"{nm}_rt45_prev"] = summarize(Tr45, m)
        Tne, _ = build(C, candidates(f, side, ctx(f, side, ema=False)), synth)
        P[f"{nm}_no_ema200"] = summarize(Tne, m)
        Tum, _ = build(C, candidates(f, side, cx, univ="u_main"), synth)
        P[f"{nm}_u_main_as_universe"] = summarize(Tum, m)
        c_ = candidates(f, side, cx, maxstop=False)
        Tns, _ = build(C, c_, synth)
        P[f"{nm}_no_20pct_cap"] = summarize(Tns, m)
        if len(T):
            P[f"{nm}_by_year"] = {int(y): dict(n=int(len(g)), mean=float(g.R_far.mean()), mean_near=float(g.R_near.mean()))
                                  for y, g in T.groupby(T.E.dt.year)}
            st = T[T.code_far == -1]
            P[f"{nm}_emergency_stop_loss_in_X"] = dict(n=int(len(st)), max=float(-st.R_far.min()) if len(st) else None,
                                                     p99=float(np.percentile(-st.R_far, 99)) if len(st) else None,
                                                     beyond_liq_3x=int(st.beyond_liq.sum()))
            w = T[(T.mae_atr >= 1) & (T.R_far > 0)]
            P[f"{nm}_days_deeper_1atr_then_profit"] = dict(n=int(len(w)), share_of_all=float(len(w) / len(T)),
                                                          days_below_median=float(w.days_below_1atr.median()) if len(w) else None,
                                                          days_below_p90=float(w.days_below_1atr.quantile(0.9)) if len(w) else None,
                                                          recov_days_median=float(w.recov_days.median()) if len(w) else None)
            P[f"{nm}_no_fund_history_trades"] = int(T.no_fund.sum())
    if len(rnd["long"]) or len(rnd["short"]):
        P["random_in_context_alone"] = {nm: (summarize(rnd[nm], m) if len(rnd[nm]) else None) for nm in ("long", "short")}
    both = pd.concat([main[nm] for nm in ("long", "short") if len(main[nm])], ignore_index=True)
    if len(both):
        P["portfolio_X3_one"] = portfolio(both, 0.03, 1)
        P["portfolio_X3_three"] = portfolio(both, 0.03, 3)
    res["prints"] = P
    res["drop_code2"] = dict(on=os.environ.get("HOLD1_DROP_CODE2") == "1", removed=DROP2)
    for nm in ("long", "short"):
        if len(main[nm]):
            main[nm].to_csv(f"{OUT}/hold1_trades_{nm}{tag}.csv", index=False)
        if len(rnd[nm]):
            rnd[nm].to_csv(f"{OUT}/hold1_random_{nm}{tag}.csv", index=False)
    fn = f"{OUT}/hold1_result{tag}.json"
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=str)
    print(fn)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "pre":
        r = pre()
        os.makedirs(OUT, exist_ok=True)
        json.dump(r, open(f"{OUT}/hold1_pre.json", "w"), ensure_ascii=False, indent=1, default=str)
        print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    elif sys.argv[1] == "run":
        run()
