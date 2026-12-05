"""BNC1 «отскок внутри тренда вниз» — исполнитель (запись reports/phase-plan-2026-12-03/12-prereg-BNC1-v1.0.md, sha256 7cfad3dd…).

    python3 own/bnc1.py pre                     # события, уровни, корзины, счёт — без исходов (сверка с bnc1/ автора)
    BNC1_SYNTH=1 python3 own/bnc1.py run        # синтетика: R_net заменён шумом, путь перемешан — проверка кода
    BNC1_RUN=journal python3 own/bnc1.py run    # прогон (вс 06.12 после PH1/HOLD1; строка журнала PR-20261205-0d90f5ed)

Код панели и AP1 — из main (рабочая копия /home/user/tp-main @46f4d08: panel/custom.py, panel/nb.py, studies/ap1/),
поэтому файл запускается как скрипт, а не модулем own (иначе подхватится panel ветки).

Прочтения исполнителя (записаны до исходов; где текст молчит — общее правило штаба 05.12 п. 1–5):
- Зона «не старше 30 суток» — как в AP1: от подтверждения t_conf (t_conf + 30 сут > закрытия бара).
- «Не тронута до бара Т3 включительно» — первое касание зоны (t2 в ap1_zones) позже открытия бара Т3 или его нет.
- К-а: «не ближе 8 баров к Т3 события (а) той же монеты» — |бар − Т3| ≥ 8 баров для ЛЮБОЙ реакции лонг с Т3 этой монеты
  (bad = 0, has_t3 = 1, любой режим): исключаем больше, а не меньше. Попытка с исключённым баром, пустым баром, без ATR,
  без уровня или с запасом < 1 — неудачная; до 20 попыток на розыгрыш.
- Зерно 20261205: отдельные генераторы с этим зерном для К-а `u_main`, К-а `d_univ`, К-в и для каждой ветки плацебо;
  события идут в порядке (монета, Т3).
- Вселенная дня E (К-а, плацебо) — как колонка AP1: топ-40 / d_univ по строке дня E − 1 (day_active = E).
- Цензура: (а) — код −9 `custom`-пути (делистинг до срока — код 2, выход по последнему close, в зачёте, как в custom);
  (в) — ветка B0 из ap1_out без изменений (там срок за данными — NaN при любом делистинге).
- «Проход» цели: high ≥ цель · 1.0002 («не меньше 0.02%» — граница входит), исполнение по цене цели.
- (б): ряд — дни, где есть единица «глубоко» или «мелко» (главное); печать — все дни с единицами (б); слово по строгой.
- (в), строка d_univ: сделки (а) строки d_univ как источник уровней и d_univ = 1 у события.
"""
import os, sys, json, hashlib, subprocess, math, warnings, datetime as dt
warnings.filterwarnings("ignore", category=RuntimeWarning)

TPM = "/home/user/tp-main"
sys.path.insert(0, TPM)
sys.path.insert(0, os.path.join(TPM, "studies", "ap1"))
import numpy as np, pandas as pd
from numba import njit
from scipy import stats
from panel.custom import bar_path          # noqa: E402  (panel из main)
from panel import nb                       # noqa: E402
from panel.factory import nw_t             # noqa: E402
import ap1_core as A                       # noqa: E402
import ap1_out as AO                       # noqa: E402

PARQ = "/mnt/project-files/data/panel"
CDIR = "/mnt/project-files/sprint-2026-12-04/c/"
REC = "/mnt/project-files/reports/phase-plan-2026-12-03/12-prereg-BNC1-v1.0.md"
REC_SHA = "7cfad3dd428ed5080ca05951093e04e3d615e66afeb916e95fbeee9d1432923d"
EV_SHA = "b1269b1ddde52eea68c60c1d91bf9ab26cd2dfdba5b6c09a9ecb532c0a8c0860"
ZN_SHA = "ed0421229ba94c14b62b4e9587f834399a558f3a1f25072e84dafb886c3e5797"
MAP = "/mnt/project-files/reports/phase-plan-2026-12-03/map-v1.0/btc-regime-days-v1.0.csv"
MAP_SHA = "2f5644350991f028e589d91804e611cc1819b15854594db939e3144944d99228"
PRJ = "/mnt/project-files/data/panel/ledger/prereg/PR-20261205-0d90f5ed.json"
OUT = "/mnt/project-files/reports/strategies-2026-12-03/out/bnc1"
M15, H, D = A.M15, A.H, A.D
HZ = 288
SEED = 20261205
NDRAW, NTRY = 5, 20
F_MKT, F_LIM = 0.0005 + 0.0002, 0.0002
CUT1, CUT2 = -0.388820, -0.200840
LAG = 8
P1_END = pd.Timestamp("2023-12-31", tz="UTC").value // 10**6 + D
SYNTH = bool(os.environ.get("BNC1_SYNTH"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def gates(run=False):
    assert sha(REC) == REC_SHA, "запись BNC1 изменилась"
    assert sha(CDIR + "ap1_events.parquet") == EV_SHA, "ap1_events не тот"
    assert sha(CDIR + "ap1_zones.parquet") == ZN_SHA, "ap1_zones не тот"
    assert sha(MAP) == MAP_SHA, "карта режима не та"
    head = subprocess.check_output(["git", "-C", TPM, "rev-parse", "--short", "HEAD"]).decode().strip()
    assert head == "46f4d08", f"main в {TPM} не 46f4d08 ({head})"
    if run and not SYNTH:
        assert os.environ.get("BNC1_RUN") == "journal", "прогон только с BNC1_RUN=journal"
        j = json.load(open(PRJ))
        assert j["spec"]["record_sha256"] == REC_SHA, "строка журнала не про эту запись"
    return head


# ---------------------------------------------------------------- данные
def regime():
    m = pd.read_csv(MAP)
    m["day"] = pd.to_datetime(m["date"]).astype("datetime64[ms]").astype("int64")
    return dict(zip(m.day, m.rt30_prev))


def daily():
    d = pd.read_parquet(os.path.join(PARQ, "daily.parquet"),
                        columns=["sym", "day", "close", "d_turnover_med30", "d_age_d", "d_tradable", "d_tradfi", "d_univ",
                                 "d_ema200_dist", "d_dhh20", "d_liq_up", "d_atr_pct"])
    return d


def universe(d):
    """Как ap1_events.universe(), по daily панели на диске проекта: day_active = day + 1 сутки."""
    e = d[(d.d_age_d >= 90) & (d.d_tradable == 1) & (d.d_tradfi == 0) & d.d_turnover_med30.notna() & (d.sym != "BTCUSDT")].copy()
    e["rk"] = e.groupby("day")["d_turnover_med30"].rank(ascending=False, method="first")
    U = {}
    for day, g in e[e.rk <= 40].groupby("day"):
        U[int(day) + D] = sorted(g.sym)
    DU = {}
    for day, g in d[(d.d_univ == 1) & (d.sym != "BTCUSDT")].groupby("day"):
        DU[int(day) + D] = sorted(g.sym)
    return U, DU


class Coin:
    """15m путь монеты (для исходов — bar_path из main, с funding), ATR(1h) на закрытии бара, шорт-зоны AP1."""
    cache = {}

    def __init__(self, sym, zones):
        P = bar_path(sym, "15m", PARQ)
        self.P = P
        self.ts = P["ts"]
        self.o, self.h, self.l, self.c = P["o"], P["h"], P["l"], P["c"]
        if SYNTH:
            self._shuffle(sym)
        self.atr = A.atr_at_close(self.ts, self.o, self.h, self.l, self.c)
        z = zones[(zones.sym == sym) & (zones.side == -1)]
        self.zL, self.zc, self.zt2 = z.L.to_numpy(float), z.t_conf.to_numpy(np.int64), z.t2.to_numpy(np.int64)

    def _shuffle(self, sym):
        """Синтетика: доходности баров переставлены внутри суток (уровни и ATR дня близки, связь с событиями разорвана)."""
        import zlib
        rng = np.random.default_rng(zlib.crc32(sym.encode()))
        c = self.c.copy()
        ok = np.isfinite(c)
        r = np.full(len(c), np.nan)
        r[1:] = np.log(c[1:] / c[:-1])
        idx = np.flatnonzero(np.isfinite(r))
        day = self.ts[idx] // D
        perm = idx.copy()
        for dd in np.unique(day):
            s = np.flatnonzero(day == dd)
            perm[s] = idx[s][rng.permutation(len(s))]
        hi = np.log(self.h / self.c)
        lo = np.log(self.l / self.c)
        op = np.log(self.o / self.c)
        newr = np.zeros(len(c))
        newr[idx] = r[perm]
        newc = np.full(len(c), np.nan)
        lc = np.log(c[ok][0])
        acc = lc + np.cumsum(np.nan_to_num(newr))
        newc[ok] = np.exp(acc[ok])
        src = np.arange(len(c))
        src[idx] = perm
        self.c = newc
        self.h = newc * np.exp(np.nan_to_num(hi[src]))
        self.l = newc * np.exp(np.nan_to_num(lo[src]))
        self.o = newc * np.exp(np.nan_to_num(op[src]))
        for k in ("c", "h", "l", "o"):
            v = getattr(self, k)
            v[~ok] = np.nan
        self.P = dict(self.P, o=self.o, h=self.h, l=self.l, c=self.c)

    @classmethod
    def get(cls, sym, zones):
        if sym not in cls.cache:
            cls.cache[sym] = Coin(sym, zones)
        return cls.cache[sym]

    def idx(self, t):
        j = np.searchsorted(self.ts, t)
        return int(j) if j < len(self.ts) and self.ts[j] == t else -1

    def level(self, j, en):
        """Ближайший сверху от en уровень шорт-зоны AP1 на закрытии бара j: подтверждён, не тронут до бара j включительно,
        не старше 30 суток от подтверждения."""
        tb, tc = self.ts[j], self.ts[j] + M15
        act = (self.zc <= tc) & ((self.zt2 < 0) | (self.zt2 > tb)) & (self.zc + 30 * D > tc) & (self.zL > en)
        if not act.any():
            return np.nan, -1, -1
        k = np.flatnonzero(act)[np.argmin(self.zL[act])]
        return float(self.zL[k]), int(self.zc[k]), int(self.zt2[k])


# ---------------------------------------------------------------- события
def events_a(e, zones, reg, d):
    """Реакции лонг с Т3 (bad 0) во всех режимах; уровень, цель, запас, глубина. Только признаки."""
    L3 = e[(e.side == 1) & (e.has_t3 == 1) & (e.bad == 0)].copy()
    L3["dayE"] = L3.t3_close // D * D
    L3["reg"] = L3.dayE.map(reg)
    rows = []
    for sym, g in L3.groupby("sym", sort=True):
        C = Coin.get(sym, zones)
        for r in g.sort_values("t3").itertuples(index=False):
            j = C.idx(r.t3)
            if j < 0 or not np.isfinite(C.c[j]):
                continue
            en = C.c[j]
            st = C.l[j] - 0.25 * r.atr1h
            Lup, zc, zt2 = C.level(j, en)
            tgt = Lup - 0.1 * r.atr1h
            room = (tgt - en) / (en - st) if np.isfinite(Lup) and en > st else np.nan
            rows.append(dict(sym=sym, t2=r.t2, t3=r.t3, t3_close=r.t3_close, j3=j, L=r.L, atr1h=r.atr1h, en=en, st=st,
                             Lup=Lup, z_conf=zc, z_t2=zt2, tgt=tgt, room=room, k_atr=(en - st) / r.atr1h,
                             u_main=r.u_main, d_univ=r.d_univ, dayE=r.dayE, reg=r.reg,
                             cens=int(j + HZ >= len(C.ts) and not C.P["delisted"])))
    a = pd.DataFrame(rows)
    dd = d[["sym", "day", "d_ema200_dist", "d_dhh20"]].copy()
    dd["dayE"] = dd.day + D
    a = a.merge(dd.drop(columns="day"), on=["sym", "dayE"], how="left")
    bt = d[d.sym == "BTCUSDT"][["day", "d_ema200_dist"]].rename(columns={"d_ema200_dist": "btc_depth"})
    bt["dayE"] = bt.day + D
    a = a.merge(bt.drop(columns="day"), on="dayE", how="left")
    a["bucket"] = depth_bucket(a.d_ema200_dist.to_numpy())
    a["year"] = pd.to_datetime(a.dayE, unit="ms").dt.year
    a["per"] = np.where(a.dayE < P1_END, "P1", "P2")
    return a


def depth_bucket(x):
    x = np.asarray(x, float)
    return np.where(np.isnan(x), -1, np.where(x <= CUT1, 2, np.where(x <= CUT2, 1, 0)))   # 2 глубоко, 1 средне, 0 мелко


def events_c(e, a_src, reg, row="u_main"):
    """Шорт-события AP1 (bad 0) на зонах-целях сделок (а): касание позже бара Т3 и раньше Т3_close + 72 ч (строго),
    день касания в режиме −1, `row` = 1 у события."""
    S = e[(e.side == -1) & (e.bad == 0)].copy()
    S["dayT"] = S.t2 // D * D
    S["reg"] = S.dayT.map(reg)
    tg = a_src[["sym", "Lup", "z_conf", "t3", "t3_close"]].rename(columns={"Lup": "L", "z_conf": "t_conf", "t3": "a_t3",
                                                                             "t3_close": "a_t3c"})
    j = S.merge(tg, on=["sym", "L", "t_conf"], how="inner")
    j = j[(j.t2 > j.a_t3) & (j.t2 < j.a_t3c + 72 * H)]
    keys = j.drop_duplicates(["sym", "t2", "L"])[["sym", "t2", "L"]]
    c = S.merge(keys, on=["sym", "t2", "L"], how="inner")
    c = c[(c.reg == -1) & (c[row] == 1)].copy()
    c["dayE"] = c.dayT
    c["year"] = pd.to_datetime(c.dayE, unit="ms").dt.year
    c["per"] = np.where(c.dayE < P1_END, "P1", "P2")
    return c.sort_values(["sym", "t2"]).reset_index(drop=True)


def main_a(a, row="u_main"):
    m = a[(a.reg == -1) & (a[row] == 1)]
    return m, m[m.room >= 1].reset_index(drop=True)


def pre():
    head = gates()
    reg = regime()
    d = daily()
    e = pd.read_parquet(CDIR + "ap1_events.parquet")
    zones = pd.read_parquet(CDIR + "ap1_zones.parquet")
    os.makedirs(OUT, exist_ok=True)
    ca = os.path.join(OUT, "bnc1_a_all_pre.parquet")
    a = pd.read_parquet(ca) if os.path.exists(ca) and os.environ.get("BNC1_REUSE") else events_a(e, zones, reg, d)
    a.to_parquet(ca, index=False)
    rep = dict(code_main=head, built_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    for row in ("u_main", "d_univ"):
        allr, m = main_a(a, row)
        r = dict(reactions=int(len(allr)), no_level=int(allr.Lup.isna().sum()),
                 room_lt1=int((allr.Lup.notna() & (allr.room < 1)).sum()), events=int(len(m)),
                 days=int(m.dayE.nunique()), coins=int(m.sym.nunique()), units=int(m.groupby(["sym", "dayE"]).ngroups),
                 P1=int((m.per == "P1").sum()), P2=int((m.per == "P2").sum()), censored=int(m.cens.sum()),
                 by_year=m.year.value_counts().sort_index().to_dict(),
                 first_event=str(pd.Timestamp(m.dayE.min(), unit="ms").date()))
        if row == "u_main":
            b = m[m.bucket >= 0]
            r["buckets"] = {int(k): dict(n=int(len(g)), units=int(g.groupby(["sym", "dayE"]).ngroups), days=int(g.dayE.nunique()))
                            for k, g in b.groupby("bucket")}
            r["depth_empty"] = int((m.bucket < 0).sum())
            r["room_q"] = m.room.quantile([.05, .5, .95]).round(2).tolist()
            r["room_atr_median"] = float(((m.tgt - m.en) / m.atr1h).median())
            r["risk_pct_median"] = float(((m.en - m.st) / m.en).median())
            cost = (F_MKT + F_LIM) / ((m.en - m.st) / m.en)
            r["cost_R_median"], r["cost_gt_015"] = float(cost.median()), float((cost > 0.15).mean())
            r["events_per_day_median"], r["events_per_day_max"] = float(m.groupby("dayE").size().median()), int(m.groupby("dayE").size().max())
        c = events_c(e, m, reg, row)
        r["c_events"] = int(len(c))
        r["c_days"], r["c_coins"] = int(c.dayE.nunique()), int(c.sym.nunique())
        r["c_units"] = int(c.groupby(["sym", "dayE"]).ngroups)
        r["c_P1"], r["c_P2"] = int((c.per == "P1").sum()), int((c.per == "P2").sum())
        rep[row] = r
        m.to_parquet(os.path.join(OUT, f"bnc1_a_{row}_pre.parquet"), index=False)
        c[["sym", "t2", "L", "t_conf", "atr1h", "dayE", "u_main", "d_univ", "per"]].to_parquet(os.path.join(OUT, f"bnc1_c_{row}_pre.parquet"), index=False)
    # сверка с файлами автора (только ключи и признаки; колонку R автора не читаем)
    au = "/mnt/project-files/reports/phase-plan-2026-12-03/bnc1/"
    am = pd.read_parquet(au + "bnc_a_main.parquet", columns=["sym", "t2", "t3", "Lup", "tgt", "room", "d_ema200_dist"])
    mine = pd.read_parquet(os.path.join(OUT, "bnc1_a_u_main_pre.parquet"))
    k = mine.merge(am, on=["sym", "t2", "t3"], how="outer", suffixes=("", "_au"), indicator=True)
    both = k[k._merge == "both"]
    rep["reconcile_a_main"] = dict(mine=int(len(mine)), author=int(len(am)), both=int(len(both)),
                                   only_mine=int((k._merge == "left_only").sum()), only_author=int((k._merge == "right_only").sum()),
                                   Lup_diff=int((~np.isclose(both.Lup, both.Lup_au, rtol=0, atol=0, equal_nan=True)).sum()),
                                   room_maxabsdiff=float(np.nanmax(np.abs(both.room - both.room_au))) if len(both) else None,
                                   depth_diff=int((~np.isclose(both.d_ema200_dist, both.d_ema200_dist_au, equal_nan=True)).sum()))
    av = pd.read_parquet(au + "bnc_v_events.parquet", columns=["sym", "t2", "u_main"])
    av = av[av.u_main == 1]
    cm = pd.read_parquet(os.path.join(OUT, "bnc1_c_u_main_pre.parquet"))
    kc = cm.merge(av[["sym", "t2"]].drop_duplicates(), on=["sym", "t2"], how="outer", indicator=True)
    rep["reconcile_c"] = dict(mine=int(len(cm)), author=int(len(av)), both=int((kc._merge == "both").sum()),
                              only_mine=int((kc._merge == "left_only").sum()), only_author=int((kc._merge == "right_only").sum()))
    json.dump(rep, open(os.path.join(OUT, "bnc1_pre.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))


# ---------------------------------------------------------------- исходы
@njit(cache=True)
def walk(o, h, l, c, fcum, n_valid, delisted, e, en, sd, sp, tp, trig, hz, fee_in, fee_stop, fee_tgt, fee_time):
    """Одна сделка с бара e (следующего за сигнальным), вход по en. Как nb.tb_custom_px, но цель срабатывает при
    high ≥ trig (лонг) / low ≤ trig (шорт), исполнение по tp. Возвращает R_net, код, бар выхода, экстремум пути за весь срок
    (max high для лонга / min low для шорта; NaN, если срок не помещается)."""
    if e < 0 or e >= n_valid or np.isnan(o[e]) or np.isnan(en):
        return np.nan, -7, -1, np.nan
    risk = (en - sp) / en if sd == 1 else (sp - en) / en
    if not risk > 0:
        return np.nan, -8, -1, np.nan
    end = e + hz
    ext = np.nan
    if end <= n_valid:
        ext = -1e300 if sd == 1 else 1e300
        for t in range(e, end):
            if not np.isnan(h[t]):
                if sd == 1:
                    ext = max(ext, h[t])
                else:
                    ext = min(ext, l[t])
    cd = -9
    tx = -1
    gross = np.nan
    fee = 0.0
    for t in range(e, min(end, n_valid)):
        if np.isnan(h[t]):
            continue
        hit_s = l[t] <= sp if sd == 1 else h[t] >= sp
        hit_t = False
        if not np.isnan(tp):
            hit_t = h[t] >= trig if sd == 1 else l[t] <= trig
        if hit_s:
            px = sp
            if (sd == 1 and o[t] < sp) or (sd == -1 and o[t] > sp):
                px = o[t]
            gross = (px / en - 1.0) * sd
            fee = fee_in + fee_stop
            cd = -2 if hit_t else -1
            tx = t
            break
        if hit_t:
            gross = (tp / en - 1.0) * sd
            fee = fee_in + fee_tgt
            cd = 1
            tx = t
            break
    if cd == -9:
        if end <= n_valid:
            t = end - 1
            while t >= e and np.isnan(c[t]):
                t -= 1
            if t >= e:
                gross = (c[t] / en - 1.0) * sd
                fee = fee_in + fee_time
                cd = 0
                tx = t
        elif delisted:
            t = n_valid - 1
            while t >= e and np.isnan(c[t]):
                t -= 1
            if t >= e:
                gross = (c[t] / en - 1.0) * sd
                fee = fee_in + fee_time
                cd = 2
                tx = t
    if cd == -9:
        return np.nan, -9, -1, ext
    fund = (fcum[tx] - fcum[e]) * sd
    return (gross - fee - fund) / risk, cd, tx, ext


def long_trade(C, j, en, st, tgt, atr):
    """Сделка (а)/К-а с закрытия бара j: оба варианта цели, отскок B, срез 50% на +1R (печать)."""
    P = C.P
    args = (C.o, C.h, C.l, C.c, P["fcum"], P["n_valid"], P["delisted"], j + 1, en, 1, st)
    fees = (F_MKT, F_MKT, F_LIM, F_MKT)
    r1, c1, tx, ext = walk(*args, tgt, tgt, HZ, *fees)
    r2, c2, _, _ = walk(*args, tgt, tgt * 1.0002, HZ, *fees)
    rh, ch, _, _ = walk(*args, en + (en - st), en + (en - st), HZ, *fees)
    b_old = (np.nanmax(C.h[j + 1:tx + 1]) - en) / atr if tx > j else np.nan
    return dict(R_touch=r1, code_touch=c1, R_pass=r2, code_pass=c2, B=(ext - en) / atr if np.isfinite(ext) else np.nan, B_old=b_old,
                R_half=0.5 * rh + 0.5 * r1 if np.isfinite(rh) and np.isfinite(r1) else np.nan)


def short_trade(C, j, en, atr, fee_in):
    P = C.P
    r, cd, _, _ = walk(C.o, C.h, C.l, C.c, P["fcum"], P["n_valid"], P["delisted"], j + 1, en, -1, en + atr,
                       en - 3 * atr, en - 3 * atr, HZ, fee_in, F_MKT, F_LIM, F_MKT)
    return r, cd


class Drawer:
    def __init__(self, zones, U, excl, depth):
        self.zones, self.U, self.excl, self.depth = zones, U, excl, depth

    def near(self, sym, t, excl=None):
        x = (excl or self.excl).get(sym)
        if x is None or not len(x):
            return False
        k = np.searchsorted(x, t)
        for q in (k - 1, k):
            if 0 <= q < len(x) and abs(x[q] - t) < 8 * M15:
                return True
        return False

    def long_draw(self, rng, dayE, k_atr, coin=None, bar=None):
        """Один розыгрыш К-а: до 20 попыток. coin/bar фиксируют монету («та же монета») или бар («тот же момент»)."""
        lst = self.U.get(int(dayE), [])
        for _ in range(NTRY):
            sym = coin if coin is not None else (lst[rng.integers(len(lst))] if lst else None)
            if sym is None:
                return None
            t = bar if bar is not None else int(dayE + rng.integers(96) * M15)
            if bar is not None and coin is None and sym is None:
                return None
            if self.near(sym, t):
                continue
            C = Coin.get(sym, self.zones)
            j = C.idx(t)
            if j < 0 or not np.isfinite(C.c[j]) or not np.isfinite(C.atr[j]):
                continue
            en, a = C.c[j], C.atr[j]
            st = en - k_atr * a
            Lup, _, _ = C.level(j, en)
            if not np.isfinite(Lup):
                continue
            tgt = Lup - 0.1 * a
            room = (tgt - en) / (en - st)
            if not room >= 1:
                continue
            r = long_trade(C, j, en, st, tgt, a)
            r.update(sym=sym, t=t, room=room, bucket=int(depth_bucket([self.depth.get((sym, int(dayE)), np.nan)])[0]))
            return r
        return None

    def short_draw(self, rng, dayT, coin=None):
        lst = self.U.get(int(dayT), [])
        for _ in range(NTRY):
            if not lst:
                return None
            sym = coin if coin is not None else lst[rng.integers(len(lst))]
            t = int(dayT + rng.integers(96) * M15)
            C = Coin.get(sym, self.zones)
            j = C.idx(t)
            if j < 0 or not np.isfinite(C.c[j]) or not np.isfinite(C.atr[j]):
                continue
            r, cd = short_trade(C, j, C.c[j], C.atr[j], F_LIM)
            return dict(R=r, code=cd, sym=sym, t=t)
        return None


# ---------------------------------------------------------------- статистика
def series(ev, col):
    """ev: sym, dayE, col. Единица — монета и день (среднее), значение дня — среднее единиц; ряд по дням."""
    u = ev.groupby(["sym", "dayE"])[col].mean().reset_index()
    return u.groupby("dayE")[col].mean().sort_index()


def dstat(ev, col):
    ev = ev[np.isfinite(ev[col])]
    if len(ev) < 3:
        return dict(n=int(len(ev)))
    x = series(ev, col)
    t = nw_t(x.to_numpy(), LAG)
    se = abs(x.mean() / t) if t and np.isfinite(t) and t != 0 else np.nan
    out = dict(n=int(len(ev)), units=int(ev.groupby(["sym", "dayE"]).ngroups), days=int(len(x)), est=float(x.mean()),
               t=float(t), se=float(se), p=float(stats.norm.sf(t)) if np.isfinite(t) else None)
    for per in ("P1", "P2"):
        g = ev[ev.per == per]
        out[per] = float(series(g, col).mean()) if len(g) else None
        out[per + "_n"] = int(len(g))
    nd = len(x)
    contrib = (ev.groupby("sym")[col].sum() / nd).sort_values(ascending=False)
    top = list(contrib.index[:3])
    g = ev[~ev.sym.isin(top)]
    out["no_top3"] = float(series(g, col).mean()) if len(g) else None
    out["top3"] = top
    return out


def bstat(units, lag=LAG, alt_days=None):
    """(б): units — sym, dayE, bucket (2/1/0), B (среднее единицы), per. ψ_d по формуле записи; t = Σψ / √NW(Σψ)."""
    u = units[np.isfinite(units.B) & units.bucket.isin([0, 1, 2])]
    dm = u[u.bucket.isin([0, 2])]
    if dm.bucket.nunique() < 2:
        return dict(n=int(len(u)))
    Bbar = dm.B.mean()
    Nd, Ns = (dm.bucket == 2).sum(), (dm.bucket == 0).sum()
    dm = dm.assign(w=np.where(dm.bucket == 2, (dm.B - Bbar) / Nd, -(dm.B - Bbar) / Ns))
    psi = dm.groupby("dayE").w.sum()
    if alt_days is not None:
        psi = psi.reindex(sorted(set(u.dayE)), fill_value=0.0)
    psi = psi.sort_index()
    t = nw_t(psi.to_numpy(), lag)
    means = u.groupby("bucket").B.mean().to_dict()
    out = dict(units=int(len(u)), days=int(len(psi)), diff=float(psi.sum()), t=float(t),
               p=float(stats.norm.sf(t)) if np.isfinite(t) else None,
               mean_deep=float(means.get(2, np.nan)), mean_mid=float(means.get(1, np.nan)), mean_shallow=float(means.get(0, np.nan)))
    out["order_ok"] = bool(out["mean_deep"] >= out["mean_mid"] >= out["mean_shallow"])
    per = dm.assign(per=np.where(dm.dayE < P1_END, "P1", "P2"))
    for pp in ("P1", "P2"):
        g = per[per.per == pp]
        out[pp] = float(g.w.sum()) if len(g) else None
    nd = len(psi)
    contrib = (dm.groupby("sym").w.sum() / nd).sort_values(ascending=False)
    top = list(contrib.index[:3])
    r = u[~u.sym.isin(top)]
    rr = r[r.bucket.isin([0, 2])]
    if rr.bucket.nunique() == 2:
        out["no_top3"] = float(rr[rr.bucket == 2].B.mean() - rr[rr.bucket == 0].B.mean())
    out["top3"] = top
    return out


def units_b(ev, col="B", bcol="bucket", sym="sym"):
    g = ev[np.isfinite(ev[col]) & (ev[bcol] >= 0)]
    return g.groupby([sym, "dayE", bcol])[col].mean().reset_index().rename(columns={sym: "sym", bcol: "bucket", col: "B"})


def run():
    head = gates(run=True)
    t0 = dt.datetime.now(dt.timezone.utc)
    reg = regime()
    d = daily()
    U, DU = universe(d)
    e = pd.read_parquet(CDIR + "ap1_events.parquet")
    zones = pd.read_parquet(CDIR + "ap1_zones.parquet")
    a = events_a(e, zones, reg, d)
    if not SYNTH:
        pre_a = pd.read_parquet(os.path.join(OUT, "bnc1_a_u_main_pre.parquet"))
        _, m0 = main_a(a, "u_main")
        assert len(m0) == len(pre_a) and np.allclose(m0.tgt, pre_a.tgt) and np.allclose(m0.room, pre_a.room), "события не те, что до исходов"
    depth = {(s, int(k) + D): v for s, k, v in zip(d.sym, d.day, d.d_ema200_dist)}
    L3 = e[(e.side == 1) & (e.has_t3 == 1) & (e.bad == 0)]
    excl = {s: np.sort(g.t3.to_numpy(np.int64)) for s, g in L3.groupby("sym")}
    S_all = e[(e.side == -1) & (e.bad == 0)]
    excl_c = {s: np.sort(g.t2.to_numpy(np.int64)) for s, g in S_all.groupby("sym")}
    res = dict(record=REC, record_sha256=REC_SHA, code_main=head, code_exec=subprocess.check_output(
        ["git", "-C", "/home/user/trade-panel", "log", "-1", "--format=%h", "--", "own/bnc1.py"]).decode().strip(),
        synthetic=SYNTH, started_utc=t0.isoformat(),
        header=["Прочтения исполнителя — в шапке own/bnc1.py; вход (а) по close Т3, исходы со следующего бара, срок 288 баров.",
                "Цензура: событие выпадает целиком, если код −9 у сигнала или любого его розыгрыша."])
    OUTD = OUT + ("/synth" if SYNTH else "")
    os.makedirs(OUTD, exist_ok=True)

    def sig_a(m):
        rows = []
        for r in m.itertuples(index=False):
            C = Coin.get(r.sym, zones)
            j = int(r.j3)
            en = C.c[j]
            st = C.l[j] - 0.25 * r.atr1h
            Lup, _, _ = C.level(j, en)
            tgt = Lup - 0.1 * r.atr1h
            if not SYNTH:
                assert np.isclose(en, r.en) and np.isclose(tgt, r.tgt)
            if not (np.isfinite(tgt) and en > st and (tgt - en) / (en - st) >= 1):
                rows.append(dict(R_touch=np.nan, R_pass=np.nan, B=np.nan, B_old=np.nan, R_half=np.nan)); continue
            rows.append(long_trade(C, j, en, st, tgt, r.atr1h))
        return pd.concat([m.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

    def draws_a(m, Usets, seed, mode="rand"):
        Dr = Drawer(zones, Usets, excl, depth)
        rng = np.random.default_rng(seed)
        out = []
        for i, r in enumerate(m.itertuples(index=False)):
            for k in range(NDRAW):
                if mode == "rand":
                    x = Dr.long_draw(rng, r.dayE, r.k_atr)
                elif mode == "same_coin":
                    x = Dr.long_draw(rng, r.dayE, r.k_atr, coin=r.sym)
                else:   # другая монета в тот же момент (бар Т3)
                    lst = [q for q in Usets.get(int(r.dayE), []) if q != r.sym]
                    x = None
                    for _ in range(NTRY):
                        if not lst:
                            break
                        x = Dr.long_draw(rng, r.dayE, r.k_atr, coin=lst[rng.integers(len(lst))], bar=int(r.t3))
                        if x is not None:
                            break
                if x is not None:
                    x["ev"] = i
                    out.append(x)
        return pd.DataFrame(out)

    def diff(sig, dr, col, sc=None):
        sc = sc or col
        g = dr.groupby("ev")
        x = sig.copy()
        x["ctrl"] = g[col].mean().reindex(range(len(sig))).to_numpy()
        x["ctrl_bad"] = g[col].apply(lambda q: q.isna().any()).reindex(range(len(sig))).fillna(True).to_numpy().astype(bool)
        x["d"] = np.where(np.isfinite(x[sc]) & ~x.ctrl_bad & np.isfinite(x.ctrl), x[sc] - x.ctrl, np.nan)
        return x

    # ===== 1. сделки и розыгрыши (а)
    A_res = {}
    for row, Us in (("u_main", U), ("d_univ", DU)):
        _, m = main_a(a, row)
        sig = sig_a(m)
        dr = draws_a(m, Us, SEED)
        sig.to_parquet(os.path.join(OUTD, f"bnc1_a_{row}_signals.parquet"), index=False)
        dr.to_parquet(os.path.join(OUTD, f"bnc1_a_{row}_draws.parquet"), index=False)
        A_res[row] = (sig, dr)
        print(row, "(а):", len(sig), "событий,", len(dr), "розыгрышей", flush=True)
    # ===== 2. события и розыгрыши (в)
    C_res = {}
    for row, Us in (("u_main", U), ("d_univ", DU)):
        _, m = main_a(a, row)
        c = events_c(e, m, reg, row)
        rows = []
        for sym, g in c.groupby("sym", sort=True):
            C = Coin.get(sym, zones)
            br = AO.branches(dict(C.P, ts=C.ts), g)
            rows.append(pd.concat([g.reset_index(drop=True), br[["R_B0", "code_B0", "cens"]].reset_index(drop=True)], axis=1))
        c = pd.concat(rows, ignore_index=True)
        touch = []
        for r in c.itertuples(index=False):
            C = Coin.get(r.sym, zones)
            j = C.idx(r.t2)
            touch.append(j >= 0 and C.h[j] > r.L)
            if SYNTH:   # синтетика: уровни на перемешанном пути не значат ничего — сигнал (в) = шорт по правилам К-в в баре касания
                rr, cd = short_trade(C, j, C.c[j], C.atr[j], F_LIM) if j >= 0 and np.isfinite(C.atr[j]) else (np.nan, -7)
                c.loc[c.index[len(touch) - 1], "R_B0"] = rr
        if not SYNTH:
            assert all(touch), f"(в): у {len(touch) - sum(touch)} событий бар касания не выше L — сетка не та"
        Dr = Drawer(zones, Us, excl, depth)
        rng = np.random.default_rng(SEED)
        out = []
        for i, r in enumerate(c.itertuples(index=False)):
            for k in range(NDRAW):
                x = Dr.short_draw(rng, r.dayE)
                if x is not None:
                    x["ev"] = i
                    out.append(x)
        dv = pd.DataFrame(out)
        c["Rsig"] = c.R_B0
        cc = diff(c, dv, "R", "Rsig")
        cc.to_parquet(os.path.join(OUTD, f"bnc1_c_{row}_signals.parquet"), index=False)
        dv.to_parquet(os.path.join(OUTD, f"bnc1_c_{row}_draws.parquet"), index=False)
        C_res[row] = (cc, dv)
        print(row, "(в):", len(cc), "событий,", len(dv), "розыгрышей", flush=True)
    # ===== 3. первая строка: фон режима (контроли) и различимый эффект по разбросу контролей — до средних сигналов
    sig, dr = A_res["u_main"]
    first = dict(no_draw_events_a_u_main=int(len(sig) - dr.ev.nunique()))
    for nm, (S_, D_, col) in (("Ka", (sig, dr, "R_touch")), ("Kv", (C_res["u_main"][0], C_res["u_main"][1], "R"))):
        tmp = S_[["sym", "dayE", "per"]].copy()
        tmp["c"] = D_.groupby("ev")[col].mean().reindex(range(len(S_))).to_numpy()
        first[f"{nm}_mean_R"] = dstat(tmp, "c")
        dd = D_.assign(k=D_.groupby("ev").cumcount())
        p1 = dd[dd.k == 0].set_index("ev")[col]
        pr = dd[dd.k > 0].groupby("ev")[col].mean()
        tmp["pseudo"] = (p1 - pr).reindex(range(len(S_))).to_numpy()
        ps = dstat(tmp, "pseudo")
        se = ps.get("se")
        first[f"MDE_{nm}_t3"] = 3 * se * math.sqrt((1 + 1 / 5) / (1 + 1 / 4)) if se else None
        first[f"MDE_{nm}_t3.6"] = 3.6 * se * math.sqrt((1 + 1 / 5) / (1 + 1 / 4)) if se else None
    res["first_line"] = first
    print("ПЕРВАЯ СТРОКА (до средних сигналов):", json.dumps({k: (v.get("est") if isinstance(v, dict) else v) for k, v in first.items()},
                                                             ensure_ascii=False, default=str), flush=True)
    # ===== 4. гипотезы
    hyp = {}
    for row in ("u_main", "d_univ"):
        s_, d_ = A_res[row]
        for v in ("touch", "pass"):
            x = diff(s_, d_, f"R_{v}")
            hyp[f"a_D_{v}_{row}"] = dstat(x, "d")
            hyp[f"a_A_{v}_{row}"] = dstat(x[np.isfinite(x.d)], f"R_{v}")
            x.to_parquet(os.path.join(OUTD, f"bnc1_a_{row}_{v}_diff.parquet"), index=False)
    xb = diff(sig, dr, "B")
    keep = np.isfinite(xb.d).to_numpy() & (xb.bucket >= 0).to_numpy()
    sb = xb[keep]
    ub = units_b(sb)
    hyp["b_main"] = bstat(ub)
    hyp["b_alldays_print"] = bstat(ub, alt_days=True)
    drb = dr[dr.ev.isin(np.flatnonzero(keep))].copy()
    drb["dayE"] = sig.dayE.to_numpy()[drb.ev.to_numpy()]
    hyp["b_control"] = bstat(units_b(drb))
    hyp["b_vs_market"] = (hyp["b_main"].get("diff", np.nan) - hyp["b_control"].get("diff", np.nan))
    hyp["b_old_measure_print"] = bstat(units_b(sb, col="B_old"))
    for row in ("u_main", "d_univ"):
        cc = C_res[row][0]
        hyp[f"c_D_{row}"] = dstat(cc, "d")
        hyp[f"c_A_{row}_print"] = dstat(cc[np.isfinite(cc.d)], "Rsig")
    hyp["placebo_a"] = placebo_a(a, zones, U, excl, depth, reg)
    hyp["placebo_c"] = placebo_c(C_res["u_main"][0], zones, U, excl_c, reg)
    res["hypotheses"] = hyp
    res["verdicts"] = verdicts(hyp)
    # ===== 5. печать
    Pr = prints(a, sig, dr, sb, A_res, C_res, e, zones, reg, d, U, excl, depth)
    _, m = main_a(a, "u_main")
    for mode in ("same_coin", "other_coin_same_bar"):
        dx = draws_a(m, U, SEED, mode)
        x = diff(sig, dx, "R_touch")
        Pr[f"a_D_control_{mode}"] = dstat(x, "d")
    Pr["a_second_reaction_struct_v02"] = second_reaction(e, zones, reg, U, excl, depth)
    Pr["a_second_level_d_liq_up"] = second_level(sig, d, zones)
    res["prints"] = Pr
    res["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    fn = os.path.join(OUTD, "bnc1_result.json")
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(res["verdicts"], ensure_ascii=False, indent=1, default=str))
    print("записано", fn)


def second_reaction(e, zones, reg, U, excl, depth):
    """Печать: реакция по структуре v0.2 (exec/35, записано до исходов). Касание Т2 лонг-зоны AP1 (bad 0); первый час 1h,
    закрытый в (Т2, Т2 + 8 ч], с event = 2. Прочтение i: trend этого часа = −1 (буквально); ii: trend предыдущего часа = −1
    (слом вверх против тренда вниз). Вход по close часа; стоп = минимум 15m от бара Т2 до часа входа − 0.25 ATR(1h) события;
    цель — уровень по правилам (а) на закрытии часа; запас ≥ 1; режим дня входа −1; u_main события; срок 288 баров."""
    ev = e[(e.side == 1) & (e.bad == 0) & (e.u_main == 1)]
    st = pd.read_parquet(os.path.join(PARQ, "struct_v02_1h.parquet"), columns=["sym", "bar", "trend", "event"],
                         filters=[("sym", "in", sorted(ev.sym.unique()))])
    out = {}
    for rd in ("i", "ii"):
        rows, drs = [], []
        rng = np.random.default_rng(SEED)
        Dr = Drawer(zones, U, excl, depth)
        for sym, g in ev.groupby("sym", sort=True):
            s1 = st[st.sym == sym].sort_values("bar")
            if not len(s1):
                continue
            bar, tr, evn = s1.bar.to_numpy(np.int64), s1.trend.to_numpy(), s1.event.to_numpy()
            trp = np.r_[0, tr[:-1]]
            okb = (evn == 2) & ((tr == -1) if rd == "i" else (trp == -1))
            C = Coin.get(sym, zones)
            for r in g.sort_values("t2").itertuples(index=False):
                lo = np.searchsorted(bar + H, r.t2, side="right")
                hi = np.searchsorted(bar + H, r.t2 + 8 * H, side="right")
                k = np.flatnonzero(okb[lo:hi])
                if not len(k):
                    continue
                tclose = int(bar[lo + k[0]] + H)
                E = tclose // D * D
                j = C.idx(tclose - M15)
                i2 = C.idx(r.t2)
                if j < 0 or i2 < 0 or reg.get(E) != -1 or j < i2:
                    continue
                en = C.c[j]
                stp = np.nanmin(C.l[i2:j + 1]) - 0.25 * r.atr1h
                Lup, _, _ = C.level(j, en)
                tgt = Lup - 0.1 * r.atr1h
                if not (np.isfinite(tgt) and en > stp and (tgt - en) / (en - stp) >= 1):
                    continue
                x = long_trade(C, j, en, stp, tgt, r.atr1h)
                ka = (en - stp) / r.atr1h
                cv = [Dr.long_draw(rng, E, ka) for _ in range(NDRAW)]
                cv = [q["R_touch"] for q in cv if q is not None]
                d_ = x["R_touch"] - np.mean(cv) if cv and np.isfinite(x["R_touch"]) and np.all(np.isfinite(cv)) else np.nan
                rows.append(dict(sym=sym, dayE=E, per="P1" if E < P1_END else "P2", R=x["R_touch"], d=d_))
        T = pd.DataFrame(rows)
        out[rd] = dict(A=dstat(T, "R"), D=dstat(T, "d")) if len(T) else dict(n=0)
    return out


def second_level(sig, d, zones):
    """Печать: уровень = d_liq_up (ближайший неснятый дневной свинг-хай): close(E−1) · (1 + d_liq_up · d_atr_pct);
    цель = уровень − 0.1 ATR(1h), запас ≥ 1, остальное как (а). Только абсолют A (без контроля)."""
    dd = d[["sym", "day", "close", "d_liq_up", "d_atr_pct"]].copy()
    dd["dayE"] = dd.day + D
    x = sig.merge(dd.drop(columns="day"), on=["sym", "dayE"], how="left")
    rows = []
    for r in x.itertuples(index=False):
        lv = r.close * (1 + r.d_liq_up * r.d_atr_pct) if np.isfinite(r.d_liq_up) and np.isfinite(r.d_atr_pct) else np.nan
        tgt = lv - 0.1 * r.atr1h
        C = Coin.get(r.sym, zones)
        en, stp = C.c[int(r.j3)], r.st
        if not (np.isfinite(tgt) and en > stp and (tgt - en) / (en - stp) >= 1):
            continue
        q = long_trade(C, int(r.j3), en, stp, tgt, r.atr1h)
        rows.append(dict(sym=r.sym, dayE=r.dayE, per=r.per, R=q["R_touch"]))
    T = pd.DataFrame(rows)
    return dict(A=dstat(T, "R"), n_no_level=int(len(sig) - len(T))) if len(T) else dict(n=0)


def placebo_a(a, zones, U, excl, depth, reg):
    _, m = main_a(a, "u_main")
    rng = np.random.default_rng(SEED)
    rngd = np.random.default_rng(SEED)
    Dr = Drawer(zones, U, excl, depth)
    rows, drop = [], dict(regime=0, universe=0, term=0, near=0, level=0, bar=0)
    for r in m.itertuples(index=False):
        t = int(r.t3 + 7 * D)
        E = int(r.dayE + 7 * D)
        if reg.get(E) != -1:
            drop["regime"] += 1; continue
        if r.sym not in set(U.get(E, [])):
            drop["universe"] += 1; continue
        if Dr.near(r.sym, t):
            drop["near"] += 1; continue
        C = Coin.get(r.sym, zones)
        j = C.idx(t)
        if j < 0 or not np.isfinite(C.c[j]) or not np.isfinite(C.atr[j]):
            drop["bar"] += 1; continue
        if j + HZ >= len(C.ts):
            drop["term"] += 1; continue
        en, at = C.c[j], C.atr[j]
        st = en - r.k_atr * at
        Lup, _, _ = C.level(j, en)
        tgt = Lup - 0.1 * at
        if not np.isfinite(Lup) or not (tgt - en) / (en - st) >= 1:
            drop["level"] += 1; continue
        x = long_trade(C, j, en, st, tgt, at)
        ctrl = [Dr.long_draw(rngd, E, r.k_atr) for _ in range(NDRAW)]
        ctrl = [q for q in ctrl if q is not None]
        if not ctrl:
            drop["level"] += 1; continue
        out = dict(sym=r.sym, dayE=E, per="P1" if E < P1_END else "P2")
        for v in ("touch", "pass"):
            cv = [q[f"R_{v}"] for q in ctrl]
            out[f"d_{v}"] = x[f"R_{v}"] - np.mean(cv) if np.isfinite(x[f"R_{v}"]) and np.all(np.isfinite(cv)) else np.nan
        rows.append(out)
    P = pd.DataFrame(rows)
    return dict(dropped=drop, touch=dstat(P, "d_touch") if len(P) else None, pass_=dstat(P, "d_pass") if len(P) else None)


def placebo_c(cc, zones, U, excl_c, reg):
    rngd = np.random.default_rng(SEED)
    Dr = Drawer(zones, U, excl_c, {})
    rows, drop = [], dict(regime=0, universe=0, term=0, near=0, bar=0)
    for r in cc.itertuples(index=False):
        t = int(r.t2 + 7 * D)
        E = int(r.dayE + 7 * D)
        if reg.get(E) != -1:
            drop["regime"] += 1; continue
        if r.sym not in set(U.get(E, [])):
            drop["universe"] += 1; continue
        if Dr.near(r.sym, t):
            drop["near"] += 1; continue
        C = Coin.get(r.sym, zones)
        j = C.idx(t)
        if j < 0 or not np.isfinite(C.c[j]) or not np.isfinite(C.atr[j]):
            drop["bar"] += 1; continue
        if j + HZ >= len(C.ts):
            drop["term"] += 1; continue
        R, cd = short_trade(C, j, C.c[j], C.atr[j], F_LIM)
        ctrl = [Dr.short_draw(rngd, E) for _ in range(NDRAW)]
        cv = [q["R"] for q in ctrl if q is not None]
        if not cv:
            continue
        rows.append(dict(sym=r.sym, dayE=E, per="P1" if E < P1_END else "P2",
                         d=R - np.mean(cv) if np.isfinite(R) and np.all(np.isfinite(cv)) else np.nan))
    P = pd.DataFrame(rows)
    return dict(dropped=drop, d=dstat(P, "d") if len(P) else None)


def word_D(h, dun):
    ok = (h.get("t") or 0) > 3 and (h.get("est") or 0) > 0 and (h.get("P1") or 0) > 0 and (h.get("P2") or 0) > 0 \
        and (h.get("no_top3") or 0) > 0 and (dun.get("est") or 0) > 0
    return ok


def verdicts(hyp):
    V = {}
    pl_a = hyp["placebo_a"]
    pl_ok_a = all(abs((pl_a.get(k) or {}).get("t", 99)) < 2 for k in ("touch", "pass_"))
    pl_c = hyp["placebo_c"]
    pl_ok_c = abs((pl_c.get("d") or {}).get("t", 99)) < 2
    # (а)
    okD = {v: word_D(hyp[f"a_D_{v}_u_main"], hyp[f"a_D_{v}_d_univ"]) for v in ("touch", "pass")}
    tiers = {}
    for v in ("touch", "pass"):
        h = hyp[f"a_A_{v}_u_main"]
        tA = h.get("t") or -99
        pos = (h.get("P1") or 0) > 0 and (h.get("P2") or 0) > 0 and (h.get("est") or 0) > 0
        tiers[v] = 2 if (tA >= 3 and pos) else (1 if (tA >= 1.645 and pos) else 0)
    tier = min(tiers.values())
    if not pl_ok_a:
        wa = "не знаем (плацебо со сдвигом |t| ≥ 2)"
    elif all(okD.values()):
        wa = {2: "D_а пройдена; A_а перекрывает сторону режима", 1: "D_а пройдена; кандидат, абсолют не доказан",
              0: "D_а пройдена, A_а нет"}[tier]
    elif any(okD.values()):
        wa = "не пройдено (варианты цели расходятся, слово по строгому)"
    else:
        wa = "не пройдено"
    V["a"] = dict(word=wa, passed_by_record=bool(all(okD.values()) and pl_ok_a), D_ok=okD, A_tiers=tiers,
                  p_D_family=max(hyp[f"a_D_{v}_u_main"].get("p") or 1 for v in ("touch", "pass")),
                  p_A_family=max(hyp[f"a_A_{v}_u_main"].get("p") or 1 for v in ("touch", "pass")),
                  p_rows={k: hyp[k].get("p") for k in hyp if k.startswith("a_")}, placebo_ok=pl_ok_a)
    # (б)
    ws = []
    for k in ("b_main", "b_alldays_print"):
        h = hyp[k]
        ok = (h.get("t") or 0) > 3 and h.get("order_ok") and (h.get("P1") or 0) > 0 and (h.get("P2") or 0) > 0 \
            and (h.get("no_top3") or 0) > 0
        ws.append(bool(ok))
    mk = (hyp["b_vs_market"] or 0) > 0
    if all(ws) and mk:
        wb = "пройдено"
    elif all(ws):
        wb = "разность есть, отличия от рынка нет"
    elif any(ws):
        wb = "не пройдено (ряды дней расходятся, слово по строгому)"
    else:
        wb = "не пройдено"
    V["b"] = dict(word=wb, passed_by_record=bool(all(ws) and mk), rows=ws, vs_market_positive=bool(mk),
                  p_family=max(hyp[k].get("p") or 1 for k in ("b_main", "b_alldays_print")))
    # (в)
    okc = word_D(hyp["c_D_u_main"], hyp["c_D_d_univ"])
    wc = "не знаем (плацебо со сдвигом |t| ≥ 2)" if not pl_ok_c else ("пройдено" if okc else "не пройдено")
    V["c"] = dict(word=wc, passed_by_record=bool(okc and pl_ok_c), p_family=hyp["c_D_u_main"].get("p"), placebo_ok=pl_ok_c)
    return V


def prints(a, sig, dr, sb, A_res, C_res, e, zones, reg, d, U, excl, depth):
    P = {}
    x = sig.copy()
    g = dr.groupby("ev")
    for v in ("touch", "pass"):
        x[f"d_{v}"] = x[f"R_{v}"] - g[f"R_{v}"].mean().reindex(range(len(x))).to_numpy()
    P["room_signals_q"] = x.room.quantile([.05, .25, .5, .75, .95]).round(2).tolist()
    P["room_Ka_q"] = dr.room.quantile([.05, .25, .5, .75, .95]).round(2).tolist()
    x["room_t"] = pd.qcut(x.room, 3, labels=False)
    P["D_by_room_tercile"] = {int(k): dstat(gg, "d_touch") for k, gg in x.groupby("room_t")}
    P["a_by_year"] = {int(k): dict(n=int(len(gg)), R_touch=float(gg.R_touch.mean()), d_touch=float(gg.d_touch.mean()))
                      for k, gg in x.groupby("year")}
    cost = (F_MKT + F_LIM) / ((x.en - x.st) / x.en)
    P["a_cost_le_015"] = dstat(x[cost <= 0.15], "d_touch")
    P["a_room_ge3"] = dict(D=dstat(x[x.room >= 3], "d_touch"), A=dstat(x[x.room >= 3], "R_touch"))
    P["a_half_at_1R"] = dstat(x, "R_half")
    P["a_by_depth_bucket"] = {int(k): dict(A=dstat(gg, "R_touch"), D=dstat(gg, "d_touch")) for k, gg in x.groupby("bucket")}
    for col, nm in (("d_dhh20", "dhh20"), ("btc_depth", "btc_depth")):
        y = x[x[col].notna()].copy()
        y["q"] = pd.qcut(y[col], 3, labels=False, duplicates="drop")
        P[f"a_by_{nm}_tercile"] = {int(k): dict(A=dstat(gg, "R_touch"), D=dstat(gg, "d_touch"),
                                                 B=float(gg.B.mean())) for k, gg in y.groupby("q")}
    P["b_old_measure_note"] = "прежняя мера = максимум high до выхода сделки (касание) минус вход, в ATR(1h): hypotheses.b_old_measure_print"
    # (а) в режимах 0 и +1 (без контролей)
    for rg in (0, 1):
        mm = a[(a.reg == rg) & (a.u_main == 1) & (a.room >= 1) & (a.cens == 0)]
        rows = []
        for r in mm.itertuples(index=False):
            C = Coin.get(r.sym, zones)
            q = long_trade(C, r.j3, C.c[r.j3], r.st, r.tgt, r.atr1h)
            rows.append(q["R_touch"])
        mm = mm.assign(R_touch=rows)
        P[f"a_regime_{rg}"] = dstat(mm, "R_touch")
    # цель 3 ATR (B2 из AP1) на событиях (а)
    rows = []
    for sym, gg in sig.groupby("sym"):
        C = Coin.get(sym, zones)
        ev = e.merge(gg[["sym", "t2", "t3"]], on=["sym", "t2", "t3"])
        ev = ev[ev.side == 1]
        if not len(ev):
            continue
        Pp = dict(C.P, ts=C.ts, o=C.o, h=C.h, l=C.l, c=C.c)
        br = AO.branches(Pp, ev)
        rows.append(pd.DataFrame(dict(sym=sym, dayE=ev.t3_close.to_numpy() // D * D, R=br.R_B2.to_numpy(),
                                      per=np.where(ev.t3_close.to_numpy() < P1_END, "P1", "P2"))))
    if rows:
        P["a_target_3atr_B2"] = dstat(pd.concat(rows), "R")
    # (в): без условия «после отскока»; вход по close бара касания
    cc, dv = C_res["u_main"]
    S = e[(e.side == -1) & (e.bad == 0)].copy()
    S["dayE"] = S.t2 // D * D
    S = S[(S.dayE.map(reg) == -1) & (S.u_main == 1)]
    rows = []
    for sym, gg in S.groupby("sym"):
        C = Coin.get(sym, zones)
        Pp = dict(C.P, ts=C.ts, o=C.o, h=C.h, l=C.l, c=C.c)
        br = AO.branches(Pp, gg)
        rows.append(pd.DataFrame(dict(sym=sym, dayE=gg.dayE.to_numpy(), R=br.R_B0.to_numpy(),
                                      per=np.where(gg.dayE.to_numpy() < P1_END, "P1", "P2"))))
    P["c_without_after_bounce_A"] = dstat(pd.concat(rows), "R")
    rows = []
    for r in cc.itertuples(index=False):
        C = Coin.get(r.sym, zones)
        j = C.idx(r.t2)
        if j < 0:
            rows.append(np.nan); continue
        en = C.c[j]
        Lv, at = r.L, r.atr1h
        rr, _, _, _ = walk(C.o, C.h, C.l, C.c, C.P["fcum"], C.P["n_valid"], C.P["delisted"], j + 1, en, -1, Lv + at,
                           Lv - 3 * at, Lv - 3 * at, HZ, F_MKT, F_MKT, F_LIM, F_MKT)
        rows.append(rr)
    c2 = cc.assign(R_close=rows)
    c2["d_close"] = c2.R_close - c2.ctrl
    P["c_entry_close_touch_bar"] = dict(A=dstat(c2, "R_close"), D=dstat(c2[~c2.ctrl_bad], "d_close"))
    P["c_by_year"] = {int(k): dict(n=int(len(gg)), R=float(gg.Rsig.mean()), d=float(gg.d.mean())) for k, gg in cc.groupby("year")}
    # доля событий, где в тот же час > 2 монет с событием (а)
    hh = sig.t3 // H
    nco = sig.groupby(hh).sym.transform("nunique")
    P["a_share_events_gt2_coins_same_hour"] = float((nco > 2).mean())
    P["a_events_per_day"] = dict(median=float(sig.groupby("dayE").size().median()), max=int(sig.groupby("dayE").size().max()))
    # контроли «та же монета, тот же день» и «другая монета в тот же момент» — печать
    return P


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pre"
    if cmd == "pre":
        pre()
    elif cmd == "run":
        run()
