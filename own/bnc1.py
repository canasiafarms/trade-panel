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


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pre"
    if cmd == "pre":
        pre()
    elif cmd == "run":
        run()
