"""AP1b — реакция в зоне на 5m против той же реакции на 15m (запись reports/strategies-2026-12-03/25-prereg-AP1b-v1.0.md,
sha256 9ec76406…, журнал PR-20261208-d1b77814).

    python3 own/ap1b.py pre                       # шаги до исходов (§5): покрытие, реакции, время, расстояния, ширина стопов
    AP1B_RUN=journal python3 own/ap1b.py run      # исходы: ночью по BKK, из замороженного коммита
    AP1B_SYNTH=1 python3 own/ap1b.py run          # синтетика: 5m-путь перемешан внутри суток — проверка кода

Код панели (nb.tb_custom_px, factory.nw_t) — из main /home/user/tp-main @46f4d08, как в AP1; поэтому файл запускается скриптом.

Прочтения исполнителя (текст записи их не задаёт; записаны до исходов):
- Сетка 5m без дыр от первого до последнего бара монеты; funding накопленный — как panel.custom.bar_path, на сетке 5m.
- Голос события: есть k0 (5m-бар внутри 15m-бара Т2 с минимумом за L) и Т2 + 72 ч помещается в 5m-данные монеты.
- Вход B2_15 — close 15m-бара Т3 из klines15 (как в AP1); путь — с 5m-бара, открытого в момент закрытия 15m-бара Т3.
- Индекс бара в окне контроля считается от k0; пустой бар в розыгрыше — розыгрыш без сделки (0).
- Издержки: вход по рынку 0.07%, стоп и срок 0.07%, цель 0.02%, база — цена входа (nb.tb_custom_px).
"""
import os, sys, json, hashlib, subprocess, datetime as dt
from concurrent.futures import ProcessPoolExecutor
TPM = "/home/user/tp-main"
sys.path.insert(0, TPM)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from panel import nb                              # noqa: E402
from panel.factory import nw_t                    # noqa: E402
import ap1b_data as DATA                          # noqa: E402

REC = "/mnt/project-files/reports/strategies-2026-12-03/25-prereg-AP1b-v1.0.md"
REC_SHA = "9ec764063c167ee036f98c84dc2e6e3267516d81eb3baee7e1de8bee3f40d3b2"
EV = DATA.EV
EV_SHA = "b1269b1ddde52eea68c60c1d91bf9ab26cd2dfdba5b6c09a9ecb532c0a8c0860"
PRJ = "/mnt/project-files/data/panel/ledger/prereg/PR-20261208-d1b77814.json"
K15 = DATA.K15
FUND = "/mnt/project-files/data/panel/funding"
OUT = os.environ.get("AP1B_OUT", "/home/user/out_local/ap1b")
SEALED = "/mnt/project-files/sprint-2026-12-04/hq-sealed/ap1b"
M5, M15, H, D = 300_000, 900_000, 3_600_000, 86_400_000
CLOSED = DATA.CLOSED
WIN = 24                     # окно реакции: 2 ч = 24 бара 5m от открытия Т2
HZ = 864                     # 72 ч = 864 бара 5m от открытия Т2
MED = 288                    # медиана объёма: 24 ч
K_STOP = 1.0
F_MKT, F_LIM = 0.0005 + 0.0002, 0.0002
P1_END = 1704067200000       # 01.01.2024
NDRAW, NSEED, SEED0 = 5, 7, 20261208
SYNTH = bool(os.environ.get("AP1B_SYNTH"))
LAG = 8


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def gates(run=False):
    assert sha(REC) == REC_SHA, "запись AP1b изменилась"
    assert sha(EV) == EV_SHA, "ap1_events не тот"
    head = subprocess.check_output(["git", "-C", TPM, "rev-parse", "--short", "HEAD"]).decode().strip()
    assert head == "46f4d08", f"main в {TPM} не 46f4d08 ({head})"
    me = subprocess.check_output(["git", "-C", os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "log", "-1", "--format=%h %cI"]).decode().strip()
    st = subprocess.check_output(["git", "-C", os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "status", "--porcelain"]).decode().strip()
    if run and not SYNTH:
        assert os.environ.get("AP1B_RUN") == "journal", "исходы только с AP1B_RUN=journal"
        assert st == "", "дерево не чистое"
        j = json.load(open(PRJ))
        assert j["spec"]["sha256"] == REC_SHA, "строка журнала не про эту запись"
    return dict(main=head, code=me, git_status_empty=(st == ""), numpy=np.__version__)


# ---------------------------------------------------------------- данные монеты
def path5(sym):
    k = DATA.load5(sym)
    ts = np.arange(k.ts.iloc[0], k.ts.iloc[-1] + M5, M5, dtype=np.int64)
    g = k.set_index("ts").reindex(ts)
    o, h, l, c, v = (g[x].to_numpy(float) for x in ("o", "h", "l", "c", "v"))
    if SYNTH:
        o, h, l, c = shuffle(sym, ts, o, h, l, c)
    fp = os.path.join(FUND, f"{sym}.parquet")
    if os.path.exists(fp):
        f = pd.read_parquet(fp).sort_values("ts")
        ft, fr = f["ts"].to_numpy(np.int64), f["rate"].to_numpy(float)
        cum = np.r_[0.0, np.cumsum(np.nan_to_num(fr))]
        fcum = cum[np.searchsorted(ft, ts, side="right")]
    else:
        fcum = np.floor((ts - ts[0]) / (8 * H)) * 0.0001
    med = pd.Series(v).rolling(MED, min_periods=MED).median().shift(1).to_numpy()
    return dict(ts=ts, o=o, h=h, l=l, c=c, v=v, med=med, fcum=fcum, n_valid=len(ts), delisted=bool(ts[-1] < CLOSED - 48 * H))


def shuffle(sym, ts, o, h, l, c):
    """Синтетика: доходности 5m-баров переставлены внутри суток (связь с уровнями и событиями разорвана)."""
    import zlib
    rng = np.random.default_rng(zlib.crc32(sym.encode()))
    ok = np.isfinite(c)
    r = np.full(len(c), np.nan)
    r[1:] = np.log(c[1:] / c[:-1])
    idx = np.flatnonzero(np.isfinite(r))
    day = ts[idx] // D
    perm = idx.copy()
    for dd in np.unique(day):
        s = np.flatnonzero(day == dd)
        perm[s] = idx[s][rng.permutation(len(s))]
    hi, lo, op = np.log(h / c), np.log(l / c), np.log(o / c)
    newr = np.zeros(len(c))
    newr[idx] = r[perm]
    nc = np.full(len(c), np.nan)
    acc = np.log(c[ok][0]) + np.cumsum(np.nan_to_num(newr))
    nc[ok] = np.exp(acc[ok])
    src = np.arange(len(c))
    src[idx] = perm
    out = [nc * np.exp(np.nan_to_num(x[src])) for x in (op, hi, lo)]
    for x in out:
        x[~ok] = np.nan
    return out[0], out[1], out[2], nc


def k15(sym):
    k = pd.read_parquet(os.path.join(K15, f"{sym}.parquet"), columns=["ts", "o", "h", "l", "c"]).drop_duplicates("ts")
    return k.set_index("ts")


# ---------------------------------------------------------------- проход A: касание, окно, реакции (без исходов)
def geom_sym(args):
    sym, ev = args
    P = path5(sym)
    ts, o, h, l, c, v, med = (P[x] for x in ("ts", "o", "h", "l", "c", "v", "med"))
    n = len(ts)
    K = k15(sym)
    rows = []
    for r in ev.itertuples(index=False):
        sd, L, A, t2 = int(r.side), float(r.L), float(r.atr1h), int(r.t2)
        i2 = int(np.searchsorted(ts, t2))
        row = dict(uid=int(r.uid), vote=0, reason="", n5_in_t2=0)
        if i2 >= n or ts[i2] != t2:
            row["reason"] = "нет 5m-бара Т2"; rows.append(row); continue
        sub = np.arange(i2, min(i2 + 3, n))
        row["n5_in_t2"] = int(np.isfinite(c[sub]).sum())
        hit = (l[sub] < L) if sd == 1 else (h[sub] > L)
        hit = hit & np.isfinite(l[sub])
        if not hit.any():
            row["reason"] = "нет k0 в баре Т2"; rows.append(row); continue
        k0 = int(sub[np.argmax(hit)])
        if i2 + HZ > P["n_valid"]:
            row["reason"] = "срок за данными"; rows.append(row); continue
        we = i2 + WIN                       # окно: k0 … we−1
        j5 = -1
        for j in range(k0, min(we, n)):
            if np.isfinite(med[j]) and np.isfinite(c[j]) and v[j] >= 2 * med[j] and (
                    (sd == 1 and l[j] < L and c[j] > L) or (sd == -1 and h[j] > L and c[j] < L)):
                j5 = j; break
        row.update(vote=1, i2=i2, k0=k0, nwin=int(we - k0), j5=j5)
        # 15m-нога
        t3 = int(r.t3)
        if t3 > 0:
            j15 = int(np.searchsorted(ts, t3 + M15))      # 5m-бар, открытый в момент закрытия 15m-бара Т3
            if SYNTH:      # синтетика: 15m-бар Т3 собирается из перемешанного 5m-пути
                en15 = float(c[j15 - 1]); ext15 = float(np.nanmin(l[j15 - 3:j15]) if sd == 1 else np.nanmax(h[j15 - 3:j15]))
            else:
                b = K.loc[t3] if t3 in K.index else None
                en15 = float(b.c) if b is not None else np.nan
                ext15 = float(b.l if sd == 1 else b.h) if b is not None else np.nan
            row.update(j15=j15, en15=en15, ext15=ext15, c5_end15=float(c[j15 - 1]) if 0 < j15 <= n else np.nan)
        else:
            row.update(j15=-1, en15=np.nan, ext15=np.nan, c5_end15=np.nan)
        if j5 >= 0:
            row.update(en5=float(c[j5]), ext5=float(l[j5] if sd == 1 else h[j5]))
        else:
            row.update(en5=np.nan, ext5=np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def load_events():
    e = pd.read_parquet(EV)
    e = e[e.bad == 0].copy()
    e = e.sort_values(["sym", "side", "t2"], ascending=[True, False, True]).reset_index(drop=True)
    e["uid"] = np.arange(len(e))
    e["day"] = e.t2 // D * D
    e["per"] = np.where(e.t2 < P1_END, "P1", "P2")
    return e


def geometry(e):
    have = set(f[:-8] for f in os.listdir(os.path.join(DATA.ROOT, "k5")))
    jobs = [(s, g) for s, g in e.groupby("sym") if s in have]
    with ProcessPoolExecutor(int(os.environ.get("AP1B_PROCS", 4))) as ex:
        G = pd.concat(list(ex.map(geom_sym, jobs)), ignore_index=True)
    x = e.drop(columns=["i2"]).merge(G, on="uid", how="left")
    x["vote"] = x.vote.fillna(0).astype(int)
    x.loc[x.reason.isna() & (x.vote == 0), "reason"] = "нет 5m монеты"
    return x


# ---------------------------------------------------------------- шаги до исходов
def pre():
    head = gates()
    e = load_events()
    x = geometry(e)
    os.makedirs(OUT, exist_ok=True)
    x.to_parquet(os.path.join(OUT, "ap1b_geometry.parquet"), index=False)
    last15 = {s: int(pd.read_parquet(os.path.join(K15, f"{s}.parquet"), columns=["ts"]).ts.max()) for s in x.sym.unique()}
    dead = {s for s, t in last15.items() if t < CLOSED - 48 * H}
    res = dict(head=head, events=int(len(x)), vote=int(x.vote.sum()), reasons=x[x.vote == 0].reason.value_counts().to_dict())
    kinds = pd.concat([pd.read_csv(os.path.join(DATA.ROOT, "kinds", f)) for f in os.listdir(os.path.join(DATA.ROOT, "kinds"))])
    res["archive_files"] = dict(total=int(len(kinds)), with_header=int(kinds.header.sum()), microseconds=int(kinds.us.sum()))
    chk = os.path.join(DATA.ROOT, "check", "k5_vs_k15.csv")
    if os.path.exists(chk):
        ck = pd.read_csv(chk)
        res["check_5m_vs_15m"] = dict(bars=int(ck.n.sum()), coins_close_below_999=ck[ck.eq_c < 0.999].sym.tolist(),
                                      mean_eq=ck[[c for c in ck.columns if c.startswith("eq_")]].mean().round(5).to_dict())
    v = x[x.vote == 1].copy()
    v["r15"], v["r5"] = (v.t3 > 0), (v.j5 >= 0)
    v["grp"] = np.select([v.r15 & v.r5, v.r5 & ~v.r15, v.r15 & ~v.r5], ["обе", "только 5m", "только 15m"], "ни одной")
    rows = {}
    for nm, m in (("all", np.ones(len(v), bool)), ("u_main_P1", (v.u_main == 1) & (v.per == "P1")),
                  ("u_main_P2", (v.u_main == 1) & (v.per == "P2")), ("d_univ_P1", (v.d_univ == 1) & (v.per == "P1"))):
        g = v[m]
        both = g[g.grp == "обе"]
        t5 = (g.ts5_close - g.t2) / 60000 if "ts5_close" in g else None
        A = g.atr1h
        d5 = (g.en5 - g.L) * g.side / A
        d15 = (g.en15 - g.L) * g.side / A
        w5 = ((g.en5 - g.ext5) * g.side + 0.25 * A) / g.en5 * 100
        w15 = ((g.en15 - g.ext15) * g.side + 0.25 * A) / g.en15 * 100
        tgt = g.L + g.side * 3 * A
        rows[nm] = dict(
            events_vote=int(len(g)), groups=g.grp.value_counts().to_dict(),
            days=int(g.day.nunique()), units=int(g.groupby(["sym", "side", "day"]).ngroups),
            minutes_to_entry_5m=((g.k0 * 0 + (g.j5 - g.i2 + 1) * 5)[g.r5]).quantile([.1, .5, .9]).round(1).tolist(),
            minutes_to_entry_15m=((g.j15 - g.i2) * 5)[g.r15].quantile([.1, .5, .9]).round(1).tolist(),
            both_5m_earlier_minutes=((both.j15 - (both.j5 + 1)) * 5).quantile([.1, .5, .9]).round(1).tolist(),
            both_5m_inside_15m_t3_bar=float(((both.j5 + 1 > both.j15 - 3) & (both.j5 + 1 <= both.j15)).mean()) if len(both) else None,
            entry_above_L_atr_5m=d5[g.r5].quantile([.1, .5, .9]).round(3).tolist(),
            entry_above_L_atr_15m=d15[g.r15].quantile([.1, .5, .9]).round(3).tolist(),
            beyond_target_5m=int(((g.en5 - tgt) * g.side >= 0)[g.r5].sum()), beyond_target_15m=int(((g.en15 - tgt) * g.side >= 0)[g.r15].sum()),
            natural_stop_pct_5m=w5[g.r5].quantile([.1, .5, .9]).round(3).tolist(),
            natural_stop_pct_15m=w15[g.r15].quantile([.1, .5, .9]).round(3).tolist(),
            natural_stop_lt_067_5m=float((w5[g.r5] < 0.67).mean()), natural_stop_lt_100_5m=float((w5[g.r5] < 1.0).mean()),
            natural_stop_lt_067_15m=float((w15[g.r15] < 0.67).mean()), natural_stop_lt_100_15m=float((w15[g.r15] < 1.0).mean()),
            close15_vs_5m_mismatch=int((~np.isclose(g.en15, g.c5_end15, rtol=1e-9))[g.r15].sum()),
            win_bars=g.nwin.quantile([.1, .5, .9]).tolist())
    res["rows"] = rows
    res["dead_coins"] = dict(coins=sorted(dead), events=int(x.sym.isin(dead).sum()), vote=int(x[x.sym.isin(dead)].vote.sum()))
    res["by_year_vote_share"] = x.assign(y=pd.to_datetime(x.t2, unit="ms").dt.year).groupby("y").vote.mean().round(4).to_dict()
    fn = os.path.join(OUT, "ap1b_pre.json")
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


# ---------------------------------------------------------------- проход B: исходы
def sim(P, e_idx, en, side, st, tgt, end):
    hz = np.maximum(end - e_idx, 0).astype(np.int64)
    R, G, CST, cd, tx, mf, ma = nb.tb_custom_px(P["o"], P["h"], P["l"], P["c"], P["fcum"], P["n_valid"], P["delisted"],
                                                e_idx.astype(np.int64), en.astype(float), side.astype(np.int64),
                                                st.astype(float), tgt.astype(float), hz, F_MKT, F_MKT, F_LIM, F_MKT)
    return R, CST, cd


def leg(P, g, j_entry_next, en, st, end):
    """Сделка ноги; нет входа (NaN) или вход за целью — 0 (код −6 / −8)."""
    sd = g.side.to_numpy(np.int64)
    tgt = (g.L + g.side * 3 * g.atr1h).to_numpy(float)
    ok = np.isfinite(en) & (j_entry_next >= 0) & ((tgt - en) * sd > 0) & ((en - st) * sd > 0)
    R, C, cd = np.zeros(len(g)), np.full(len(g), np.nan), np.where(np.isfinite(en), -8, -6).astype(int)
    if ok.any():
        r_, c_, k_ = sim(P, j_entry_next[ok], en[ok], sd[ok], st[ok], tgt[ok], end[ok])
        R[ok], C[ok], cd[ok] = r_, c_, k_
    bad = np.isin(cd, (-9, -7))
    return R, C, cd, bad


def out_sym(args):
    sym, g, draws1, draws2 = args
    P = path5(sym)
    o, c = P["o"], P["c"]
    sd = g.side.to_numpy(np.int64)
    A = g.atr1h.to_numpy(float)
    i2 = g.i2.to_numpy(np.int64)
    end = i2 + HZ
    j5 = g.j5.to_numpy(np.int64)
    j15 = g.j15.to_numpy(np.int64)
    en5 = np.where(j5 >= 0, g.en5.to_numpy(float), np.nan)
    en15 = np.where(j15 >= 0, g.en15.to_numpy(float), np.nan)
    out = dict(uid=g.uid.to_numpy())
    cens = np.zeros(len(g), bool)

    def put(name, R, C, cd, bad):
        nonlocal cens
        out[f"R_{name}"], out[f"cost_{name}"], out[f"code_{name}"] = R, C, cd
        return bad

    nx5 = np.where(j5 >= 0, j5 + 1, -1)
    # главная строка: стоп 1.0 ATR от входа, конец Т2 + 72 ч
    cens |= put("5", *leg(P, g, nx5, en5, en5 - sd * K_STOP * A, end))
    cens |= put("15", *leg(P, g, j15, en15, en15 - sd * K_STOP * A, end))
    # печать: естественные стопы
    st5n = g.ext5.to_numpy(float) - sd * 0.25 * A
    st15n = g.ext15.to_numpy(float) - sd * 0.25 * A
    put("5_nat", *leg(P, g, nx5, en5, st5n, end)); put("15_nat", *leg(P, g, j15, en15, st15n, end))
    # печать: «как наблюдатель» — естественный, но не уже 1.00% цены
    def widen(en, st):
        w = (en - st) * sd / en
        return np.where(w < 0.01, en * (1 - sd * 0.01), st)
    put("5_obs", *leg(P, g, nx5, en5, widen(en5, st5n), end)); put("15_obs", *leg(P, g, j15, en15, widen(en15, st15n), end))
    # печать: срок 72 ч от своего входа
    put("5_own", *leg(P, g, nx5, en5, en5 - sd * K_STOP * A, nx5 + HZ)); put("15_own", *leg(P, g, j15, en15, en15 - sd * K_STOP * A, j15 + HZ))
    # печать: вход по открытию следующего 5m-бара
    eo5 = np.where(nx5 >= 0, o[np.clip(nx5, 0, len(o) - 1)], np.nan)
    eo15 = np.where(j15 >= 0, o[np.clip(j15, 0, len(o) - 1)], np.nan)
    put("5_open", *leg(P, g, nx5, eo5, eo5 - sd * K_STOP * A, end)); put("15_open", *leg(P, g, j15, eo15, eo15 - sd * K_STOP * A, end))
    # контроли: случайный бар окна (от k0), 5 розыгрышей на событие, 7 зёрен
    k0 = g.k0.to_numpy(np.int64)
    for nm, D_ in (("c1", draws1), ("c2", draws2)):
        if D_ is None:
            continue
        for k in range(NSEED):
            acc = np.zeros(len(g)); has = np.zeros(len(g), bool)
            for q in range(NDRAW):
                b = D_[k][:, q]
                use = b >= 0
                jb = np.where(use, k0 + b, -1)
                enb = np.where(use, c[np.clip(jb, 0, len(c) - 1)], np.nan)
                R, C, cd, bad = leg(P, g, np.where(use, jb + 1, -1), enb, enb - sd * K_STOP * A, end)
                acc += np.where(use, R, 0.0); has |= use
                cens |= bad & use
            out[f"R_{nm}_{k}"] = np.where(has, acc / NDRAW, np.nan)
    out["cens"] = cens.astype(int)
    return pd.DataFrame(out)


def make_draws(x):
    """Генератор по записи §4 п. 3: порядок — тикер ↑, лонг раньше шорта, t2 ↑ (x уже так отсортирован)."""
    d1 = {k: np.full((len(x), NDRAW), -1, np.int64) for k in range(NSEED)}
    d2 = {k: np.full((len(x), NDRAW), -1, np.int64) for k in range(NSEED)}
    m1 = np.flatnonzero((x.vote == 1).to_numpy() & (x.j5.fillna(-1) >= 0).to_numpy())
    m2 = np.flatnonzero((x.vote == 1).to_numpy())
    nwin = x.nwin.fillna(0).to_numpy(np.int64)
    for k in range(NSEED):
        g1 = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED0, k])))
        for i in m1:
            d1[k][i] = g1.integers(0, nwin[i], size=NDRAW)
        g2 = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED0, 100 + k])))
        for i in m2:
            d2[k][i] = g2.integers(0, nwin[i], size=NDRAW)
    return d1, d2


def series(df, col):
    u = df.groupby(["sym", "side", "day"])[col].mean().reset_index()
    return u.groupby("day")[col].mean().sort_index()


def stat(df, col):
    df = df[np.isfinite(df[col])]
    if len(df) < 3:
        return dict(n=int(len(df)))
    s = series(df, col)
    t = nw_t(s.to_numpy(), LAG)
    return dict(n=int(len(df)), days=int(len(s)), est=float(s.mean()), t=float(t), p=float(stats.norm.sf(t)) if np.isfinite(t) else None)


def run():
    head = gates(run=True)
    t0 = dt.datetime.now(dt.timezone.utc).isoformat()
    print("код:", head, "старт", t0, flush=True)
    e = load_events()
    x = geometry(e)
    d1, d2 = make_draws(x)
    v = x[x.vote == 1]
    jobs = []
    for s, g in v.groupby("sym"):
        idx = g.index.to_numpy()
        jobs.append((s, g, {k: d1[k][idx] for k in range(NSEED)}, {k: d2[k][idx] for k in range(NSEED)}))
    with ProcessPoolExecutor(int(os.environ.get("AP1B_PROCS", 4))) as ex:
        O = pd.concat(list(ex.map(out_sym, jobs)), ignore_index=True)
    T = v.merge(O, on="uid")
    T = T[T.cens == 0].copy()
    T["D"] = T.R_5 - T.R_15
    for sfx in ("nat", "obs", "own", "open"):
        T[f"D_{sfx}"] = T[f"R_5_{sfx}"] - T[f"R_15_{sfx}"]
    hi = (T.cost_5 > 0.15) | (T.cost_15 > 0.15)
    T["D_lowcost"] = np.where(hi, np.nan, T.D)
    for k in range(NSEED):
        T[f"C1_{k}"] = np.where(T.j5 >= 0, T.R_5 - T[f"R_c1_{k}"], np.nan)
        T[f"C2_{k}"] = T.R_5 - T[f"R_c2_{k}"]
    tag = "_synth" if SYNTH else ""
    outd = OUT
    os.makedirs(outd, exist_ok=True)
    T.to_parquet(os.path.join(outd, f"ap1b_trades{tag}.parquet"), index=False)
    rows = dict(u_main_P1=(T.u_main == 1) & (T.per == "P1"), u_main_P2=(T.u_main == 1) & (T.per == "P2"),
                d_univ_P1=(T.d_univ == 1) & (T.per == "P1"), d_univ_P2=(T.d_univ == 1) & (T.per == "P2"))
    res = dict(record=REC, record_sha256=REC_SHA, ledger="PR-20261208-d1b77814", head=head, synthetic=SYNTH, started_utc=t0,
               events_vote=int(len(v)), censored=int(len(v) - len(T)))
    HR = {}
    for nm, m in rows.items():
        g = T[m]
        HR[nm] = dict(D=stat(g, "D"), B2_5=stat(g, "R_5"), B2_15=stat(g, "R_15"), D_lowcost=stat(g, "D_lowcost"),
                     **{f"D_{s}": stat(g, f"D_{s}") for s in ("nat", "obs", "own", "open")},
                     C1=[stat(g, f"C1_{k}") for k in range(NSEED)], C2=[stat(g, f"C2_{k}") for k in range(NSEED)])
    g = T[rows["u_main_P1"]]
    HR["u_main_P1_by_group"] = {grp: stat(g[np.select([(g.t3 > 0) & (g.j5 >= 0), g.j5 >= 0, g.t3 > 0], ["обе", "только 5m", "только 15m"], "ни одной") == grp], "D")
                               for grp in ("обе", "только 5m", "только 15m")}
    HR["u_main_P1_by_side"] = {int(s_): stat(g[g.side == s_], "D") for s_ in (1, -1)}
    HR["u_main_P1_by_year"] = {int(y): stat(g[pd.to_datetime(g.t2, unit="ms").dt.year == y], "D") for y in (2021, 2022, 2023)}
    hr = (g.t2 % D) / H
    HR["u_main_P1_window_serega"] = dict(in_=stat(g[(hr >= 2) & (hr < 14)], "D"), out=stat(g[(hr < 2) | (hr >= 14)], "D"))
    HR["cost_gt015_share"] = dict(leg5=float((T.cost_5 > 0.15).mean()), leg15=float((T.cost_15 > 0.15).mean()))
    # пустая мера: перестановка ног внутри события (200 раз), МРЭ
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED0, 999])))
    tt = []
    for _ in range(200):
        flip = rng.integers(0, 2, len(g)) * 2 - 1
        tt.append(stat(g.assign(Dp=g.D * flip), "Dp")["t"])
    HR["perm_t_quantiles"] = np.nanquantile(tt, [.05, .5, .95, .99]).round(3).tolist()
    res["rows"] = HR
    # слова
    m = HR["u_main_P1"]
    c1 = m["D"].get("est", -1) >= 0.0005 * 100 and (m["D"].get("t") or -9) > 3
    c2 = (HR["u_main_P2"]["D"].get("est") or -1) > 0 and (HR["d_univ_P1"]["D"].get("est") or -1) > 0
    c3 = all((q.get("est") or -1) > 0 and (q.get("t") or -9) > 2 for q in m["C1"])
    c4 = (m["D_lowcost"].get("est") or -1) > 0
    word = "прошло по записи" if (c1 and c2 and c3 and c4) else "не прошло"
    if word == "прошло по записи" and (m["B2_5"].get("est") or 0) <= 0:
        word += " — лучшая из двух минусовых (правилом входа не становится)"
    res["conditions"] = dict(main=c1, sign_P2_d_univ=c2, better_than_random_all_seeds=c3, without_cost_gt015=c4,
                             level1_P2_t_gt2=(HR["u_main_P2"]["D"].get("t") or -9) > 2)
    res["word"] = word
    res["p_one_sided"] = m["D"].get("p")
    res["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    fn = os.path.join(outd, f"ap1b_result{tag}.json")
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(dict(word=word, conditions=res["conditions"], D=m["D"], C1_t=[q.get("t") for q in m["C1"]]), ensure_ascii=False, default=str))
    print("записано", fn)


if __name__ == "__main__":
    {"pre": pre, "run": run}[sys.argv[1]]()
