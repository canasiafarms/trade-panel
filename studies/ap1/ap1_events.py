"""AP1: события и признаки (без исходов). Запуск: python ap1_events.py OUT_DIR"""
import os, sys, math
import numpy as np, pandas as pd, duckdb
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, "/home/user/trade-panel")
import ap1_core as A

M15, H, D = A.M15, A.H, A.D
LIFE = 30 * D
SESS = [0, 7 * 60, 13 * 60 + 30, 21 * 60]           # минуты UTC начала сессий
_G = {}


def btc():
    if "btc" not in _G:
        ts, o, h, l, c, v = A.load15("BTCUSDT")
        a = A.atr_at_close(ts, o, h, l, c)
        con = duckdb.connect(); con.execute("SET enable_progress_bar=false")
        r = con.execute("SELECT ts, f_btc_regime FROM '/home/user/data/panel/panel_20*.parquet' WHERE sym='BTCUSDT' ORDER BY ts").df()
        _G["btc"] = (ts, o, c, a, r.ts.to_numpy(np.int64), r.f_btc_regime.to_numpy(float))
    return _G["btc"]


def sess_start(t):
    day = t // D * D
    mins = (t - day) // 60000
    k = max(i for i, s in enumerate(SESS) if s <= mins)
    cur = day + SESS[k] * 60000
    prev = day + SESS[k - 1] * 60000 if k > 0 else day - D + SESS[-1] * 60000
    return k, cur, prev


def one(sym):
    ts, o, h, l, c, v = A.load15(sym)
    n = len(ts)
    if n < 2000:
        return None
    atrc = A.atr_at_close(ts, o, h, l, c)
    atrb = np.r_[np.nan, atrc[:-1]]                       # ATR к открытию бара
    med96 = pd.Series(v).rolling(96, min_periods=96).median().shift(1).to_numpy()
    lo, hi = A.swings_4h(ts, o, h, l, c)
    # свинги 15m (3/3, строгие) для начала подхода
    hs = pd.Series(h); ls = pd.Series(l)
    sh15 = (hs > hs.shift(1).rolling(3).max()) & (hs > hs[::-1].shift(1).rolling(3).max()[::-1])
    sl15 = (ls < ls.shift(1).rolling(3).min()) & (ls < ls[::-1].shift(1).rolling(3).min()[::-1])
    SH, SL = np.flatnonzero(sh15.to_numpy()), np.flatnonzero(sl15.to_numpy())
    oi = None
    fo = f"/home/user/data/oi5/{sym}.parquet"
    if os.path.exists(fo):
        oi = pd.read_parquet(fo)
        oit, oiv = oi.ts.to_numpy(np.int64) + 10 * 60000, oi.oi.to_numpy(float)     # известно через 10 мин после метки
    bts, bo, bc, ba, rts, rreg = btc()
    zones_rows, ev_rows = [], []
    for side, Z in ((1, lo), (-1, hi)):
        if not Z:
            continue
        lvl = np.array([z[0] for z in Z]); tconf = np.array([z[2] for z in Z], np.int64)
        s0 = np.searchsorted(ts, tconf); s0 = np.where(s0 < n, s0, -1)
        T2, ARM, T1, END = A.scan(ts, h, l, c, atrc, lvl, s0, side, LIFE)
        zones_rows.append(pd.DataFrame(dict(sym=sym, side=side, L=lvl, t_conf=tconf, t2=np.where(T2 >= 0, ts[np.maximum(T2, 0)], -1),
                                            armed=ARM >= 0, end=END)))
        # все касания (для A4): индекс, уровень, отскок >= 1 ATR за 8 баров
        tidx = T2[T2 >= 0]; tl = lvl[T2 >= 0]
        bounce = np.zeros(len(tidx), bool)
        for q, (i, L) in enumerate(zip(tidx, tl)):
            j2 = min(n, i + 8)
            a = atrb[i]
            if np.isfinite(a):
                bounce[q] = (np.nanmax(h[i:j2]) - L >= a) if side == 1 else (L - np.nanmin(l[i:j2]) >= a)
        order = np.argsort(tidx); tidx, tl, bounce = tidx[order], tl[order], bounce[order]
        # события: взведённые касания; на баре одно событие — ближайшая зона
        ok = (T2 >= 0) & (ARM >= 0)
        df = pd.DataFrame(dict(z=np.flatnonzero(ok), i2=T2[ok], L=lvl[ok], t1=T1[ok], tconf=tconf[ok]))
        if df.empty:
            continue
        nz_bar = df.groupby("i2").size()
        df = df.sort_values(["i2", "L"], ascending=[True, side == -1]).groupby("i2").head(1)   # лонг: верхняя, шорт: нижняя
        df["n_zones_bar"] = df.i2.map(nz_bar).to_numpy()
        piv = SH if side == 1 else SL
        for r in df.itertuples(index=False):
            i2, L = int(r.i2), float(r.L)
            a2 = atrb[i2]
            t1eff = r.t1 if r.t1 >= 0 else i2
            # начало подхода: последний свинг 15m раньше Т1, подтверждённый (p+3 <= i2-1) к бару Т2
            k = np.searchsorted(piv, t1eff) - 1
            shifted = False
            while k >= 0 and piv[k] + 3 > i2 - 1:
                k -= 1; shifted = True
            if k < 0 or not np.isfinite(a2) or a2 <= 0:
                ev_rows.append(dict(side=side, i2=i2, L=L, bad=1)); continue
            p = int(piv[k]); N = i2 - p
            start = h[p] if side == 1 else l[p]
            height = (start - L) * side / a2
            speed = height / (N / 4)
            seg_h, seg_l = h[p:i2], l[p:i2]
            if side == 1:
                rm = np.minimum.accumulate(np.where(np.isnan(seg_l), np.inf, seg_l))
                pb = np.nanmax(seg_h[1:] - rm[:-1]) / a2 if N > 1 else 0.0
            else:
                rm = np.maximum.accumulate(np.where(np.isnan(seg_h), -np.inf, seg_h))
                pb = np.nanmax(rm[:-1] - seg_l[1:]) / a2 if N > 1 else 0.0
            if N < 8:
                a3 = np.nan
            else:
                last = max(4, math.ceil(N / 3)); s = np.arange(i2 - last, i2); f, g = s[: last // 2], s[last // 2:]
                rng1, rng2 = np.nanmean(h[f] - l[f]), np.nanmean(h[g] - l[g])
                ext = (np.nanmin(l[g]) > np.nanmin(l[f])) if side == 1 else (np.nanmax(h[g]) < np.nanmax(h[f]))
                a3 = float(ext and rng2 < rng1)
            # Т3
            t3 = -1
            for j in range(i2, min(n, i2 + 8)):
                if np.isfinite(med96[j]) and v[j] >= 2 * med96[j] and (
                        (side == 1 and l[j] < L and c[j] > L) or (side == -1 and h[j] > L and c[j] < L)):
                    t3 = j; break
            # A4
            q0, q1 = np.searchsorted(tidx, p), np.searchsorted(tidx, i2)
            a4n, a4b = int(q1 - q0), int(bounce[q0:q1].sum())
            # A6
            doi = np.nan
            if oi is not None:
                u0, u1 = np.searchsorted(oit, ts[p], "right") - 1, np.searchsorted(oit, ts[i2], "right") - 1
                if u0 >= 0 and u1 >= 0 and ts[p] - oit[u0] <= 3 * H and ts[i2] - oit[u1] <= 3 * H:
                    doi = oiv[u1] / oiv[u0] - 1
            # A7
            b0, b1 = np.searchsorted(bts, ts[p]), np.searchsorted(bts, ts[i2]) - 1
            bmove = np.nan
            if 0 <= b0 < len(bts) and b1 >= 0 and bts[b0] == ts[p]:
                ab = ba[b1]
                bmove = (bc[b1] - bo[b0]) / ab if np.isfinite(ab) and ab > 0 else np.nan
            rr = np.searchsorted(rts, ts[i2] // H * H - H)
            reg = rreg[rr] if rr < len(rts) and rts[rr] == ts[i2] // H * H - H else np.nan
            # A8
            sk, scur, sprev = sess_start(int(ts[i2]))
            ic, ip = np.searchsorted(ts, scur), np.searchsorted(ts, sprev)
            dcur = ts[i2] // D * D; idc, idp = np.searchsorted(ts, dcur), np.searchsorted(ts, dcur - D)
            if side == 1:
                sw_s = bool(i2 > ic and ic > ip and np.nanmin(l[ic:i2]) < np.nanmin(l[ip:ic]))
                sw_d = bool(i2 > idc and idc > idp and np.nanmin(l[idc:i2]) < np.nanmin(l[idp:idc]))
            else:
                sw_s = bool(i2 > ic and ic > ip and np.nanmax(h[ic:i2]) > np.nanmax(h[ip:ic]))
                sw_d = bool(i2 > idc and idc > idp and np.nanmax(h[idc:i2]) > np.nanmax(h[idp:idc]))
            ev_rows.append(dict(side=side, i2=i2, t2=int(ts[i2]), L=L, bad=0, t_conf=int(r.tconf), t1=int(ts[r.t1]) if r.t1 >= 0 else -1,
                                t3=int(ts[t3]) if t3 >= 0 else -1, t3_close=int(ts[t3] + M15) if t3 >= 0 else -1,
                                n_zones_bar=int(r.n_zones_bar), p=int(ts[p]), start_shifted=shifted, appr_bars=N,
                                height_atr=height, speed=speed, pullback_atr=pb, a3=a3, a4_n=a4n, a4_bounce=a4b,
                                d_oi=doi, btc_move_atr=bmove, btc_regime=reg, age_h=(ts[i2] - r.tconf) / H,
                                session=sk, sweep_prev_sess=sw_s, sweep_prev_day=sw_d, atr1h=a2))
    ev = pd.DataFrame(ev_rows)
    if len(ev):
        ev.insert(0, "sym", sym)
    zs = pd.concat(zones_rows) if zones_rows else None
    return ev, zs


def universe():
    d = pd.read_parquet("/home/user/data/panel/daily.parquet",
                        columns=["sym", "day", "d_turnover_med30", "d_age_d", "d_tradable", "d_tradfi", "d_univ"])
    e = d[(d.d_age_d >= 90) & (d.d_tradable == 1) & (d.d_tradfi == 0) & d.d_turnover_med30.notna() & (d.sym != "BTCUSDT")].copy()
    e["rk"] = e.groupby("day")["d_turnover_med30"].rank(ascending=False, method="first")
    u = e[e.rk <= 40][["sym", "day"]].assign(u_main=1)
    du = d[(d.d_univ == 1) & (d.sym != "BTCUSDT")][["sym", "day"]].assign(d_univ=1)
    m = u.merge(du, on=["sym", "day"], how="outer").fillna(0)
    m["day_active"] = m["day"] + D
    return m[["sym", "day_active", "u_main", "d_univ"]]


def main(out):
    syms = [x.strip() for x in open("/home/user/data/u_main_ever.txt") if x.strip() and x.strip() != "BTCUSDT"]
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(one, syms))
    ev = pd.concat([r[0] for r in res if r is not None and len(r[0])], ignore_index=True)
    zs = pd.concat([r[1] for r in res if r is not None and r[1] is not None], ignore_index=True)
    u = universe()
    for df, tcol in ((ev, "t2"), (zs, "t_conf")):
        df["day_active"] = df[tcol] // D * D
        x = df.merge(u, on=["sym", "day_active"], how="left")
        df["u_main"], df["d_univ"] = x["u_main"].fillna(0).astype(int).to_numpy(), x["d_univ"].fillna(0).astype(int).to_numpy()
    os.makedirs(out, exist_ok=True)
    ev.to_parquet(os.path.join(out, "ap1_events_raw.parquet"), index=False)
    zs.to_parquet(os.path.join(out, "ap1_zones.parquet"), index=False)
    print(len(syms), "монет;", len(zs), "зон;", len(ev), "событий (bad", int(ev.bad.sum()), ")")


if __name__ == "__main__":
    main(sys.argv[1])
