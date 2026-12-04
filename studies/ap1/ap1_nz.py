"""AP1 §7 контроли: не-зоны (200 наборов), сдвинутая зона (±1 ATR). Тот же конвейер, что у настоящих зон:
взвод, Т1/Т2/Т3, одно событие на бар (ближайшая зона), признаки скорость/откат/A3, ветки B0 и B2 (ap1_out.branches).
Не-зона: на каждую настоящую зону — та же монета, случайный 15m-бар r того же календарного месяца UTC, что и подтверждение
зоны; псевдоуровень на том же расстоянии от цены в ATR(1h), на каком настоящий L был в момент подтверждения:
dist = side·(close[s0−1] − L)/ATR[s0−1];  L' = close[r] − side·dist·ATR[r]; зона живёт с бара r+1, срок 30 дней.
Сдвинутая зона: L ± 1·ATR[s0−1], время то же.
Запуск: python ap1_nz.py OUT_DIR [N_SETS]  ->  OUT_DIR/ap1_ctrl_events.parquet (set: 0..N−1 не-зоны, −1 настоящие
(самопроверка), −2 сдвиг +1 ATR, −3 сдвиг −1 ATR). Исходы B0/B2 считаются в том же проходе — запускать после 05.12 05:00 UTC.
С --no-outcomes — только события и признаки (для самопроверки до исходов)."""
import os, sys, math, hashlib
import numpy as np, pandas as pd
from numba import njit
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, "/home/user/trade-panel")
import ap1_core as A
import ap1_out as AO
from panel.custom import bar_path

M15, H, D = A.M15, A.H, A.D
LIFE = 30 * D


@njit(cache=True)
def feats(h, l, c, v, med96, atrb, piv, i2s, t1s, Ls, side):
    m = len(i2s)
    n = len(h)
    P = np.full(m, -1, np.int64); SH = np.zeros(m, np.int8); NN = np.zeros(m, np.int64)
    HT = np.full(m, np.nan); SP = np.full(m, np.nan); PB = np.full(m, np.nan); A3 = np.full(m, np.nan)
    T3 = np.full(m, -1, np.int64); BAD = np.zeros(m, np.int8)
    for q in range(m):
        i2 = i2s[q]; L = Ls[q]
        a2 = atrb[i2]
        t1eff = t1s[q] if t1s[q] >= 0 else i2
        k = np.searchsorted(piv, t1eff) - 1
        shifted = 0
        while k >= 0 and piv[k] + 3 > i2 - 1:
            k -= 1; shifted = 1
        if k < 0 or not np.isfinite(a2) or a2 <= 0:
            BAD[q] = 1
            continue
        p = piv[k]; N = i2 - p
        start = h[p] if side == 1 else l[p]
        height = (start - L) * side / a2
        P[q] = p; SH[q] = shifted; NN[q] = N; HT[q] = height; SP[q] = height / (N / 4)
        # откат: максимальный отскок от бегущего экстремума внутри подхода
        if N > 1:
            best = -np.inf
            if side == 1:
                rm = np.inf
                for t in range(p, i2 - 1):
                    if not np.isnan(l[t]) and l[t] < rm:
                        rm = l[t]
                    x = h[t + 1] - rm
                    if not np.isnan(x) and x > best:
                        best = x
            else:
                rm = -np.inf
                for t in range(p, i2 - 1):
                    if not np.isnan(h[t]) and h[t] > rm:
                        rm = h[t]
                    x = rm - l[t + 1]
                    if not np.isnan(x) and x > best:
                        best = x
            PB[q] = best / a2
        else:
            PB[q] = 0.0
        if N >= 8:
            last = max(4, math.ceil(N / 3)); s0 = i2 - last; half = last // 2
            r1 = 0.0; n1 = 0; r2 = 0.0; n2 = 0
            e1 = np.inf if side == 1 else -np.inf; e2 = e1
            for t in range(s0, s0 + half):
                x = h[t] - l[t]
                if not np.isnan(x):
                    r1 += x; n1 += 1
                if side == 1:
                    if not np.isnan(l[t]) and l[t] < e1: e1 = l[t]
                else:
                    if not np.isnan(h[t]) and h[t] > e1: e1 = h[t]
            for t in range(s0 + half, i2):
                x = h[t] - l[t]
                if not np.isnan(x):
                    r2 += x; n2 += 1
                if side == 1:
                    if not np.isnan(l[t]) and l[t] < e2: e2 = l[t]
                else:
                    if not np.isnan(h[t]) and h[t] > e2: e2 = h[t]
            rng1 = r1 / n1 if n1 else np.nan; rng2 = r2 / n2 if n2 else np.nan
            ext = (e2 > e1) if side == 1 else (e2 < e1)
            A3[q] = 1.0 if (ext and rng2 < rng1) else 0.0
        for j in range(i2, min(n, i2 + 8)):
            if np.isfinite(med96[j]) and v[j] >= 2 * med96[j] and (
                    (side == 1 and l[j] < L and c[j] > L) or (side == -1 and h[j] > L and c[j] < L)):
                T3[q] = j
                break
    return P, SH, NN, HT, SP, PB, A3, T3, BAD


def seed(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")


def prep(sym):
    ts, o, h, l, c, v = A.load15(sym)
    atrc = A.atr_at_close(ts, o, h, l, c)
    atrb = np.r_[np.nan, atrc[:-1]]
    med96 = pd.Series(v).rolling(96, min_periods=96).median().shift(1).to_numpy()
    hs = pd.Series(h); ls = pd.Series(l)
    sh15 = (hs > hs.shift(1).rolling(3).max()) & (hs > hs[::-1].shift(1).rolling(3).max()[::-1])
    sl15 = (ls < ls.shift(1).rolling(3).min()) & (ls < ls[::-1].shift(1).rolling(3).min()[::-1])
    return dict(ts=ts, o=o, h=h, l=l, c=c, v=v, atrc=atrc, atrb=atrb, med96=med96,
                SH=np.flatnonzero(sh15.to_numpy()).astype(np.int64), SL=np.flatnonzero(sl15.to_numpy()).astype(np.int64))


def events_from_levels(X, side, lvl, s0):
    ts = X["ts"]
    T2, ARM, T1, END = A.scan(ts, X["h"], X["l"], X["c"], X["atrc"], lvl, s0, side, LIFE)
    ok = (T2 >= 0) & (ARM >= 0)
    if not ok.any():
        return None
    df = pd.DataFrame(dict(i2=T2[ok], L=lvl[ok], t1i=T1[ok]))
    df = df.sort_values(["i2", "L"], ascending=[True, side == -1]).groupby("i2").head(1)
    piv = X["SH"] if side == 1 else X["SL"]
    i2 = df.i2.to_numpy(np.int64)
    P, SH, NN, HT, SP, PB, A3, T3, BAD = feats(X["h"], X["l"], X["c"], X["v"], X["med96"], X["atrb"], piv, i2,
                                               df.t1i.to_numpy(np.int64), df.L.to_numpy(float), side)
    out = pd.DataFrame(dict(side=side, t2=ts[i2], L=df.L.to_numpy(), t1=np.where(df.t1i >= 0, ts[np.maximum(df.t1i, 0)], -1),
                            t3=np.where(T3 >= 0, ts[np.maximum(T3, 0)], -1), speed=SP, pullback_atr=PB, a3=A3,
                            height_atr=HT, appr_bars=NN, start_shifted=SH, bad=BAD, atr1h=X["atrb"][i2]))
    return out[out.bad == 0]


def one(args):
    sym, zs, n_sets, outcomes = args
    X = prep(sym)
    ts, c, atrc = X["ts"], X["c"], X["atrc"]
    n = len(ts)
    Pb = bar_path(sym, "15m", AO.PARQ) if outcomes else None
    res = []
    month = pd.to_datetime(ts, unit="ms").to_period("M").asi8 if False else (pd.DatetimeIndex(pd.to_datetime(ts, unit="ms")).year * 12 + pd.DatetimeIndex(pd.to_datetime(ts, unit="ms")).month).to_numpy()
    okbar = np.isfinite(c) & np.isfinite(atrc) & (np.arange(n) >= 100) & (np.arange(n) + 1 < n)
    for side in (1, -1):
        z = zs[zs.side == side]
        if z.empty:
            continue
        L = z.L.to_numpy(float)
        s0 = np.searchsorted(ts, z.t_conf.to_numpy(np.int64))
        good = (s0 >= 1) & (s0 < n)
        L, s0 = L[good], s0[good]
        ref = s0 - 1
        aref = atrc[ref]
        dist = side * (c[ref] - L) / aref
        fin = np.isfinite(dist) & np.isfinite(aref) & (aref > 0)
        sets = [(-1, L, s0), (-2, L + aref, s0), (-3, L - aref, s0)]
        zm = month[s0]
        rng = np.random.default_rng(seed(f"{sym}|{side}"))
        cand_by_m = {m_: np.flatnonzero(okbar & (month == m_)) for m_ in np.unique(zm)}
        for k in range(n_sets):
            r = np.full(len(L), -1, np.int64)
            for m_, cand in cand_by_m.items():
                sel = np.flatnonzero((zm == m_) & fin)
                if len(cand) and len(sel):
                    r[sel] = rng.choice(cand, len(sel))
            okr = r >= 0
            Lp = np.where(okr, c[np.maximum(r, 0)] - side * dist * atrc[np.maximum(r, 0)], np.nan)
            sets.append((k, Lp[okr], (r + 1)[okr]))
        for sid, lv, ss in sets:
            fin2 = np.isfinite(lv) & (lv > 0)
            e = events_from_levels(X, side, np.ascontiguousarray(lv[fin2]), np.ascontiguousarray(ss[fin2].astype(np.int64)))
            if e is None or e.empty:
                continue
            e.insert(0, "set", sid)
            if outcomes:
                b = AO.branches(Pb, e)
                for col in ("R_B0", "R_B2", "code_B0", "trade_B2", "cost_B0", "cost_B2"):
                    e[col] = b[col].to_numpy()
            res.append(e)
    if not res:
        return None
    out = pd.concat(res, ignore_index=True)
    out["has_t3"] = (out.t3 > 0).astype(np.int8)
    out["has_t1"] = (out.t1 > 0).astype(np.int8)
    keep = ["set", "side", "t2", "has_t1", "has_t3", "speed", "pullback_atr", "a3", "atr1h"] + \
           [c_ for c_ in ("R_B0", "R_B2", "code_B0", "trade_B2", "cost_B0", "cost_B2") if c_ in out]
    out = out[keep]
    out["set"] = out["set"].astype(np.int16); out["side"] = out["side"].astype(np.int8)
    for col in ("speed", "pullback_atr", "a3", "atr1h", "R_B0", "R_B2", "cost_B0", "cost_B2"):
        if col in out:
            out[col] = out[col].astype("float32")
    for col in ("code_B0", "trade_B2"):
        if col in out:
            out[col] = out[col].astype(np.int8)
    out.insert(0, "sym", sym)
    return out


def main(out, n_sets=200, outcomes=True):
    zs = pd.read_parquet(os.path.join(out, "ap1_zones.parquet"))
    jobs = [(s, g, n_sets, outcomes) for s, g in zs.groupby("sym")]
    with ProcessPoolExecutor(3) as ex:
        parts = [p for p in ex.map(one, jobs) if p is not None]
    r = pd.concat(parts, ignore_index=True)
    name = "ap1_ctrl_events.parquet" if outcomes else "ap1_ctrl_events_noout.parquet"
    r.to_parquet(os.path.join(out, name), index=False)
    print(len(r), "событий;", r.groupby("set").size().describe().to_dict())


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], int(a[1]) if len(a) > 1 else 200, outcomes="--no-outcomes" not in sys.argv)
