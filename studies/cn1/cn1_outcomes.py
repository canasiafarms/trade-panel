"""CN1: исходы по записи 13-prereg-CN1-v1.0.md (ряд А, ряд Б, строка 4h, К2, вторичные). Запуск только после
разрешения прогона (журнал/штаб): python cn1_outcomes.py EVENTS.parquet OUT_DIR [--dry]

--dry: время каждого события заменяется случайным часом той же монеты (проверка кода без чтения исходов записи).
Издержки: тейкер 0.05% + проскальзывание 0.02% на вход и на любой выход (запись: «taker на вход и на выход»), funding.
"""
import os, sys, json, math
import numpy as np, pandas as pd
sys.path.insert(0, "/home/user/trade-panel"); sys.path.insert(0, os.path.dirname(__file__))
from panel import nb
from panel.custom import bar_path
from panel.factory import nw_t

PANEL, PARQ = "/home/user/data/panel", "/home/user/data/parquet"
H, D = 3_600_000, 86_400_000
FEE = 0.0005 + 0.0002
P_COLS = ["ts", "close", "f_atr1h_pct", "f_atr4h_pct", "f_liq_up_4h", "f_liq_dn_4h", "f_liq_dn_D", "f_liq_up_D", "f_tradable",
          "f_c1h_clv", "f_struct_4h", "f_struct_D", "f_c4h_hammer", "f_c4h_engulf", "f_c4h_pierce"]
REG = None


def btc_regime():
    global REG
    if REG is None:
        import duckdb
        c = duckdb.connect(); c.execute("SET enable_progress_bar=false")
        REG = c.execute("SELECT ts, f_btc_regime FROM '/home/user/data/panel/panel_20*.parquet' WHERE sym='BTCUSDT'").df().set_index("ts")["f_btc_regime"]
    return REG


def sym_data(sym):
    P = bar_path(sym, "1h", PARQ)
    g = pd.read_parquet(os.path.join(PANEL, "sym", f"{sym}.parquet"), columns=P_COLS).drop_duplicates("ts").set_index("ts").reindex(P["ts"])
    return P, g


def run_geom(P, ev_i, side, stop_px, tgt_px, hz, en):
    R, G, CST, cd, tx, mf, ma = nb.tb_custom_px(P["o"], P["h"], P["l"], P["c"], P["fcum"], P["n_valid"], P["delisted"],
                                               ev_i, en, side, stop_px, tgt_px, hz, FEE, FEE, FEE, FEE)
    return R, G, CST, cd


def per_sym(args):
    sym, ev, dry, seed, minimal = args
    P, g = sym_data(sym)
    ts, o, h, l, c = P["ts"], P["o"], P["h"], P["l"], P["c"]
    n = len(ts)
    ev = ev.copy()
    i = np.searchsorted(ts, ev["ts"].to_numpy(np.int64))
    if dry:
        rng = np.random.default_rng(seed)
        i = rng.integers(30, max(31, n - 300), len(ev))
        ev["ts"] = ts[i]
    ok = (i >= 1) & (i + 1 < n) & (ts[np.minimum(i, n - 1)] == ev["ts"].to_numpy(np.int64))
    i = np.where(ok, i, 1)
    e = i + 1
    sd = ev["side"].to_numpy(np.int64)
    en = o[e]
    atr = g["f_atr1h_pct"].to_numpy()[i] * g["close"].to_numpy()[i]
    hz120 = np.full(len(ev), 120, np.int64)
    # ряд А
    stopA = np.where(sd == 1, np.minimum(l[i], l[i - 1]) - 0.1 * atr, np.maximum(h[i], h[i - 1]) + 0.1 * atr)
    riskA = (en - stopA) * sd
    tgtA = en + sd * 3 * riskA
    RA, GA, CA, cdA = run_geom(P, e, sd, stopA, tgtA, hz120, en)
    # ряд Б
    stopB, tgtB = en - sd * atr, en + sd * 3 * atr
    RB, GB, CB, cdB = run_geom(P, e, sd, stopB, tgtB, hz120, en)
    if minimal:
        res = pd.DataFrame(dict(R_A=RA, cost_A=CA, code_A=cdA, R_B=RB), index=ev.index)
        res.loc[~ok, :] = np.nan
        return pd.concat([ev, res], axis=1)
    # структурная цель (вторичная): ближайший неснятый свинг 4h на закрытии t
    a4 = g["f_atr4h_pct"].to_numpy()[i] * g["close"].to_numpy()[i]
    liq = np.where(sd == 1, g["f_liq_up_4h"].to_numpy()[i], g["f_liq_dn_4h"].to_numpy()[i])
    tS = g["close"].to_numpy()[i] + sd * liq * a4
    roomR = (tS - en) * sd / riskA
    tS = np.where(roomR >= 1.5, tS, np.nan)
    RS, GS, CS, cdS = run_geom(P, e, sd, stopA, tS, hz120, en)
    RS = np.where(np.isfinite(tS), RS, np.nan)
    # MFE/MAE за 5, 10, 20 баров (R ряда А), знаковый ход 24 ч в ATR
    out = dict()
    for k in (5, 10, 20):
        mfe, mae = np.full(len(ev), np.nan), np.full(len(ev), np.nan)
        for q in range(len(ev)):
            a, b = e[q], min(n, e[q] + k)
            if b > a and riskA[q] > 0:
                if sd[q] == 1:
                    mfe[q], mae[q] = (np.nanmax(h[a:b]) - en[q]) / riskA[q], (np.nanmin(l[a:b]) - en[q]) / riskA[q]
                else:
                    mfe[q], mae[q] = (en[q] - np.nanmin(l[a:b])) / riskA[q], (en[q] - np.nanmax(h[a:b])) / riskA[q]
        out[f"mfe{k}"], out[f"mae{k}"] = mfe, mae
    j24 = np.minimum(e + 23, n - 1)
    mv24 = np.where(e + 23 < n, (c[j24] - en) * sd / atr, np.nan)
    reg = btc_regime().reindex(ev["ts"].to_numpy() // H * H).to_numpy()   # строка t = час t, f_* на его закрытии
    res = pd.DataFrame(dict(R_A=RA, G_A=GA, cost_A=CA, code_A=cdA, risk_pct_A=riskA / en, R_B=RB, cost_B=CB, code_B=cdB,
                            R_S=RS, roomS_R=roomR, mv24_atr=mv24, btc_regime=reg,
                            struct_4h=g["f_struct_4h"].to_numpy()[i], struct_D=g["f_struct_D"].to_numpy()[i],
                            clv=g["f_c1h_clv"].to_numpy()[i], **out), index=ev.index)
    bad = ~ok
    res.loc[bad, :] = np.nan
    return pd.concat([ev, res], axis=1)


def main(evp, out, dry=False, minimal=False, name=None):
    ev = pd.read_parquet(evp)
    if "side" in ev and ev["side"].dtype == object:
        ev["side"] = np.where(ev.side == "L", 1, -1)
    if "t" in ev and "ts" not in ev:
        ev = ev.rename(columns={"t": "ts"})
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(s, g, dry, k, minimal) for k, (s, g) in enumerate(ev.groupby("sym"))]
    with ProcessPoolExecutor(3) as ex:
        parts = list(ex.map(per_sym, jobs))
    r = pd.concat(parts).sort_index()
    os.makedirs(out, exist_ok=True)
    r.to_parquet(os.path.join(out, (name or "cn1_outcomes") + ("_dry" if dry else "") + ".parquet"), index=False)
    print(len(r), "строк; NaN R_A", round(float(r.R_A.isna().mean()), 4), "NaN R_B", round(float(r.R_B.isna().mean()), 4))


if __name__ == "__main__":
    nm = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--name=")]
    main(sys.argv[1], sys.argv[2], "--dry" in sys.argv, "--minimal" in sys.argv, nm[0] if nm else None)
