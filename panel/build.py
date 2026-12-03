"""Сборка панели.
  проход 1: по каждой монете признаки f_* + исходы y_* -> PANEL/sym/{SYM}.parquet
  проход 2: рынок (BTC, сила против BTC, бета/остаток, ширина рынка, ранги) -> PANEL/xs.parquet
  проход 3: склейка по годам -> PANEL/panel_{YYYY}.parquet (то, что читает panel.query)
Запуск: python -m panel.build [--symbols A,B] [--workers 4] [--skip1]
"""
import argparse, glob, json, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import duckdb
from . import config as C, features as FE, outcomes as OU

H = FE.H


def closed_ms():
    return int(pd.Timestamp(C.CLOSED_FROM, tz="UTC").value // 10**6)


def pass1_one(args):
    sym, parq, outdir = args
    try:
        r = FE.symbol_panel(sym, parq)
        if r is None:
            return sym, 0, "short"
        df, aux = r
        last = int(aux["ts"][-1])
        delisted = last < closed_ms() - 48 * H
        y = OU.compute(aux, len(df), delisted)
        df = pd.concat([df.reset_index(drop=True), y], axis=1)
        df["delisted"] = np.int8(delisted)
        os.makedirs(outdir, exist_ok=True)
        df.to_parquet(os.path.join(outdir, f"{sym}.parquet"), index=False, compression="zstd")
        return sym, len(df), "ok"
    except Exception as e:
        import traceback
        return sym, 0, "err " + traceback.format_exc()[-600:]


def pass1(symbols, workers, parq=C.PARQ, panel=C.PANEL):
    outdir = os.path.join(panel, "sym")
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(pass1_one, [(s, parq, outdir) for s in symbols], chunksize=2):
            res.append(r)
            if r[2].startswith("err"):
                print("!", r[0], r[2], flush=True)
            if len(res) % 50 == 0:
                print(f"  проход 1: {len(res)}/{len(symbols)} {time.time()-t0:.0f} c", flush=True)
    ok = [r for r in res if r[2] == "ok"]
    print(f"проход 1: монет {len(ok)}, строк {sum(r[1] for r in ok):,}, {time.time()-t0:.0f} c", flush=True)
    return res


XS_COLS = ["sym", "ts", "close", "f_ret_1h", "f_ret_4h", "f_ret_24h", "f_ret_168h", "f_ret_720h", "f_univ",
           "f_tradable", "f_age_d", "f_ema50D_dist", "f_fund_last", "f_struct_4h", "f_struct_D", "f_bos_4h",
           "f_bos_D", "f_atr4h_pct"]


def pass2(panel=C.PANEL):
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(panel, "sym", "*.parquet")))
    con = duckdb.connect()
    cols = ", ".join(XS_COLS)
    df = con.execute(f"SELECT {cols} FROM read_parquet({files!r})").df()
    btc = df[df.sym == "BTCUSDT"].set_index("ts")
    if not len(btc):
        raise SystemExit("нет BTCUSDT в панели")
    bmap = {"f_btc_ret_1h": "f_ret_1h", "f_btc_ret_4h": "f_ret_4h", "f_btc_ret_24h": "f_ret_24h",
            "f_btc_ret_168h": "f_ret_168h", "f_btc_ret_720h": "f_ret_720h", "f_btc_struct_4h": "f_struct_4h",
            "f_btc_struct_D": "f_struct_D", "f_btc_bos_4h": "f_bos_4h", "f_btc_bos_D": "f_bos_D",
            "f_btc_atr4h_pct": "f_atr4h_pct"}
    B = pd.DataFrame({k: btc[v] for k, v in bmap.items()})
    sd, s4 = B["f_btc_struct_D"], B["f_btc_struct_4h"]
    B["f_btc_regime"] = np.where(sd.isna() | s4.isna(), np.nan, np.where(sd == s4, sd, 0)).astype(np.float32)
    df = df.join(B, on="ts")
    out = []
    for sym, g in df.groupby("sym", sort=False):
        g = g.sort_values("ts")
        lc = np.log(g["close"].ffill().to_numpy())
        r336 = lc - np.roll(lc, 336)
        r336[:336] = np.nan
        bl = np.log(btc["close"].reindex(g["ts"]).ffill().to_numpy())
        b336 = bl - np.roll(bl, 336)
        b336[:336] = np.nan
        x = pd.DataFrame({"sym": sym, "ts": g["ts"].to_numpy()})
        x["f_rs_btc_168h"] = (g["f_ret_168h"] - g["f_btc_ret_168h"]).to_numpy()
        x["f_rs_btc_336h"] = r336 - b336
        x["f_rs_btc_720h"] = (g["f_ret_720h"] - g["f_btc_ret_720h"]).to_numpy()
        rc, rb = g["f_ret_1h"].astype(float), g["f_btc_ret_1h"].astype(float)
        cov = rc.rolling(720, min_periods=500).cov(rb)
        var = rb.rolling(720, min_periods=500).var()
        beta = (cov / var).to_numpy()
        x["f_beta_btc_720h"] = beta
        x["f_resid_168h"] = (g["f_ret_168h"] - beta * g["f_btc_ret_168h"]).to_numpy()
        out.append(x)
    X = pd.concat(out, ignore_index=True)
    df = df.merge(X, on=["sym", "ts"], how="left")
    # ширина рынка по монетам фильтра (если их < 10 — по всем торгуемым старше 30 дней)
    act = ((df.f_tradable == 1) & (df.f_age_d >= 30)).to_numpy()
    uni = (df.f_univ == 1).to_numpy()
    up = (df.f_ret_24h > 0).astype(float).where(df.f_ret_24h.notna())
    ab = (df.f_ema50D_dist > 0).astype(float).where(df.f_ema50D_dist.notna())
    tmp = pd.DataFrame({"ts": df.ts, "up": up, "ab": ab})
    gu, ga = tmp[uni].groupby("ts"), tmp[act].groupby("ts")
    br = pd.DataFrame({"up_a": ga["up"].mean(), "ema_a": ga["ab"].mean(), "na": ga.size()})
    br = br.join(pd.DataFrame({"up_u": gu["up"].mean(), "ema_u": gu["ab"].mean(), "nu": gu.size()}), how="left")
    use_u = br["nu"].fillna(0) >= 10
    br["f_br_up24"] = np.where(use_u, br["up_u"], br["up_a"])
    br["f_br_ema50D"] = np.where(use_u, br["ema_u"], br["ema_a"])
    br["f_br_n"] = np.where(use_u, br["nu"], br["na"])
    br["f_br_base_univ"] = use_u.astype(np.int8)
    df = df.join(br[["f_br_up24", "f_br_ema50D", "f_br_n", "f_br_base_univ"]], on="ts")
    df.loc[act, "f_xs_rank_ret168"] = df[act].groupby("ts")["f_ret_168h"].rank(pct=True)
    df.loc[act, "f_xs_rank_fund"] = df[act].groupby("ts")["f_fund_last"].rank(pct=True)
    df.loc[act, "f_xs_rank_rs336"] = df[act].groupby("ts")["f_rs_btc_336h"].rank(pct=True)
    keep = ["sym", "ts"] + list(bmap) + ["f_btc_regime", "f_rs_btc_168h", "f_rs_btc_336h", "f_rs_btc_720h",
                                         "f_beta_btc_720h", "f_resid_168h", "f_br_up24", "f_br_ema50D", "f_br_n",
                                         "f_br_base_univ", "f_xs_rank_ret168", "f_xs_rank_fund", "f_xs_rank_rs336"]
    xs = df[keep].copy()
    for c in xs.columns[2:]:
        xs[c] = xs[c].astype(np.float32)
    xs.to_parquet(os.path.join(panel, "xs.parquet"), index=False, compression="zstd")
    print(f"проход 2: строк {len(xs):,}, {time.time()-t0:.0f} c", flush=True)


def pass3(panel=C.PANEL):
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(panel, "sym", "*.parquet")))
    con = duckdb.connect()
    con.execute("SET memory_limit='9GB'; SET threads=4; SET preserve_insertion_order=false")
    y0, y1 = int(C.START[:4]), int(C.CLOSED_FROM[:4])
    for y in range(y0, y1 + 1):
        a = int(pd.Timestamp(f"{y}-01-01", tz="UTC").value // 10**6)
        b = int(pd.Timestamp(f"{y + 1}-01-01", tz="UTC").value // 10**6)
        dst = os.path.join(panel, f"panel_{y}.parquet")
        con.execute(f"""COPY (SELECT s.*, x.* EXCLUDE (sym, ts) FROM read_parquet({files!r}, union_by_name=true) s
                       LEFT JOIN read_parquet('{os.path.join(panel, 'xs.parquet')}') x USING (sym, ts)
                       WHERE s.ts >= {a} AND s.ts < {b} ORDER BY s.ts, s.sym)
                       TO '{dst}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 200000)""")
        n = con.execute(f"SELECT count(*) FROM '{dst}'").fetchone()[0]
        print(f"  {y}: {n:,} строк", flush=True)
    meta = dict(version=C.PANEL_VERSION, built=pd.Timestamp.utcnow().isoformat(), closed_from=C.CLOSED_FROM,
                features=FE.DOC)
    with open(os.path.join(panel, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"проход 3: {time.time()-t0:.0f} c", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip1", action="store_true")
    ap.add_argument("--parq", default=C.PARQ)
    ap.add_argument("--panel", default=C.PANEL)
    a = ap.parse_args()
    syms = [s for s in a.symbols.split(",") if s] or sorted(
        os.path.basename(p)[:-8] for p in glob.glob(os.path.join(a.parq, "klines", "*.parquet")))
    if not a.skip1:
        pass1(syms, a.workers, a.parq, a.panel)
    pass2(a.panel)
    pass3(a.panel)
