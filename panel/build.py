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
        nt = (df["f_tradable"] == 0).to_numpy()          # исходы только для торгуемых часов (аудит 03.12)
        for c_ in y.columns:
            if c_.startswith("y_tbc_"):
                y.loc[nt, c_] = -9
            elif c_.startswith("y_"):
                y.loc[nt, c_] = np.nan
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


BMAP = {"f_btc_ret_1h": "f_ret_1h", "f_btc_ret_4h": "f_ret_4h", "f_btc_ret_24h": "f_ret_24h",
        "f_btc_ret_168h": "f_ret_168h", "f_btc_ret_720h": "f_ret_720h", "f_btc_struct_4h": "f_struct_4h",
        "f_btc_struct_D": "f_struct_D", "f_btc_bos_4h": "f_bos_4h", "f_btc_bos_D": "f_bos_D",
        "f_btc_atr4h_pct": "f_atr4h_pct"}
_BTC = None


def _btc(panel):
    global _BTC
    if _BTC is None:
        b = pd.read_parquet(os.path.join(panel, "sym", "BTCUSDT.parquet"),
                            columns=["ts", "close"] + list(BMAP.values())).set_index("ts")
        B = pd.DataFrame({k: b[v] for k, v in BMAP.items()})
        sd, s4 = B["f_btc_struct_D"], B["f_btc_struct_4h"]
        B["f_btc_regime"] = np.where(sd.isna() | s4.isna(), np.nan, np.where(sd == s4, sd, 0))
        B["_btc_close"] = b["close"]
        # SMT BTC/ETH (ICT): на ТФ ровно один из пары обновил лой 20 баров -> +1 (бычья), хай -> −1
        ep = os.path.join(panel, "sym", "ETHUSDT.parquet")
        if os.path.exists(ep):
            cols = [f"f_c{tf}_{k}" for tf in ("1h", "4h", "D") for k in ("newlo", "newhi")]
            e = pd.read_parquet(ep, columns=["ts"] + cols).set_index("ts").reindex(B.index)
            bb = pd.read_parquet(os.path.join(panel, "sym", "BTCUSDT.parquet"), columns=["ts"] + cols).set_index("ts")
            for tf in ("1h", "4h", "D"):
                lo = (bb[f"f_c{tf}_newlo"] != e[f"f_c{tf}_newlo"]) & bb[f"f_c{tf}_newlo"].notna() & e[f"f_c{tf}_newlo"].notna()
                hi = (bb[f"f_c{tf}_newhi"] != e[f"f_c{tf}_newhi"]) & bb[f"f_c{tf}_newhi"].notna() & e[f"f_c{tf}_newhi"].notna()
                B[f"f_smt_{tf}"] = np.where(lo & ~hi, 1, np.where(hi & ~lo, -1, 0)).astype(float)
                B.loc[bb[f"f_c{tf}_newlo"].isna() | e[f"f_c{tf}_newlo"].isna(), f"f_smt_{tf}"] = np.nan
        _BTC = B
    return _BTC


def pass2_one(args):
    sym, panel = args
    B = _btc(panel)
    g = pd.read_parquet(os.path.join(panel, "sym", f"{sym}.parquet"),
                        columns=["ts", "close", "f_ret_1h", "f_ret_168h", "f_ret_720h"]).set_index("ts")
    g = g.join(B, how="left")
    lc = np.log(g["close"].ffill().to_numpy())
    bl = np.log(g["_btc_close"].ffill().to_numpy())
    x = pd.DataFrame({"sym": sym, "ts": g.index.to_numpy()})
    for k in list(BMAP) + ["f_btc_regime"] + [c for c in B.columns if c.startswith("f_smt_")]:
        x[k] = g[k].to_numpy()
    x["f_rs_btc_168h"] = (g["f_ret_168h"] - g["f_btc_ret_168h"]).to_numpy()
    r336, b336 = lc - np.roll(lc, 336), bl - np.roll(bl, 336)
    r336[:336] = np.nan
    x["f_rs_btc_336h"] = r336 - b336
    x["f_rs_btc_720h"] = (g["f_ret_720h"] - g["f_btc_ret_720h"]).to_numpy()
    rc, rb = g["f_ret_1h"].astype(float), g["f_btc_ret_1h"].astype(float)
    beta = (rc.rolling(720, min_periods=500).cov(rb) / rb.rolling(720, min_periods=500).var()).to_numpy()
    x["f_beta_btc_720h"] = beta
    x["f_resid_168h"] = (g["f_ret_168h"] - beta * g["f_btc_ret_168h"]).to_numpy()
    for c in x.columns[2:]:
        x[c] = x[c].astype(np.float32)
    os.makedirs(os.path.join(panel, "xs_sym"), exist_ok=True)
    x.to_parquet(os.path.join(panel, "xs_sym", f"{sym}.parquet"), index=False, compression="zstd")
    return sym


def pass2(panel=C.PANEL, workers=4):
    """Рынок. По монете (BTC, сила против BTC, бета, остаток) — в пуле; ширина и ранги по часу — в duckdb
    (вне памяти). Ранги = cume_dist() среди торгуемых крипто-монет (не TradFi) старше 30 дней в этот час."""
    global _BTC
    _BTC = None
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(panel, "sym", "*.parquet")))
    syms = [os.path.basename(f)[:-8] for f in files]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(pass2_one, [(s, panel) for s in syms], chunksize=8))
    xfiles = sorted(glob.glob(os.path.join(panel, "xs_sym", "*.parquet")))
    tmp = os.path.join(panel, "_duck_tmp")
    con = duckdb.connect()
    con.execute(f"SET memory_limit='8GB'; SET threads=4; SET temp_directory='{tmp}'; SET preserve_insertion_order=false")
    con.execute(f"""CREATE VIEW s AS SELECT a.sym, a.ts, a.f_ret_24h, a.f_ema50D_dist, a.f_fund_last, a.f_univ,
                    a.f_tradable, a.f_age_d, a.f_ret_168h, x.f_rs_btc_336h, a.f_tradfi
                    FROM read_parquet({files!r}, union_by_name=true) a
                    JOIN read_parquet({xfiles!r}) x USING (sym, ts)""")
    con.execute(f"""COPY (
        WITH b AS (SELECT ts,
              avg(CASE WHEN f_univ = 1 THEN (f_ret_24h > 0)::DOUBLE END) AS up_u,
              avg(CASE WHEN f_univ = 1 THEN (f_ema50D_dist > 0)::DOUBLE END) AS ema_u,
              count(CASE WHEN f_univ = 1 THEN 1 END) AS nu,
              avg(CASE WHEN f_tradable = 1 AND f_age_d >= 30 AND f_tradfi = 0 THEN (f_ret_24h > 0)::DOUBLE END) AS up_a,
              avg(CASE WHEN f_tradable = 1 AND f_age_d >= 30 AND f_tradfi = 0 THEN (f_ema50D_dist > 0)::DOUBLE END) AS ema_a,
              count(CASE WHEN f_tradable = 1 AND f_age_d >= 30 AND f_tradfi = 0 THEN 1 END) AS na
            FROM s GROUP BY ts)
        SELECT ts,
          CAST(CASE WHEN nu >= 10 THEN up_u ELSE up_a END AS FLOAT) AS f_br_up24,
          CAST(CASE WHEN nu >= 10 THEN ema_u ELSE ema_a END AS FLOAT) AS f_br_ema50D,
          CAST(CASE WHEN nu >= 10 THEN nu ELSE na END AS FLOAT) AS f_br_n,
          CAST(nu >= 10 AS TINYINT) AS f_br_base_univ
        FROM b) TO '{os.path.join(panel, 'breadth.parquet')}' (FORMAT PARQUET)""")
    con.execute(f"""COPY (SELECT sym, ts,
          CAST(CASE WHEN f_ret_168h IS NOT NULL THEN cume_dist() OVER (PARTITION BY ts, f_ret_168h IS NULL ORDER BY f_ret_168h) END AS FLOAT) AS f_xs_rank_ret168,
          CAST(CASE WHEN f_fund_last IS NOT NULL THEN cume_dist() OVER (PARTITION BY ts, f_fund_last IS NULL ORDER BY f_fund_last) END AS FLOAT) AS f_xs_rank_fund,
          CAST(CASE WHEN f_rs_btc_336h IS NOT NULL THEN cume_dist() OVER (PARTITION BY ts, f_rs_btc_336h IS NULL ORDER BY f_rs_btc_336h) END AS FLOAT) AS f_xs_rank_rs336
        FROM s WHERE f_tradable = 1 AND f_age_d >= 30 AND f_tradfi = 0) TO '{os.path.join(panel, 'ranks.parquet')}'
        (FORMAT PARQUET, COMPRESSION ZSTD)""")
    print(f"проход 2: монет {len(xfiles)}, {time.time()-t0:.0f} c", flush=True)


def load_xs(panel):
    """Рыночные колонки для тестов и малых наборов: xs_sym + ширина + ранги одной таблицей."""
    x = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(panel, "xs_sym", "*.parquet"))])
    x = x.merge(pd.read_parquet(os.path.join(panel, "breadth.parquet")), on="ts", how="left")
    return x.merge(pd.read_parquet(os.path.join(panel, "ranks.parquet")), on=["sym", "ts"], how="left")


def pass3(panel=C.PANEL):
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(panel, "sym", "*.parquet")))
    xfiles = sorted(glob.glob(os.path.join(panel, "xs_sym", "*.parquet")))
    con = duckdb.connect()
    con.execute(f"SET memory_limit='8GB'; SET threads=4; SET temp_directory='{os.path.join(panel, '_duck_tmp')}'; "
                "SET preserve_insertion_order=false")
    y0, y1 = int(C.START[:4]), int(C.CLOSED_FROM[:4])
    for y in range(y0, y1 + 1):
        a = int(pd.Timestamp(f"{y}-01-01", tz="UTC").value // 10**6)
        b = int(pd.Timestamp(f"{y + 1}-01-01", tz="UTC").value // 10**6)
        dst = os.path.join(panel, f"panel_{y}.parquet")
        con.execute(f"""COPY (SELECT s.*, x.* EXCLUDE (sym, ts), br.* EXCLUDE (ts), rk.* EXCLUDE (sym, ts)
                       FROM read_parquet({files!r}, union_by_name=true) s
                       LEFT JOIN read_parquet({xfiles!r}) x USING (sym, ts)
                       LEFT JOIN read_parquet('{os.path.join(panel, 'breadth.parquet')}') br USING (ts)
                       LEFT JOIN read_parquet('{os.path.join(panel, 'ranks.parquet')}') rk USING (sym, ts)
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
    pass2(a.panel, a.workers)
    pass3(a.panel)
