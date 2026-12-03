"""CN1: локальная сборка часовых признаков панели (код панели origin/main, features.symbol_panel) для монет,
бывших в топ-40 хотя бы один день. Только признаки f_* и цены o/h/l/c; исходы y_* не считаются.
Причина: копия часовой панели в /mnt/project-files/data/panel/hourly/ без файлов по годам (03.12 15:00 UTC).
Запуск: PYTHONPATH=/home/user/panel-main python3 own/cn1_build.py"""
import os, sys, numpy as np, pandas as pd, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
K15 = "/mnt/project-files/data/panel/klines15"
ROOT = "/home/user/pdata"
OUT = os.path.join(ROOT, "cn1_feat")
CLOSED = int(pd.Timestamp("2026-12-01", tz="UTC").value // 10**6)
H = 3_600_000
KEEP = ["sym", "ts", "close", "f_gap", "f_tradable", "f_atr1h_pct", "f_atr4h_pct",
        "f_liq_dn_4h", "f_liq_dn_D", "f_liq_up_4h", "f_liq_up_D",
        "f_c1h_hammer", "f_c1h_engulf", "f_c1h_pierce", "f_c1h_sfp", "f_c1h_vol_rel", "f_c1h_clv",
        "f_c4h_hammer", "f_c4h_engulf", "f_c4h_pierce", "f_c4h_sfp", "f_c4h_vol_rel",
        "f_rng_status", "f_rng_pos", "f_swl_168h", "f_swh_168h", "f_swl_720h", "f_swh_720h",
        "f_struct_4h", "f_struct_D"]


def to_1h(sym):
    k = pq.read_table(f"{K15}/{sym}.parquet").to_pandas()
    k = k[k.ts < CLOSED].sort_values("ts")
    k["hts"] = (k.ts // H) * H
    g = k.groupby("hts").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"),
                              qv=("qv", "sum"), n=("n", "sum"), tbv=("tbv", "sum"), tbq=("tbq", "sum")).reset_index()
    g = g.rename(columns={"hts": "ts"})
    d = os.path.join(ROOT, "parquet", "klines")
    os.makedirs(d, exist_ok=True)
    g.to_parquet(os.path.join(d, f"{sym}.parquet"), index=False)
    return g


def one(sym):
    try:
        from panel import features as FE
        assert "panel-main" in FE.__file__, FE.__file__
        g = to_1h(sym)
        r = FE.symbol_panel(sym, os.path.join(ROOT, "parquet"))
        if r is None:
            return sym, 0, "short"
        df, aux = r
        df = df.reset_index(drop=True)
        df["sym"] = sym
        miss = [c for c in KEEP if c not in df.columns]
        df = df[[c for c in KEEP if c in df.columns]].merge(g[["ts", "o", "h", "l"]], on="ts", how="left")
        os.makedirs(OUT, exist_ok=True)
        df.to_parquet(os.path.join(OUT, f"{sym}.parquet"), index=False)
        return sym, len(df), "ok" + (f" missing {miss}" if miss else "")
    except Exception:
        import traceback
        return sym, 0, "err " + traceback.format_exc()[-500:]


def symbols():
    sys.path.append("/home/user/trade-panel")
    from own import common as K
    D = K.load_daily(["d_univ"])
    return sorted(set(D.loc[D.u_main == 1, "sym"]) | {"BTCUSDT", "ETHUSDT"})


if __name__ == "__main__":
    syms = symbols()
    have = {f[:-8] for f in os.listdir(K15) if f.endswith(".parquet")}
    syms = [s for s in syms if s in have]
    print(len(syms), "symbols", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("W", "6"))) as ex:
        for s, n, st in ex.map(one, syms):
            print(s, n, st, flush=True)
