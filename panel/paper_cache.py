"""Кэш в формате paper/data.py (pickle) из архива панели — чтобы движок paper/backtest.py шёл на 2021–2026
без повторной загрузки. k15: DataFrame (индекс мс открытия, o h l c v qv n tbq); funding: Series (мс -> ставка);
metrics: DataFrame с индексом = момент, когда значение ИЗВЕСТНО (метка + 5 мин снимок + 5 мин публикация,
консервативный вариант paper/data.py, когда сдвиг не определён).
Запуск: python -m panel.paper_cache OUT_DIR SYM1,SYM2,...
"""
import glob, io, os, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from . import config as C


def k15(sym, out):
    p = os.path.join(C.PARQ, "klines15", f"{sym}.parquet")
    if not os.path.exists(p):
        return 0
    d = pd.read_parquet(p).drop_duplicates("ts").sort_values("ts").set_index("ts")
    d = d[["o", "h", "l", "c", "v", "qv", "n", "tbq"]].astype(float)
    d.index = d.index.astype("int64")
    d.index.name = "t"
    d.to_pickle(os.path.join(out, "k15", f"{sym}.pkl"))
    return len(d)


def funding(sym, out):
    p = os.path.join(C.PARQ, "funding", f"{sym}.parquet")
    if not os.path.exists(p):
        return 0
    f = pd.read_parquet(p)
    s = pd.Series(f["rate"].to_numpy(float), index=f["ts"].to_numpy(np.int64)).sort_index()
    s.index.name = "t"
    s.to_pickle(os.path.join(out, "funding", f"{sym}.pkl"))
    return len(s)


def metrics(sym, out):
    files = sorted(glob.glob(os.path.join(C.RAW, "metrics", sym, "*.zip")))
    if not files:
        return 0
    parts = []
    for fp in files:
        with zipfile.ZipFile(fp) as z:
            parts.append(pd.read_csv(io.BytesIO(z.read(z.namelist()[0]))))
    f = pd.concat(parts, ignore_index=True)
    lab = pd.to_datetime(f["create_time"], utc=True).dt.as_unit("ms").astype("int64")
    keep = {"sum_open_interest_value": "oi", "sum_open_interest": "oi_qty", "count_toptrader_long_short_ratio": "ls_top",
            "count_long_short_ratio": "ls_all", "sum_taker_long_short_vol_ratio": "taker_ls"}
    f = f.rename(columns=keep)[list(keep.values())].astype(float)
    f["label_ms"] = lab.to_numpy()
    f = f.drop_duplicates("label_ms", keep="last").sort_values("label_ms")
    f["snap_shift_min"] = 5
    f["shift_src"] = "conservative"
    f["ts_conv"] = 1
    f.index = (f["label_ms"] + 10 * 60_000).astype("int64")
    f.index.name = "t"
    f.to_pickle(os.path.join(out, "metrics", f"{sym}.pkl"))
    return len(f)


def one(args):
    sym, out, with_m = args
    return sym, k15(sym, out), funding(sym, out), metrics(sym, out) if with_m else 0


if __name__ == "__main__":
    out, syms = sys.argv[1], sys.argv[2].split(",")
    with_m = "--no-metrics" not in sys.argv
    for k in ("k15", "funding", "metrics"):
        os.makedirs(os.path.join(out, k), exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, [(s, out, with_m) for s in syms]):
            print(*r, flush=True)
