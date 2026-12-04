"""OI за 5 минут из сырых архивов data.binance.vision daily/metrics -> /home/user/data/oi5/{SYM}.parquet (ts = create_time, мс UTC; oi)."""
import os, sys, io, zipfile, glob
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
RAW, OUT = "/home/user/data/raw/metrics", "/home/user/data/oi5"


def one(sym):
    if os.path.exists(os.path.join(OUT, f"{sym}.parquet")) and "--force" not in sys.argv:
        return sym, -1
    fs = sorted(glob.glob(os.path.join(RAW, sym, "*.zip")))
    parts = []
    for f in fs:
        try:
            with zipfile.ZipFile(f) as z:
                d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), usecols=["create_time", "sum_open_interest"])
            parts.append(d)
        except Exception:
            pass
    if not parts:
        return sym, 0
    d = pd.concat(parts)
    t = pd.to_datetime(d["create_time"], utc=True, errors="coerce")
    d = pd.DataFrame({"ts": t.dt.as_unit("ms").astype("int64"), "oi": pd.to_numeric(d["sum_open_interest"], errors="coerce")})[t.notna().to_numpy()]
    d = d.dropna().sort_values("ts").drop_duplicates("ts", keep="last")
    d.to_parquet(os.path.join(OUT, f"{sym}.parquet"), index=False)
    return sym, len(d)


if __name__ == "__main__":
    syms = [x.strip() for x in open(sys.argv[1]) if x.strip()]
    with ProcessPoolExecutor(3) as ex:
        for s, n in ex.map(one, syms):
            print(s, n, flush=True)
