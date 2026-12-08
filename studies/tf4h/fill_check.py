"""v1.1 §12.5: выборочная сверка 30 исполнений лимитных модулей по 15m-свечам (без исходов)."""
import sys, os, json
import numpy as np, pandas as pd, duckdb
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from panel import config as C
M15 = 900_000
LIMIT = ("ash", "clarence", "ob_nf_vgt2", "ob_nf_vmax", "storyline_v2", "ict_fvg", "ict_ote")
u = duckdb.connect().sql(f"""select uid, strategy, symbol, side, t_entry, fill_px from '{C.DURABLE}/setups/real_u7/real_u7.parquet'
    where row='fill' and strategy in {LIMIT}""").df()
pick = u.sample(30, random_state=20261208)
rows = []
for _, r in pick.iterrows():
    k = pd.read_parquet(os.path.join(C.DURABLE, "klines15", f"{r.symbol}.parquet"), columns=["ts", "o", "h", "l", "c"])
    b = k[k.ts == r.t_entry - M15]
    prev = k[(k.ts < r.t_entry - M15) & (k.ts >= r.t_entry - 4 * M15)]
    if not len(b):
        rows.append(dict(uid=r.uid, ok=False, why="нет свечи")); continue
    b = b.iloc[0]
    inside = b.l <= r.fill_px <= b.h
    crossed = (b.l <= r.fill_px) if r.side == 1 else (b.h >= r.fill_px)
    rows.append(dict(uid=r.uid, strategy=r.strategy, symbol=r.symbol, side=int(r.side), t_fill=int(r.t_entry), px=float(r.fill_px),
                     bar_l=float(b.l), bar_h=float(b.h), inside=bool(inside), crossed=bool(crossed), ok=bool(inside and crossed)))
df = pd.DataFrame(rows)
print(df.to_string()); print("ok", int(df.ok.sum()), "из", len(df))
df.to_csv(sys.argv[1] if len(sys.argv) > 1 else "fill_check.csv", index=False)
