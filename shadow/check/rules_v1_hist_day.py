"""Тест правил тени 05.12: исторический день -> файл сигналов движка (hist-режим, кэш истории) -> правила на настоящем Ctx."""
import sys, os, json, hashlib
sys.path.insert(0, "/home/user/trade-panel")
import pandas as pd, numpy as np
from shadow import engine_day as E, data as DM, registry as R, run_day as RD
day = sys.argv[1]; out = "/home/user/shadow_test/engine_signals"; os.makedirs(out, exist_ok=True)
D = 86_400_000
d = pd.Timestamp(day, tz="UTC"); dms = int(d.value // 10**6)
p = os.path.join(out, f"{day}.parquet")
if not os.path.exists(p):
    S = E.syms()
    w0, w1 = (d - pd.Timedelta(days=E.WARMUP_D)).strftime("%Y-%m-%d"), (d + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    hd = E.run_engine(w0, w1, S, E.CACHE_MAIN, hist=True, workers=8)
    hd = hd[(hd.t_signal >= dms) & (hd.t_signal < dms + D) & (hd.kind != "placebo")]
    o = hd[[c for c in E.KEEP if c in hd.columns]].copy()
    o["kind_hist"] = hd.kind.astype(str).values; o["gate_fail_hist"] = hd.gate_fail.astype(str).values
    for c in o.columns:
        if o[c].dtype == object: o[c] = o[c].astype(str)
    o.to_parquet(p, index=False)
def es(ctx, day_ms=None):
    day_ms = ctx.day if day_ms is None else day_ms
    f = os.path.join(out, pd.Timestamp(day_ms, unit="ms", tz="UTC").strftime("%Y-%m-%d") + ".parquet")
    return pd.read_parquet(f) if os.path.exists(f) else pd.DataFrame()
DM.Ctx.engine_signals = es
res = {}
for rep in range(2):
    ctx = DM.Ctx(dms)
    for r in R.RULES:
        s = RD.load_rule(r).signals(dms, ctx)
        res.setdefault(r["rule_id"], []).append(hashlib.sha256(s.to_csv(index=False).encode()).hexdigest()[:16] + f" n={len(s)}")
print(day, "режим", DM.Ctx(dms).regime(), json.dumps(res, ensure_ascii=False))
