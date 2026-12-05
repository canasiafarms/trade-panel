"""ТЕСТОВОЕ правило для сверки тени с ядром бэктеста (не торговое, не в реестр): каждый день в 08:00 UTC топ-10 вселенной,
сторона = режим BTC D+4H (REG2; 0 — нет сделок); два варианта входа: рынок (стоп 3%, цель 3R, 72 ч) и лимит на 1% лучше
close (стоп 3% от лимита, цель 3R)."""
import numpy as np, pandas as pd


def signals(day_ms, ctx):
    t = day_ms + 8 * 3600_000
    side = ctx.btc_regime_at(t)
    if not side or side != side:
        return pd.DataFrame()
    side = int(side)
    rows = []
    for s in ctx.universe().sym.head(10):
        b = ctx.bars(s, "15m", t)
        if b is None or not len(b) or b.ts.iloc[-1] + 900_000 != t:
            continue
        c = float(b.c.iloc[-1])
        rows.append(dict(t_decision_ms=t, sym=s, side=side, entry_type="market", entry_px=np.nan,
                         stop_px=c * (1 - side * 0.03), tgt_px=c * (1 + side * 0.09), horizon_h=72, sel_stage="test", sel_score=0.0, extra=""))
        lim = c * (1 - side * 0.01)
        rows.append(dict(t_decision_ms=t, sym=s, side=side, entry_type="limit", entry_px=lim,
                         stop_px=lim * (1 - side * 0.03), tgt_px=lim * (1 + side * 0.09), horizon_h=72, sel_stage="test", sel_score=0.0, extra=""))
    return pd.DataFrame(rows)
