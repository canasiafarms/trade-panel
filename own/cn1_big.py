"""CN1 вторичная строка «крупное поглощение» (условия Fable 03.12 15:21Z), только признаки до исходов:
тело бара t ≥ 1.0 × ATR14(1h) на закрытии t−1. Четыре клетки: поглощение крупное/мелкое, К1-бар в сторону сделки
крупный / остальной К1."""
import json, glob, os
import numpy as np, pandas as pd
FEAT = "/home/user/pdata/cn1_feat"
OUT = "/mnt/project-files/reports/strategies-2026-12-03/out"
H = 3_600_000


def body_atr(E):
    parts = []
    for sym, g in E.groupby("sym"):
        m = pd.read_parquet(f"{FEAT}/{sym}.parquet", columns=["ts", "o", "close", "f_atr1h_pct"]).sort_values("ts")
        m["atr_prev"] = (m.f_atr1h_pct * m.close).shift(1)
        m.loc[m.ts.diff() != H, "atr_prev"] = np.nan
        m["body_atr"] = (m.close - m.o).abs() / m.atr_prev
        parts.append(g.merge(m[["ts", "body_atr"]], on="ts", how="left"))
    return pd.concat(parts, ignore_index=True)


def run():
    E = pd.read_parquet(f"{OUT}/cn1_events_pre.parquet")
    E = E[E.cls.isin(["fig_zone", "K1"])]
    E = body_atr(E)
    big = E.body_atr >= 1.0
    cells = {"engulf_big": (E.cls == "fig_zone") & E.engulf & big,
             "engulf_small": (E.cls == "fig_zone") & E.engulf & ~big,
             "K1_dir_big": (E.cls == "K1") & E.up & big,
             "K1_rest": (E.cls == "K1") & ~(E.up & big)}
    res = {"atr_nan_share": float(E.body_atr.isna().mean())}
    for nm, m in cells.items():
        x = E[m]
        res[nm] = dict(P1=int((x.per == "P1").sum()), P2=int((x.per == "P2").sum()), vol15=float(x.vol15.mean()),
                       h_since={"0-1": float(((x.h_since >= 0) & (x.h_since <= 1)).mean()),
                                "2-5": float(((x.h_since >= 2) & (x.h_since <= 5)).mean()),
                                "6+": float(((x.h_since >= 6) | (x.h_since < 0)).mean())},
                       med_risk_pct=float(x.risk_pct.median()), share_cost_gt015=float((x.cost_R > 0.15).mean()))
    res["very_weak"] = {nm: bool(min(v["P1"], v["P2"]) < 300) for nm, v in res.items() if isinstance(v, dict) and "P1" in v}
    json.dump(res, open(f"{OUT}/cn1_big_pre.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    run()
