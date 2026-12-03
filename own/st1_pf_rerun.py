"""Пересчёт портфелей ST1 из сохранённых сделок после исправления времени выхода (03.12 ~18:40 UTC)."""
import pandas as pd, json
from own import st1, common as K
T = pd.read_csv("/mnt/project-files/reports/strategies-2026-12-03/out/st1_ladder/st1_trades_main_7d.csv.gz")
out = {}
for kind in ("sig", "placebo"):
    TT = T[T.kind != "placebo"] if kind == "sig" else T[T.kind == "placebo"]
    for fam in ("L", "M"):
        for lim in (True, False):
            for v in st1.VARS:
                for nm, (a, b) in (("P1", K.P1), ("P2", K.P2)):
                    aa, bb = (pd.Timestamp(x).value // 10**6 for x in (a, b))
                    X = TT[(TT.fam == fam) & (TT.t >= aa) & (TT.t <= bb + 86400000)]
                    pr = st1.portfolio(X, v, limits=lim)
                    if pr:
                        d = pr[0]
                        out[f"{kind}_{fam}_{'lim' if lim else 'nolim'}_{v}_{nm}"] = {k: d[k] for k in ("n", "mean_trade_pct", "mean_month_pct", "maxdd_pct", "worst_month_pct", "months_neg", "months", "liquidations") if k in d}
json.dump(out, open("/mnt/project-files/reports/strategies-2026-12-03/out/st1_ladder/st1_portfolio_fixed.json", "w"), indent=1, default=float)
for k, d in out.items():
    if "_lim_" in k: print(k, d["n"], round(d["mean_trade_pct"], 4), round(d["mean_month_pct"], 2), round(d["maxdd_pct"], 1), d.get("liquidations"))
