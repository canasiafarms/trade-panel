"""ST1 для входов T1 (E-T1): варианты стопа S1–S6 на сделках T1, парно по совпавшим входам (монета, день сигнала),
плацебо — случайный день того же месяца, та же монета и сторона (запись ST1 v1.0). Только после заморозки v1.0.

    python -m own.st1_t1 run
"""
import json, os, sys
import numpy as np, pandas as pd
from . import common as K
from . import t1 as T
from . import st1

OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out")


def run(seed=5):
    assert os.path.exists("/mnt/project-files/reports/strategies-2026-12-03/00-prereg-v1.0.md"), "запись не заморожена"
    C, TS, INU, weak5, ATR, TURN, reg = T.load()
    P = T.Path15()
    rows = []
    for mode in st1.VARS:
        for sym in C.columns:
            if os.path.exists(f"{T.K15}/k15/{sym}.pkl"):
                for tr in T.simulate_coin(sym, C, TS, INU, weak5, ATR, reg, P, stop_mode=mode):
                    if not tr.get("skipped"):
                        rows.append(dict(tr, kind="signal"))
    S = pd.DataFrame(rows)
    # плацебо: для каждой сделки S1 — случайный день того же месяца, та же монета и сторона, все 6 вариантов
    rng = np.random.default_rng(seed)
    base = S[S.stop_mode == "S1"]
    days = C.index
    prow = []
    for r in base.itertuples():
        m0 = pd.Timestamp(r.sig_date).to_period("M")
        cand = np.flatnonzero((days.to_period("M") == m0) & ~np.isnan(ATR[r.sym].to_numpy(float)))
        if not len(cand):
            continue
        i = int(rng.choice(cand))
        for mode in st1.VARS:
            tr = T._trade_from(r.sym, i, r.dir, C, TS, ATR, P, stop_mode=mode)
            if tr and not tr.get("skipped") and not tr.get("open_end"):
                prow.append(dict(tr, kind="placebo", pid=f"{r.sym}|{r.sig_date}"))
    PL = pd.DataFrame(prow)
    for X in (S, PL):
        X["var"] = X.stop_mode
        X["t"] = X.entry_t
        X["t_exit"] = X.exit_t
        X["d"] = X.dir
        X["code"] = np.where(X.reason == "stop", -1, 0)
    S["id"] = S.sym + "|" + S.sig_date.astype(str)
    PL["id"] = PL.pid
    S.to_csv(os.path.join(OUT, "st1_t1_trades.csv.gz"), index=False)
    res = {"matched_share": float(S.groupby("id")["var"].nunique().eq(len(st1.VARS)).mean())}
    o, pv = st1.paired(S, PL, "E-T1", lag=15)
    res["paired_E-T1"] = o
    res["portfolio_E-T1"] = {}
    for v in st1.VARS:
        for nm, (a, b) in (("P1", K.P1), ("P2", K.P2)):
            aa, bb = (pd.Timestamp(x).value // 10 ** 6 for x in (a, b))
            X = S[(S.t >= aa) & (S.t <= bb + 86_400_000)]
            pr = st1.portfolio(X, v)
            if pr:
                res["portfolio_E-T1"][f"{v}_{nm}"] = pr[0]
                pr[1].to_csv(os.path.join(OUT, f"st1_monthly_E-T1_{v}_{nm}.csv"), index=False)
    res["p_one_sided_P1"] = pv
    with open(os.path.join(OUT, "st1_t1_result.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
