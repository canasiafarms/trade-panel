"""F1 — фильтр funding (запись до прогона, раздел F1).

    python -m own.f1 run      # только после заморозки v1.0

Признак: FR3 = сумма ставок funding за 3 дня (d_fund_3d). «Перегрет лонг»: перцентиль FR3 монеты за 90 прошлых дней
≥ 0.95 и FR3 ≥ 0.0009 (= 0.03% за 8 ч). «Перегрет шорт»: перцентиль ≤ 0.05 и FR3 ≤ −0.0003 (= −0.01% за 8 ч).
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from . import common as K

OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out")
SETUPS = os.environ.get("OWN_SETUPS", "/mnt/project-files/data/panel/setups")
P_HI, P_LO = 0.95, 0.05
ABS_HI, ABS_LO = 0.0009, -0.0003


def fund_flags():
    D = K.load_daily(["d_univ", "d_tradable", "d_fund_3d"])
    D = D.sort_values(["sym", "date"])
    D["p90"] = D.groupby("sym")["d_fund_3d"].transform(lambda s: s.rolling(90, min_periods=60).rank(pct=True))
    D["hot_L"] = (D.p90 >= P_HI) & (D.d_fund_3d >= ABS_HI)
    D["hot_S"] = (D.p90 <= P_LO) & (D.d_fund_3d <= ABS_LO)
    return D


def _excess_t(df, ycol, flag, by, lag=10):
    """Разница «перегрет − остальные» внутри групп by; t по дням (среднее избытка за день = наблюдение)."""
    base = df[~df[flag]].groupby(by)[ycol].mean().rename("base")
    h = df[df[flag]].join(base, on=by)
    h["ex"] = h[ycol] - h["base"]
    out = {}
    for nm in ("all", "P1", "P2"):
        g = h if nm == "all" else h[h.per == nm]
        m, n, sd, t = K.block_t(g.ex.to_numpy(), g.date.dt.normalize().to_numpy(), lag=lag)
        out[nm] = dict(n=int(len(g)), n_days=n, excess_R=m, t_day=t, mde_R=K.mde(sd, n) if n > 2 else None,
                       hot_R=float(g[ycol].mean()) if len(g) else None)
    if len(h):
        contrib = h.groupby("sym")["ex"].sum().sort_values()
        top3 = contrib.head(3).index.tolist()                 # самые «помогающие» гипотезе (самые минусовые)
        g = h[~h.sym.isin(top3)]
        out["wo_top3"] = dict(top3=top3, excess_R=float(g.ex.mean()) if len(g) else None)
    return out


def panel_base(F):
    from .reg import votes
    V = votes()
    D = K.load_daily(["d_univ", "d_tradable", "dy_tb_L_s10_t30_h5d", "dy_tb_S_s10_t30_h5d"])
    D = D.merge(F[["sym", "date", "hot_L", "hot_S"]], on=["sym", "date"], how="left")
    D = D[(D.d_univ == 1) & (D.d_tradable == 1)].copy()
    D["regime"] = D.date.map(V["side_simple"]).fillna(0)
    D["per"] = K.period_of(D.date)
    D[["hot_L", "hot_S"]] = D[["hot_L", "hot_S"]].fillna(False).astype(bool)
    res = {"share_hot_L": float(D.hot_L.mean()), "share_hot_S": float(D.hot_S.mean())}
    res["L"] = _excess_t(D.dropna(subset=["dy_tb_L_s10_t30_h5d"]), "dy_tb_L_s10_t30_h5d", "hot_L", ["regime"])
    res["S"] = _excess_t(D.dropna(subset=["dy_tb_S_s10_t30_h5d"]), "dy_tb_S_s10_t30_h5d", "hot_S", ["regime"])
    return res


def load_setups():
    fs = sorted(glob.glob(os.path.join(SETUPS, "*.parquet")))
    S = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return S


def setups_base(F, S):
    """Сделки сетапов: признак funding на закрытии последнего полного дня до сигнала."""
    S = S.copy()
    S["date"] = pd.to_datetime(S["time_utc"], utc=True).dt.tz_localize(None)
    S["fday"] = S.date.dt.normalize() - pd.Timedelta(days=1)
    S = S.merge(F[["sym", "date", "hot_L", "hot_S"]].rename(columns={"sym": "symbol", "date": "fday"}),
                on=["symbol", "fday"], how="left")
    S[["hot_L", "hot_S"]] = S[["hot_L", "hot_S"]].fillna(False).astype(bool)
    S["per"] = K.period_of(S.date)
    S["sym"] = S.symbol
    reg_col = "regime_d4h" if "regime_d4h" in S else "btc_d_trend"
    res = {"n_signals": int(len(S)), "regime_col": reg_col}
    L = S[S.direction == "long"]
    Sh = S[S.direction == "short"]
    res["L"] = _excess_t(L, "R", "hot_L", ["strategy", reg_col], lag=8)
    res["S"] = _excess_t(Sh, "R", "hot_S", ["strategy", reg_col], lag=8)
    return res


def run():
    assert os.path.exists("/mnt/project-files/reports/strategies-2026-12-03/00-prereg-v1.0.md"), "запись не заморожена"
    os.makedirs(OUT, exist_ok=True)
    F = fund_flags()
    res = {"panel": panel_base(F)}
    if glob.glob(os.path.join(SETUPS, "*.parquet")):
        res["setups"] = setups_base(F, load_setups())
    with open(os.path.join(OUT, "f1_result.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
