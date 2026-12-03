"""CS — выбор монеты (запись до прогона, раздел CS). Ребалансировка по понедельникам (день входа = пн, d_dow = 0).

    python -m own.cs run      # только после заморозки v1.0
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from . import common as K

OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out")
HORIZON = 5


def _pctl90(D, col):
    D = D.sort_values(["sym", "date"])
    return D.groupby("sym")[col].transform(lambda s: s.rolling(90, min_periods=60).rank(pct=True))


def load():
    D = K.load_daily(["d_univ", "d_tradable", "d_dow", "d_rs_btc_14d", "d_beta_btc_90d", "d_atr_pct",
                      "d_ls_top_pos", "d_fund_3d", "d_fund_1d", "d_btc_ema50_dist", "dy_ret_5d",
                      "dy_tb_L_s10_t30_h5d", "dy_tb_S_s10_t30_h5d"])
    D = D.sort_values(["sym", "date"])
    # funding за 5 дней удержания (дни d+1…d+5), факт: сумма d_fund_1d следующих 5 дней
    f = D.groupby("sym")["d_fund_1d"]
    D["fund_fwd5"] = sum(f.shift(-k) for k in range(1, HORIZON + 1))
    D["p_ls_top"] = _pctl90(D, "d_ls_top_pos")
    D["p_fund3"] = _pctl90(D, "d_fund_3d")
    btc = D[D.sym == "BTCUSDT"].set_index("date")["dy_ret_5d"]
    D["btc_ret5"] = D.date.map(btc)                       # для единицы 4 «альфа» (v1.0 [F: B4])
    U = D[(D.u_main == 1) & (D.d_dow == 0) & (D.sym != "BTCUSDT")].copy()
    U = U[U.groupby("date").sym.transform("size") >= 15]          # v1.0: недели с < 15 монетами пропускаются
    U["wk"] = K.week_key(U.date)
    U["per"] = K.period_of(U.date)
    U["btc_up"] = U.d_btc_ema50_dist > 0
    return U


def week_stats(U, score, side, mask, name):
    """score: больше = лучше в сторону side. Исходы: % после издержек и funding, %/ATR, R, альфа (минус бета × BTC).
    Решение v1.0: CS-1, CS-3 — y_pct и y_vol (t > 3) + IC (t > 2) + альфа того же знака; CS-2 — y_vol и y_alpha (t > 3)."""
    X = U[mask & U[score].notna()].copy()
    sg = 1 if side == "L" else -1
    X["y_pct"] = sg * X.dy_ret_5d - 2 * K.COST_SIDE - sg * X.fund_fwd5
    X["y_vol"] = X.y_pct / X.d_atr_pct
    X["y_R"] = X.dy_tb_L_s10_t30_h5d if side == "L" else X.dy_tb_S_s10_t30_h5d
    X["y_alpha"] = sg * (X.dy_ret_5d - X.d_beta_btc_90d * X.btc_ret5) - 2 * K.COST_SIDE - sg * X.fund_fwd5
    X["q"] = X.groupby("wk")[score].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)
                                               if len(s) >= 10 else np.nan)
    out = {"name": name, "n_rows": int(len(X)), "n_weeks": int(X.wk.nunique())}
    for y in ("y_pct", "y_vol", "y_R", "y_alpha"):
        W = X.dropna(subset=["q", y]).groupby(["wk", "q"])[y].mean().unstack()
        if W.shape[1] < 5:
            continue
        spread = W[4] - W[0]
        ew = X.dropna(subset=[y]).groupby("wk")[y].mean().reindex(W.index)
        top_vs_ew = W[4] - ew
        ic = X.dropna(subset=[y]).groupby("wk").apply(
            lambda g: stats.spearmanr(g[score], g[y]).statistic if len(g) >= 10 else np.nan).dropna()
        per = pd.Series(K.period_of(pd.to_datetime([pd.Timestamp.fromisocalendar(w // 100, w % 100, 1)
                                                    for w in W.index])), index=W.index)
        r = {}
        for nm in ("all", "P1", "P2"):
            sel = per.index if nm == "all" else per.index[per == nm]
            s = spread.reindex(sel).dropna()
            m, n, sd, t = K.block_t(s.to_numpy(), np.arange(len(s)), lag=2, conservative=True)
            tv = top_vs_ew.reindex(sel).dropna()
            icn = ic.reindex(sel).dropna()
            mi, ni, sdi, ti = K.block_t(icn.to_numpy(), np.arange(len(icn)), lag=2, conservative=True)
            r[nm] = dict(spread=m, t=t, n_weeks=n, mde=K.mde(sd, n) if n > 2 else None,
                         top_vs_ew=float(tv.mean()), ic=mi, t_ic=ti, mde_ic=K.mde(sdi, ni) if ni > 2 else None)
        r["quintile_means"] = {str(int(k)): float(v) for k, v in W.mean().items()}
        out[y] = r
    return out


def run():
    assert os.path.exists("/mnt/project-files/reports/strategies-2026-12-03/00-prereg-v1.0.md"), "запись не заморожена"
    os.makedirs(OUT, exist_ok=True)
    U = load()
    U["s_rs"] = U.d_rs_btc_14d
    rb = U.groupby("wk")["d_beta_btc_90d"].rank(pct=True)
    ra = U.groupby("wk")["d_atr_pct"].rank(pct=True)
    U["s_quiet"] = -(rb + ra) / 2                       # тише = лучше
    U["s_hot"] = (U.p_ls_top + U.p_fund3) / 2           # горячее = лучше для шорта
    res = {}
    allm = pd.Series(True, index=U.index)
    res["CS1_rs_btcup"] = week_stats(U, "s_rs", "L", U.btc_up, "сила против BTC, лонг, BTC выше EMA50")
    res["CS1_rs_all"] = week_stats(U, "s_rs", "L", allm, "сила против BTC, лонг, все недели (вторичное)")
    res["CS2_quiet_btcup"] = week_stats(U, "s_quiet", "L", U.btc_up, "тихие (бета+ATR), лонг, BTC выше EMA50")
    res["CS3_hot_btcdn"] = week_stats(U, "s_hot", "S", ~U.btc_up & (U.date >= "2021-12-01"),
                                      "перегретые (L/S топ + funding), шорт, BTC ниже EMA50, с 12.2021")
    # вторичное: двойная сортировка — сила внутри третей беты
    X = U[U.btc_up].copy()
    X["bt"] = X.groupby("wk")["d_beta_btc_90d"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)
                                                           if len(s) >= 9 else np.nan)
    res["CS1_within_beta_terciles"] = {str(int(b)): week_stats(X[X.bt == b], "s_rs", "L",
                                                               pd.Series(True, index=X[X.bt == b].index),
                                                               f"сила внутри трети беты {int(b)}")
                                       for b in (0, 1, 2)}
    with open(os.path.join(OUT, "cs_result.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
