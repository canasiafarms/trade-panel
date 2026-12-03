"""SEL1 шаги до исходов (запись 07-prereg-SEL1-v1.0.md, раздел «Шаги до исходов»). Только признаки, R_net не читается.
Запуск: python3 -m own.sel1_pre run"""
import json, os
import numpy as np, pandas as pd, pyarrow.parquet as pq
from . import common as K

SET = os.environ.get("SETUPS", "/mnt/project-files/data/panel/setups")
OUT = "/mnt/project-files/reports/strategies-2026-12-03/out"
COLS = ["uid", "symbol", "direction", "kind", "strategy", "run", "t_decision", "plan_entry", "stop_original", "stop_pct",
        "mr_rng", "mr_rng_lo", "mr_rng_hi", "mr_dr_pos", "htf_zone_ok", "mr_swept_lo", "mr_swept_hi", "mr_vsa_side",
        "est_cost_R", "mr_near_up", "mr_near_dn", "btc_pos20_third", "univ_v3_ok", "mr_untradable",
        "critic_btc_freefall", "btc_d_impulse_up", "macro_window"]
SNAP = ["uid", "f_relvol_1h", "f_liq_dn_1h", "f_liq_up_1h", "f_atr4h_pct"]


def reg_side():
    """Сторона REG v1.0 дня d (голоса на закрытии d) действует на сигналы дня d+1."""
    V = pd.read_csv(f"{OUT}/reg_votes.csv", index_col=0, parse_dates=True)
    s = V["side"].astype(int)
    s.index = s.index + pd.Timedelta(days=1)
    return s


def b3_vote():
    """B3 (REG2): день d с BTC close-to-close ≤ −8% или 3 дня ≤ −15% → голос −1 на дни d+1…d+7."""
    d = pd.read_parquet("/mnt/project-files/data/panel/klines15/BTCUSDT.parquet", columns=["ts", "c"])
    d.index = pd.to_datetime(d.ts, unit="ms")
    c = d.c.resample("1D", label="left", closed="left").last()       # close дня d (метка = начало дня)
    shock = (c.pct_change() <= -0.08) | (c.pct_change(3) <= -0.15)
    v = pd.Series(0, index=c.index)
    for day in c.index[shock.fillna(False).to_numpy()]:
        v[(v.index >= day + pd.Timedelta(days=1)) & (v.index <= day + pd.Timedelta(days=7))] = -1
    return v


def load():
    s = pq.read_table(f"{SET}/setups.parquet", columns=COLS).to_pandas()
    s = s[s.kind.isin(["real", "rejected", "shadow_rr"])]
    sn = pq.read_table(f"{SET}/setups_snapshot.parquet", columns=SNAP).to_pandas()
    s = s.merge(sn, on="uid", how="left")
    s["date"] = pd.to_datetime(s.t_decision, unit="ms").dt.normalize()
    s["d"] = np.where(s.direction == "long", 1, -1)
    return s


def conditions(s):
    d, e, st = s.d.to_numpy(), s.plan_entry.to_numpy(float), s.stop_original.to_numpy(float)
    L = d == 1
    rs = reg_side().reindex(s.date).fillna(0).to_numpy().astype(int)
    lo, hi = s.mr_rng_lo.to_numpy(float), s.mr_rng_hi.to_numpy(float)
    pos = (e - lo) / (hi - lo)
    rng_edge = (s.mr_rng == "confirmed").to_numpy() & np.where(L, pos <= 1 / 3, pos >= 2 / 3) & (pos >= 0) & (pos <= 1)
    k1a = (rs != 0) & (rs == d)
    k1b = (rs == 0) & rng_edge
    C = pd.DataFrame(index=s.index)
    C["K1"] = k1a | k1b
    C["K1_branch"] = np.where(k1a, "regime", np.where(k1b, "range_edge", "no"))
    drp = s.mr_dr_pos.to_numpy(float)
    C["K2"] = np.where(L, drp <= 1 / 3, drp >= 2 / 3) & (s.htf_zone_ok.to_numpy(float) == 1)
    swl, swh = s.mr_swept_lo.to_numpy(float), s.mr_swept_hi.to_numpy(float)
    C["K3"] = np.where(L, (swl == 1) & (swh == 0), (swh == 1) & (swl == 0))
    C["K4"] = s.f_relvol_1h.to_numpy(float) >= 1.5
    room = np.where(L, (s.mr_near_up.to_numpy(float) - e) / (e - st), (e - s.mr_near_dn.to_numpy(float)) / (st - e))
    C["K5"] = (s.est_cost_R.to_numpy(float) <= 0.10) & (room >= 3)
    need = (s.stop_pct.to_numpy(float) / 100) / s.f_atr4h_pct.to_numpy(float)
    k6a = np.where(L, s.f_liq_dn_1h.to_numpy(float) >= need, s.f_liq_up_1h.to_numpy(float) >= need)
    bt = s.btc_pos20_third.astype(str).to_numpy()
    k6b = np.where(L, (bt != "high") & (bt != "n/a"), (bt != "low") & (bt != "n/a"))
    ut = s.mr_untradable
    k6c = (s.univ_v3_ok.to_numpy() == 1) & (ut.notna() & (ut.astype(str) == "")).to_numpy()
    C["K6a"], C["K6b"], C["K6c"] = k6a, k6b, k6c
    C["K6"] = k6a & k6b & k6c
    b3 = b3_vote().reindex(s.date).fillna(0).to_numpy()
    k7 = np.where(L, (s.critic_btc_freefall.to_numpy(float) == 0) & (b3 == 0), s.btc_d_impulse_up.to_numpy(float) == 0)
    C["K7"] = k7 & (s.macro_window.astype(str).to_numpy() == "none")
    ks = ["K1", "K2", "K3", "K4", "K5", "K6", "K7"]
    C["n_ok"] = C[ks].sum(axis=1)
    C["A"] = C["n_ok"] == 7
    nulls = {"K1": float(np.isnan(lo).mean()), "K2": float(np.isnan(drp).mean() + 0), "K3": float(np.isnan(swl).mean()),
             "K4": float(s.f_relvol_1h.isna().mean()), "K5": float(np.isnan(room).mean()),
             "K6a": float(np.isnan(need).mean()), "K6c_untradable_nan": float(ut.isna().mean()),
             "K7_freefall_nan": float(s.critic_btc_freefall.isna().mean())}
    return C, nulls


def run():
    s = load()
    C, nulls = conditions(s)
    X = pd.concat([s[["uid", "symbol", "d", "date", "strategy", "run", "kind"]], C], axis=1)
    X["per"] = K.period_of(X.date)
    X["year"] = X.date.dt.year
    res = {"n_signals": int(len(X)), "by_run": X.groupby("run").size().to_dict(), "nulls": nulls}
    res["share_each"] = {k: float(X[k].mean()) for k in ["K1", "K2", "K3", "K4", "K5", "K6", "K6a", "K6b", "K6c", "K7"]}
    res["share_each_by_per"] = {p: {k: float(g[k].mean()) for k in ["K1", "K2", "K3", "K4", "K5", "K6", "K7"]} for p, g in X.groupby("per")}
    res["n_ok_dist"] = {int(k): int(v) for k, v in X.n_ok.value_counts().sort_index().items()}
    res["K3_and_K6a"] = float((X.K3 & X.K6a).mean())
    A = X[X.A]
    U = A.drop_duplicates(["symbol", "d", "date"])
    res["A_signals"] = int(len(A))
    res["A_units"] = int(len(U))
    res["A_units_by_per_side"] = {f"{p}|{'L' if d == 1 else 'S'}": int(n) for (p, d), n in U.groupby(["per", "d"]).size().items()}
    res["A_units_by_year"] = {int(y): int(n) for y, n in U.groupby("year").size().items()}
    res["A_units_by_strategy"] = U.strategy.value_counts().to_dict()
    res["A_K1_branch"] = A.K1_branch.value_counts(normalize=True).to_dict()
    span = {"P1": (pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31")), "P2": (pd.Timestamp("2024-01-01"), pd.Timestamp("2026-11-30"))}
    res["share_days_without_A"] = {}
    res["units_per_year"] = {}
    for p, (a, z) in span.items():
        days = pd.date_range(a, z)
        have_sig = X[(X.per == p)].date.nunique()
        res["share_days_without_A"][p] = dict(all_days=float(1 - U[U.per == p].date.nunique() / len(days)),
                                              days_with_any_signal=int(have_sig),
                                              of_days_with_signals=float(1 - U[U.per == p].date.nunique() / max(have_sig, 1)))
        res["units_per_year"][p] = float((U.per == p).sum() / (len(days) / 365.25))
    n_all = len(U)
    res["very_weak_flag"] = bool(n_all < 120 or min((U.per == "P1").sum(), (U.per == "P2").sum()) < 40)
    rate = np.mean([v for v in res["units_per_year"].values() if v > 0]) if n_all else 0
    res["years_to_120_forward"] = float(120 / rate) if rate > 0 else None
    X.to_parquet(f"{OUT}/sel1_conditions_pre.parquet", index=False)
    with open(f"{OUT}/sel1_pre.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    run()
