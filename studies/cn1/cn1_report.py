"""CN1: таблицы по записи 13 (H-CN-1 и вторичные). python cn1_report.py OUT_DIR [--dry]"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/home/user/trade-panel")
from panel.factory import nw_t

H, D = 3_600_000, 86_400_000
LAG = 10


def dday(df):
    return (df["ts"].to_numpy(np.int64) + H) // D * D       # день решения (закрытие бара t)


def daily_diff(a, b, col):
    ma = a.groupby(dday(a))[col].mean()
    mb = b.groupby(dday(b))[col].mean()
    j = pd.concat([ma.rename("a"), mb.rename("b")], axis=1)
    both = j.dropna()
    x = (both.a - both.b).to_numpy()
    return dict(diff=round(float(x.mean()), 4) if len(x) else None, t_main=round(nw_t(x, LAG), 2) if len(x) > 3 else None,
                days=int(len(x)), days_dropped_share=round(float(1 - len(both) / max(1, ma.notna().sum())), 4),
                mean_a=round(float(a[col].mean()), 4), mean_b=round(float(b[col].mean()), 4), n_a=int(a[col].notna().sum()), n_b=int(b[col].notna().sum()))


def k2(fig, zb, draws=1000, seed=7):
    zb = zb.dropna(subset=["R_A"]).copy()
    zb["key"] = zb.sym + "|" + zb.side.astype(str) + "|" + zb.month
    zb = zb.sort_values("key")
    keys, start, cnt = np.unique(zb.key.to_numpy(), return_index=True, return_counts=True)
    pos = {k: (s, c) for k, s, c in zip(keys, start, cnt)}
    f = fig.dropna(subset=["R_A"]).copy()
    f["key"] = f.sym + "|" + f.side.astype(str) + "|" + pd.to_datetime(f.ts, unit="ms").dt.strftime("%Y-%m")
    sc = np.array([pos.get(k, (-1, 0)) for k in f.key])
    m = sc[:, 1] > 0
    s0, c0 = sc[m, 0], sc[m, 1]
    R = zb.R_A.to_numpy()
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for d in range(draws):
        idx = s0 + np.floor(rng.random(len(s0)) * c0).astype(np.int64)
        means[d] = R[idx].mean()
    fm = float(f.R_A[m].mean())
    return dict(fig_mean=round(fm, 4), k2_p50=round(float(np.percentile(means, 50)), 4), k2_p95=round(float(np.percentile(means, 95)), 4),
                above_p95=bool(fm > np.percentile(means, 95)), pct_rank=round(float((means < fm).mean()), 4), matched_share=round(float(m.mean()), 4))


def main(out, dry=False):
    sfx = "_dry" if dry else ""
    r = pd.read_parquet(os.path.join(out, f"cn1_outcomes{sfx}.parquet"))
    zb = pd.read_parquet(os.path.join(out, f"cn1_zonebars_out{sfx}.parquet"))
    # вторая вселенная d_univ (прошлый день к дню решения)
    du = pd.read_parquet("/home/user/data/panel/daily.parquet", columns=["sym", "day", "d_univ"])
    du = du[du.d_univ == 1].assign(day=lambda x: x.day + D)[["sym", "day"]].assign(dun=1)
    r["day"] = dday(r)
    r = r.merge(du, on=["sym", "day"], how="left"); r["dun"] = r.dun.fillna(0)
    R = {}
    for uni, U in (("u_main", r), ("d_univ", r[r.dun == 1])):
        fig, k1 = U[U.cls == "fig_zone"], U[U.cls == "K1"]
        res = {}
        for row in ("R_A", "R_B"):
            res[row] = {"all": daily_diff(fig, k1, row)}
            for P in ("P1", "P2"):
                res[row][P] = daily_diff(fig[fig.per == P], k1[k1.per == P], row)
            top3 = fig.groupby("sym")[row].sum().nlargest(3).index.tolist()
            res[row]["without_top3"] = dict(coins=top3, **daily_diff(fig[~fig.sym.isin(top3)], k1[~k1.sym.isin(top3)], row))
            res[row]["vs_K1_dir"] = daily_diff(fig, k1[k1.up], row)
            res[row]["vs_K1_against"] = daily_diff(fig, k1[~k1.up], row)
            b = pd.cut(U.h_since, [-1, 1, 5, 10**6], labels=["0-1h", "2-5h", "6h+"])
            res[row]["buckets"] = {str(k): daily_diff(fig[b[fig.index] == k], k1[b[k1.index] == k], row) for k in ["0-1h", "2-5h", "6h+"]}
        if uni == "u_main":
            res["K2"] = k2(fig, zb)
        # вторичные (не в зачёт)
        sec = {}
        sec["vol15"] = daily_diff(fig[fig.vol15], fig[~fig.vol15], "R_A")
        sec["mv24_fig_minus_K1"] = daily_diff(fig, k1, "mv24_atr")
        for f in ("hammer", "engulf", "pierce"):
            sec[f"fig_{f}_A"] = daily_diff(fig[fig[f]], k1, "R_A")
            sec[f"fig_{f}_B"] = daily_diff(fig[fig[f]], k1, "R_B")
        sfp = U[U.cls == "sfp_nofig_zone"]
        sec["sfp_nofig_vs_K1_A"] = daily_diff(sfp, k1, "R_A")
        sec["sfp_nofig_vs_K1_B"] = daily_diff(sfp, k1, "R_B")
        edge = np.where(fig.side == 1, fig.clv >= 0.7, fig.clv <= 0.3)
        sec["clv_edge_vs_rest_A"] = daily_diff(fig[edge], fig[~edge], "R_A")
        for st in ("struct_4h", "struct_D"):
            al = (fig[st] * fig.side) > 0
            sec[f"{st}_with_vs_against_A"] = daily_diff(fig[al], fig[(fig[st] * fig.side) < 0], "R_A")
        reg = {}
        for name, X in (("fig", fig), ("K1", k1)):
            s = np.sign(X.btc_regime * X.side)
            reg[name] = {k: dict(n=int((s == v).sum()), R_A=round(float(X.R_A[s == v].mean()), 4), R_B=round(float(X.R_B[s == v].mean()), 4))
                         for k, v in (("with", 1), ("against", -1), ("none", 0))}
        sec["regime_table"] = reg
        k3f, k3n = U[U.cls == "K3_fig_out"], U[U.cls == "K3_nofig_out"]
        sec["K3_out_fig_minus_nofig_A"] = daily_diff(k3f, k3n, "R_A")
        sec["K3_out_fig_minus_nofig_B"] = daily_diff(k3f, k3n, "R_B")
        # крупное поглощение (тело >= 1 ATR14(1h) на t-1): нужна колонка big из событий панели
        if "big" in U:
            # big неизвестен у 30 событий (нет ATR на t-1 при слиянии): в эти ячейки не идут, число — в big_unknown
            fk, k1k = fig[fig.big.notna()].copy(), k1[k1.big.notna()].copy()
            fk["big"], k1k["big"] = fk.big.astype(bool), k1k.big.astype(bool)
            sec["big_unknown"] = dict(fig=int(fig.big.isna().sum()), K1=int(k1.big.isna().sum()))
            eb, es = fk[fk.engulf & fk.big], fk[fk.engulf & ~fk.big]
            kb, kr = k1k[k1k.up & k1k.big], k1k[~(k1k.up & k1k.big)]
            sec["big_cells"] = {nm: dict(n=int(len(X)), R_B=round(float(X.R_B.mean()), 4), mv24=round(float(X.mv24_atr.mean()), 4),
                                         R_A=round(float(X.R_A.mean()), 4)) for nm, X in
                                (("engulf_big", eb), ("engulf_small", es), ("K1_dir_big", kb), ("K1_rest", kr))}
            sec["big_engulf_vs_big_K1_B"] = daily_diff(eb, kb, "R_B")
        hi = U.cost_A > 0.15
        sec["cost_gt_015"] = {c: dict(share=round(float(hi[U.cls == c].mean()), 4), R_A_with=round(float(U.R_A[U.cls == c].mean()), 4),
                                      R_A_without=round(float(U.R_A[(U.cls == c) & ~hi].mean()), 4)) for c in ("fig_zone", "K1")}
        sec["H_CN1_without_cost_gt_015_A"] = daily_diff(fig[~(fig.cost_A > 0.15)], k1[~(k1.cost_A > 0.15)], "R_A")
        sec["struct_target"] = {c: dict(no_room_share=round(float(U.R_S[U.cls == c].isna().mean()), 4), R_S=round(float(U.R_S[U.cls == c].mean()), 4))
                                for c in ("fig_zone", "K1")}
        sec["mfe_mae"] = {c: {k: round(float(U[U.cls == c][k].mean()), 3) for k in ("mfe5", "mae5", "mfe10", "mae10", "mfe20", "mae20")}
                          for c in ("fig_zone", "K1")}
        res["secondary"] = sec
        R[uni] = res
    a = R["u_main"]
    v = a["R_A"]
    passed = (v["all"]["diff"] or -9) >= 0.05 and (v["all"]["t_main"] or 0) > 3 and (v["P1"]["diff"] or -9) > 0 and (v["P2"]["diff"] or -9) > 0 \
        and (v["without_top3"]["diff"] or -9) > 0 and a["K2"]["above_p95"] and (a["R_B"]["all"]["diff"] or -9) > 0
    R["verdict_H_CN1"] = "прошло" if passed else "не прошло"
    # вторичная строка «ТФ 1H против 4H» (cn1_4h.py): фигура 4h в зоне минус К1 4h, лаг 15 (срок 10 дней + 5)
    p4 = os.path.join(out, f"cn1_4h{sfx}.parquet")
    if os.path.exists(p4):
        global LAG
        q = pd.read_parquet(p4)
        lag0, LAG = LAG, 15
        R["secondary_4h"] = {}
        for per, Q in (("all", q), ("P1", q[q.P == "P1"]), ("P2", q[q.P == "P2"])):
            f4, k4 = Q[Q.cls == "fig4_zone"], Q[Q.cls == "K1_4"]
            R["secondary_4h"][per] = dict(R_A=daily_diff(f4, k4, "R_A"), R_B=daily_diff(f4, k4, "R_B"))
        LAG = lag0
    json.dump(R, open(os.path.join(out, f"cn1_result{sfx}.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print(R["verdict_H_CN1"], json.dumps(a["R_A"]["all"], ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], "--dry" in sys.argv)
