"""TF4H — статистика и вердикты по записи v1.0 (§6, §7). Печатает JSON и markdown в OUT.
  python -m studies.tf4h.report --out DIR
"""
import argparse, json, math, os, sys
import numpy as np, pandas as pd
from scipy import stats as SS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from studies.tf4h import tf4h as T     # noqa: E402

DAY = T.DAY


def month_t(val, t4):
    """[О1] t по средним календарных месяцев ряда дневных средних."""
    d = pd.Series(np.asarray(val, float)).groupby(np.asarray(t4) // DAY).mean().dropna()
    if not len(d):
        return float("nan"), 0, float("nan")
    mk = pd.to_datetime(d.index.to_numpy() * DAY, unit="ms", utc=True)
    m = d.groupby(mk.year * 12 + mk.month).mean()
    n = len(m)
    if n < 3 or m.std(ddof=1) == 0:
        return float(m.mean()), n, float("nan")
    return float(m.mean()), n, float(m.mean() / (m.std(ddof=1) / math.sqrt(n)))


def series_stat(df, col, with_month=True):
    v = df[col].to_numpy(float)
    ok = np.isfinite(v)
    sub = df[ok]
    ds = T.day_stat(sub[col], sub.t4)
    r = dict(n=int(ok.sum()), mean_trade=float(np.nanmean(v)) if ok.any() else float("nan"), **ds)
    se = abs(ds["mean_day"] / ds["t_main"]) if ds["t_main"] and np.isfinite(ds["t_main"]) and ds["t_main"] != 0 else float("nan")
    r["MRE_t2"], r["MRE_t3"] = 2 * se, 3 * se
    if with_month:
        mm, nm, tm = month_t(sub[col], sub.t4)
        r.update(month_mean=mm, n_months=nm, t_month=tm)
    top, st = T.wo_top3(sub, col)
    r["top3"] = top
    r["wo_top3_mean_day"] = st["mean_day"]
    r["wo_top3_t"] = st["t_main"]
    r["wo_top3_ok"] = bool(np.sign(st["mean_day"]) == np.sign(ds["mean_day"]) and abs(st["mean_day"]) >= 0.5 * abs(ds["mean_day"]))
    return r


def t_used(r, ctrl):
    return min(r["t_main"], r["t_month"]) if ctrl else r["t_main"]


def verdict(conds):
    """conds: список (per-period dict t, needs ctrl flag) по всем условиям; [О7] слова."""
    ok = all(c["pass"] for c in conds)
    if ok:
        return "прошло на уровень 1 (в тень)"
    main = [c for c in conds if c.get("main")]
    if all((c["t"] <= 1) or (c["mean"] < 0) for c in main):
        return "не прошло"
    return "не знаем"


def holm(pvals, m):
    p = sorted(pvals.items(), key=lambda x: x[1])
    out, stop = {}, False
    for i, (k, v) in enumerate(p):
        thr = 0.05 / (m - i)
        if stop or v > thr:
            stop = True
            out[k] = False
        else:
            out[k] = True
    return out


def build(out):
    ev = pd.read_parquet(os.path.join(out, "events_outcomes.parquet"))
    rnd = pd.read_parquet(os.path.join(out, "random.parquet"))
    tk = ev[ev.taken].copy()
    R = dict(n_events_ok=int(len(ev)), n_taken=int(len(tk)),
             busy_share=float(1 - ev.taken[ev.fits].mean()), not_fit=int((~ev.fits).sum()))
    # контроль: среднее трёх розыгрышей на событие, по зерну
    rnd = rnd[rnd.has]
    key = ["symbol", "side", "t4_event"]
    ctrl = rnd.groupby(key + ["seed"]).agg(c_R=("R_net", "mean"), c_G=("R_gross", "mean"), c_Rt=("Rt_net", "mean")).reset_index()
    ctrl = ctrl.rename(columns={"t4_event": "t4"})
    res = {}
    for per, g in tk.groupby("period"):
        P = {}
        P["own_R_net"] = series_stat(g, "R_net", with_month=True)
        P["own_R_gross"] = series_stat(g, "R_gross", with_month=False)
        P["cost_R_mean"] = float(g.cost_R.mean())
        P["exit_codes"] = {str(k): int(v) for k, v in g.exit_code.value_counts().items()}
        seeds = {}
        for s, cs in ctrl.groupby("seed"):
            m = g.merge(cs, on=["symbol", "side", "t4"], how="inner")
            m["dif"] = m.R_net - m.c_R
            m["dif_t"] = m.Rt_net - m.c_Rt
            seeds[int(s)] = dict(ctrl_R_net=series_stat(m, "c_R", with_month=False),
                                 ctrl_R_gross_mean=float(m.c_G.mean()),
                                 dif=series_stat(m, "dif"), trail_ctrl_dif=series_stat(m, "dif_t"),
                                 n_with_ctrl=int(len(m)))
        P["seeds"] = seeds
        # строгое зерно: наименьшая t (по меньшей из двух)
        P["worst_seed_H1"] = min(seeds, key=lambda s: t_used(seeds[s]["dif"], True))
        P["worst_seed_H3"] = min(seeds, key=lambda s: t_used(seeds[s]["trail_ctrl_dif"], True))
        # H2
        h2 = g[np.isfinite(g.u15_R_net)].copy()
        h2["dif2"] = h2.R_net - h2.u15_R_net
        h2["dif2_gross"] = h2.R_gross - h2.u15_R_gross
        h2["dif2_cost"] = h2.dif2_gross - h2.dif2          # издержки 15m минус издержки 4h, в R
        P["H2_dif"] = series_stat(h2, "dif2")
        P["H2_dif_gross"] = series_stat(h2, "dif2_gross", with_month=False)
        P["H2_cost_saving_mean"] = float(h2.dif2_cost.mean())
        P["u15_on_taken"] = series_stat(h2, "u15_R_net", with_month=False)
        # H3
        g3 = g[np.isfinite(g.Rt_net)].copy()
        g3["dif3"] = g3.Rt_net - g3.R_net
        P["H3_dif"] = series_stat(g3, "dif3")
        P["trail_own"] = series_stat(g3, "Rt_net", with_month=False)
        # обязательные строки v1.1: без ash; поднят до 3% / за структурой — по трём утверждениям
        ws = P["worst_seed_H1"]; cs = ctrl[ctrl.seed == ws]
        mm = g.merge(cs, on=["symbol", "side", "t4"], how="left")
        mm["dif"] = mm.R_net - mm.c_R
        mm["dif2"] = mm.R_net - mm.u15_R_net
        mm["dif3"] = mm.Rt_net - mm.R_net
        subsets = {"wo_ash": mm[mm.strat_first != "ash"], "clamped3": mm[mm.clamped3], "structural": mm[~mm.clamped3]}
        P["must_rows"] = {k: dict(H1_own=series_stat(v, "R_net", with_month=False), H1_dif=series_stat(v, "dif"),
                                  H2_dif=series_stat(v, "dif2"), H3_dif=series_stat(v, "dif3"), n=int(len(v)))
                          for k, v in subsets.items()}
        res[per] = P
    R["periods"] = res
    # [О3] три строки ряда 15m: взятые события, места без подтверждения, все места
    geo = pd.read_parquet(os.path.join(out, "geometry.parquet"))
    members = pd.read_parquet(os.path.join(out, "members.parquet"))
    gu = T.u15_row(members, geo)
    tk_keys = tk[["symbol", "side", "b4"]].assign(_tk=1)
    gu = gu.merge(tk_keys, on=["symbol", "side", "b4"], how="left")
    u3 = {}
    for per, g in gu.groupby("period"):
        u3[per] = dict(taken=series_stat(g[g._tk == 1], "u15_R_net", with_month=False),
                       no_confirm=series_stat(g[g.status == "no_confirm"], "u15_R_net", with_month=False),
                       all_places=series_stat(g, "u15_R_net", with_month=False))
    R["u15_three_rows"] = u3
    # проверка кода §5: R_net случайного входа > 0 при t > 2 в любом периоде — стоп
    R["code_check_stop"] = any(P["seeds"][s]["ctrl_R_net"]["mean_day"] > 0 and P["seeds"][s]["ctrl_R_net"]["t_main"] > 2
                               for P in res.values() for s in P["seeds"])
    # вердикты
    V = {}
    pv = {}
    for h in ("H-4H-1", "H-4H-2", "H-4H-3"):
        conds = []
        tmins = []
        for per, P in res.items():
            if h == "H-4H-1":
                own = P["own_R_net"]; d = P["seeds"][P["worst_seed_H1"]]["dif"]
                conds += [dict(pass_=None, t=own["t_main"], mean=own["mean_day"], main=False, wo=own["wo_top3_ok"]),
                          dict(t=t_used(d, True), mean=d["mean_day"], main=True, wo=d["wo_top3_ok"])]
            elif h == "H-4H-2":
                d = P["H2_dif"]
                conds += [dict(t=d["t_main"], mean=d["mean_day"], main=True, wo=d["wo_top3_ok"])]
            else:
                d = P["H3_dif"]; c = P["seeds"][P["worst_seed_H3"]]["trail_ctrl_dif"]
                conds += [dict(t=d["t_main"], mean=d["mean_day"], main=True, wo=d["wo_top3_ok"]),
                          dict(t=t_used(c, True), mean=c["mean_day"], main=False, wo=c["wo_top3_ok"])]
        for c in conds:
            c["pass"] = bool(c["mean"] > 0 and c["t"] > 2 and c["wo"])
        tmin = min(c["t"] for c in conds)
        V[h] = dict(word=verdict(conds), t_min=tmin, strict_t3=bool(all(c["t"] > 3 for c in conds)))
        pv[h] = float(1 - SS.norm.cdf(tmin)) if np.isfinite(tmin) else 1.0
    for m in (3, 10):
        ho = holm(pv, m)
        for h in V:
            V[h][f"holm_m{m}"] = ho[h]
    for h in V:
        V[h]["p_one_sided"] = pv[h]
        V[h]["proved"] = bool(V[h]["word"].startswith("прошло") and V[h]["strict_t3"] and V[h]["holm_m10"])
    R["verdicts"] = V
    return R


def secondary(out):
    """§8 — вторичные строки (не в зачёт)."""
    ev = pd.read_parquet(os.path.join(out, "events_outcomes.parquet"))
    tk = ev[ev.taken]
    S = {}
    for per, g in tk.groupby("period"):
        rows = {}
        for mod, gm in g.groupby("strat_first"):
            rows[f"module:{mod}"] = series_stat(gm, "R_net", with_month=False)
        for sd, gs in g.groupby("side"):
            rows[f"side:{sd}"] = series_stat(gs, "R_net", with_month=False)
        for rg, gr in g.groupby("regime_d4h"):
            rows[f"btc_d4h:{rg}"] = series_stat(gr, "R_net", with_month=False)
        rows["d_3_5"] = series_stat(g[g.d < 0.05], "R_net", with_month=False)
        rows["d_5_8"] = series_stat(g[g.d >= 0.05], "R_net", with_month=False)
        rows["clamped3_share_by_module"] = g.groupby("strat_first").clamped3.mean().to_dict()
        S[per] = rows
    return S


def secondary_more(out):
    """§8.4, 8.4а, 8.8: d_univ, только real, без макро-окон, счёт на одном депо."""
    import duckdb
    from studies.tf4h import portfolio as PF
    ev = pd.read_parquet(os.path.join(out, "events_outcomes.parquet"))
    members = pd.read_parquet(os.path.join(out, "members.parquet"))
    tk = ev[ev.taken].copy()
    tk["macro"] = PF.macro_mask(tk.t4.to_numpy())
    real_keys = members[members.kind == "real"][["symbol", "side", "b4"]].drop_duplicates().assign(has_real=True)
    tk = tk.merge(real_keys, on=["symbol", "side", "b4"], how="left")
    tk["has_real"] = tk.has_real.fillna(False).astype(bool)
    snap = duckdb.connect().sql(f"select uid, d_univ from '{T.SETUPS}/snapshot/*.parquet'").df()
    tk = tk.merge(snap.rename(columns={"uid": "uid_first"}), on="uid_first", how="left")
    S = {}
    for per, g in tk.groupby("period"):
        S[per] = dict(no_macro=series_stat(g[~g.macro], "R_net", with_month=False), macro_share=float(g.macro.mean()),
                      only_real=series_stat(g[g.has_real], "R_net", with_month=False), real_share=float(g.has_real.mean()),
                      d_univ=series_stat(g[g.d_univ == 1], "R_net", with_month=False),
                      d_univ_trail=series_stat(g[g.d_univ == 1], "Rt_net", with_month=False))
    # счёт на одном депо (без макро-окон)
    base = tk[~tk.macro]
    acc = {}
    fx = pd.DataFrame(dict(t_entry=base.t4, t_exit=base.exit_close, R=base.R_net, side=base.side, symbol=base.symbol,
                           stopped=base.exit_code.isin([-1, -2])))
    acc["tf4h_fixed"] = PF.summarize(PF.run(fx.dropna()))
    trl = pd.DataFrame(dict(t_entry=base.t4, t_exit=base.exit_close_t, R=base.Rt_net, side=base.side, symbol=base.symbol,
                            stopped=base.exit_code_t == -1))
    acc["tf4h_trail"] = PF.summarize(PF.run(trl.dropna()))
    # ряд 15m (fill) — самый ранний сигнал каждого взятого события
    u = duckdb.connect().sql(f"""select uid, t_entry, t_exit, R_net, closed_by_stop from '{T.SETUPS}/real_u7/real_u7.parquet'
                                 where row = 'fill' and hz_fits = 1 and exit_code > -7""").df()
    first = base[["uid_first", "symbol", "side"]].merge(u, left_on="uid_first", right_on="uid")
    m15 = pd.DataFrame(dict(t_entry=first.t_entry, t_exit=first.t_exit, R=first.R_net, side=first.side,
                            symbol=first.symbol, stopped=first.closed_by_stop.astype(bool)))
    m15 = m15[~PF.macro_mask(m15.t_entry.to_numpy())]
    acc["u15_fill"] = PF.summarize(PF.run(m15.dropna()))
    S["account_0p5pct"] = acc
    return S


def fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = build(a.out)
    R["secondary"] = secondary(a.out)
    R["secondary_more"] = secondary_more(a.out)
    json.dump(R, open(os.path.join(a.out, "report.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: R[k] for k in ("n_events_ok", "n_taken", "busy_share", "not_fit", "code_check_stop", "verdicts")},
                     ensure_ascii=False, indent=1, default=str))
