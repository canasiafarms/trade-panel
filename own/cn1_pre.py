"""CN1 шаги до исходов (запись 13-prereg-CN1-v1.0.md, раздел «Шаги до исходов»). Только признаки и геометрия,
исходы не читаются и не считаются. Вход: часовые признаки own/cn1_build.py (/home/user/pdata/cn1_feat).
Запуск: python3 -m own.cn1_pre run"""
import json, os, sys, glob
import numpy as np, pandas as pd
from . import common as K

FEAT = os.environ.get("CN1_FEAT", "/home/user/pdata/cn1_feat")
OUT = "/mnt/project-files/reports/strategies-2026-12-03/out"
H = 3_600_000
COST = 2 * K.COST_SIDE
FIGS = ("hammer", "engulf", "pierce")


def univ_hours():
    D = K.load_daily(["d_univ"])
    U = D[D.u_main == 1][["sym", "day"]].copy()
    U["day_next"] = U["day"] + K.DAY_MS          # вселенная дня d действует на часы дня d+1
    return {s: set(g.day_next.to_numpy()) for s, g in U.groupby("sym")}


def lagged(a, k):
    out = np.zeros_like(a)
    out[k:] = a[:-k]
    return out


def dedupe24(idx, ts):
    keep, last = [], -10**18
    for i in idx:
        if ts[i] >= last + 24 * H:
            keep.append(i)
            last = ts[i]
    return np.array(keep, int)


def hours_since_entry(cond):
    """Вход в зону: бар с cond после ≥ 24 баров подряд без cond. Для каждого бара — часов от последнего входа (≤ t)."""
    n = len(cond)
    off = (~cond).astype(int)
    run = np.zeros(n, int)          # длина серии «без cond», заканчивающейся на баре i
    for i in range(n):
        run[i] = run[i - 1] + 1 if off[i] and i else (1 if off[i] else 0)
    entry = np.zeros(n, bool)
    entry[1:] = cond[1:] & (run[:-1] >= 24)
    last = np.full(n, -1)
    cur = -1
    for i in range(n):
        if entry[i]:
            cur = i
        last[i] = cur
    return last


def events_sym(df, uni):
    ts = df.ts.to_numpy(np.int64)
    o, h, l, c = (df[x].to_numpy(float) for x in ("o", "h", "l", "close"))
    a1 = df.f_atr1h_pct.to_numpy(float) * c
    a4 = df.f_atr4h_pct.to_numpy(float) * c
    n = len(df)
    ent_day = ((ts + H) // K.DAY_MS) * K.DAY_MS
    inu = np.array([d in uni for d in ent_day])
    o_next = np.r_[o[1:], np.nan]
    rows = []
    for side in (1, -1):
        if side == 1:
            cond = (df.f_liq_dn_4h.to_numpy(float) <= 0.5) | (df.f_liq_dn_D.to_numpy(float) <= 0.5)
            liq_tgt = df.f_liq_up_4h.to_numpy(float)
            bnd = (df.f_rng_status.to_numpy(float) == 2) & (df.f_rng_pos.to_numpy(float) <= 0.2)
            stop = np.minimum(l, np.r_[np.nan, l[:-1]]) - 0.1 * a1
        else:
            cond = (df.f_liq_up_4h.to_numpy(float) <= 0.5) | (df.f_liq_up_D.to_numpy(float) <= 0.5)
            liq_tgt = df.f_liq_dn_4h.to_numpy(float)
            bnd = (df.f_rng_status.to_numpy(float) == 2) & (df.f_rng_pos.to_numpy(float) >= 0.8)
            stop = np.maximum(h, np.r_[np.nan, h[:-1]]) + 0.1 * a1
        cond = np.nan_to_num(cond).astype(bool)
        c1, c2, c3 = lagged(cond, 1), lagged(cond, 2), lagged(cond, 3)
        zone = c1 | c2 | c3
        mem_only = zone & ~c1
        out_zone = ~zone & ~lagged(bnd, 1)
        fig = {f: (df[f"f_c1h_{f}"].to_numpy(float) == side) for f in FIGS}
        anyfig = fig["hammer"] | fig["engulf"] | fig["pierce"]
        sfp = df.f_c1h_sfp.to_numpy(float) == side
        up = (c > o) if side == 1 else (c < o)
        ok = inu & np.isfinite(o_next) & np.isfinite(c) & (np.arange(n) > 3)
        last_entry = hours_since_entry(cond)
        risk = side * (o_next - stop)
        tgt = c + side * liq_tgt * a4
        room = side * (tgt - o_next) / risk
        classes = {"fig_zone": ok & zone & anyfig, "K1": ok & zone & ~anyfig,
                   "K3_fig_out": ok & out_zone & anyfig, "K3_nofig_out": ok & out_zone & ~anyfig,
                   "sfp_nofig_zone": ok & zone & sfp & ~anyfig}
        for cl, m in classes.items():
            for i in dedupe24(np.flatnonzero(m), ts):
                rows.append(dict(ts=int(ts[i]), side=side, cls=cl, hammer=bool(fig["hammer"][i]),
                                 engulf=bool(fig["engulf"][i]), pierce=bool(fig["pierce"][i]), up=bool(up[i]),
                                 mem_only=bool(mem_only[i]), vol15=bool(df.f_c1h_vol_rel.to_numpy(float)[i] >= 1.5),
                                 h_since=(i - last_entry[i]) if last_entry[i] >= 0 else -1,
                                 risk_pct=float(risk[i] / o_next[i]) if np.isfinite(risk[i]) else np.nan,
                                 cost_R=float(COST * o_next[i] / risk[i]) if risk[i] > 0 else np.nan,
                                 room_R=float(room[i]) if np.isfinite(room[i]) else np.nan,
                                 zone_lvl=float(c[i] - side * (df.f_liq_dn_4h.to_numpy(float)[i] if side == 1 else df.f_liq_up_4h.to_numpy(float)[i]) * a4[i]),
                                 bnd=bool(lagged(bnd, 1)[i])))
    return rows


def build():
    uni = univ_hours()
    allr = []
    for f in sorted(glob.glob(f"{FEAT}/*.parquet")):
        sym = os.path.basename(f)[:-8]
        if sym not in uni:
            continue
        df = pd.read_parquet(f).sort_values("ts").reset_index(drop=True)
        r = events_sym(df, uni[sym])
        for x in r:
            x["sym"] = sym
        allr += r
    E = pd.DataFrame(allr)
    E["date"] = pd.to_datetime(E.ts, unit="ms")
    E["year"] = E.date.dt.year
    E["per"] = K.period_of(E.date)
    E = E[E.date < pd.Timestamp("2026-12-01")]
    return E


def summarize(E):
    res = {}
    res["counts_cls_per_side"] = {f"{c}|{p}|{s}": int(n) for (c, p, s), n in E.groupby(["cls", "per", "side"]).size().items()}
    res["counts_cls_year"] = {f"{c}|{y}": int(n) for (c, y), n in E.groupby(["cls", "year"]).size().items()}
    F = E[E.cls == "fig_zone"]
    res["fig_zone_by_figure"] = {f"{f}|{p}": int(F[F[f]].groupby("per").size().get(p, 0)) for f in ("hammer", "engulf", "pierce") for p in ("P1", "P2")}
    res["K1_up_down"] = {f"{p}|{'up' if u else 'down'}": int(n) for (p, u), n in E[E.cls == "K1"].groupby(["per", "up"]).size().items()}
    nmin = min(int((F.per == "P1").sum()), int((F.per == "P2").sum()))
    res["very_weak_flag"] = bool(nmin < 300)
    res["mde_R_est"] = {p: float(3 * 1.5 * np.sqrt(2 / max(int((F.per == p).sum()), 1))) for p in ("P1", "P2")}
    g = {}
    for c, x in E.groupby("cls"):
        g[c] = dict(n=int(len(x)), share_cost_gt015=float((x.cost_R > 0.15).mean()),
                    share_bad_stop=float(~(x.risk_pct > 0)).mean() if False else float((~(x.risk_pct > 0)).mean()),
                    med_risk_pct=float(x.risk_pct.median()), med_cost_R=float(x.cost_R.median()),
                    share_no_room=float(((x.room_R < 1.5) | x.room_R.isna()).mean()),
                    share_no_target=float(x.room_R.isna().mean()),
                    share_mem_only=float(x.mem_only.mean()),
                    h_since={"0-1": float(((x.h_since >= 0) & (x.h_since <= 1)).mean()),
                             "2-5": float(((x.h_since >= 2) & (x.h_since <= 5)).mean()),
                             "6+": float(((x.h_since >= 6) | (x.h_since < 0)).mean()),
                             "no_entry_in_window": float((x.h_since < 0).mean())},
                    share_vol15=float(x.vol15.mean()), share_range_boundary=float(x.bnd.mean()))
    res["geometry_by_cls"] = g
    return res


def charts(E, n=5, seed=7):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    d = os.path.join(OUT, "cn1_charts")
    os.makedirs(d, exist_ok=True)
    F = E[E.cls == "fig_zone"]
    picks = []
    for f in FIGS:
        x = F[F[f] & ~F[[g for g in FIGS if g != f]].any(axis=1)]
        picks += [(f, r) for _, r in x.iloc[rng.choice(len(x), min(n, len(x)), replace=False)].iterrows()]
    k1 = E[(E.cls == "K1") & E.up]
    picks += [("K1_up", r) for _, r in k1.iloc[rng.choice(len(k1), n, replace=False)].iterrows()]
    out = []
    for j, (lab, r) in enumerate(picks):
        df = pd.read_parquet(f"{FEAT}/{r.sym}.parquet", columns=["ts", "o", "h", "l", "close", "f_atr4h_pct",
                                                                  "f_liq_dn_4h", "f_liq_dn_D", "f_liq_up_4h", "f_liq_up_D"])
        w = df[(df.ts <= r.ts) & (df.ts > r.ts - 48 * H)]          # только прошлое и бар события
        # уровень зоны — на последнем из баров t−1…t−3, где условие зоны выполнялось (свип мог его уже снять)
        lv = np.nan
        for kk in (1, 2, 3):
            b = df[df.ts == r.ts - kk * H]
            if not len(b):
                continue
            b = b.iloc[0]
            cand = [b[f"f_liq_{'dn' if r.side == 1 else 'up'}_{tf}"] for tf in ("4h", "D")]
            cand = [x for x in cand if x == x and x <= 0.5]
            if cand:
                lv = b.close - r.side * min(cand) * b.f_atr4h_pct * b.close
                break
        r = r.copy()
        r["zone_lvl"] = lv
        fig, ax = plt.subplots(figsize=(9, 4))
        for i, b in enumerate(w.itertuples()):
            col = "#2a9d8f" if b.close >= b.o else "#e76f51"
            ax.vlines(i, b.l, b.h, color=col, lw=1)
            ax.vlines(i, min(b.o, b.close), max(b.o, b.close), color=col, lw=5)
        ax.axhline(r.zone_lvl, ls="--", color="gray", lw=0.8)
        ax.axvline(len(w) - 1, color="k", lw=0.5, alpha=0.3)
        ax.set_title(f"{lab} {'L' if r.side == 1 else 'S'} {r.sym} {pd.Timestamp(r.ts, unit='ms')} UTC")
        fn = os.path.join(d, f"cn1_{j:02d}_{lab}.png")
        fig.savefig(fn, dpi=80, bbox_inches="tight")
        plt.close(fig)
        out.append(dict(file=os.path.basename(fn), label=lab, sym=r.sym, ts=int(r.ts), side=int(r.side)))
    return out


def run():
    E = build()
    E.to_parquet(os.path.join(OUT, "cn1_events_pre.parquet"), index=False)
    res = summarize(E)
    res["charts"] = charts(E)
    with open(os.path.join(OUT, "cn1_pre.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "charts"}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    run()
