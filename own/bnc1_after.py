"""BNC1 после сверки со вторым кодом (просьба штаба 05.12 08:48 UTC, RECONCILE-BNC1-2026-12-05.md).

    python3 own/bnc1_after.py        # из чистого дерева; исполнитель own/bnc1.py @33eb4df не меняется

1. Главная строка по тексту записи §1: сделка, срок которой (288 баров после бара входа) не помещается до открытия
   последней свечи 30.11.2026 23:45, в зачёт не идёт. Событие выпадает целиком, если срок не помещается у сигнала или
   у любого его розыгрыша (как у второго кода). В прогоне 05.12 выпадали только сделки без выхода (код −9).
   Для (в): срок сигнала — 287 баров от бара касания (ветка B0), розыгрыша — 288 (как у второго кода).
2. Плацебо (а) и (в) со сдвигом +7 суток и розыгрыши К-а — по 7 зёрнам 20261205 + k, k = 0…6 (k = 0 — зерно прогона).
   Плацебо печатается в двух видах: как в прогоне (функции bnc1 без изменений) и по тексту (тот же срок).
   Условие записи |t| < 2 строгое: выполнено, только если выполнено при каждом зерне и в обоих вариантах цели.
3. Перед счётом проверка: из сохранённых таблиц прогона без новой цензуры получаются числа bnc1_result.json.
"""
import os, sys, json, subprocess, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bnc1 as B                      # noqa: E402  (вставляет tp-main @46f4d08 в sys.path)
import numpy as np, pandas as pd      # noqa: E402

M15, D, HZ = B.M15, B.D, B.HZ
LAST = 1796083200000 - M15            # открытие последней свечи 30.11.2026 23:45 UTC
SRC = B.OUT
OUTA = "/mnt/project-files/reports/strategies-2026-12-03/out/bnc1_after"
LOC = "/home/user/out_local/bnc1_after"
SEEDS = [B.SEED + k for k in range(7)]


def late(t, n=HZ):
    return np.asarray(t, dtype=np.int64) + n * M15 > LAST


def text_mask(sig, dr, tcol="t3", nsig=HZ):
    """True — событие выпадает по тексту (срок сигнала или любого розыгрыша за 30.11 23:45)."""
    bad = late(sig[tcol].to_numpy(), nsig)
    ev_bad = dr.ev[late(dr.t.to_numpy())].unique()
    bad |= np.isin(np.arange(len(sig)), ev_bad)
    return bad


def diff(sig, dr, col, sc=None, extra_bad=None):
    sc = sc or col
    g = dr.groupby("ev")
    x = sig.copy()
    x["ctrl"] = g[col].mean().reindex(range(len(sig))).to_numpy()
    x["ctrl_bad"] = g[col].apply(lambda q: q.isna().any()).reindex(range(len(sig))).fillna(True).to_numpy().astype(bool)
    ok = np.isfinite(x[sc]) & ~x.ctrl_bad & np.isfinite(x.ctrl)
    if extra_bad is not None:
        ok &= ~extra_bad
    x["d"] = np.where(ok, x[sc] - x.ctrl, np.nan)
    return x


def a_rows(sig, dr, dsig_un, dr_un, text):
    """D_а, A_а (касание, проход) на u_main и d_univ; text — цензура по сроку."""
    out = {}
    for row, (s_, d_) in (("u_main", (sig, dr)), ("d_univ", (dsig_un, dr_un))):
        eb = text_mask(s_, d_) if text else None
        for v in ("touch", "pass"):
            x = diff(s_, d_, f"R_{v}", extra_bad=eb)
            out[f"a_D_{v}_{row}"] = B.dstat(x, "d")
            out[f"a_A_{v}_{row}"] = B.dstat(x[np.isfinite(x.d)], f"R_{v}")
        if text:
            out[f"text_censored_{row}"] = int(eb.sum())
    return out


def b_rows(sig, dr, text):
    eb = text_mask(sig, dr) if text else None
    xb = diff(sig, dr, "B", extra_bad=eb)
    keep = np.isfinite(xb.d).to_numpy() & (xb.bucket >= 0).to_numpy()
    sb = xb[keep]
    ub = B.units_b(sb)
    r = dict(b_main=B.bstat(ub), b_alldays_print=B.bstat(ub, alt_days=True))
    drb = dr[dr.ev.isin(np.flatnonzero(keep))].copy()
    drb["dayE"] = sig.dayE.to_numpy()[drb.ev.to_numpy()]
    r["b_control"] = B.bstat(B.units_b(drb))
    r["b_vs_market"] = r["b_main"].get("diff", np.nan) - r["b_control"].get("diff", np.nan)
    return r


def c_rows(cc, dv, text):
    out = {}
    eb = text_mask(cc, dv, "t2", HZ - 1) if text else None
    x = diff(cc, dv, "R", "Rsig", extra_bad=eb)
    out["c_D"] = B.dstat(x, "d")
    if text:
        out["text_censored"] = int(eb.sum())
    return out


def placebo_a_text(a, zones, U, excl, depth, reg):
    """Как bnc1.placebo_a (тот же порядок розыгрышей), плюс срок по тексту: у сдвинутого события и у его розыгрышей."""
    _, m = B.main_a(a, "u_main")
    rngd = np.random.default_rng(B.SEED)
    Dr = B.Drawer(zones, U, excl, depth)
    rows, drop = [], dict(regime=0, universe=0, term=0, near=0, level=0, bar=0, ctrl_term=0)
    for r in m.itertuples(index=False):
        t = int(r.t3 + 7 * D)
        E = int(r.dayE + 7 * D)
        if reg.get(E) != -1:
            drop["regime"] += 1; continue
        if r.sym not in set(U.get(E, [])):
            drop["universe"] += 1; continue
        if Dr.near(r.sym, t):
            drop["near"] += 1; continue
        C = B.Coin.get(r.sym, zones)
        j = C.idx(t)
        if j < 0 or not np.isfinite(C.c[j]) or not np.isfinite(C.atr[j]):
            drop["bar"] += 1; continue
        if j + HZ >= len(C.ts):
            drop["term"] += 1; continue
        en, at = C.c[j], C.atr[j]
        st = en - r.k_atr * at
        Lup, _, _ = C.level(j, en)
        tgt = Lup - 0.1 * at
        if not np.isfinite(Lup) or not (tgt - en) / (en - st) >= 1:
            drop["level"] += 1; continue
        x = B.long_trade(C, j, en, st, tgt, at)
        ctrl = [Dr.long_draw(rngd, E, r.k_atr) for _ in range(B.NDRAW)]
        ctrl = [q for q in ctrl if q is not None]
        if not ctrl:
            drop["level"] += 1; continue
        if late([t])[0] or late([q["t"] for q in ctrl]).any():
            drop["ctrl_term"] += 1; continue
        out = dict(sym=r.sym, dayE=E, per="P1" if E < B.P1_END else "P2")
        for v in ("touch", "pass"):
            cv = [q[f"R_{v}"] for q in ctrl]
            out[f"d_{v}"] = x[f"R_{v}"] - np.mean(cv) if np.isfinite(x[f"R_{v}"]) and np.all(np.isfinite(cv)) else np.nan
        rows.append(out)
    P = pd.DataFrame(rows)
    return dict(dropped=drop, touch=B.dstat(P, "d_touch") if len(P) else None, pass_=B.dstat(P, "d_pass") if len(P) else None)


def placebo_c_text(cc, zones, U, excl_c, reg):
    rngd = np.random.default_rng(B.SEED)
    Dr = B.Drawer(zones, U, excl_c, {})
    rows, drop = [], dict(regime=0, universe=0, term=0, near=0, bar=0, ctrl_term=0)
    for r in cc.itertuples(index=False):
        t = int(r.t2 + 7 * D)
        E = int(r.dayE + 7 * D)
        if reg.get(E) != -1:
            drop["regime"] += 1; continue
        if r.sym not in set(U.get(E, [])):
            drop["universe"] += 1; continue
        if Dr.near(r.sym, t):
            drop["near"] += 1; continue
        C = B.Coin.get(r.sym, zones)
        j = C.idx(t)
        if j < 0 or not np.isfinite(C.c[j]) or not np.isfinite(C.atr[j]):
            drop["bar"] += 1; continue
        if j + HZ >= len(C.ts):
            drop["term"] += 1; continue
        R, cd = B.short_trade(C, j, C.c[j], C.atr[j], B.F_LIM)
        ctrl = [Dr.short_draw(rngd, E) for _ in range(B.NDRAW)]
        ctrl = [q for q in ctrl if q is not None]
        if not ctrl:
            continue
        if late([t])[0] or late([q["t"] for q in ctrl]).any():
            drop["ctrl_term"] += 1; continue
        cv = [q["R"] for q in ctrl]
        rows.append(dict(sym=r.sym, dayE=E, per="P1" if E < B.P1_END else "P2",
                         d=R - np.mean(cv) if np.isfinite(R) and np.all(np.isfinite(cv)) else np.nan))
    P = pd.DataFrame(rows)
    return dict(dropped=drop, d=B.dstat(P, "d") if len(P) else None)


def draws_a(m, Usets, seed, zones, excl, depth):
    """Как run().draws_a, режим rand."""
    Dr = B.Drawer(zones, Usets, excl, depth)
    rng = np.random.default_rng(seed)
    out = []
    for i, r in enumerate(m.itertuples(index=False)):
        for _ in range(B.NDRAW):
            x = Dr.long_draw(rng, r.dayE, r.k_atr)
            if x is not None:
                x["ev"] = i
                out.append(x)
    return pd.DataFrame(out)


def draws_c(c, Usets, seed, zones, excl, depth):
    Dr = B.Drawer(zones, Usets, excl, depth)
    rng = np.random.default_rng(seed)
    out = []
    for i, r in enumerate(c.itertuples(index=False)):
        for _ in range(B.NDRAW):
            x = Dr.short_draw(rng, r.dayE)
            if x is not None:
                x["ev"] = i
                out.append(x)
    return pd.DataFrame(out)


def short(h):
    if not isinstance(h, dict):
        return h
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()
            if k in ("n", "days", "est", "t", "p", "P1", "P2", "no_top3", "diff", "order_ok")}


def main():
    head = B.gates()
    st = subprocess.check_output(["git", "-C", "/home/user/trade-panel", "status", "--porcelain"]).decode().strip()
    com = subprocess.check_output(["git", "-C", "/home/user/trade-panel", "log", "-1", "--format=%h %cI"]).decode().strip()
    print("код:", com, "| git status:", repr(st), "| tp-main", head, flush=True)
    assert st == "", "дерево не чистое"
    os.makedirs(OUTA, exist_ok=True)
    os.makedirs(LOC, exist_ok=True)
    res = dict(code=com, git_status_empty=True, tp_main=head, started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
               source_run=os.path.join(SRC, "bnc1_result.json"), seeds=SEEDS)
    R0 = json.load(open(os.path.join(SRC, "bnc1_result.json")))
    H0 = R0["hypotheses"]

    # ---- 0. сохранённые таблицы прогона: проверка и цензура по тексту
    S = {}
    for row in ("u_main", "d_univ"):
        S[row] = (pd.read_parquet(os.path.join(SRC, f"bnc1_a_{row}_signals.parquet")),
                  pd.read_parquet(os.path.join(SRC, f"bnc1_a_{row}_draws.parquet")))
    C0 = {row: (pd.read_parquet(os.path.join(SRC, f"bnc1_c_{row}_signals.parquet")),
                pd.read_parquet(os.path.join(SRC, f"bnc1_c_{row}_draws.parquet"))) for row in ("u_main", "d_univ")}
    frozen = a_rows(*S["u_main"], *S["d_univ"], text=False)
    for k, v in frozen.items():
        assert np.isclose(v["est"], H0[k]["est"]) and np.isclose(v["t"], H0[k]["t"]), f"не воспроизводится {k}"
    fb = b_rows(*S["u_main"], text=False)
    assert np.isclose(fb["b_main"]["t"], H0["b_main"]["t"]), "не воспроизводится (б)"
    for row in ("u_main", "d_univ"):
        fc = c_rows(C0[row][0].drop(columns=["ctrl", "ctrl_bad", "d"]), C0[row][1], text=False)
        assert np.isclose(fc["c_D"]["t"], H0[f"c_D_{row}"]["t"]), f"не воспроизводится (в) {row}"
    print("проверка: таблицы прогона дают числа bnc1_result.json — да", flush=True)
    txt = a_rows(*S["u_main"], *S["d_univ"], text=True)
    tb = b_rows(*S["u_main"], text=True)
    tc = {row: c_rows(C0[row][0].drop(columns=["ctrl", "ctrl_bad", "d"]), C0[row][1], text=True) for row in ("u_main", "d_univ")}
    res["seed0_text"] = dict(a={k: short(v) if isinstance(v, dict) else v for k, v in txt.items()},
                             b={k: short(v) if isinstance(v, dict) else v for k, v in tb.items()},
                             c={row: {k: short(v) if isinstance(v, dict) else v for k, v in tc[row].items()} for row in tc})
    print("главная строка по тексту (зерно прогона):", json.dumps(res["seed0_text"], ensure_ascii=False, default=str), flush=True)

    # ---- 1. по зёрнам
    reg = B.regime()
    d = B.daily()
    U, DU = B.universe(d)
    e = pd.read_parquet(B.CDIR + "ap1_events.parquet")
    zones = pd.read_parquet(B.CDIR + "ap1_zones.parquet")
    a = B.events_a(e, zones, reg, d)
    depth = {(s, int(k) + D): v for s, k, v in zip(d.sym, d.day, d.d_ema200_dist)}
    L3 = e[(e.side == 1) & (e.has_t3 == 1) & (e.bad == 0)]
    excl = {s: np.sort(g.t3.to_numpy(np.int64)) for s, g in L3.groupby("sym")}
    S_all = e[(e.side == -1) & (e.bad == 0)]
    excl_c = {s: np.sort(g.t2.to_numpy(np.int64)) for s, g in S_all.groupby("sym")}
    _, m_u = B.main_a(a, "u_main")
    _, m_d = B.main_a(a, "d_univ")
    assert len(m_u) == len(S["u_main"][0]) and len(m_d) == len(S["d_univ"][0])
    seeds = {}
    for sd in SEEDS:
        B.SEED = sd
        r = {}
        dr_u = draws_a(m_u, U, sd, zones, excl, depth)
        dr_d = draws_a(m_d, DU, sd, zones, excl, depth)
        if sd == SEEDS[0]:
            assert len(dr_u) == len(S["u_main"][1]) and np.allclose(dr_u.R_touch.to_numpy(), S["u_main"][1].R_touch.to_numpy(),
                                                                       equal_nan=True), "зерно прогона не воспроизводит розыгрыши"
        for lab, text in (("frozen", False), ("text", True)):
            aa = a_rows(S["u_main"][0], dr_u, S["d_univ"][0], dr_d, text)
            bb = b_rows(S["u_main"][0], dr_u, text)
            r[lab] = dict(D_touch=short(aa["a_D_touch_u_main"]), D_pass=short(aa["a_D_pass_u_main"]),
                          D_touch_d_univ=short(aa["a_D_touch_d_univ"]), A_touch=short(aa["a_A_touch_u_main"]),
                          A_pass=short(aa["a_A_pass_u_main"]), b_t=bb["b_main"].get("t"), b_vs_market=bb["b_vs_market"])
        cc_u = C0["u_main"][0].drop(columns=["ctrl", "ctrl_bad", "d"])
        dv = draws_c(cc_u, U, sd, zones, excl, depth)
        r["c_D_frozen"] = short(c_rows(cc_u, dv, False)["c_D"])
        r["c_D_text"] = short(c_rows(cc_u, dv, True)["c_D"])
        pa = B.placebo_a(a, zones, U, excl, depth, reg)
        pt = placebo_a_text(a, zones, U, excl, depth, reg)
        pc = B.placebo_c(C0["u_main"][0], zones, U, excl_c, reg)
        pct = placebo_c_text(C0["u_main"][0], zones, U, excl_c, reg)
        r["placebo_a_frozen"] = dict(touch=short(pa["touch"]), pass_=short(pa["pass_"]), dropped=pa["dropped"])
        r["placebo_a_text"] = dict(touch=short(pt["touch"]), pass_=short(pt["pass_"]), dropped=pt["dropped"])
        r["placebo_c_frozen"] = dict(d=short(pc["d"]), dropped=pc["dropped"])
        r["placebo_c_text"] = dict(d=short(pct["d"]), dropped=pct["dropped"])
        if sd == SEEDS[0]:
            assert np.isclose(pa["touch"]["t"], H0["placebo_a"]["touch"]["t"]), "плацебо (а) зерна прогона не воспроизводится"
        seeds[str(sd)] = r
        print(sd, json.dumps(dict(D_t=r["text"]["D_touch"]["t"], D_p=r["text"]["D_pass"]["t"],
                                  pl_a=[r["placebo_a_frozen"]["touch"]["t"], r["placebo_a_frozen"]["pass_"]["t"],
                                        r["placebo_a_text"]["touch"]["t"], r["placebo_a_text"]["pass_"]["t"]],
                                  pl_c=[r["placebo_c_frozen"]["d"]["t"], r["placebo_c_text"]["d"]["t"]],
                                  b_vs=r["text"]["b_vs_market"], c=r["c_D_text"]["t"]), default=str), flush=True)
    B.SEED = SEEDS[0]
    res["by_seed"] = seeds

    # ---- 2. сводка и строгие слова
    def rng_(f):
        v = [f(r) for r in seeds.values()]
        v = [x for x in v if x is not None and np.isfinite(x)]
        return [round(min(v), 4), round(max(v), 4)] if v else None

    pl_a_ok = {s: all(abs(r[k][v]["t"]) < 2 for k in ("placebo_a_frozen", "placebo_a_text") for v in ("touch", "pass_"))
               for s, r in seeds.items()}
    pl_c_ok = {s: all(abs(r[k]["d"]["t"]) < 2 for k in ("placebo_c_frozen", "placebo_c_text")) for s, r in seeds.items()}
    Dok = {s: all(B.word_D(r["text"][f"D_{v}"], r["text"]["D_touch_d_univ"]) for v in ("touch", "pass")) for s, r in seeds.items()}
    summ = dict(
        D_touch_text_est=rng_(lambda r: r["text"]["D_touch"]["est"]), D_touch_text_t=rng_(lambda r: r["text"]["D_touch"]["t"]),
        D_pass_text_t=rng_(lambda r: r["text"]["D_pass"]["t"]), D_touch_text_p=rng_(lambda r: r["text"]["D_touch"]["p"]),
        D_pass_text_p=rng_(lambda r: r["text"]["D_pass"]["p"]),
        D_d_univ_text_est=rng_(lambda r: r["text"]["D_touch_d_univ"]["est"]),
        A_touch_text=short(txt["a_A_touch_u_main"]), A_pass_text=short(txt["a_A_pass_u_main"]),
        placebo_a_frozen_t_touch=rng_(lambda r: r["placebo_a_frozen"]["touch"]["t"]),
        placebo_a_frozen_t_pass=rng_(lambda r: r["placebo_a_frozen"]["pass_"]["t"]),
        placebo_a_text_t_touch=rng_(lambda r: r["placebo_a_text"]["touch"]["t"]),
        placebo_a_text_t_pass=rng_(lambda r: r["placebo_a_text"]["pass_"]["t"]),
        placebo_a_text_est=rng_(lambda r: r["placebo_a_text"]["touch"]["est"]),
        placebo_a_ok_seeds=int(sum(pl_a_ok.values())),
        placebo_c_text_t=rng_(lambda r: r["placebo_c_text"]["d"]["t"]), placebo_c_ok_seeds=int(sum(pl_c_ok.values())),
        b_vs_market_text=rng_(lambda r: r["text"]["b_vs_market"]),
        b_vs_market_plus_seeds=int(sum((r["text"]["b_vs_market"] or 0) > 0 for r in seeds.values())),
        c_D_text_t=rng_(lambda r: r["c_D_text"]["t"]), c_D_text_p=rng_(lambda r: r["c_D_text"]["p"]),
        D_ok_seeds=int(sum(Dok.values())), n_seeds=len(seeds))
    pa_all = all(pl_a_ok.values())
    wa = ("не знаем (плацебо со сдвигом |t| ≥ 2 хотя бы при одном зерне)" if not pa_all else
          ("D_а пройдена" if all(Dok.values()) else "не пройдено"))
    res["summary"] = summ
    res["words"] = dict(a=wa, a_placebo_condition="выполнено при всех зёрнах" if pa_all else
                        f"не выполнено: |t| < 2 в {summ['placebo_a_ok_seeds']} из {len(seeds)} зёрен (оба варианта цели, оба вида)",
                        b="не прошло (t по тексту " + str(round(tb["b_main"]["t"], 2)) + ")",
                        c="не прошло" if all(pl_c_ok.values()) else "не прошло; плацебо (в) |t| ≥ 2 хотя бы при одном зерне")
    res["family_p_staff"] = dict(D_a=0.00067, A_a=0.344, b=0.220, c=0.744,
                                 note="наибольшее по вариантам цели и двум кодам (штаб 05.12 08:48 UTC)")
    res["family_p_mine_text_max_over_seeds"] = dict(
        D_a=max(summ["D_touch_text_p"][1], summ["D_pass_text_p"][1]),
        A_a=max(txt["a_A_touch_u_main"]["p"], txt["a_A_pass_u_main"]["p"]),
        b=max(tb["b_main"]["p"] or 1, tb["b_alldays_print"]["p"] or 1), c=summ["c_D_text_p"][1])
    res["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    fn = os.path.join(OUTA, "bnc1_after.json")
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(dict(summary=summ, words=res["words"], fam=res["family_p_mine_text_max_over_seeds"]),
                     ensure_ascii=False, indent=1, default=str))
    print("записано", fn)


if __name__ == "__main__":
    main()
