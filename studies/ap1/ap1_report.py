"""AP1: отчёт по записи v1.0 (§6 утверждения, §7 контроли, вторичное). Запускать после ap1_out.py и ap1_nz.py.
python ap1_report.py OUT_DIR [--dry]  ->  OUT_DIR/ap1_result.json, OUT_DIR/ap1_report.md

Статистика (§6): единица = (монета, сторона, день Т2): среднее её событий; дневное среднее — по единицам; разница групп —
по дням, где есть обе группы; H-AP-3 — парная разница B2 − B0 на тех же событиях. t_main — Ньюи–Уэст по дневным рядам,
лаг 8. Holm по трём утверждениям: односторонние p в заявленную сторону, порог α = p(t = 3) = 0.00135, пороги α/3, α/2, α.
Зачёт: u_main, P1; знак на P2 и на d_univ печатается; не-зоны: разница вне 95% (в заявленную сторону) 200 наборов.
Цензура (срок за 30.11) в счёт не идёт. Результат в % депо при риске 1% = R; Серёге — при 0.5% (= R·0.5)."""
import os, sys, json, math
import numpy as np, pandas as pd
from numba import njit
from scipy.stats import norm
sys.path.insert(0, "/home/user/trade-panel"); sys.path.insert(0, os.path.dirname(__file__))
from panel.factory import nw_t
import ap1_core as A

D = 86_400_000
LAG = 8
P1_END = int(pd.Timestamp("2024-01-01", tz="UTC").value // 10**6)
ALPHA = float(norm.sf(3.0))
CLAIMS = {"H-AP-1": dict(sign=-1, thr=-0.05), "H-AP-2": dict(sign=1, thr=0.05), "H-AP-3": dict(sign=1, thr=0.05)}


def unit_daily(df, col):
    if df.empty:
        return pd.Series(dtype=float)
    u = df.groupby(["sym", "side", "day"], observed=True)[col].mean().reset_index()
    return u.groupby("day")[col].mean()


def diff_groups(a, b, col):
    ma, mb = unit_daily(a, col), unit_daily(b, col)
    j = pd.concat([ma.rename("a"), mb.rename("b")], axis=1).dropna()
    x = (j.a - j.b).to_numpy()
    return dict(diff=float(x.mean()) if len(x) else np.nan, t=nw_t(x, LAG) if len(x) > 3 else np.nan, days=int(len(x)),
                n_a=int(a[col].notna().sum()), n_b=int(b[col].notna().sum()),
                mean_a=float(ma.mean()) if len(ma) else np.nan, mean_b=float(mb.mean()) if len(mb) else np.nan)


def paired(a, ca, cb):
    a = a.assign(_d=a[ca] - a[cb])
    m = unit_daily(a, "_d").to_numpy()
    return dict(diff=float(m.mean()) if len(m) else np.nan, t=nw_t(m, LAG) if len(m) > 3 else np.nan, days=int(len(m)),
                n=int(a._d.notna().sum()), mean_a=float(unit_daily(a, ca).mean()), mean_b=float(unit_daily(a, cb).mean()))


def claims(ev, b0="pct_B0", b2="pct_B2"):
    r = {}
    x = ev[ev.A2.notna()]
    r["H-AP-1"] = diff_groups(x[x.A2 == 1], x[x.A2 == 0], b0)
    x = ev[ev.A3.notna()]
    r["H-AP-2"] = diff_groups(x[x.A3 == 1], x[x.A3 == 0], b0)
    r["H-AP-3"] = paired(ev[ev.fast == 1], b2, b0)
    return r


@njit(cache=True)
def _thirds(t, x, gs, ge, gt, gx, win, min_n):
    out = np.full(len(t), np.nan)
    for g in range(len(gs)):
        a0, b0 = gs[g], ge[g]
        for i in range(a0, b0):
            if not np.isfinite(x[i]):
                continue
            lo = a0
            while lo < i and t[lo] < t[i] - win:
                lo += 1
            ref = np.empty(i - a0)
            m = 0
            for k in range(lo, i):
                if t[k] < t[i] and np.isfinite(x[k]):
                    ref[m] = x[k]; m += 1
            if m < min_n:
                a2 = np.searchsorted(gt, t[i] - win)
                b2 = np.searchsorted(gt, t[i])
                ref = np.empty(b2 - a2); m = 0
                for k in range(a2, b2):
                    if np.isfinite(gx[k]):
                        ref[m] = gx[k]; m += 1
                if m < min_n:
                    continue
            r = ref[:m]
            q1 = np.quantile(r, 1 / 3); q2 = np.quantile(r, 2 / 3)
            out[i] = 0.0 if x[i] <= q1 else (2.0 if x[i] > q2 else 1.0)
    return out


def thirds_fast(df, col):
    """Те же трети, что ap1_pre.thirds (монета, прошлые 365 дней, при < 30 — все события набора), для одного набора."""
    d = df.sort_values(["sym", "t2"], kind="stable")
    t = d.t2.to_numpy(np.int64); x = d[col].to_numpy(float)
    codes = d.sym.astype("category").cat.codes.to_numpy()
    gs = np.r_[0, np.flatnonzero(np.diff(codes)) + 1]; ge = np.r_[gs[1:], len(d)]
    og = np.argsort(t, kind="stable")
    out = _thirds(t, x, gs, ge, t[og], x[og], 365 * D, 30)
    return pd.Series(out, index=d.index).reindex(df.index)


def holm(ps):
    order = sorted(ps, key=lambda k: ps[k])
    res, ok = {}, True
    for i, k in enumerate(order):
        thr = ALPHA / (len(order) - i)
        ok = ok and ps[k] <= thr
        res[k] = dict(p=ps[k], thr=thr, pass_=bool(ok))
    return res


def btc_24h(t2):
    ts, o, h, l, c, v = A.load15("BTCUSDT")
    i = np.searchsorted(ts, t2) - 1
    j = i - 96
    ok = (i >= 0) & (j >= 0)
    return np.where(ok, c[np.maximum(i, 0)] / c[np.maximum(j, 0)] - 1, np.nan)


def fmt(r):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}


def main(out, dry=False):
    e = pd.read_parquet(os.path.join(out, "ap1_events.parquet"))
    o = pd.read_parquet(os.path.join(out, "ap1_outcomes.parquet"))
    ev = e[e.bad == 0].merge(o, on=["sym", "t2", "side"], how="inner", validate="1:1")
    ev = ev[ev.cens == 0].copy()
    ph = pd.read_parquet("/home/user/data/panel/phase_v1.parquet")
    ev["phase"] = (ev.day - D).map(ph.set_index("day").rt30)
    ev["btc24"] = btc_24h(ev.t2.to_numpy(np.int64))
    for b in ("B0", "B1", "B2", "B3"):
        ev[f"pct05_{b}"] = ev[f"pct_{b}"] * 0.5
    R, L = {}, ["# AP1 — результат по записи v1.0" + (" (СУХОЙ ПРОГОН, не результат)" if dry else ""), ""]
    main_ = ev[(ev.u_main == 1) & (ev.period == "P1")]
    res = claims(main_)
    ps = {k: float(norm.sf(CLAIMS[k]["sign"] * res[k]["t"])) if np.isfinite(res[k]["t"]) else 1.0 for k in res}
    hl = holm(ps)
    # контроли
    nzp = os.path.join(out, "ap1_ctrl_events.parquet")
    ctrl = {}
    if os.path.exists(nzp):
        cz = pd.read_parquet(nzp)
        cz["day"] = cz.t2 // D * D
        cz["day_active"] = cz["day"]
        u = A_universe(out)
        cz = cz.merge(u, on=["sym", "day_active"], how="left")
        cz["u_main"] = cz.u_main.fillna(0); cz["d_univ"] = cz.d_univ.fillna(0)
        cz = cz[(cz.code_B0 != -9)]
        sets = {}
        for sid, g in cz.groupby("set"):
            g = g.copy()
            g["speed_t3"] = thirds_fast(g, "speed"); g["pb_t3"] = thirds_fast(g, "pullback_atr")
            g["A2"] = np.where(g.speed_t3.isna() | g.pb_t3.isna(), np.nan, ((g.speed_t3 == 0) & (g.pb_t3 == 0)).astype(float))
            g["fast"] = np.where(g.speed_t3.isna(), np.nan, (g.speed_t3 == 2).astype(float))
            g["A3"] = g.a3
            g["pct_B0"], g["pct_B2"] = g.R_B0.astype(float), g.R_B2.astype(float)
            m = g[(g.u_main == 1) & (g.t2 < P1_END)]
            sets[int(sid)] = dict(n=len(m), **{k: v["diff"] for k, v in claims(m).items()})
        S = pd.DataFrame(sets).T
        nz = S[S.index >= 0]
        for k in CLAIMS:
            s = CLAIMS[k]["sign"]
            q = float(np.nanquantile(nz[k], 0.95 if s > 0 else 0.05))
            ctrl[k] = dict(nz_q=q, nz_mean=float(nz[k].mean()), n_sets=int(nz[k].notna().sum()),
                           beyond=bool((res[k]["diff"] - q) * s > 0), shift_plus=float(S.loc[-2, k]) if -2 in S.index else None,
                           shift_minus=float(S.loc[-3, k]) if -3 in S.index else None,
                           self_check_real=float(S.loc[-1, k]) if -1 in S.index else None)
        ctrl["events_real_vs_nz"] = dict(real=int(S.loc[-1, "n"]) if -1 in S.index else None, nz_mean=float(nz.n.mean()))
    # знак на P2 и d_univ
    side_rows = {}
    for nm, sub in (("P2_u_main", ev[(ev.u_main == 1) & (ev.period == "P2")]), ("P1_d_univ", ev[(ev.d_univ == 1) & (ev.period == "P1")]),
                    ("P2_d_univ", ev[(ev.d_univ == 1) & (ev.period == "P2")])):
        side_rows[nm] = {k: fmt(v) for k, v in claims(sub).items()}
    # пустой признак (МРЭ): случайные метки с теми же долями, 200 розыгрышей
    rng = np.random.default_rng(11)
    mre = {k: [] for k in CLAIMS}
    for _ in range(200):
        x = main_.copy()
        for c_ in ("A2", "A3", "fast"):
            v = x[c_].to_numpy().copy(); okv = ~np.isnan(v); v[okv] = rng.permutation(v[okv]); x[c_] = v
        for k, v in claims(x).items():
            mre[k].append(v["diff"])
    mre = {k: dict(q95_abs=float(np.nanquantile(np.abs(v), 0.95)), sd=float(np.nanstd(v))) for k, v in mre.items()}
    # вердикт
    verdict = {}
    for k, c in CLAIMS.items():
        r = res[k]
        ok_thr = (r["diff"] - c["thr"]) * c["sign"] >= 0
        ok_t = (r["t"] * c["sign"]) > 3 if np.isfinite(r["t"]) else False
        signs = [np.sign(side_rows[nm][k]["diff"]) == c["sign"] for nm in ("P2_u_main", "P1_d_univ")]
        ok_nz = ctrl.get(k, {}).get("beyond", None)
        verdict[k] = dict(**fmt(r), p_one_sided=ps[k], holm_pass=hl[k]["pass_"], thr_pass=bool(ok_thr), t_pass=bool(ok_t),
                          sign_P2=bool(signs[0]), sign_d_univ=bool(signs[1]), nonzone_pass=ok_nz,
                          passed=bool(ok_thr and ok_t and hl[k]["pass_"] and signs[0] and signs[1] and ok_nz is True))
    R.update(claims_P1_u_main=verdict, other_rows=side_rows, controls=ctrl, mre_empty_feature=mre, dry=dry,
             n_events=dict(all=len(ev), P1_u_main=len(main_)))
    # вторичное
    sec = {}
    base = ev[ev.u_main == 1]
    for nm, grp in (("A4 пройдено зон>0", base.a4_n > 0), ("A4 отскок>0", base.a4_bounce > 0), ("A6 треть", base.d_oi_t3),
                    ("A6 знак", np.sign(base.d_oi)), ("A7 ход BTC треть", base.btc_move_atr_t3), ("A7 режим D+4H", base.btc_regime),
                    ("A7 возраст треть", base.age_h_t3), ("A8 сессия", base.session), ("A8 снят минимум сессии", base.sweep_prev_sess),
                    ("A8 снят минимум дня", base.sweep_prev_day), ("фаза rt30", base.phase), ("сторона", base.side)):
        t = base.assign(_g=grp).groupby(["_g", "period"]).agg(n=("pct_B0", "size"), B0=("pct_B0", "mean"), B2=("pct_B2", "mean"))
        sec[nm] = {f"{a}|{b}": dict(n=int(r_.n), B0=round(float(r_.B0), 4), B2=round(float(r_.B2), 4)) for (a, b), r_ in t.iterrows()}
    p1 = base[base.period == "P1"]
    sec["B1 − B0 (P1)"] = fmt(paired(p1, "pct_B1", "pct_B0"))
    sec["B3 − B0 (P1, оговорка: условно на касание)"] = fmt(paired(p1, "pct_B3", "pct_B0"))
    sec["спокойный BTC |24ч|<3% (P1)"] = {k: fmt(v) for k, v in claims(p1[p1.btc24.abs() < 0.03]).items()}
    sec["отскок 1 ATR раньше провала (доля, P1)"] = round(float((p1.bounce_first == 1).mean()), 4)
    sec["издержки > 0.15R: доля B0"] = round(float((p1.cost_B0 > 0.15).mean()), 4)
    sec["без сделок с издержками > 0.15R"] = {k: fmt(v) for k, v in claims(p1[p1.cost_B0 <= 0.15]).items()}
    sec["средние ветки по единицам (P1, % депо при 1%)"] = {b: round(float(unit_daily(p1, f"pct_{b}").mean()), 4) for b in ("B0", "B1", "B2", "B3")}
    sec["d_univ первой строкой Серёге (P1, % депо при 0.5%)"] = {b: round(float(unit_daily(ev[(ev.d_univ == 1) & (ev.period == "P1")], f"pct05_{b}").mean()), 4) for b in ("B0", "B2")}
    # разрезы по фазе и режиму BTC — отдельным файлом (штаб 05.12 11:40 BKK: запись BNC1 считает AP1 в режиме «тренд вниз»;
    # этот файл веткам стратегий и математики не отправлять до слова штаба). Расчёт не менялся, только раскладка по файлам.
    REG_KEYS = ("A7 ход BTC треть", "A7 режим D+4H", "фаза rt30", "спокойный BTC |24ч|<3% (P1)")
    reg = {k: sec.pop(k) for k in REG_KEYS if k in sec}
    R["secondary"] = sec
    json.dump(R, open(os.path.join(out, "ap1_result.json"), "w"), ensure_ascii=False, indent=1, default=float)
    json.dump(dict(note="AP1: разрезы по фазе rt30_prev и режиму/ходу BTC. Не отправлять веткам стратегий и математики "
                        "до слова штаба (BNC1).", dry=dry, by_regime=reg),
              open(os.path.join(out, "ap1_result_regime.json"), "w"), ensure_ascii=False, indent=1, default=float)
    L += [f"События: {len(ev)}; P1 u_main {len(main_)}.", "", "## Утверждения (u_main, P1)", ""]
    for k, v in verdict.items():
        L += [f"- **{k}**: разница {v['diff']:+.4f}% депо (риск 1%), t_main {v['t']:+.2f}, дней {v['days']}; Holm {'да' if v['holm_pass'] else 'нет'}; "
              f"знак P2 {'да' if v['sign_P2'] else 'нет'}, d_univ {'да' if v['sign_d_univ'] else 'нет'}; не-зоны {v['nonzone_pass']}; "
              f"**{'прошло' if v['passed'] else 'не прошло'}**"]
    L += ["", "Контроли, вторичное и МРЭ — в ap1_result.json. Разрезы по фазе и режиму BTC — отдельно, ap1_result_regime.json."]
    open(os.path.join(out, "ap1_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def A_universe(out):
    import ap1_events as AE
    return AE.universe()


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], dry="--dry" in sys.argv)
