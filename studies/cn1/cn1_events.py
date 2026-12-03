"""CN1: независимая пересборка событий по записи reports/strategies-2026-12-03/13-prereg-CN1-v1.0.md (только события, без исходов).

Источник: часовая панель ветки панели (PANEL/sym/{SYM}.parquet, сборка 03.12 16:14 UTC) + OHLC 1h из PARQ/klines (cut_frozen).
Вселенная: топ-40 по d_turnover_med30 дня d (возраст ≥ 90 дн., d_tradable = 1, без TradFi) действует на решения, принятые в день d+1 (закрытие бара t = t + 1 ч).
Строка панели ts = открытие часа, f_* = состояние на закрытии этого часа. Сигнальный бар t, вход open t+1.
Правило 24 часов: внутри (монета, сторона, класс) берётся первое событие, следующее не раньше чем через 24 ч (t − t_prev ≥ 24 ч).
"""
import os, sys, json
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/user/trade-panel")
from panel.custom import hourly_path

PANEL = "/home/user/data/panel"
PARQ = "/home/user/data/parquet"
H, D = 3_600_000, 86_400_000
CLOSED = int(pd.Timestamp("2026-12-01", tz="UTC").value // 10**6)
COLS = ["ts", "f_tradable", "close", "f_atr1h_pct", "f_liq_dn_4h", "f_liq_dn_D", "f_liq_up_4h", "f_liq_up_D",
        "f_c1h_hammer", "f_c1h_engulf", "f_c1h_pierce", "f_c1h_sfp", "f_c1h_vol_rel", "f_rng_status", "f_rng_pos"]


def universe():
    d = pd.read_parquet(os.path.join(PANEL, "daily.parquet"),
                        columns=["sym", "day", "d_turnover_med30", "d_age_d", "d_tradable", "d_tradfi"])
    e = d[(d.d_age_d >= 90) & (d.d_tradable == 1) & (d.d_tradfi == 0) & d.d_turnover_med30.notna()].copy()
    e["rk"] = e.groupby("day")["d_turnover_med30"].rank(ascending=False, method="first")
    u = e[e.rk <= 40][["sym", "day"]].copy()
    u["day_active"] = u["day"] + D
    return u


def dedup(ts, mask):
    idx = np.flatnonzero(mask)
    keep = np.zeros(len(ts), bool)
    last = -10**18
    for i in idx:
        if ts[i] - last >= 24 * H:
            keep[i] = True
            last = ts[i]
    return keep


def one(args):
    sym, days = args
    P = hourly_path(sym, PARQ)
    g = pd.read_parquet(os.path.join(PANEL, "sym", f"{sym}.parquet"), columns=COLS).drop_duplicates("ts").set_index("ts")
    ts = P["ts"]
    g = g.reindex(ts)
    o, h, l, c = P["o"], P["h"], P["l"], P["c"]
    n = len(ts)
    sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]] if k < n else np.full(n, np.nan)
    inu = np.isin(((ts + H) // D) * D, days)          # вселенная по моменту решения (закрытие бара t)
    o_next = np.r_[o[1:], np.nan]
    ok = inu & (g.f_tradable.to_numpy() == 1) & np.isfinite(o_next) & (ts + H < CLOSED) & np.isfinite(c)
    atr_abs_prev = sh(g.f_atr1h_pct.to_numpy() * g.close.to_numpy(), 1)
    body = np.abs(c - o)
    out = []
    for side, s in (("L", 1), ("S", -1)):
        la, lb = (g.f_liq_dn_4h.to_numpy(), g.f_liq_dn_D.to_numpy()) if s == 1 else (g.f_liq_up_4h.to_numpy(), g.f_liq_up_D.to_numpy())
        pz = (la <= 0.5) | (lb <= 0.5)                       # NaN -> False
        pz_f = pz.astype(float)
        z1, z2, z3 = sh(pz_f, 1), sh(pz_f, 2), sh(pz_f, 3)
        zone = (z1 == 1) | (z2 == 1) | (z3 == 1)
        allout = (z1 == 0) & (z2 == 0) & (z3 == 0)           # все три бара есть и вне зоны
        rs, rp = sh(g.f_rng_status.to_numpy(), 1), sh(g.f_rng_pos.to_numpy(), 1)
        border = (rs == 2) & ((rp <= 0.2) if s == 1 else (rp >= 0.8))
        out_z = allout & ~border
        ham = g.f_c1h_hammer.to_numpy() == s
        eng = g.f_c1h_engulf.to_numpy() == s
        pie = g.f_c1h_pierce.to_numpy() == s
        sfp = g.f_c1h_sfp.to_numpy() == s
        fig = ham | eng | pie
        only_mem = zone & (z1 != 1)
        cls = {"fig_zone": ok & zone & fig, "K1": ok & zone & ~fig, "K3_fig_out": ok & out_z & fig,
               "K3_nofig_out": ok & out_z & ~fig, "sfp_nofig_zone": ok & zone & sfp & ~fig}
        for name, m in cls.items():
            k = dedup(ts, m)
            i = np.flatnonzero(k)
            if not len(i):
                continue
            dirbar = (c[i] - o[i]) * s > 0
            out.append(pd.DataFrame({
                "sym": sym, "t": ts[i], "side": side, "cls": name,
                "hammer": ham[i], "engulf": eng[i], "pierce": pie[i], "sfp": sfp[i],
                "up": c[i] > o[i], "dirbar": dirbar,
                "big": body[i] >= atr_abs_prev[i], "only_mem": only_mem[i],
                "vol15": g.f_c1h_vol_rel.to_numpy()[i] >= 1.5,
                "stopA_pct": np.where(s == 1, o_next[i] - (np.minimum(l[i], sh(l, 1)[i]) - 0.1 * g.f_atr1h_pct.to_numpy()[i] * c[i]),
                                      (np.maximum(h[i], sh(h, 1)[i]) + 0.1 * g.f_atr1h_pct.to_numpy()[i] * c[i]) - o_next[i]) / o_next[i],
            }))
    return pd.concat(out) if out else None


def main(outp):
    u = universe()
    days = u.groupby("sym")["day_active"].apply(lambda x: np.sort(x.to_numpy())).to_dict()
    syms = sorted(days)
    with ProcessPoolExecutor(3) as ex:
        parts = [r for r in ex.map(one, [(s, days[s]) for s in syms]) if r is not None]
    ev = pd.concat(parts, ignore_index=True)
    ev["year"] = pd.to_datetime(ev.t, unit="ms", utc=True).dt.year
    ev["P"] = np.where(ev.year <= 2023, "P1", "P2")
    ev.to_parquet(outp, index=False)
    print(len(syms), "монет во вселенной;", len(ev), "событий")


if __name__ == "__main__":
    main(sys.argv[1])
