"""CN1 К2: все бары «в зоне» (та же зона с памятью 3 бара, та же вселенная и допуск), без правила 24 ч и без условия фигуры."""
import os, sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
import cn1_events as E


def zb(args):
    sym, days = args
    g = pd.read_parquet(os.path.join(E.PANEL, "sym", f"{sym}.parquet"), columns=E.COLS).drop_duplicates("ts").set_index("ts")
    from panel.custom import hourly_path
    P = hourly_path(sym, E.PARQ)
    ts = P["ts"]; g = g.reindex(ts); n = len(ts)
    sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]
    inu = np.isin(((ts + E.H) // E.D) * E.D, days)
    o_next = np.r_[P["o"][1:], np.nan]
    ok = inu & (g.f_tradable.to_numpy() == 1) & np.isfinite(o_next) & (ts + E.H < E.CLOSED) & np.isfinite(P["c"])
    out = []
    for side, s in (("L", 1), ("S", -1)):
        la, lb = (g.f_liq_dn_4h.to_numpy(), g.f_liq_dn_D.to_numpy()) if s == 1 else (g.f_liq_up_4h.to_numpy(), g.f_liq_up_D.to_numpy())
        pz = ((la <= 0.5) | (lb <= 0.5)).astype(float)
        zone = (sh(pz, 1) == 1) | (sh(pz, 2) == 1) | (sh(pz, 3) == 1)
        i = np.flatnonzero(ok & zone)
        out.append(pd.DataFrame({"sym": sym, "ts": ts[i], "side": s}))
    return pd.concat(out)


def main(outp):
    u = E.universe()
    days = u.groupby("sym")["day_active"].apply(lambda x: np.sort(x.to_numpy())).to_dict()
    with ProcessPoolExecutor(3) as ex:
        parts = list(ex.map(zb, [(s, days[s]) for s in sorted(days)]))
    z = pd.concat(parts, ignore_index=True)
    z["month"] = pd.to_datetime(z.ts, unit="ms").dt.strftime("%Y-%m")
    z.to_parquet(outp, index=False)
    print(len(z), "баров в зоне")


if __name__ == "__main__":
    main(sys.argv[1])
