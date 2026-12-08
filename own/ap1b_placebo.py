"""AP1b — калибровка плацебо (просьба аудита 08.12 12:13Z, правило чтения Fable): 12 реализаций синтетики 4
(тела 5m-баров переставлены по всей истории монеты и центрированы, путь без гэпов, тени — множители того же бара;
lt1.shuffle_nogap(whole=True, center=True)). Код AP1b не меняется: подменяется только перестановка пути.

    AP1B_PROCS=2 python3 own/ap1b_placebo.py 0 1 2 … 11     # реализации; итоги в /home/user/out_local/ap1b_placebo/p{N}/

События и уровни (t2, L, atr1h, вселенные) — настоящие из ap1_events; на перемешанном пути k0, реакции Т3 на 5m и 15m
определяются заново (15m-бар Т3 собирается из перемешанного 5m-пути, как в синтетике AP1b). Событие без k0 теряет голос."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["AP1B_SYNTH"] = "1"
import numpy as np        # noqa: E402
import pandas as pd       # noqa: E402
import ap1b as A          # noqa: E402
import lt1                # noqa: E402

_geom_orig = A.geom_sym


def geom_sym_p(args):
    """v2 калибровки (08.12 ~13:40Z): реакция Т3 на 15m пересчитывается на перемешанном пути по правилу AP1 §3
    (8 баров 15m от Т2 включительно, low за L и close обратно, объём ≥ 2 медиан 96 баров 15m перед ним), иначе 15m-нога
    плацебо входила бы во времена реакций настоящих данных, а 5m-нога — по перемешанному пути (перекос частоты сделок)."""
    sym, ev = args
    P = A.path5(sym)
    ts = P["ts"]
    g = ts // A.M15
    df = pd.DataFrame(dict(g=g, h=P["h"], l=P["l"], c=P["c"], v=P["v"]))
    a = df.groupby("g").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"), n=("c", "count"))
    a = a.reindex(pd.RangeIndex(a.index.min(), a.index.max() + 1))
    a.loc[a.n < 3, ["h", "l", "c", "v"]] = np.nan
    med = a.v.rolling(96, min_periods=96).median().shift(1).to_numpy()
    h, l, c, v = (a[x].to_numpy(float) for x in ("h", "l", "c", "v"))
    g0 = int(a.index[0])
    t3 = []
    for r in ev.itertuples(index=False):
        k2 = int(r.t2 // A.M15) - g0
        out = -1
        for k in range(k2, min(k2 + 8, len(c))):
            if not (np.isfinite(c[k]) and np.isfinite(med[k])):
                continue
            ok = (l[k] < r.L and c[k] > r.L) if r.side == 1 else (h[k] > r.L and c[k] < r.L)
            if ok and v[k] >= 2 * med[k]:
                out = (g0 + k) * A.M15
                break
        t3.append(out)
    return _geom_orig((sym, ev.assign(t3=np.array(t3, dtype=np.int64))))


def main(perms):
    for p in perms:
        os.environ["LT1_PERM"] = str(p)
        A.geom_sym = geom_sym_p
        A.k15 = lambda sym: A.pd.DataFrame(columns=["o", "h", "l", "c"]).rename_axis("ts")   # в синтетике 15m-бар Т3 из 5m-пути; klines15 перенесены на ноутбук 08.12
        A.shuffle = lambda sym, ts, o, h, l, c: lt1.shuffle_nogap(sym, ts, o, h, l, c, whole=True, center=True)
        A.OUT = f"/home/user/out_local/ap1b_placebo2/p{p}"
        os.makedirs(A.OUT, exist_ok=True)
        A.run()


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]])
