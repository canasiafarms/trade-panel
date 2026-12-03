"""Тест на подсмотр для признаков на пивотах (v1.0 §0.6в): значение на дату X не меняется при усечении истории после X."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from panel import nb
from own import reg, st1, t1

K15 = os.environ.get("PAPER_CACHE", "/home/user/paper_cache")


def test_btc_struct_4h(n=40, seed=0):
    full = reg.btc_struct_4h()
    k = pd.read_pickle(f"{K15}/k15/BTCUSDT.pkl")
    rng = np.random.default_rng(seed)
    bad = 0
    for X in rng.choice(full.index[100:-10], n, replace=False):
        cut = k[k.index < (pd.Timestamp(X) + pd.Timedelta(days=1)).value // 10 ** 6]
        kk = cut.copy(); kk.index = pd.to_datetime(kk.index, unit="ms")
        h4 = kk.resample("4h", label="left", closed="left").agg({"h": "max", "l": "min"}).dropna()
        st = pd.Series(nb.structure(h4["h"].to_numpy(float), h4["l"].to_numpy(float), 2), index=h4.index)
        v = st[(st.index.hour == 20) & (st.index.normalize() == X)]
        a, b = full.get(X, np.nan), (v.iloc[-1] if len(v) else np.nan)
        if not ((a == b) or (a != a and b != b)):
            bad += 1
    return bad, n


def test_swing_beyond(n=40, seed=1):
    Y = st1.Sym("ETHUSDT")
    rng = np.random.default_rng(seed)
    bad = 0
    for j in rng.integers(2000, len(Y.t) - 2000, n):
        e = Y.c[j - 1]; d = 1; s0 = e * 0.98
        a = st1.swing_beyond(Y, j, d, s0, e)
        class Cut: pass
        Z = Cut(); Z.t, Z.h, Z.l, Z.c = Y.t[:j], Y.h[:j], Y.l[:j], Y.c[:j]
        b = st1.swing_beyond(Z, j, d, s0, e)
        bad += int(not np.isclose(a, b))
    return bad, n


def test_swing_d(n=40, seed=2):
    C = pd.read_parquet("/mnt/project-files/data/panel/daily.parquet", columns=["sym", "day", "close"])
    cs = C[C.sym == "ETHUSDT"].sort_values("day").close.to_numpy(float)
    rng = np.random.default_rng(seed)
    bad = 0
    for i in rng.integers(100, len(cs) - 100, n):
        e = cs[i]; s0 = e * 0.95
        a = t1.swing_d(cs, i, 1, s0, e, 0.03)
        b = t1.swing_d(cs[:i + 1], i, 1, s0, e, 0.03)
        bad += int(not np.isclose(a, b))
    return bad, n


if __name__ == "__main__":
    for f in (test_btc_struct_4h, test_swing_beyond, test_swing_d):
        print(f.__name__, "расхождений / проверок:", f())
