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


def _perturb(x, frm, rng):
    y = x.copy()
    y[frm:] = y[frm:] * rng.uniform(0.5, 1.5, len(y) - frm)
    return y


def test_swing_beyond(n=40, seed=1):
    """Аудит F6: будущее (бары ≥ j) портится шумом — результат не должен меняться. Контроль чувствительности:
    порча прошлого (бары [j−300, j)) должна менять результат хотя бы иногда, иначе тест слепой."""
    Y = st1.Sym("ETHUSDT")
    rng = np.random.default_rng(seed)
    bad = changed_past = 0
    class Cut: pass
    for j in rng.integers(2000, len(Y.t) - 2000, n):
        e = Y.c[j - 1]; d = 1; s0 = e * 0.98
        a = st1.swing_beyond(Y, j, d, s0, e)
        Z = Cut(); Z.t = Y.t; Z.h, Z.l, Z.c = (_perturb(x, j, rng) for x in (Y.h, Y.l, Y.c))
        bad += int(not np.isclose(a, st1.swing_beyond(Z, j, d, s0, e)))
        W = Cut(); W.t = Y.t; W.c = Y.c; W.h = Y.h.copy(); W.l = Y.l.copy()
        W.l[j - 300:j] = W.l[j - 300:j] * rng.uniform(0.97, 1.0, 300); W.h[j - 300:j] = np.maximum(W.h[j - 300:j], W.l[j - 300:j])
        changed_past += int(not np.isclose(a, st1.swing_beyond(W, j, d, s0, e)))
    assert changed_past > 0, "тест не чувствителен к прошлому"
    return bad, n


def test_swing_d(n=40, seed=2):
    """Аудит F6: дни > i портятся шумом — результат не должен меняться; порча прошлого должна его менять иногда."""
    C = pd.read_parquet("/mnt/project-files/data/panel/daily.parquet", columns=["sym", "day", "close"])
    cs = C[C.sym == "ETHUSDT"].sort_values("day").close.to_numpy(float)
    rng = np.random.default_rng(seed)
    bad = changed_past = 0
    for i in rng.integers(100, len(cs) - 100, n):
        e = cs[i]; s0 = e * 0.95
        a = t1.swing_d(cs, i, 1, s0, e, 0.03)
        bad += int(not np.isclose(a, t1.swing_d(_perturb(cs, i + 1, rng), i, 1, s0, e, 0.03)))
        w = cs.copy(); w[i - 50:i] = w[i - 50:i] * rng.uniform(0.85, 1.0, 50)
        changed_past += int(not np.isclose(a, t1.swing_d(w, i, 1, s0, e, 0.03)))
    assert changed_past > 0, "тест не чувствителен к прошлому"
    return bad, n


if __name__ == "__main__":
    for f in (test_btc_struct_4h, test_swing_beyond, test_swing_d):
        print(f.__name__, "расхождений / проверок:", f())
