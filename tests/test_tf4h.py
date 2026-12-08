"""TF4H: синтетика (без реальных исходов) — 4h из 15m, геометрия, трейлинг, подсмотр, dedupe."""
import numpy as np, pandas as pd
from studies.tf4h import tf4h as T

M15, H4 = T.M15, T.H4


def synth_path(n4=60, seed=0, t0=1_609_459_200_000, drift=0.0):
    rng = np.random.default_rng(seed)
    n = n4 * 16
    ts = t0 + np.arange(n, dtype=np.int64) * M15
    r = rng.normal(drift, 0.003, n)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.001, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.001, n)))
    return dict(ts=ts, o=o, h=h, l=l, c=c, fcum=np.zeros(n), n_valid=n, delisted=False, step=M15)


def test_bars4h_ohlc():
    P = synth_path()
    B = T.bars4h(P)
    k = 5
    s = slice(k * 16, k * 16 + 16)
    assert B["o"][k] == P["o"][s][0] and B["c"][k] == P["c"][s][-1]
    assert np.isclose(B["h"][k], P["h"][s].max()) and np.isclose(B["l"][k], P["l"][s].min())
    assert np.isnan(B["atr"][13]) and np.isfinite(B["atr"][14])


def test_incomplete_bar_masked():
    P = synth_path()
    P["c"][16 * 20 + 3] = np.nan
    B = T.bars4h(P)
    assert not B["complete"][20] and np.isnan(B["c"][20])
    assert np.isnan(B["atr"][20:34]).all()


def _ev(P, k, side, L):
    b4 = int(P["ts"][0]) + k * H4
    return pd.DataFrame(dict(symbol=["X"], side=[side], b4=[b4], L=[L], t4=[b4 + H4]))


def test_geometry_long_clamp_and_skip():
    P = synth_path(seed=3)
    B = T.bars4h(P)
    k = 30
    en = B["c"][k]
    r = T.geometry_symbol(_ev(P, k, 1, en * 0.999), P, B)
    assert r.status.iloc[0] in ("ok", "stop_gt_8")
    if r.status.iloc[0] == "ok":
        assert 0.03 <= r.d.iloc[0] <= 0.08
        assert np.isclose(r.entry.iloc[0], en)
        assert r.e15.iloc[0] == B["i15_first"][k] + 16
    # уровень выше close — нет подтверждения
    r2 = T.geometry_symbol(_ev(P, k, 1, en * 1.01), P, B)
    assert r2.status.iloc[0] == "no_confirm"
    # далёкий уровень снизу — стоп шире 8%
    r3 = T.geometry_symbol(_ev(P, k, 1, en * 0.85), P, B)
    assert r3.status.iloc[0] == "stop_gt_8"


def test_geometry_no_lookahead():
    """Обрезка будущего после t4 не меняет решение и стоп."""
    P = synth_path(seed=5)
    B = T.bars4h(P)
    for k in (20, 33, 47):
        ev = _ev(P, k, -1, B["c"][k] * 1.002)
        r_full = T.geometry_symbol(ev, P, B)
        cut = (k + 1) * 16 + 1
        Pc = {kk: (v[:cut] if isinstance(v, np.ndarray) else v) for kk, v in P.items()}
        Pc["n_valid"] = cut
        Bc = T.bars4h(Pc)
        r_cut = T.geometry_symbol(ev, Pc, Bc)
        assert r_full.status.iloc[0] == r_cut.status.iloc[0]
        for col in ("entry", "stop", "d"):
            a, b = r_full[col].iloc[0], r_cut[col].iloc[0]
            assert (np.isnan(a) and np.isnan(b)) or np.isclose(a, b)


def test_trail_be_and_trailing():
    # путь: вход 100, стоп 95 (5%), рост до +1R на закрытии 4h, затем откат — выход в плюсе
    n = 16 * 12
    c = np.full(n, 100.0)
    c[16:32] = np.linspace(100, 106, 16)       # к закрытию первой 4h после входа +6% > 1R (5%)
    c[32:48] = np.linspace(106, 112, 16)
    c[48:] = np.linspace(112, 90, n - 48)
    o = np.r_[100.0, c[:-1]]; h = np.maximum(o, c); l = np.minimum(o, c)
    is4end = np.zeros(n, bool); is4end[15::16] = True
    atr = np.full(n, 1.0)
    R, G, CS, cd, tx, ms = T.trail_kernel(o, h, l, c, np.zeros(n), n, False, is4end, atr,
                                          np.array([16]), np.array([100.0]), np.array([1]), np.array([95.0]),
                                          np.array([160]), 0.0, 0.0, 0.0, 0.0014, 2.0)
    assert cd[0] == -1 and G[0] > 1.5           # вышли по трейлингу: max close 4h 112 − 2 = 110 → +2R
    assert np.isclose(G[0], (110 / 100 - 1) / 0.05, atol=0.05)


def test_trail_no_be_hits_initial_stop():
    n = 16 * 4
    c = np.linspace(100, 90, n)
    o = np.r_[100.0, c[:-1]]; h = np.maximum(o, c); l = np.minimum(o, c)
    is4end = np.zeros(n, bool); is4end[15::16] = True
    R, G, CS, cd, tx, ms = T.trail_kernel(o, h, l, c, np.zeros(n), n, False, is4end, np.ones(n),
                                          np.array([0]), np.array([100.0]), np.array([1]), np.array([97.0]),
                                          np.array([60]), 0.0007, 0.0007, 0.0007, 0.0014, 2.0)
    assert cd[0] == -1 and np.isclose(G[0], -1.0, atol=1e-6)


def test_dedupe_exit_before_entry():
    r = pd.DataFrame(dict(symbol=["X", "X", "X"], side=[1, 1, 1], t4=[0, 10, 20], exit_close=[10.0, 25.0, 30.0],
                          fits=[True, True, True]))
    d = T.dedupe(r)
    assert d.taken.tolist() == [True, True, False]
