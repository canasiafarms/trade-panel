"""Ручные пути для tb_custom: цель, стоп, оба в одном баре, гэп за стоп, время, стоп не с той стороны, шорт, funding."""
import numpy as np
from panel import nb

FI, FS, FT, FX = 0.0007, 0.0007, 0.0002, 0.0007


def run(o, h, l, c, side, sp, tp, hz, fcum=None, delisted=False):
    n = len(o)
    f = np.zeros(n) if fcum is None else np.asarray(fcum, float)
    A = [np.asarray(x, float) for x in (o, h, l, c)]
    return nb.tb_custom(*A, f, n, delisted, np.array([0]), np.array([side]), np.array([sp], float),
                        np.array([tp], float), np.array([hz]), FI, FS, FT, FX)


def test_target():
    R, G, CS, cd, tx, *_ = run([100, 101, 102], [101, 102, 106], [99.5, 100.5, 101], [101, 102, 105], 1, 98, 106, 10)
    assert cd[0] == 1 and tx[0] == 2 and np.isclose(R[0], (0.06 - FI - FT) / 0.02)


def test_stop_same_bar():
    R, G, CS, cd, tx, *_ = run([100, 100], [107, 101], [97, 99], [100, 100], 1, 98, 106, 10)
    assert cd[0] == -2 and np.isclose(R[0], (-0.02 - FI - FS) / 0.02)


def test_gap_through_stop():
    R, G, CS, cd, tx, *_ = run([100, 95], [100.5, 96], [99, 94], [100, 95], 1, 98, 106, 10)
    assert cd[0] == -1 and tx[0] == 1 and np.isclose(G[0], -0.05 / 0.02)


def test_time_and_wrong_side():
    R, G, CS, cd, tx, *_ = run([100, 100, 100], [101, 101, 101], [99, 99, 99], [100, 100, 100.5], 1, 98, 106, 3)
    assert cd[0] == 0 and np.isclose(G[0], 0.005 / 0.02)
    R, G, CS, cd, *_ = run([100, 100], [101, 101], [99, 99], [100, 100], 1, 101, 106, 3)
    assert cd[0] == -8 and np.isnan(R[0])


def test_short_with_funding():
    # шорт получает funding: fcum вырос на 0.001 к бару выхода -> +0.001 к доходности
    R, G, CS, cd, tx, *_ = run([100, 99, 97], [100.5, 99.5, 97.5], [99, 98, 93], [99, 98, 94], -1, 102, 94, 10,
                               fcum=[0, 0, 0.001])
    assert cd[0] == 1 and tx[0] == 2 and np.isclose(R[0], (0.06 - FI - FT + 0.001) / 0.02)


def test_tb_custom_px_entry_close_and_first_bar_gap():
    import numpy as np
    from panel import nb
    o = np.array([100., 100.5, 97., 99., 101.]); h = np.array([101., 101., 99., 100., 112.])
    l = np.array([99., 99.5, 96., 98., 100.]); c = np.array([100.4, 100., 98., 99.5, 111.])
    f = np.zeros(5)
    one = lambda e, px, sp, tp: nb.tb_custom_px(o, h, l, c, f, 5, False, np.array([e]), np.array([px]), np.array([1]),
                                               np.array([sp]), np.array([tp]), np.array([4]), 0.0, 0.0, 0.0, 0.0)
    # вход по close бара 0 (100.4), бар 1 не трогает стоп 98 и цель 110; бар 2 открылся гэпом 97 < стопа -> выход по open
    R, G, CST, cd, tx, _, _ = one(1, 100.4, 98.0, 110.0)
    assert cd[0] == -1 and tx[0] == 2 and abs(G[0] - (97 / 100.4 - 1) / ((100.4 - 98) / 100.4)) < 1e-12
    # гэп за стоп уже на первом баре после входа: вход 100.4, стоп 100.45 недопустим (-8); стоп 100.0, open бара 1 = 100.5 — нет гэпа
    R, G, CST, cd, tx, _, _ = one(1, 100.4, 100.45, np.nan)
    assert cd[0] == -8
    # гэп на баре e: вход по close 103 (искусственно), стоп 101, open бара 1 = 100.5 -> выход по 100.5
    R, G, CST, cd, tx, _, _ = one(1, 103.0, 101.0, np.nan)
    assert cd[0] == -1 and tx[0] == 1 and abs(G[0] - (100.5 / 103 - 1) / (2 / 103)) < 1e-12


def test_outcomes_15m_matches_kernel_on_project_layout(tmp_path):
    import numpy as np, pandas as pd, os
    from panel import custom
    os.makedirs(tmp_path / "klines15"); os.makedirs(tmp_path / "funding")
    t0 = 1_700_000_000_000 // 900_000 * 900_000
    n = 40
    ts = t0 + 900_000 * np.arange(n)
    c = 100 + np.arange(n) * 0.5
    k = pd.DataFrame(dict(ts=ts, o=c - 0.1, h=c + 0.3, l=c - 0.4, c=c, v=1.0, qv=1.0, n=1, tbv=0.5, tbq=0.5))
    k.to_parquet(tmp_path / "klines15" / "XUSDT.parquet")
    pd.DataFrame(dict(ts=[ts[8]], rate=[0.0], interval_h=[8])).to_parquet(tmp_path / "funding" / "XUSDT.parquet")
    ev = pd.DataFrame(dict(sym=["XUSDT"], t_entry=[ts[5]], side=[1], stop_px=[c[4] - 1.0], tgt_px=[c[4] + 2.0], horizon_h=[5],
                           entry_px_given=[c[4]]))
    out = custom.outcomes(ev, parq=str(tmp_path), tf="15m", fee_in=0, fee_stop=0, fee_tgt=0, fee_time=0)
    # цена растёт на 0.5 за бар: хай бара i = c[i] + 0.3 >= c[4] + 2 впервые при i = 8 -> цель
    assert out.exit_code[0] == 1 and out.exit_ts[0] == ts[8] and abs(out.R_gross[0] - 2.0) < 1e-12
