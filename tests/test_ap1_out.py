"""AP1 ветки: синтетические пути (лонг), проверка правил входа/выхода без реальных данных."""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "studies", "ap1"))
import ap1_out as AO

M15 = AO.M15


def path(rows):
    o, h, l, c = (np.array([r[k] for r in rows], float) for k in range(4))
    n = len(rows)
    ts = np.arange(n, dtype=np.int64) * M15 + 1_600_000_000_000
    return dict(ts=ts, o=o, h=h, l=l, c=c, fcum=np.zeros(n), n_valid=n, delisted=False)


def ev(P, i2, L=100.0, A=1.0, t1=-1, t3=-1):
    return pd.DataFrame(dict(side=[1], t2=[P["ts"][i2]], L=[L], atr1h=[A],
                             t1=[P["ts"][t1] if t1 >= 0 else -1], t3=[P["ts"][t3] if t3 >= 0 else -1]))


def flat(n, x=103.0):
    return [(x, x + 0.1, x - 0.1, x)] * n


def test_b0_stop_in_touch_bar_counts_and_target_not():
    rows = flat(5) + [(101, 104, 98.9, 103.5)] + flat(300, 103.5)   # бар Т2: low 98.9 <= стоп 99, high 104 >= цель 103
    P = path(rows)
    r = AO.branches(P, ev(P, 5))
    assert r.code_B0.iloc[0] == -3
    assert abs(r.G_B0.iloc[0] + 1) < 1e-9
    assert abs(r.R_B0.iloc[0] - (-1 - (AO.F_LIM + AO.F_MKT) / 0.01)) < 1e-9


def test_b0_target_next_bar_and_entry_at_L():
    rows = flat(5) + [(101, 101, 99.5, 100.5)] + [(100.5, 103.2, 100.4, 103)] + flat(300, 103)
    P = path(rows)
    r = AO.branches(P, ev(P, 5))
    assert r.code_B0.iloc[0] == 1
    assert abs(r.G_B0.iloc[0] - 3) < 1e-9
    assert abs(r.rr_B0.iloc[0] - 3) < 1e-9


def test_b0_gap_below_L_fills_at_open():
    rows = flat(5) + [(99.5, 99.8, 99.2, 99.6)] + flat(300, 99.6)
    P = path(rows)
    r = AO.branches(P, ev(P, 5))
    assert abs(r.rr_B0.iloc[0] - (103 - 99.5) / (99.5 - 99)) < 1e-9
    assert r.code_B0.iloc[0] == 0          # время


def test_b2_no_t3_is_zero_and_entry_at_t3_close():
    rows = flat(5) + [(101, 101, 99.5, 100.5)] + [(100.5, 100.6, 99.6, 100.2)] + flat(300, 100.2)
    P = path(rows)
    r = AO.branches(P, ev(P, 5))
    assert r.R_B2.iloc[0] == 0 and r.trade_B2.iloc[0] == 0
    r = AO.branches(P, ev(P, 5, t3=6))
    assert r.trade_B2.iloc[0] == 1
    assert abs(r.rr_B2.iloc[0] - (103 - 100.2) / (100.2 - (99.6 - 0.25))) < 1e-9


def test_time_exit_horizon_288_from_t2_and_censor():
    rows = flat(5) + [(101, 101, 99.5, 100.5)] + flat(286, 100.5) + [(100.5, 104, 100.4, 104)] + flat(10, 104)
    P = path(rows)
    r = AO.branches(P, ev(P, 5))
    assert r.code_B0.iloc[0] == 1          # цель в баре i2+287 — последний в сроке
    rows = flat(5) + [(101, 101, 99.5, 100.5)] + flat(287, 100.5) + [(100.5, 104, 100.4, 104)] + flat(10, 104)
    P = path(rows)
    r = AO.branches(P, ev(P, 5))
    assert r.code_B0.iloc[0] == 0
    P = path(flat(5) + [(101, 101, 99.5, 100.5)] + flat(50, 100.5))
    r = AO.branches(P, ev(P, 5))
    assert np.isnan(r.R_B0.iloc[0]) and r.cens.iloc[0] == 1
