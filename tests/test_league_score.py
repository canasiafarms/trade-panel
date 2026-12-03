"""Ручные пути цены для счёта лиги (league/score.py)."""
import numpy as np, pandas as pd
from league import score, config as C

T0 = 1_800_000_000_000 // 60_000 * 60_000


def path(prices):
    """prices: список (o, h, l, c) по минутам с T0."""
    return pd.DataFrame([(T0 + i * 60_000, *p) for i, p in enumerate(prices)], columns=["ts", "o", "h", "l", "c"])


def flat(n, px=100.0):
    return [(px, px, px, px)] * n


def test_market_target():
    m = path([(100, 100.5, 99.5, 100)] + [(100, 103.1, 99.9, 103)] + flat(300, 103))
    r = score.simulate(m, 1, T0, 4, stop_px=98, target_px=103)
    assert r["status"] == "done" and r["exit_code"] == 1 and r["exit_px"] == 103
    f = score.finish(r, 1, "X", None)
    want = (0.03 - (C.FEE_TAKER + C.SLIPPAGE) - C.FEE_MAKER) / 0.02
    assert abs(f["r_net"] - want) < 1e-9


def test_same_bar_stop_first():
    m = path([(100, 100, 100, 100), (100, 104, 97, 100)] + flat(300))
    r = score.simulate(m, 1, T0, 4, stop_px=98, target_px=103)
    assert r["exit_code"] == -2 and r["exit_px"] == 98


def test_gap_through_stop_exits_at_open():
    m = path([(100, 100, 100, 100), (96, 96.5, 95, 96)] + flat(300, 96))
    r = score.simulate(m, 1, T0, 4, stop_px=98, target_px=103)
    assert r["exit_code"] == -1 and r["exit_px"] == 96


def test_short_and_time_exit():
    m = path(flat(4 * 60 + 10, 100.0))
    m.loc[100, ["h", "l", "c"]] = [100.5, 99, 99.2]
    r = score.simulate(m, -1, T0, 4, stop_px=102, target_px=95)
    assert r["exit_code"] == 0 and r["exit_px"] == 100.0 and abs(r["mfe_r"] - 0.5) < 1e-9


def test_entry_after_decision_minute():
    m = path([(100, 100, 100, 100), (101, 101, 101, 101)] + flat(300, 101))
    r = score.simulate(m, 1, T0 + 5_000, 4, stop_pct=0.02, target_pct=0.04)
    assert r["entry_px"] == 101 and r["entry_ms"] == T0 + 60_000


def test_limit_fill_and_no_target_in_fill_bar():
    m = path([(100, 100, 99.6, 99.8), (99.8, 104, 98.9, 103.5)] + flat(300, 103.5))
    r = score.simulate(m, 1, T0, 4, stop_px=97, target_px=103, limit_px=99, valid_until_ms=T0 + 3_600_000)
    assert r["entry_px"] == 99 and r["exit_code"] == 1 and r["exit_ms"] > T0 + 120_000


def test_limit_nofill():
    m = path(flat(200, 100))
    r = score.simulate(m, 1, T0, 4, stop_px=97, target_px=103, limit_px=99, valid_until_ms=T0 + 60 * 60_000)
    assert r["status"] == "nofill"


def test_open_when_data_short():
    m = path(flat(30, 100))
    r = score.simulate(m, 1, T0, 4, stop_px=97, target_px=103)
    assert r["status"] == "open"


def test_void_when_price_beyond_stop():
    m = path(flat(300, 96))
    r = score.simulate(m, 1, T0, 4, stop_px=98, target_px=103)
    assert r["status"] == "void"


def test_funding_sign():
    f = pd.DataFrame({"sym": ["X", "X"], "ts": [T0 + 8 * 3_600_000, T0 + 16 * 3_600_000], "rate": [0.0002, 0.0001]})
    v, flag = score.funding_sum(f, "X", 1, T0, T0 + 17 * 3_600_000)
    assert flag == 0 and abs(v + 0.0003) < 1e-12
    v, flag = score.funding_sum(f, "X", -1, T0, T0 + 17 * 3_600_000)
    assert abs(v - 0.0003) < 1e-12
