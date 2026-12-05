"""Модуль структуры v0.2: порт = эталон v0.1.2 до значения; подтверждение E2 = confirm_ext эталона;
обрезка истории не меняет прошлое; вид панели берёт бар, закрытый к закрытию строки (явный сдвиг)."""
import importlib.util, os, sys
import numpy as np, pandas as pd
import pytest
from panel import structure as S, config as C

REF = "/mnt/project-files/reports/phase-plan-2026-12-03/variants-v0.3/structure_v012.py"
EV = {"": 0, "bos_up": 1, "bos_dn": 1, "choch_up": 2, "choch_dn": 2}
LAB = {"": 0, "HH": 1, "LH": 2, "HL": 3, "LL": 4}
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "LUNAUSDT", "FTTUSDT"]


def _ref():
    spec = importlib.util.spec_from_file_location("structure_v012", REF)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _bars(sym, tf):
    k = pd.read_parquet(os.path.join(C.PARQ, "klines", f"{sym}.parquet"), columns=["ts", "o", "h", "l", "c", "qv"])
    from panel.features import cut_frozen
    return S.bars(S.grid_1h(cut_frozen(k)), tf)


def confirm_ext(tr, ev, h, l, c):     # копия variants.py (Fable 04.12), события в старых именах
    ph = np.zeros(len(tr), int); cur = 0; ext = np.nan
    for t in range(len(tr)):
        if cur == 0 and tr[t] != 0: cur = tr[t]
        elif tr[t] != cur:
            if ev[t].startswith('choch'):
                ext = l[t] if tr[t] == -1 else h[t]
            elif (tr[t] == -1 and (c[t] < ext or ev[t] == 'bos_dn')) or (tr[t] == 1 and (c[t] > ext or ev[t] == 'bos_up')):
                cur = tr[t]
        ph[t] = cur
    return ph


PARAMS = [dict(N=5), dict(N=5, prot_mode="last_swing"), dict(N=2), dict(N=3, closes_needed=2),
          dict(N=5, closes_needed=2, closes_bos=1), dict(N=8, break_by="wick"),
          dict(N=5, prot_mode="last_swing", closes_needed=2, closes_bos=1)]


@pytest.mark.parametrize("sym", SYMS)
@pytest.mark.parametrize("tf", ["w", "d", "4h", "1h"])
def test_port_equals_reference(sym, tf):
    R = _ref()
    b = _bars(sym, tf)
    if tf == "1h":
        b = b.iloc[-6000:]
    df = pd.DataFrame({"h": b.h.values, "l": b.l.values, "c": b.c.values, "o": b.o.values})
    h, l, c = (df[x].to_numpy(float) for x in "hlc")
    for P in PARAMS:
        N = P["N"]
        if len(df) < 2 * N + 3:
            continue
        r = R.structure(df, **P)
        cn = P.get("closes_needed", 1)
        cb = P.get("closes_bos", cn)
        tr, ev, pr, rf, sh, sl, sw, si, swp, ct = S.core(h, l, c, N, P.get("prot_mode") == "last_swing",
                                                        P.get("break_by", "close") == "close", cn, cb)
        tag = f"{sym} {tf} {P}"
        assert (tr == r.trend.values).all(), tag
        assert (ev == r.event.map(EV).values).all(), tag
        np.testing.assert_array_equal(pr, r.prot.values, err_msg=tag)
        np.testing.assert_array_equal(rf, r.ref.values, err_msg=tag)
        np.testing.assert_array_equal(sh, r.sh.values, err_msg=tag)
        np.testing.assert_array_equal(sl, r.sl.values, err_msg=tag)
        assert (sw == r.last_swing.map(LAB).values).all(), tag
        np.testing.assert_array_equal(np.where(si >= 0, si, np.nan), r.bars_since_bos.values, err_msg=tag)
        assert (ct == confirm_ext(r.trend.values, r.event.values, h, l, c)).all(), tag


def test_sweep_definition():
    b = _bars("BTCUSDT", "d")
    h, l, c = (b[x].to_numpy(float) for x in "hlc")
    tr, ev, pr, rf, sh, sl, sw, si, swp, ct = S.core(h, l, c, 5, False, True, 1, 1)
    # уровни до бара t = состояние после бара t−1 (prot[t−1]; ref[t−1] при t−1 до свингов бара t−1 — ref обновляется
    # свингами на шаге 2 того же бара, поэтому ref[t−1] = уровень, стоявший до бара t)
    n_ok = 0
    for t in range(1, len(c)):
        if ev[t] != 0 or tr[t - 1] == 0:
            continue
        hi = rf[t - 1] if tr[t - 1] == 1 else pr[t - 1]
        lo = pr[t - 1] if tr[t - 1] == 1 else rf[t - 1]
        s_hi = np.isfinite(hi) and h[t] > hi and c[t] <= hi
        s_lo = np.isfinite(lo) and l[t] < lo and c[t] >= lo
        exp = 2 if (s_hi and s_lo) else (1 if s_hi else (-1 if s_lo else 0))
        assert swp[t] == exp, t
        n_ok += exp != 0
    assert n_ok > 10


@pytest.mark.parametrize("sym", ["BTCUSDT", "SOLUSDT", "FTTUSDT"])
def test_truncation(sym):
    """Расчёт по истории до момента T даёт на барах, закрытых к T, то же, что по всей истории."""
    from panel.features import cut_frozen
    k = cut_frozen(pd.read_parquet(os.path.join(C.PARQ, "klines", f"{sym}.parquet"),
                                   columns=["ts", "o", "h", "l", "c", "qv"]))
    full = S.symbol(sym)
    rs = np.random.default_rng(7)
    lo, hi = int(k.ts.iloc[0]) + 200 * S.D, int(k.ts.iloc[-1])
    for T in rs.integers(lo, hi, 4):
        T = int(T) // S.H * S.H
        part = S.symbol(sym, closed=T)
        for tf, t in part.items():
            f = full[tf].set_index("bar").loc[t["bar"]]
            t = t.set_index("bar")
            assert (t.index + S.TFS[tf][0] <= T).all()
            for col in t.columns.drop("sym"):
                np.testing.assert_array_equal(t[col].to_numpy(), f[col].to_numpy(), err_msg=f"{sym} {tf} {col} T={T}")


def test_view_bar_shift():
    """Явный сдвиг: часовая строка ts получает бар ТФ, закрытый не позже ts + 1ч, и самый поздний такой."""
    import duckdb
    d = S.find(C.PANEL, C.DURABLE)
    if d is None:
        pytest.skip("таблицы структуры не собраны")
    con = duckdb.connect()
    rs = np.random.default_rng(3)
    ts = (int(pd.Timestamp("2022-03-01", tz="UTC").value // 10**6) + rs.integers(0, 1500, 300) * S.H * 24
          + rs.integers(0, 24, 300) * S.H)
    ts = np.unique(ts)
    q = pd.DataFrame({"sym": "ETHUSDT", "ts": ts, "close": 1.0})
    con.register("qq", q)
    v = con.execute(S.hourly_select(d).format(inner="SELECT * FROM qq")).df().set_index("ts")
    for tf, (P, off, _) in S.TFS.items():
        t = pd.read_parquet(os.path.join(d, S.FNAME.format(tf=tf)), filters=[("sym", "=", "ETHUSDT")]).set_index("bar")
        bars = t.index.to_numpy()
        for x in ts:
            i = np.searchsorted(bars + P, x + S.H, side="right") - 1   # последний бар с закрытием ≤ ts + 1ч
            exp = t["trend"].iloc[i] if i >= 0 and bars[i] + P > x + S.H - P else np.nan
            got = v.loc[x, f"f_st_{tf}_trend"]
            assert (np.isnan(exp) and pd.isna(got)) or exp == got, (tf, x)
            if i >= 0:
                assert bars[i] + P <= x + S.H
    # дневная строка: бар, закрытый к закрытию дня
    day = (ts // S.D) * S.D
    con.register("dd", pd.DataFrame({"sym": "ETHUSDT", "day": day, "close": 1.0}))
    v = con.execute(S.daily_select(d).format(inner="SELECT * FROM dd")).df()
    t = pd.read_parquet(os.path.join(d, S.FNAME.format(tf="d")), filters=[("sym", "=", "ETHUSDT")]).set_index("bar")
    assert (v["d_st_d_trend"].to_numpy() == t.loc[v["day"], "trend"].to_numpy()).all()


def test_tables_open_period_only():
    d = S.find(C.PANEL, C.DURABLE)
    if d is None:
        pytest.skip("таблицы структуры не собраны")
    closed = int(pd.Timestamp(C.CLOSED_FROM, tz="UTC").value // 10**6)
    for tf, (P, off, _) in S.TFS.items():
        t = pd.read_parquet(os.path.join(d, S.FNAME.format(tf=tf)), columns=["bar"])
        assert (t["bar"] + P).max() <= closed, tf
        assert ((t["bar"] - off) % P == 0).all(), tf
