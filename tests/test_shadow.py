import os, pytest
from shadow import store

COLS = ["a", "b"]


def test_chain_append_and_tamper(tmp_path):
    p = str(tmp_path / "x.csv")
    store.append(p, COLS, [dict(a=1, b=float("nan")), dict(a=2, b=0.5)])
    store.append(p, COLS, [dict(a=3, b=None)])
    _, n, rows = store.verify(p, COLS)
    assert n == 3 and rows[0]["b"] == "" and rows[1]["b"] == "0.5"
    s = open(p).read().replace("0.5", "0.6")
    open(p, "w").write(s)
    with pytest.raises(AssertionError):
        store.append(p, COLS, [dict(a=4, b=1)])


def test_registry_first_day_after_freeze():
    from shadow import registry as R
    assert R.first_day(dict(frozen_utc="2026-12-07T15:00:00Z", active_from="2026-12-08")) == "2026-12-08"
    assert R.first_day(dict(frozen_utc="2026-12-08T01:00:00Z", active_from="2026-12-08")) == "2026-12-09"
    assert R.first_day(dict(frozen_utc="2026-12-07T23:59:00", active_from="2026-12-10")) == "2026-12-10"
    for r in R.RULES:
        assert r.get("frozen_utc"), r["rule_id"]


def test_rules_v1_registry_sha():
    """Правила тени с 08.12 (штаб 05.12 19:35 UTC): файлы не изменены, первый день 08.12."""
    import hashlib
    from shadow import registry as R
    ids = {r["rule_id"]: r for r in R.RULES}
    for rid in ("regime_label_v1", "ash_long_up_v1", "ash_long_up_ctrl_v1"):
        r = ids[rid]
        assert hashlib.sha256(open(r["file"], "rb").read()).hexdigest() == r["sha256"]
        assert R.first_day(r) == "2026-12-08"


def test_rt2_registry_and_label(tmp_path, monkeypatch):
    """Метка RT2 (09.12): файл правила = пакет штаба, первый день 10.12; rt2_prev дня E = rt2 строки E−1, нет строки — None."""
    import hashlib
    import pandas as pd
    from shadow import registry as R, data as Dm
    r = {x["rule_id"]: x for x in R.RULES}["regime_label_rt2_v1"]
    raw = open(r["file"], "rb").read()
    assert hashlib.sha256(raw).hexdigest() == r["sha256"]
    assert raw == open(Dm.RT2_DIR + "/regime_label_rt2_v1.py", "rb").read()
    assert R.first_day(r) == "2026-12-10"
    h = tmp_path / "h.csv"; f = tmp_path / "f.csv"
    pd.DataFrame(dict(date=["2026-11-29", "2026-11-30"], rt2=[1, 0], rt2_box=[1, 0])).to_csv(h, index=False)
    pd.DataFrame(dict(date=["2026-12-01"], rt2=[-1], rt2_box=[0])).to_csv(f, index=False)
    monkeypatch.setattr(Dm, "RT2_HIST", str(h)); monkeypatch.setattr(Dm, "RT2_FWD", str(f))
    day = lambda d: int(pd.Timestamp(d, tz="UTC").value // 10**6)
    c = Dm.Ctx.__new__(Dm.Ctx)
    for d, want in [("2026-11-30", (1, 1)), ("2026-12-01", (0, 0)), ("2026-12-02", (-1, 0)), ("2026-12-03", (None, None))]:
        c.day = day(d)
        g = c.regime_rt2()
        assert (g["rt2_prev"], g["rt2_box_prev"]) == want, d


def test_board_ash_synthetic(tmp_path, monkeypatch):
    """Доска ash: до точки печатает только число дней; в точке — Z по дневным разницам правило − контроль."""
    import numpy as np, pandas as pd
    from shadow import board_ash as B, store
    from shadow.run_day import ROW_COLS, OUT_COLS
    rng = np.random.default_rng(1)
    rows, outs = [], []
    for i in range(160):
        d = (pd.Timestamp("2027-01-01") + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
        rows.append(dict(row_type="context", day_utc=d, rule_id=B.R, rt30_prev=1))
        for rid, mu in ((B.R, 0.3), (B.C, 0.0)):
            for k in range(3):
                t = str(1_800_000_000_000 + i * 86_400_000 + k)
                rows.append(dict(row_type="signal", day_utc=d, rule_id=rid, t_decision_ms=t, sym="X", side=1))
                outs.append(dict(rule_id=rid, t_decision_ms=t, sym="X", side=1, exit_code=1, R_net=mu + rng.normal()))
    store.append(str(tmp_path / "rows.csv"), ROW_COLS, rows)
    store.append(str(tmp_path / "outcomes.csv"), OUT_COLS, outs)
    monkeypatch.setattr(B, "ROOT", str(tmp_path))
    days, _ = B.up_days()
    assert len(days) == 160
    import sys, io
    buf = io.StringIO(); monkeypatch.setattr(sys, "stdout", buf); monkeypatch.setattr(sys, "argv", ["x", "--point", "150"])
    B.main()
    s = buf.getvalue()
    assert "Z_Б" in s and float(s.split("Z_Б = ")[1].split()[0]) > 1.5
