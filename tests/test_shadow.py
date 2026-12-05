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
