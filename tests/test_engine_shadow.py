"""Тень движка: на окне 25–30.11 (разогрев 30 дн.) сигналы и kind «как в setups» (engine_hist_run) совпадают с
setups.parquet один в один. Медленный (~2 мин): запуск RUN_ENGINE_TEST=1 pytest tests/test_engine_shadow.py"""
import glob, os
import pandas as pd
import pytest
from shadow import engine_day as E

pytestmark = pytest.mark.skipif(os.environ.get("RUN_ENGINE_TEST") != "1" or not os.path.isdir(E.CODE_DIR),
                                reason="медленный тест движка: RUN_ENGINE_TEST=1")


def _key(d):
    d = d[~d.kind.isin(["placebo", "confluence"])].copy()
    d["pe"] = d.plan_entry.astype(float).round(8); d["sp"] = d.stop.astype(float).round(8)
    return d.groupby(["kind", "strategy", "symbol", "direction", "t_signal", "pe", "sp", "tps"]).size()


def test_hist_mode_equals_setups():
    assert E.code_hash() == E.CODE_HASH
    syms = E.syms()
    t0, t1 = (int(pd.Timestamp(x, tz="UTC").value // 10**6) for x in ("2026-11-25", "2026-12-01"))
    st = pd.concat([pd.read_parquet(f, columns=["kind", "strategy", "symbol", "direction", "t_signal", "plan_entry", "stop", "tps"])
                    for f in sorted(glob.glob("/mnt/project-files/data/panel/setups/setups/B*.parquet"))])
    st = st[(st.t_signal >= t0) & (st.t_signal < t1) & st.symbol.isin(syms)]
    r = E.run_engine("2026-10-25", "2026-12-01", sorted(set(st.symbol)), E.CACHE_MAIN, hist=True)
    r = r[(r.t_signal >= t0) & (r.t_signal < t1)]
    j = pd.concat([_key(st).rename("a"), _key(r).rename("b")], axis=1).fillna(0)
    assert len(st) > 500 and (j.a == j.b).all(), j[j.a != j.b]
