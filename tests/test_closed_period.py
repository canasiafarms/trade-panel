"""Закрытый период (с 01.12.2026) недоступен расчётам недель 50–51; тень до active_from пишет только context."""
import glob, hashlib, os, sys
import duckdb, numpy as np, pandas as pd, pytest
from panel import config as C, custom

CLOSED = int(pd.Timestamp(C.CLOSED_FROM, tz="UTC").value // 10**6)
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(C.PARQ, "klines15")), reason="нет данных")


def test_open_parquet_has_no_closed_bars():
    for ds in ("klines", "klines15", "funding", "metrics"):
        fs = glob.glob(os.path.join(C.PARQ, ds, "*.parquet"))
        if fs:
            mx = duckdb.sql(f"SELECT max(ts) FROM read_parquet({fs!r}, union_by_name=true)").fetchall()[0][0]
            assert mx < CLOSED, ds


def test_bar_path_refuses_closed_bars(tmp_path):
    os.makedirs(tmp_path / "klines15")
    t = np.arange(CLOSED - 4 * 900_000, CLOSED + 4 * 900_000, 900_000)
    pd.DataFrame(dict(ts=t, o=1.0, h=1.0, l=1.0, c=1.0, qv=1.0)).to_parquet(tmp_path / "klines15" / "X.parquet")
    with pytest.raises(AssertionError):
        custom.bar_path("X", "15m", str(tmp_path))
    assert custom.bar_path("BTCUSDT", "15m")["ts"][-1] < CLOSED


def test_ap1_loader_refuses_closed_bars(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "studies", "ap1"))
    import ap1_core as A
    os.makedirs(tmp_path / "klines15")
    t = np.arange(CLOSED - 4 * 900_000, CLOSED + 4 * 900_000, 900_000)
    pd.DataFrame(dict(ts=t, o=1.0, h=1.0, l=1.0, c=1.0, v=1.0, qv=1.0)).to_parquet(tmp_path / "klines15" / "X.parquet")
    with pytest.raises(AssertionError):
        A.load15("X", str(tmp_path))


def test_shadow_writes_only_context_before_active_from(tmp_path):
    from shadow import registry, run_day
    f = tmp_path / "boom.py"
    f.write_text("def signals(day_ms, ctx):\n    raise RuntimeError('правило вызвано до active_from')\n")
    registry.RULES = [dict(rule_id="boom", file=str(f), sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                           frozen_utc="2026-12-05T19:35:00Z", active_from="2026-12-08")]
    sys.argv = ["x", "--day", "2026-11-20", "--out", str(tmp_path), "--no-download", "--data-end", "2026-11-22"]
    run_day.main()
    rows = pd.read_csv(tmp_path / "rows.csv")
    assert set(rows.row_type) == {"context"} and set(rows.rule_id) == {"context"}
    assert not os.path.exists(tmp_path / "outcomes.csv") or len(pd.read_csv(tmp_path / "outcomes.csv")) == 0


def test_decision_bar_and_market_entry():
    from shadow.data import Ctx, M15
    t = int(pd.Timestamp("2026-11-20 08:00", tz="UTC").value // 10**6)
    ctx = Ctx(t // 86_400_000 * 86_400_000, data_end_ms=t + 86_400_000)
    b = ctx.bars("ETHUSDT", "15m", t)
    assert b.ts.iloc[-1] + M15 == t                    # бар решения закрывается ровно в t и включён
    assert (b.ts + M15 <= t).all()                     # ни одного бара, закрытого позже t
    full = ctx.bars("ETHUSDT", "15m")
    assert full.ts.iloc[-1] + M15 > t                  # дальше данные есть, но не отданы
