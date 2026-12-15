import numpy as np
import pandas as pd
from panel import dxy as DX

H, D = DX.H, DX.D


def _src(tmp_path):
    # часы: пн 2025-03-10 13:00–22:00 UTC (откр.), закрытия 100, 101, ...
    idx = pd.date_range("2025-03-10 13:00", periods=14, freq="h", tz="UTC")
    pd.DataFrame({"DXY": 100.0 + np.arange(14)}, index=idx.rename("time")).to_parquet(tmp_path / "dxy_h1.parquet")
    days = pd.to_datetime(["2025-03-07", "2025-03-10"])
    pd.DataFrame({"DXY": [100.0, 102.0]}, index=days.rename("date")).to_parquet(tmp_path / "dxy_close16.parquet")
    return str(tmp_path)


def test_no_lookahead(tmp_path):
    h, d = DX.build(_src(tmp_path))
    ms = lambda s: pd.Timestamp(s, tz="UTC").value // 10**6
    # час, открытый в 13:00: на его закрытии (14:00) известен бар 13:00 (закрытие 100), изменения ещё нет
    r = h[h.ts == ms("2025-03-10 13:00")].iloc[0]
    assert r.dxy == 100 and np.isnan(r.dxy_1h) and r.dxy_age_h == 0
    r = h[h.ts == ms("2025-03-10 14:00")].iloc[0]
    assert r.dxy == 101 and abs(r.dxy_1h - 0.01) < 1e-12
    # 16:00 ET 10.03 = 20:00 UTC (летнее время с 09.03): час 19:00 закрывается в 20:00 -> 1d уже известно
    assert abs(h[h.ts == ms("2025-03-10 19:00")].dxy_1d.iloc[0] - 0.02) < 1e-12
    assert np.isnan(h[h.ts == ms("2025-03-10 18:00")].dxy_1d.iloc[0])
    # дневная строка 10.03 (закрытие 11.03 00:00): закрытие 16:00 ET 10.03 известно, возраст 4 ч
    r = d[d.day == ms("2025-03-10")].iloc[0]
    assert r.dxy == 102 and abs(r.dxy_1d - 0.02) < 1e-12 and abs(r.dxy_age_d - 4 / 24) < 1e-12


def test_selects(tmp_path):
    q = DX.hourly_select(str(tmp_path)).format(inner="SELECT 1 AS ts")
    assert "f_dxy_1h" in q and "dx.ts = q.ts" in q
    assert "d_dxy_age_d" in DX.daily_select(str(tmp_path)).format(inner="SELECT 1 AS day")
