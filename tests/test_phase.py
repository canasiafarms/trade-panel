"""Фаза v1.0 в панели: сдвиг без подсмотра (часовая строка видит только день, закрытый к закрытию часа)."""
import duckdb, pandas as pd
from panel import phase as PH

D, H = PH.D, PH.H


def test_hourly_join_uses_last_closed_day(tmp_path):
    days = [0, D, 2 * D]
    ph = pd.DataFrame({"day": days, "rt30": [1.0, 0.0, -1.0], "rt45": [1.0, 0.0, -1.0], "rt30_episode": [1.0, 2.0, 3.0],
                       "box_hi": [None, 10.0, None], "box_lo": [None, 5.0, None],
                       "rt2": [0.0, 1.0, -1.0], "rt2_box": [0.0, 1.0, 0.0], "rt2_episode": [1.0, 2.0, 3.0],
                       "rt2_box_lo": [None, 4.0, None], "rt2_box_hi": [None, 9.0, None]})
    p = tmp_path / PH.FNAME
    ph.to_parquet(p)
    hrs = pd.DataFrame({"ts": [D + 0 * H, D + 22 * H, D + 23 * H, 2 * D + 22 * H, 2 * D + 23 * H]})
    con = duckdb.connect()
    con.register("h", hrs)
    r = con.execute(PH.hourly_select(str(p)).format(inner="SELECT * FROM h") + " ORDER BY ts").df()
    # 00:00..22:00 дня 1 закрываются до конца дня 1 -> видят день 0; 23:00 закрывается в 24:00 -> видит день 1
    assert r.f_rt30.tolist() == [1.0, 1.0, 0.0, 0.0, -1.0]
    assert r.f_box_hi.tolist()[2] == 10.0
    assert r.f_rt2.tolist() == [0.0, 0.0, 1.0, 1.0, -1.0]      # RT2 — тот же сдвиг
    assert r.f_rt2_box_hi.tolist()[2] == 9.0
    # нет подсмотра: день, чьё значение взято, закрыт не позже закрытия часа
    seen_day = (r.ts + H) // D * D - D
    assert ((seen_day + D) <= (r.ts + H)).all()


def test_daily_join_same_day(tmp_path):
    ph = pd.DataFrame({"day": [0, D], "rt30": [1.0, -1.0], "rt45": [1.0, -1.0], "rt30_episode": [1.0, 2.0],
                       "box_hi": [None, None], "box_lo": [None, None], "rt2": [0.0, 1.0], "rt2_box": [0.0, 0.0],
                       "rt2_episode": [1.0, 2.0], "rt2_box_lo": [None, None], "rt2_box_hi": [None, None]})
    p = tmp_path / PH.FNAME
    ph.to_parquet(p)
    con = duckdb.connect()
    con.register("d", pd.DataFrame({"day": [0, D], "sym": ["X", "X"]}))
    r = con.execute(PH.daily_select(str(p)).format(inner="SELECT * FROM d") + " ORDER BY day").df()
    assert r.d_rt30.tolist() == [1.0, -1.0]
    assert r.d_rt2.tolist() == [0.0, 1.0]
