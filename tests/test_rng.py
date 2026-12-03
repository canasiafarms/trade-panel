"""Колонки f_rng_* совпадают с эталоном ветки «диапазоны» (main_range + annotate + entry_signal) на случайных барах."""
import os
import numpy as np, pandas as pd, pytest
from panel import rng, range_lexx as RL, config as C

P = os.path.join(C.PARQ, "klines", "ETHUSDT.parquet")


@pytest.mark.skipif(not os.path.exists(P), reason="нет данных")
def test_rng_matches_reference():
    k = pd.read_parquet(P).sort_values("ts").drop_duplicates("ts").iloc[-20000:]
    h, l, c, v = (k[x].to_numpy(float) for x in "hlcv")
    F = rng.range_features(h, l, c, v)
    R = RL.detect(h, l, c, v)
    rs = np.random.default_rng(3)
    n_chk = 0
    for t in rs.choice(np.arange(300, len(c)), 300, replace=False):
        S = RL.main_range(R, t)
        if S is None:
            assert F["f_rng_status"][t] == 0
            continue
        S = RL.annotate(S, h, l, t)
        n_chk += 1
        exp = dict(f_rng_status=2 if S["status"] == "confirmed" else 1, f_rng_touch_bot=S["n_touch_bot"],
                   f_rng_touch_top=S["n_touch_top"], f_rng_spring_no_top=float(S["spring_no_top"]),
                   f_rng_upthrust_no_bot=float(S["upthrust_no_bot"]), f_rng_width=S["width"],
                   f_rng_entry={"long": 1, "short": -1, None: 0}[RL.entry_signal(S, t)])
        for col, val in exp.items():
            assert np.isclose(F[col][t], val, rtol=1e-5), (t, col, F[col][t], val)
    assert n_chk > 50
