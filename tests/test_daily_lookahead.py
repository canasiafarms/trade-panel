"""Тест на подсмотр для дневной панели: признаки d_* дней, закрытых до T, не меняются, если данные после T убрать."""
import os, shutil, tempfile
import numpy as np, pandas as pd, pytest
from panel import daily as DL
from tests.test_lookahead import _cut_parq, _ms, SRC, SYMS

CUTS = os.environ.get("LA_DCUTS", "2022-05-10 13:00,2024-03-15 00:00,2026-06-01 07:00").split(",")
D = 86_400_000


@pytest.fixture(scope="module")
def full():
    syms = [s for s in SYMS if os.path.exists(os.path.join(SRC, "klines", f"{s}.parquet"))]
    return DL.build(SRC, os.path.join(tempfile.mkdtemp(), "d.parquet"), 2, syms), syms


@pytest.mark.parametrize("cut", CUTS)
def test_daily_no_lookahead(full, cut):
    F, syms = full
    T = _ms(cut)
    tmp = tempfile.mkdtemp()
    try:
        _cut_parq(SRC, os.path.join(tmp, "parq"), T, syms)
        live = [s for s in syms if os.path.exists(os.path.join(tmp, "parq", "klines", f"{s}.parquet"))]
        Cc = DL.build(os.path.join(tmp, "parq"), os.path.join(tmp, "d.parquet"), 2, live)
        a = F[F.day + D <= T].set_index(["sym", "day"]).sort_index()
        b = Cc[Cc.day + D <= T].set_index(["sym", "day"]).sort_index()
        common = a.index.intersection(b.index)
        assert len(common) > 300
        bad = {}
        for c in [c for c in b.columns if c.startswith("d_")]:
            x, y = a.loc[common, c].to_numpy(float), b.loc[common, c].to_numpy(float)
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            if not same.all():
                i = np.where(~same)[0][:3]
                bad[c] = (int((~same).sum()), [(str(common[j]), x[j], y[j]) for j in i])
        assert not bad, f"подсмотр в дневных признаках при T={cut}: {bad}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
