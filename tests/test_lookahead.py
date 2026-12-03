"""Тест на подсмотр будущего.

Для нескольких моментов T строим панель дважды: по полным данным и по данным, обрезанным на T
(свечи, премия и метрики с началом < T, funding с расчётом <= T). Все признаки f_* у строк с ts < T
обязаны совпасть до бита (NaN = NaN). Любое расхождение = признак использует данные после момента решения.

Дополнительно: исходы y_* в обрезанной панели у последних строк должны быть NaN или достигнуты
до T (цензура, а не экстраполяция).
Запуск: python -m pytest tests/test_lookahead.py -q   (нужны parquet в PANEL_TEST_PARQ или config.PARQ)
"""
import os, shutil, tempfile
import numpy as np, pandas as pd, pytest
from panel import config as C, build as B

SYMS = os.environ.get("LA_SYMS", "BTCUSDT,ETHUSDT,SOLUSDT,LUNAUSDT,DOGEUSDT").split(",")
CUTS = os.environ.get("LA_CUTS", "2022-05-10 13:00,2024-03-15 07:00,2026-06-01 00:00").split(",")
SRC = os.environ.get("PANEL_TEST_PARQ", C.PARQ)
H = 3_600_000


def _ms(s):
    return int(pd.Timestamp(s, tz="UTC").value // 10**6)


def _cut_parq(src, dst, T, syms):
    for ds in ("klines", "funding", "premium", "metrics"):
        os.makedirs(os.path.join(dst, ds), exist_ok=True)
        for s in syms:
            p = os.path.join(src, ds, f"{s}.parquet")
            if not os.path.exists(p):
                continue
            d = pd.read_parquet(p)
            d = d[d.ts <= T] if ds == "funding" else d[d.ts < T]
            if len(d):
                d.to_parquet(os.path.join(dst, ds, f"{s}.parquet"), index=False)


def _build(parq, panel, syms):
    res = B.pass1(syms, 2, parq, panel)
    B.pass2(panel)
    frames = [pd.read_parquet(os.path.join(panel, "sym", f"{s}.parquet")) for s, n, st in res if st == "ok"]
    df = pd.concat(frames, ignore_index=True)
    xs = pd.read_parquet(os.path.join(panel, "xs.parquet"))
    return df.merge(xs, on=["sym", "ts"], how="left")


@pytest.fixture(scope="module")
def full():
    tmp = tempfile.mkdtemp()
    syms = [s for s in SYMS if os.path.exists(os.path.join(SRC, "klines", f"{s}.parquet"))]
    yield _build(SRC, tmp, syms), syms
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.parametrize("cut", CUTS)
def test_no_lookahead(full, cut):
    F, syms = full
    T = _ms(cut)
    tmp = tempfile.mkdtemp()
    try:
        _cut_parq(SRC, os.path.join(tmp, "parq"), T, syms)
        live = [s for s in syms if os.path.exists(os.path.join(tmp, "parq", "klines", f"{s}.parquet"))]
        Cc = _build(os.path.join(tmp, "parq"), os.path.join(tmp, "panel"), live)
        a = F[F.ts < T].set_index(["sym", "ts"]).sort_index()
        b = Cc.set_index(["sym", "ts"]).sort_index()
        common = a.index.intersection(b.index)
        assert len(common) > 1000
        fcols = [c for c in b.columns if c.startswith("f_")]
        bad = {}
        for c in fcols:
            x, y = a.loc[common, c].to_numpy(float), b.loc[common, c].to_numpy(float)
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            if not same.all():
                i = np.where(~same)[0][:3]
                bad[c] = (int((~same).sum()), [(str(common[j]), x[j], y[j]) for j in i])
        assert not bad, f"подсмотр в признаках при T={cut}: {bad}"
        # цензура исходов: у строк, чьё окно 168ч не помещается до T, R либо NaN, либо выход до T
        last = b.reset_index()
        late = last[last.ts >= T - 168 * H]
        r = late["y_tb_L_s1_t15_h168"].to_numpy(float)
        code = late["y_tbc_L_s1_t15_h168"].to_numpy()
        assert np.all(np.isnan(r) | (code != 0)), "время-выход у цензурированных строк"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_outcome_cols_not_features():
    from panel import features as FE
    assert not [k for k in FE.DOC if k.startswith("f_") and "y_" in k]
