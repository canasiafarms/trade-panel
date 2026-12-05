"""Продолжение дневной панели вперёд (тень): тот же код panel/daily.py (symbol_daily + market) по истории + сейф.

Зачем: свежие замеры записей с 01.12 (POS1: d_ls_acc; POS2: список монет d_univ100) — тем же кодом, что в панели.
Правила тени: замороженный код панели, только дозапись (файл дня пишется один раз и не перезаписывается),
исходы dy_* не пишутся (это будущее), строки только за полностью закрытые дни (24 часа у BTC).
Ошибки панели, найденные вторым кодом (d_age_d от первой строки, медиана d_ls_acc в 31.12.2021–18.01.2022), здесь
сознательно НЕ чинятся: продолжение должно совпадать с историей; починка — новой версией панели после недели 50.
Что пусто вперёд: d_prem (premium в сейф не грузится), d_fund_* у монет без funding в сейфе (месячный архив за декабрь
появится в январе), metrics — у монет, по которым дневной архив metrics скачан.

python -m shadow.daily_fwd [--out DIR] [--check]   (--check: сверка дня 30.11 с панелью)
"""
import argparse, glob, hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

from panel import config as C, daily as DA, features as FE

D = 86_400_000
OUT = "/mnt/project-files/shadow/daily_fwd"
VAULT_PARQ = os.path.join(C.PARQ, "_vault")
_orig_rd = FE._rd


def _rd_merged(path):
    """История + сейф (тот же формат). Только для этого процесса тени."""
    a = _orig_rd(path)
    vp = path.replace(C.PARQ + os.sep, VAULT_PARQ + os.sep, 1)
    b = _orig_rd(vp) if vp != path else None
    if a is None:
        return b
    if b is None or not len(b):
        return a
    m = pd.concat([a, b], ignore_index=True)
    return m.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True) if "ts" in m else m


def _one(sym):
    FE._rd = _rd_merged
    try:
        return DA.symbol_daily(sym, C.PARQ, closed_ms=2**62)
    except Exception as e:
        print("!", sym, repr(e)[:300], flush=True)
        return None


def build(syms=None, workers=4):
    syms = syms or sorted(os.path.basename(p)[:-8] for p in glob.glob(os.path.join(C.PARQ, "klines", "*.parquet")))
    with ProcessPoolExecutor(workers) as ex:
        frames = [f for f in ex.map(_one, syms, chunksize=8) if f is not None]
    df = pd.concat(frames, ignore_index=True)
    df = df[[c for c in df.columns if not c.startswith("dy_")]]
    return DA.market(df)


def last_full_day():
    k = pd.read_parquet(os.path.join(VAULT_PARQ, "klines", "BTCUSDT.parquet"), columns=["ts"])
    return int((k.ts.max() + 3_600_000) // D * D - D)       # последний день, у которого есть час 23:00


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    df = build()
    closed = int(pd.Timestamp(C.CLOSED_FROM, tz="UTC").value // 10**6)
    if a.check:
        p = pd.read_parquet(os.path.join(C.PANEL, "daily.parquet"))
        p = p[p.day == closed - D].set_index("sym")
        f = df[df.day == closed - D].set_index("sym")
        cols = [c for c in p.columns if c.startswith("d_") and c in f.columns]
        common = p.index.intersection(f.index)
        bad = {}
        for c in cols:
            x, y = p.loc[common, c].astype(float), f.loc[common, c].astype(float)
            ne = ~((x == y) | (x.isna() & y.isna()) | (np.abs(x - y) <= 1e-6 * np.maximum(1, np.abs(x))))
            if ne.any():
                bad[c] = int(ne.sum())
        print(f"сверка 30.11: монет {len(common)} (панель {len(p)}, продолжение {len(f)}), колонок {len(cols)}, "
              f"расхождений: {bad or 0}")
        return bad
    lf = last_full_day()
    os.makedirs(a.out, exist_ok=True)
    log = []
    for day in range(closed, lf + D, D):
        ds = pd.Timestamp(day, unit="ms", tz="UTC").strftime("%Y-%m-%d")
        path = os.path.join(a.out, f"{ds}.parquet")
        if os.path.exists(path):
            continue                                    # дозапись: готовый день не трогаем
        x = df[df.day == day].sort_values("sym").reset_index(drop=True)
        prev = df[(df.day == day - D) & (df.d_tradable == 1)]
        # полнота: у каждой монеты, торговавшейся вчера, есть сегодняшняя строка с 24 часами (иначе архив дня неполный)
        full = set(x.sym[x.d_hours == 24])
        miss = sorted(set(prev.sym) - full)
        if len(miss) > max(3, 0.01 * len(prev)):
            print(f"{ds}: неполный день, нет полных свечей у {len(miss)} из {len(prev)} монет (напр. {miss[:5]}) — не пишу")
            break
        x.to_parquet(path, index=False)
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        log.append(dict(written_utc=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), day=ds, rows=len(x),
                        univ100=int((x.d_univ100 == 1).sum()), missing=len(miss), ls_acc_rows=int(x.d_ls_acc.notna().sum()), sha256=h))
    lp = os.path.join(a.out, "write_log.csv")
    if log:
        pd.DataFrame(log).to_csv(lp, mode="a", header=not os.path.exists(lp), index=False)
    print(log or "новых дней нет")


if __name__ == "__main__":
    main()
