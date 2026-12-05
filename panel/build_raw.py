"""zip из архива -> parquet по монетам. Открытый период: RAW -> PARQ; сейф: VAULT -> PARQ/_vault.

Свечи: ts (мс, открытие часа), o h l c v qv n tbv tbq. Funding: ts (мс, момент расчёта), rate, interval_h.
Премия: ts, prem (close премии за час). Метрики (5 мин) -> по часам: последнее значение, ИЗВЕСТНОЕ до ts + 1h
(метка + 10 мин < ts + 1h), taker L/S — среднее этих снимков.
Запуск: python -m panel.build_raw klines funding premium metrics [--vault]
"""
import argparse, glob, io, os, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from . import config as C

H = 3_600_000
KNOWN_LAG_MS = 10 * 60_000
KCOLS = ["ts", "o", "h", "l", "c", "v", "ct", "qv", "n", "tbv", "tbq", "ig"]


def _read_csv(zpath, names=None):
    with zipfile.ZipFile(zpath) as z:
        raw = z.read(z.namelist()[0])
    first = raw.split(b"\n", 1)[0]
    has_header = any(ch.isalpha() for ch in first.decode(errors="ignore").replace("e-", "").replace("E-", ""))
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)
    if names is not None:
        df = df.iloc[:, : len(names)]
        df.columns = names[: df.shape[1]]
    return df


def _ms(x):
    x = pd.to_numeric(x, errors="coerce").astype("float64")
    # в части архивов Binance время в микросекундах
    return np.where(x > 1e14, x // 1000, x).astype("int64")


def klines(files, prem=False):
    if not files:
        return None
    parts = []
    for f in files:
        try:
            parts.append(_read_csv(f, KCOLS))
        except Exception as e:
            print("! bad", f, e, file=sys.stderr)
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = _ms(df["ts"])
    df = df.drop_duplicates("ts", keep="last").sort_values("ts")
    if prem:
        return pd.DataFrame({"ts": df["ts"].to_numpy(), "prem": df["c"].astype("float64").to_numpy()})
    out = df[["ts", "o", "h", "l", "c", "v", "qv", "n", "tbv", "tbq"]].copy()
    for c in ["o", "h", "l", "c", "v", "qv", "tbv", "tbq"]:
        out[c] = out[c].astype("float64")
    out["n"] = pd.to_numeric(out["n"], errors="coerce").fillna(0).astype("int64")
    return out.reset_index(drop=True)


def funding(files):
    if not files:
        return None
    parts = []
    for f in files:
        d = _read_csv(f)
        d.columns = [str(c).strip() for c in d.columns]
        if "calc_time" not in d.columns:   # без заголовка: calc_time, funding_interval_hours, last_funding_rate
            d = d.iloc[:, :3]
            d.columns = ["calc_time", "funding_interval_hours", "last_funding_rate"]
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    out = pd.DataFrame({"ts": _ms(d["calc_time"]),
                        "rate": pd.to_numeric(d["last_funding_rate"], errors="coerce").astype("float64"),
                        "interval_h": pd.to_numeric(d.get("funding_interval_hours", 8), errors="coerce")})
    # время расчёта у Binance бывает с хвостом миллисекунд; округляем к ближайшей минуте
    out["ts"] = (out["ts"] + 30_000) // 60_000 * 60_000
    return out.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)


def metrics(files):
    if not files:
        return None
    parts = []
    for f in files:
        try:
            parts.append(_read_csv(f))
        except Exception as e:
            print("! bad", f, e, file=sys.stderr)
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    t = pd.to_datetime(d["create_time"], utc=True, errors="coerce")
    d, t = d[t.notna()], t[t.notna()]
    # pandas 3: единица datetime бывает us/s, поэтому явный перевод в мс (иначе // 10**6 давал секунды и 45 строк на монету)
    d = d.assign(t=t.dt.as_unit("ms").astype("int64")).sort_values("t").drop_duplicates("t", keep="last")
    # Метка времени в архиве метрик — момент снимка ИЛИ начало 5-мин окна (снимок на +5 мин); конвенция менялась
    # (paper/data.py, проверено 24.11.2026). Плюс 5 мин на публикацию. Консервативно: значение известно через 10 мин
    # после метки, и в час ts попадают только снимки, известные до ts + 1h.
    d["hour"] = (d["t"] + KNOWN_LAG_MS) // H * H
    num = ["sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
           "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]
    for c in num:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    g = d.groupby("hour")
    out = pd.DataFrame({
        "ts": g["hour"].first().to_numpy(),
        "oi": g["sum_open_interest"].last().to_numpy(),
        "oi_usd": g["sum_open_interest_value"].last().to_numpy(),
        "ls_top_acc": g["count_toptrader_long_short_ratio"].last().to_numpy(),
        "ls_top_pos": g["sum_toptrader_long_short_ratio"].last().to_numpy(),
        "ls_acc": g["count_long_short_ratio"].last().to_numpy(),
        "taker_ls": g["sum_taker_long_short_vol_ratio"].mean().to_numpy(),
        "m_n": g["t"].count().to_numpy(),
    })
    return out


def one(args):
    ds, sym, src, dst = args
    sub = {"klines": "klines", "dklines": "dklines", "funding": "funding", "premium": "premium", "metrics": "metrics",
           "klines15": "klines15", "dklines15": "dklines15"}[ds]
    files = sorted(glob.glob(os.path.join(src, sub, sym, "*.zip")))
    if ds == "klines" and src == C.VAULT:   # в сейфе дневные свечи текущего месяца + месячные
        files += sorted(glob.glob(os.path.join(src, "dklines", sym, "*.zip")))
    if ds == "klines15" and src == C.VAULT:
        files += sorted(glob.glob(os.path.join(src, "dklines15", sym, "*.zip")))
    f = {"klines": klines, "klines15": klines, "premium": lambda x: klines(x, prem=True), "funding": funding, "metrics": metrics}[ds]
    df = f(files)
    if df is None or not len(df):
        return sym, 0
    if src == C.RAW:   # страховка: в открытый parquet ничего из закрытого периода
        df = df[df["ts"] < int(pd.Timestamp(C.CLOSED_FROM, tz="UTC").value // 10**6)]
    os.makedirs(os.path.join(dst, ds), exist_ok=True)
    df.to_parquet(os.path.join(dst, ds, f"{sym}.parquet"), index=False, compression="zstd")
    return sym, len(df)


def run(datasets, vault=False, workers=4):
    src = C.VAULT if vault else C.RAW
    dst = os.path.join(C.PARQ, "_vault") if vault else C.PARQ
    for ds in datasets:
        dirs = [os.path.join(src, ds)] + ([os.path.join(src, "d" + ds)] if vault and ds in ("klines", "klines15") else [])
        syms = sorted({x for d in dirs if os.path.isdir(d) for x in os.listdir(d)})
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(one, [(ds, s, src, dst) for s in syms], chunksize=4))
        print(f"[{ds}] монет {len(res)}, строк {sum(r[1] for r in res):,}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--vault", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.datasets, a.vault, a.workers)
