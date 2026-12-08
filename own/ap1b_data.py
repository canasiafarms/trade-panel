"""AP1b, данные: 5m-бары USDT-M фьючерсов Binance из открытого архива data.binance.vision (monthly klines 5m).

    python3 -m own.ap1b_data download      # zip → /home/user/data5m/zips/{SYM}/ (сырьё только в контейнере)
    python3 -m own.ap1b_data build         # → /home/user/data5m/k5/{SYM}.parquet: ts, o, h, l, c, v (ts — открытие бара, мс UTC)
    python3 -m own.ap1b_data check         # сверка: 5m, собранные в 15m, против klines15 панели (o, h, l, c, v)

Монеты — все монеты событий AP1 (ap1_events.parquet, sha256 b1269b1d…). Месяцы 2021-01 … 2026-11: закрытый период
с 01.12.2026 не качается и не читается. Сырьё в хранилище проекта не пишется (занято 8.6 из 10 ГБ).
"""
import os, sys, io, zipfile, subprocess, json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np, pandas as pd

EV = "/mnt/project-files/sprint-2026-12-04/c/ap1_events.parquet"
K15 = "/mnt/project-files/data/panel/klines15"
ROOT = os.environ.get("AP1B_DATA", "/home/user/data5m")
URL = "https://data.binance.vision/data/futures/um/monthly/klines/{s}/5m/{s}-5m-{y}-{m:02d}.zip"
CLOSED = 1796083200000                      # 01.12.2026 00:00 UTC
M5, M15 = 300_000, 900_000
MONTHS = [(y, m) for y in range(2021, 2027) for m in range(1, 13) if (y, m) <= (2026, 11)]


def syms():
    return sorted(pd.read_parquet(EV, columns=["sym"]).sym.unique())


def _get(args):
    s, y, m = args
    d = os.path.join(ROOT, "zips", s)
    fn = os.path.join(d, f"{s}-5m-{y}-{m:02d}.zip")
    if os.path.exists(fn) or os.path.exists(fn + ".404"):
        return 0
    os.makedirs(d, exist_ok=True)
    for _ in range(4):
        r = subprocess.run(["curl", "-sS", "-o", fn + ".part", "-w", "%{http_code}", URL.format(s=s, y=y, m=m)],
                           capture_output=True, text=True)
        code = r.stdout.strip()
        if code == "200":
            os.replace(fn + ".part", fn)
            return 1
        if code == "404":
            open(fn + ".404", "w").close()
            if os.path.exists(fn + ".part"):
                os.remove(fn + ".part")
            return 0
    return -1


def download():
    jobs = [(s, y, m) for s in syms() for (y, m) in MONTHS]
    with ThreadPoolExecutor(8) as ex:
        r = list(ex.map(_get, jobs))
    print(json.dumps(dict(jobs=len(jobs), new=r.count(1), failed=r.count(-1))))


def _build(s):
    d = os.path.join(ROOT, "zips", s)
    parts, kinds = [], []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not f.endswith(".zip"):
            continue
        with zipfile.ZipFile(os.path.join(d, f)) as z:
            raw = z.read(z.namelist()[0]).decode()
        first = raw.split("\n", 1)[0]
        hdr = 0 if first.startswith("open_time") else None
        x = pd.read_csv(io.StringIO(raw), header=hdr, usecols=[0, 1, 2, 3, 4, 5])
        x.columns = ["ts", "o", "h", "l", "c", "v"]
        x["ts"] = x["ts"].astype("int64")
        us = bool(x.ts.iloc[0] > 10**14 or x.ts.iloc[-1] > 10**14)       # мкс: по первому и последнему бару файла
        if us:
            x["ts"] = x["ts"] // 1000
        kinds.append(dict(file=f, header=hdr == 0, us=us))
        parts.append(x)
    os.makedirs(os.path.join(ROOT, "kinds"), exist_ok=True)
    pd.DataFrame(kinds).to_csv(os.path.join(ROOT, "kinds", f"{s}.csv"), index=False)
    if not parts:
        return s, 0
    k = pd.concat(parts).astype({"ts": "int64"})
    k = k[k.ts < CLOSED].sort_values("ts").drop_duplicates("ts")
    k = k[k.ts % M5 == 0]
    os.makedirs(os.path.join(ROOT, "k5"), exist_ok=True)
    k.to_parquet(os.path.join(ROOT, "k5", f"{s}.parquet"), index=False)
    return s, len(k)


def build():
    with ProcessPoolExecutor(4) as ex:
        r = list(ex.map(_build, syms()))
    print(json.dumps(dict(coins=len(r), empty=[s for s, n in r if n == 0], bars=int(sum(n for _, n in r)))))


def load5(s):
    k = pd.read_parquet(os.path.join(ROOT, "k5", f"{s}.parquet"))
    assert (k.ts < CLOSED).all()
    return k


def _check(s):
    k5 = load5(s)
    k5["g"] = k5.ts // M15 * M15
    a = k5.groupby("g").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"), n=("o", "size"))
    a = a[a.n == 3]
    k15 = pd.read_parquet(os.path.join(K15, f"{s}.parquet"), columns=["ts", "o", "h", "l", "c", "v"]).drop_duplicates("ts").set_index("ts")
    j = a.join(k15, rsuffix="_15", how="inner")
    if not len(j):
        return dict(sym=s, n=0)
    out = dict(sym=s, n=int(len(j)), n15=int(len(k15)), n5_full=int(len(a)))
    for c in "ohlc":
        out[f"eq_{c}"] = float(np.isclose(j[c], j[c + "_15"], rtol=1e-9, atol=0).mean())
    out["eq_v"] = float(np.isclose(j.v, j.v_15, rtol=1e-6).mean())
    return out


def check():
    with ProcessPoolExecutor(4) as ex:
        r = pd.DataFrame(list(ex.map(_check, syms())))
    os.makedirs(os.path.join(ROOT, "check"), exist_ok=True)
    r.to_csv(os.path.join(ROOT, "check", "k5_vs_k15.csv"), index=False)
    cols = [c for c in r.columns if c.startswith("eq_")]
    print(r[cols].describe().loc[["mean", "min"]].round(5).to_string())
    print("бары сверки:", int(r.n.sum()), "; монет с долей совпадения close < 0.999:", int((r.eq_c < 0.999).sum()))


if __name__ == "__main__":
    {"download": download, "build": build, "check": check}[sys.argv[1]]()
