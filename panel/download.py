"""Загрузка архива data.binance.vision по всем USDT-перпам, включая исчезнувшие (делистнутые).

Наборы:
  klines      monthly/klines/{S}/1h        свечи 1h (OHLCV, оборот, число сделок, покупки по рынку)
  funding     monthly/fundingRate/{S}      ставки funding (время, ставка)
  premium     monthly/premiumIndexKlines/{S}/1h   премия перпа к индексу, 1h
  metrics     daily/metrics/{S}            OI, L/S (счета, топ-трейдеры), taker L/S, шаг 5 мин (с 12.2021)
  dklines     daily/klines/{S}/1h          дневные файлы свечей для текущего месяца

Файлы за период с CLOSED_FROM идут в VAULT, а не в RAW. Каждый zip сверяется с .CHECKSUM (sha256).
Запуск: python -m panel.download klines funding premium [--workers 32] [--symbols BTCUSDT,ETHUSDT]
"""
import argparse, hashlib, json, os, re, sys, time, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from . import config as C

NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
SESSION = requests.Session()
SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64, max_retries=3))

DATASETS = {
    "klines":  ("data/futures/um/monthly/klines/{s}/1h/", r"-1h-(\d{4}-\d{2})\.zip$"),
    "funding": ("data/futures/um/monthly/fundingRate/{s}/", r"-fundingRate-(\d{4}-\d{2})\.zip$"),
    "premium": ("data/futures/um/monthly/premiumIndexKlines/{s}/1h/", r"-1h-(\d{4}-\d{2})\.zip$"),
    "metrics": ("data/futures/um/daily/metrics/{s}/", r"-metrics-(\d{4}-\d{2}-\d{2})\.zip$"),
    "dklines": ("data/futures/um/daily/klines/{s}/1h/", r"-1h-(\d{4}-\d{2}-\d{2})\.zip$"),
    "klines15": ("data/futures/um/monthly/klines/{s}/15m/", r"-15m-(\d{4}-\d{2})\.zip$"),
    "dklines15": ("data/futures/um/daily/klines/{s}/15m/", r"-15m-(\d{4}-\d{2}-\d{2})\.zip$"),
}


def s3_list(prefix, delimiter=None):
    """Все ключи (или общие префиксы) под prefix, с пагинацией."""
    out, marker = [], ""
    while True:
        params = {"prefix": prefix, "marker": marker}
        if delimiter:
            params["delimiter"] = delimiter
        for k in range(5):
            try:
                r = SESSION.get(C.S3_LIST, params=params, timeout=60)
                r.raise_for_status()
                break
            except Exception:
                if k == 4:
                    raise
                time.sleep(2 * (k + 1))
        root = ET.fromstring(r.content)
        if delimiter:
            items = [p.find(NS + "Prefix").text for p in root.findall(NS + "CommonPrefixes")]
        else:
            items = [c.find(NS + "Key").text for c in root.findall(NS + "Contents")]
        out += items
        if root.find(NS + "IsTruncated").text != "true":
            return out
        nm = root.find(NS + "NextMarker")
        marker = nm.text if nm is not None else items[-1]


def list_symbols(dataset="klines"):
    """USDT-перпы из архива (вместе с делистнутыми). Квартальные фьючерсы (с '_') и USDC-пары не берём."""
    pref = DATASETS[dataset][0].split("{s}")[0]
    syms = [p[len(pref):].strip("/") for p in s3_list(pref, "/")]
    return sorted(s for s in syms if s.endswith("USDT") and "_" not in s)


def _dest(dataset, sym, fname, period):
    closed = period >= C.CLOSED_FROM[: len(period)]   # "YYYY-MM" или "YYYY-MM-DD"
    base = C.VAULT if closed else C.RAW
    return os.path.join(base, dataset, sym, fname), closed


def _fetch(url, dest):
    tmp = dest + ".part"
    for k in range(6):
        try:
            r = SESSION.get(url, timeout=120)
            if r.status_code == 404:
                return "404"
            r.raise_for_status()
            data = r.content
            ck = SESSION.get(url + ".CHECKSUM", timeout=60)
            if ck.status_code == 200:
                want = ck.text.split()[0].strip().lower()
                if hashlib.sha256(data).hexdigest() != want:
                    raise IOError("checksum mismatch")
                ok = "ok"
            else:
                ok = "nochecksum"
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dest)
            return ok
        except Exception as e:  # сеть/прокси: повтор с паузой
            if k == 5:
                return "err:" + str(e)[:120]
            time.sleep(1.5 * (k + 1))


def plan(dataset, sym, start=C.START):
    pref, rx = DATASETS[dataset]
    pref = pref.format(s=sym)
    keys = [k for k in s3_list(pref) if k.endswith(".zip")]
    jobs = []
    for k in keys:
        m = re.search(rx, k)
        if not m:
            continue
        period = m.group(1)
        if period < start[: len(period)]:
            continue
        # месячные файлы за месяц, где начинается закрытый период, целиком в сейф (CLOSED_FROM = 1-е число)
        dest, closed = _dest(dataset, sym, os.path.basename(k), period)
        if dataset in ("dklines", "dklines15") and period < C.CLOSED_FROM:
            continue   # дневные свечи нужны только там, где ещё нет месячного файла (закрытый период)
        if not os.path.exists(dest):
            jobs.append((C.BASE + "/" + k, dest))
    return jobs


def run(datasets, symbols=None, workers=32, start=C.START):
    log_path = os.path.join(C.ROOT, "download_log.jsonl")
    os.makedirs(C.ROOT, exist_ok=True)
    for ds in datasets:
        syms = symbols or list_symbols(ds if ds in ("funding", "premium", "metrics") else "klines")
        t0 = time.time()
        with ThreadPoolExecutor(16) as ex:
            plans = list(ex.map(lambda s: plan(ds, s, start), syms))
        jobs = [j for p in plans for j in p]
        print(f"[{ds}] монет {len(syms)}, файлов к загрузке {len(jobs)} (план {time.time()-t0:.0f} c)", flush=True)
        stats, done = {}, 0
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(_fetch, u, d): (u, d) for u, d in jobs}
            with open(log_path, "a") as lg:
                for f in as_completed(futs):
                    st = f.result()
                    stats[st.split(":")[0]] = stats.get(st.split(":")[0], 0) + 1
                    done += 1
                    if st not in ("ok", "nochecksum"):
                        lg.write(json.dumps({"ds": ds, "url": futs[f][0], "status": st}) + "\n")
                    if done % 2000 == 0:
                        print(f"[{ds}] {done}/{len(jobs)} {stats} {time.time()-t0:.0f} c", flush=True)
        print(f"[{ds}] готово: {stats}, {time.time()-t0:.0f} c", flush=True)
        with open(os.path.join(C.ROOT, f"symbols_{ds}.json"), "w") as f:
            json.dump(syms, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", choices=list(DATASETS))
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--start", default=C.START)
    a = ap.parse_args()
    run(a.datasets, [s for s in a.symbols.split(",") if s] or None, a.workers, a.start)
