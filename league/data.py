"""Рыночные данные для лиги. Два источника с одинаковым интерфейсом:

  RestSource   — Binance USDT-M REST (живые данные; работает с ПК, из облака отвечает 451).
  VisionSource — архив data.binance.vision (публичный, с задержкой T+1; для счёта исходов и проверки механики).

Все таблицы: индекс-колонка ts (мс UTC, время ОТКРЫТИЯ бара), только закрытые бары, если явно не сказано иное.
klines: ts, o, h, l, c, v, qv (оборот USDT), tbq (покупки по рынку, USDT)
metrics: ts (5 мин), oi_usd, ls_top_pos, ls_top_acc, ls_all, taker_ls
funding: ts (время начисления), rate
"""
import io, os, time, zipfile, datetime as dt
import numpy as np
import pandas as pd
import requests
from . import config as C

MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
KCOLS = ["ts", "o", "h", "l", "c", "v", "close_time", "qv", "n", "tbv", "tbq", "ign"]

_S = requests.Session()
_S.mount("https://", requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=2))


def _get(url, params=None, timeout=30, tries=4):
    for k in range(tries):
        try:
            r = _S.get(url, params=params, timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code in (418, 429):
                time.sleep(5 * (k + 1))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))
    return None


def _kframe(rows):
    df = pd.DataFrame(rows, columns=KCOLS[: len(rows[0])] if rows else KCOLS)
    if not len(df):
        return pd.DataFrame(columns=["ts", "o", "h", "l", "c", "v", "qv", "tbq"])
    df = df[["ts", "o", "h", "l", "c", "v", "qv", "tbq"]].copy()
    df["ts"] = df["ts"].astype("int64")
    for k in ["o", "h", "l", "c", "v", "qv", "tbq"]:
        df[k] = df[k].astype(float)
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def closed_only(df, interval, now_ms):
    """Отрезать незакрытый бар: бар закрыт, если ts + длина <= now."""
    if not len(df):
        return df
    return df[df["ts"] + MS[interval] <= now_ms].reset_index(drop=True)


class RestSource:
    name = "rest"
    F = "https://fapi.binance.com"

    def klines(self, sym, interval, start_ms, end_ms):
        out, t = [], int(start_ms)
        while t < end_ms:
            r = _get(self.F + "/fapi/v1/klines", {"symbol": sym, "interval": interval, "startTime": t,
                                                 "endTime": int(end_ms) - 1, "limit": 1500})
            rows = r.json() if r is not None else []
            if not rows:
                break
            out += rows
            nt = int(rows[-1][0]) + MS[interval]
            if nt <= t:
                break
            t = nt
            if len(rows) < 1500:
                break
        return _kframe(out)

    def funding(self, sym, start_ms, end_ms):
        r = _get(self.F + "/fapi/v1/fundingRate", {"symbol": sym, "startTime": int(start_ms), "endTime": int(end_ms),
                                                  "limit": 1000})
        rows = r.json() if r is not None else []
        df = pd.DataFrame([(int(x["fundingTime"]), float(x["fundingRate"])) for x in rows], columns=["ts", "rate"])
        return df.sort_values("ts").reset_index(drop=True)

    def metrics(self, sym, start_ms, end_ms):
        """OI, L/S, тейкеры с шагом 1h (REST хранит ~30 дней)."""
        def hist(path, field, name):
            r = _get(self.F + path, {"symbol": sym, "period": "1h", "limit": 500,
                                     "startTime": int(max(start_ms, end_ms - 29 * 86_400_000)), "endTime": int(end_ms)})
            rows = r.json() if r is not None else []
            if not isinstance(rows, list) or not rows:
                return pd.DataFrame(columns=["ts", name])
            return pd.DataFrame([(int(x["timestamp"]), float(x[field])) for x in rows], columns=["ts", name])
        parts = [hist("/futures/data/openInterestHist", "sumOpenInterestValue", "oi_usd"),
                 hist("/futures/data/topLongShortPositionRatio", "longShortRatio", "ls_top_pos"),
                 hist("/futures/data/topLongShortAccountRatio", "longShortRatio", "ls_top_acc"),
                 hist("/futures/data/globalLongShortAccountRatio", "longShortRatio", "ls_all"),
                 hist("/futures/data/takerlongshortRatio", "buySellRatio", "taker_ls")]
        df = parts[0]
        for p in parts[1:]:
            df = df.merge(p, on="ts", how="outer")
        return df.sort_values("ts").reset_index(drop=True)

    def exchange_symbols(self):
        r = _get(self.F + "/fapi/v1/exchangeInfo")
        info = r.json()["symbols"]
        return {s["symbol"]: int(s.get("onboardDate", 0)) for s in info
                if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING"}


class VisionSource:
    """Архив data.binance.vision. Свечи — дневные файлы (есть со следующего дня), funding — месячные файлы
    (есть после конца месяца; внутри текущего месяца funding неизвестен -> пусто, счёт ставит 0.01%/8ч с пометкой)."""
    name = "vision"
    B = "https://data.binance.vision/data/futures/um"

    def __init__(self, cache=C.CACHE):
        self.cache = cache

    def exchange_symbols(self):
        """USDT-перпы из листинга архива (дневные свечи), без даты листинга (возраст считает universe по свечам)."""
        import xml.etree.ElementTree as ET
        ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
        pref, out, marker = "data/futures/um/daily/klines/", [], ""
        while True:
            r = _get("https://s3-ap-northeast-1.amazonaws.com/data.binance.vision",
                     {"prefix": pref, "delimiter": "/", "marker": marker}, timeout=60)
            root = ET.fromstring(r.content)
            items = [p.find(ns + "Prefix").text[len(pref):].strip("/") for p in root.findall(ns + "CommonPrefixes")]
            out += items
            if root.find(ns + "IsTruncated").text != "true" or not items:
                break
            nm = root.find(ns + "NextMarker")
            marker = nm.text if nm is not None else pref + items[-1] + "/"
        return {s: 0 for s in out if s.endswith("USDT") and "_" not in s}

    def _zip(self, rel):
        path = os.path.join(self.cache, rel)
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
        if os.path.exists(path + ".404"):
            return None
        r = _get(self.B + "/" + rel, timeout=60)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if r is None:
            open(path + ".404", "w").close()
            return None
        with open(path, "wb") as f:
            f.write(r.content)
        return r.content

    @staticmethod
    def _csv(data):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            raw = z.read(z.namelist()[0]).decode()
        first = raw.split("\n", 1)[0]
        has_header = not first.split(",")[0].strip().lstrip("-").isdigit()
        return pd.read_csv(io.StringIO(raw), header=0 if has_header else None)

    @staticmethod
    def _days(start_ms, end_ms):
        d0 = dt.datetime.fromtimestamp(start_ms / 1000, dt.timezone.utc).date()
        d1 = dt.datetime.fromtimestamp((end_ms - 1) / 1000, dt.timezone.utc).date()
        return [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]

    def klines(self, sym, interval, start_ms, end_ms):
        frames = []
        days = self._days(start_ms, end_ms)
        # прошлые полные месяцы — месячными файлами (меньше запросов), текущий — дневными
        today = dt.datetime.now(dt.timezone.utc).date()
        months = sorted({(d.year, d.month) for d in days})
        for (y, m) in months:
            md = [d for d in days if (d.year, d.month) == (y, m)]
            month_done = (dt.date(y, m, 28) + dt.timedelta(days=4)).replace(day=1) <= today - dt.timedelta(days=2)
            data = None
            if month_done and len(md) > 3:
                data = self._zip(f"monthly/klines/{sym}/{interval}/{sym}-{interval}-{y}-{m:02d}.zip")
            if data is not None:
                frames.append(self._csv(data))
                continue
            for d in md:
                data = self._zip(f"daily/klines/{sym}/{interval}/{sym}-{interval}-{d.isoformat()}.zip")
                if data is not None:
                    frames.append(self._csv(data))
        if not frames:
            return _kframe([])
        rows = []
        for f in frames:
            f = f.iloc[:, :12]
            f.columns = KCOLS[: f.shape[1]]
            rows.append(f)
        df = pd.concat(rows, ignore_index=True)
        df = _kframe(df.values.tolist())
        return df[(df.ts >= start_ms) & (df.ts < end_ms)].reset_index(drop=True)

    def funding(self, sym, start_ms, end_ms):
        frames = []
        for (y, m) in sorted({(d.year, d.month) for d in self._days(start_ms, end_ms)}):
            data = self._zip(f"monthly/fundingRate/{sym}/{sym}-fundingRate-{y}-{m:02d}.zip")
            if data is not None:
                f = self._csv(data)
                frames.append(pd.DataFrame({"ts": f.iloc[:, 0].astype("int64"), "rate": f.iloc[:, 2].astype(float)}))
        if not frames:
            return pd.DataFrame(columns=["ts", "rate"])
        df = pd.concat(frames).drop_duplicates("ts").sort_values("ts")
        return df[(df.ts >= start_ms) & (df.ts < end_ms)].reset_index(drop=True)

    def metrics(self, sym, start_ms, end_ms):
        frames = []
        for d in self._days(start_ms, end_ms):
            data = self._zip(f"daily/metrics/{sym}/{sym}-metrics-{d.isoformat()}.zip")
            if data is None:
                continue
            f = self._csv(data)
            ts = pd.to_datetime(f["create_time"], utc=True).dt.as_unit("ms").astype("int64")
            frames.append(pd.DataFrame({"ts": ts, "oi_usd": f["sum_open_interest_value"].astype(float),
                                        "ls_top_pos": f["sum_toptrader_long_short_ratio"].astype(float),
                                        "ls_top_acc": f["count_toptrader_long_short_ratio"].astype(float),
                                        "ls_all": f["count_long_short_ratio"].astype(float),
                                        "taker_ls": f["sum_taker_long_short_vol_ratio"].astype(float)}))
        if not frames:
            return pd.DataFrame(columns=["ts", "oi_usd", "ls_top_pos", "ls_top_acc", "ls_all", "taker_ls"])
        # в архиве шаг неровный (5 мин с пропусками); снимок берёт последнее значение на момент (asof)
        df = pd.concat(frames).drop_duplicates("ts").sort_values("ts")
        return df[(df.ts >= start_ms) & (df.ts < end_ms)].reset_index(drop=True)


def get_source(name):
    return RestSource() if name == "rest" else VisionSource()


def to_ms(t):
    t = pd.Timestamp(t)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return int(t.value // 1_000_000)


def ms_to_iso(ms):
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
