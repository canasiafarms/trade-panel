"""Дневные закрытия BTCUSDT (фьючерс) с 01.12.2026 по вчера для метки фазы вперёд (forward_v1.py, решение штаба 04.12).
Закрытие дня = close последней 15m-свечи дня UTC (как в истории панели). Только BTC и только закрытия; исходы не читаются.
Запуск: python3 btc_fwd_closes.py <папка для zip> <closes.csv>"""
import io, os, sys, zipfile, urllib.request, urllib.error
import pandas as pd

URL = "https://data.binance.vision/data/futures/um/daily/klines/BTCUSDT/15m/BTCUSDT-15m-{d}.zip"


def close_of(d, folder):
    f = os.path.join(folder, f"BTCUSDT-15m-{d}.zip")
    if not os.path.exists(f):
        urllib.request.urlretrieve(URL.format(d=d), f)
    with zipfile.ZipFile(f) as z:
        raw = z.read(z.namelist()[0]).decode()
    lines = [x for x in raw.splitlines() if x and x[0].isdigit()]
    rows = [x.split(",") for x in lines]
    ot = sorted(int(r[0]) for r in rows)
    day0 = int(pd.Timestamp(d, tz="UTC").value // 10**6)
    assert len(ot) == 96 and ot[0] == day0 and ot[-1] == day0 + 95 * 900_000, f"{d}: не 96 свечей 15m"
    last = max(rows, key=lambda r: int(r[0]))
    return float(last[4])


def main(folder, out):
    os.makedirs(folder, exist_ok=True)
    assert abs(close_of("2026-11-30", folder) - 59586.7) < 0.05, "источник не совпал с историей (30.11)"
    yest = (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1))
    days = pd.date_range(pd.Timestamp("2026-12-01", tz="UTC"), yest).strftime("%Y-%m-%d")
    got = []
    for d in days:                       # архив дня публикуется с задержкой: пишем подряд идущие дни до первого 404
        try:
            got.append((d, close_of(d, folder)))
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            print(f"{d}: архива ещё нет (404), закрытия по {got[-1][0] if got else '—'}")
            break
    pd.DataFrame(got, columns=["date", "close"]).to_csv(out, index=False)
    print(out, len(got), "дн.")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
