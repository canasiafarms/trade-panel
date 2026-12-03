Фон рынка — публичные данные, без ключей и входа в аккаунты.
Скачано: 2026-12-03 11:46:53 UTC (ETF all-data: 2026-12-03 ~11:47 UTC), на ноутбуке.

fng.csv — Fear & Greed Index (alternative.me)
  URL: https://api.alternative.me/fng/?limit=0&format=json  (сырой ответ: fng.json)
  Столбцы: date (UTC из timestamp, YYYY-MM-DD), value, classification
  Строк: 3224; 2018-02-01 .. 2026-12-03
  Пропуски в источнике: 2018-04-14..2018-04-16, 2024-10-26
  sha256: 33d9f75ee26188a2a7ddae3d42ca210fed414aa0bac0ee004064efc9d011eea1

stables.csv — общий объём стейблкоинов в обращении, USD (DefiLlama)
  URL: https://stablecoins.llama.fi/stablecoincharts/all  (сырой ответ: stables_all.json)
  Столбцы: date (UTC из поля date), total_usd = totalCirculatingUSD.peggedUSD (поле было во всех строках, суммирование не понадобилось)
  Строк: 3292; 2017-11-29 .. 2026-12-03, без пропусков дней
  Оговорка: последняя строка (2026-12-03) — текущий день, может быть неполной/обновиться.
  sha256: 831a06e3f27ba588dc2688257532167a0cdbb1b313e0c5da186ba72696d97591

etf_btc.csv — дневной чистый поток спотовых BTC ETF США, млн USD, столбец Total (Farside)
  URL: https://farside.co.uk/bitcoin-etf-flow-all-data/  (страница https://farside.co.uk/btc/ показывает только ~12 последних дней)
  Столбцы: date, total_musd (отрицательные значения в источнике записаны в скобках)
  Строк: 742; 2024-01-11 .. 2026-12-02 (только торговые дни; дни с «-» в Total пропущены)
  sha256: 023f536e70e096c80a1933b08b8ca7fcdeeef6e68cf9608336e5362abddb6779

etf_eth.csv — то же для спотовых ETH ETF США (Farside)
  URL: https://farside.co.uk/ethereum-etf-flow-all-data/
  Строк: 604; 2024-07-23 .. 2026-12-02
  sha256: a65b727a03db7476912f968f518935f1c8be2f1d60903f3d69f1184555eeb757
