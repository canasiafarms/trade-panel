Фон рынка — публичные данные, без ключей и входа в аккаунты.
Скачано: 2026-12-03 11:46:53 UTC (ETF all-data: 2026-12-03 ~11:47 UTC), на ноутбуке.

fng.csv — Fear & Greed Index (alternative.me)
  URL: https://api.alternative.me/fng/?limit=0&format=json  (сырой ответ: fng.json)
  Столбцы: date (UTC из timestamp, YYYY-MM-DD), value, classification
  Строк: 3224; 2018-02-01 .. 2026-12-03
  Пропуски в источнике: 2018-04-14..2018-04-16, 2024-10-26
  sha256: bf7045388fb05056da68faae381dae786e7126935e26f07876daba64ec0b59c8

stables.csv — общий объём стейблкоинов в обращении, USD (DefiLlama)
  URL: https://stablecoins.llama.fi/stablecoincharts/all  (сырой ответ: stables_all.json)
  Столбцы: date (UTC из поля date), total_usd = totalCirculatingUSD.peggedUSD (поле было во всех строках, суммирование не понадобилось)
  Строк: 3292; 2017-11-29 .. 2026-12-03, без пропусков дней
  Оговорка: последняя строка (2026-12-03) — текущий день, может быть неполной/обновиться.
  sha256: 97b83b9b61a191427917d7038ab584ea27b396c2a2f95567b24dd8eb5a9de99f

etf_btc.csv — дневной чистый поток спотовых BTC ETF США, млн USD, столбец Total (Farside)
  URL: https://farside.co.uk/bitcoin-etf-flow-all-data/  (страница https://farside.co.uk/btc/ показывает только ~12 последних дней)
  Столбцы: date, total_musd (отрицательные значения в источнике записаны в скобках)
  Строк: 742; 2024-01-11 .. 2026-12-02 (только торговые дни; дни с «-» в Total пропущены)
  sha256: 8b56ade1bc768283b343251b5b90464f4ec2e5ca08f8562df622fdb8bfbb8c17

etf_eth.csv — то же для спотовых ETH ETF США (Farside)
  URL: https://farside.co.uk/ethereum-etf-flow-all-data/
  Строк: 604; 2024-07-23 .. 2026-12-02
  sha256: b64f96e755a5c6f5fdda6e357b689085b8a99d8d18104a6d5eff94a8b8e5fb23

Хэши sha256 — для CSV с окончаниями строк LF (как в репозитории).
