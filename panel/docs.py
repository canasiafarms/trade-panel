"""Генерирует FEATURES.md: все колонки панели с описанием. Запуск: python -m panel.docs"""
import os
from . import features as FE, config as C, outcomes as OU

XS = {
    "f_btc_ret_1h/4h/24h/168h/720h": "лог-доходность BTC за окно (те же определения, что у монеты)",
    "f_btc_struct_4h / f_btc_struct_D": "структура HH/HL у BTC на 4h / D",
    "f_btc_bos_4h / f_btc_bos_D": "последний BOS у BTC на 4h / D",
    "f_btc_regime": "режим BTC D+4H: +1 обе структуры вверх, −1 обе вниз, 0 расходятся или диапазон (определение прошлых отчётов)",
    "f_smt_1h / f_smt_4h / f_smt_D": "SMT-дивергенция BTC/ETH (ICT) на закрытом баре ТФ: +1 ровно один из пары обновил лой 20 баров (бычья), −1 ровно один обновил хай, 0 нет",
    "f_btc_atr4h_pct": "ATR4h BTC / close",
    "f_rs_btc_168h/336h/720h": "сила против BTC: доходность монеты − доходность BTC за 7/14/30 дней",
    "f_beta_btc_720h": "бета 1h-доходностей монеты к BTC за 30 дней",
    "f_resid_168h": "доходность за 7 дней за вычетом беты × доходность BTC (остаток)",
    "f_br_up24": "ширина рынка: доля монет фильтра с ростом за 24 ч (если монет фильтра < 10 — по всем торгуемым старше 30 дней)",
    "f_br_ema50D": "доля монет выше EMA50 D (та же база)",
    "f_br_n / f_br_base_univ": "сколько монет в базе ширины / 1 = база — монеты фильтра",
    "f_xs_rank_ret168 / f_xs_rank_fund / f_xs_rank_rs336": "процентильный ранг монеты среди торгуемых в этот час: доходность 7 дн., funding, сила против BTC 14 дн.",
}


def main():
    import numpy as np
    # прогон на маленьком синтетическом наборе не нужен: DOC наполняется при импорте вызовом symbol_panel,
    # поэтому строим одну монету, если есть данные
    p = os.path.join(C.PARQ, "klines", "BTCUSDT.parquet")
    if os.path.exists(p):
        FE.symbol_panel("BTCUSDT")
    L = [f"# Колонки панели ({C.PANEL_VERSION})", "",
         "Строка = (sym, ts), ts — открытие часа (мс UTC). Признаки f_* — на закрытии часа, только прошлое. "
         "Исходы y_* — будущее, в признаки и отбор не идут.", "",
         "## Служебные", "", "| колонка | описание |", "|---|---|",
         "| sym, ts | монета, открытие часа |", "| close, qv | close и оборот часа, $ |",
         "| delisted | 1 = монета снята с торгов до 01.12.2026 |", "",
         "## Признаки монеты", "", "| колонка | описание |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in FE.DOC.items() if k.startswith("f_")]
    L += ["", "## Рынок (проход 2)", "", "| колонка | описание |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in XS.items()]
    L += ["", "## Исходы", "", OU.__doc__.strip(), "",
          f"Сетка: стоп {C.TB_STOPS_ATR} × ATR4h, цель {C.TB_TARGETS_R} R, срок {C.TB_HORIZONS_H} ч, стороны L и S — "
          f"{len(OU.tb_names())} вариантов.", "",
          "| колонка | описание |", "|---|---|",
          f"| y_fund_fallback | {FE.DOC.get('y_fund_fallback', '')} |"]
    from . import daily as DA
    if os.path.exists(p):
        DA.symbol_daily("BTCUSDT")
    L += ["", "## Дневная панель (data/panel/daily.parquet)", "",
          "Строка = (sym, day), day — открытие дня 00:00 UTC (мс). Признаки d_* — на закрытии дня. "
          "Исходы dy_* — будущее.", "", "| колонка | описание |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in DA.DDOC.items()]
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "FEATURES.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
