"""Запуск backtest.py движка «как в setups.parquet»: без эр, включённых после 30.11 (univ-v3 и ворота v0.5–v0.8 бумаги).
Код движка не меняется (хэш тот же): даты включения переносятся в 2100 год в загруженном config до старта, рабочие процессы
наследуют их через fork. Вызывается из shadow/engine_day.py с cwd = каталог движка, аргументы — как у backtest.py."""
import multiprocessing as mp, os, runpy, sys

LATE_ERAS = ("UNIVERSE_V3_FROM", "GATE_V05_FROM", "GATE_V06_FROM", "GATE_V07_FROM", "GATE_V08_FROM")

if __name__ == "__main__":
    here = os.getcwd()
    sys.path.insert(0, here)
    import config as C
    for k in LATE_ERAS:
        assert hasattr(C, k), k
        # дата включения в далёком будущем = эра не наступила (None не годится: у v0.7 None значит «макро-слой включён всегда»)
        setattr(C, k, "2100-01-01T00:00:00+00:00")
    mp.set_start_method("fork", force=True)
    sys.argv = ["backtest.py"] + sys.argv[1:]
    runpy.run_path(os.path.join(here, "backtest.py"), run_name="__main__")
