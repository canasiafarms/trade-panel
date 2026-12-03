"""Урезанная копия часовой панели для других веток (хранилище проекта: ≤ 500 МБ на файл, ~10 ГБ всего).
Строки: f_univ = 1. Колонки: ключи, close и выбранные группы f_* (без исходов y_*). По месяцам.
Запуск: python -m panel.export_slim OUT_DIR [--from 2021-01] [--cols f_c1h_,f_c4h_,...]"""
import argparse, glob, os
import duckdb
from . import config as C

DEFAULT_PREFIX = ("f_univ", "f_tradable", "f_tradfi", "f_btc_regime", "f_btc_struct", "f_struct_", "f_bos_", "f_atr",
                  "f_c1h_", "f_c4h_", "f_cD_", "f_liq_", "f_sw", "f_unswept", "f_rng_", "f_smt_", "f_relvol", "f_ret_",
                  "f_fund_last", "f_ls_acc", "f_oi_chg", "f_session", "f_hour", "f_dow", "f_pos")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--panel", default=C.PANEL)
    ap.add_argument("--start", default="2021-01")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.panel, "panel_20*.parquet")))
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'; SET threads=2")
    con.execute(f"CREATE VIEW p AS SELECT * FROM read_parquet({files!r}, union_by_name=true)")
    cols = [c for c in con.execute("DESCRIBE p").df()["column_name"] if c.startswith(DEFAULT_PREFIX)]
    os.makedirs(a.out, exist_ok=True)
    months = con.execute(f"SELECT DISTINCT strftime(make_timestamp(ts*1000), '%Y-%m') m FROM p ORDER BY 1").df()["m"]
    for m in months:
        if m < a.start:
            continue
        dst = os.path.join(a.out, f"slim_{m}.parquet")
        con.execute(f"COPY (SELECT sym, ts, close, {', '.join(cols)} FROM p WHERE f_univ = 1 AND "
                    f"strftime(make_timestamp(ts*1000), '%Y-%m') = '{m}' ORDER BY ts, sym) TO '{dst}.tmp' "
                    f"(FORMAT parquet, COMPRESSION zstd)")
        os.replace(dst + ".tmp", dst)
        print(m, os.path.getsize(dst) // 2**20, "МБ", flush=True)
    print("колонок", len(cols) + 3)


if __name__ == "__main__":
    main()
