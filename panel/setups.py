"""Выкладка прогонов генераторов сетапов (движок paper, код зафиксирован хэшем) для ветки стратегий (RV1 и др.).

Вход: реестры backtest_registry.sqlite прогонов A (2021–2023) и B (2024–2026).
Выход (DURABLE/setups/):
  setups.parquet          — все записи реестра (real / rejected / shadow_rr / placebo / confluence) + производные поля;
  setups_snapshot.parquet — id + снимок панелей на момент решения (factory.enrich: f_* последнего закрытого часа,
                            d_* последнего закрытого дня); соединять по id. Пересобирается без перепрогона движка.
Запуск: python -m panel.setups RUN_A_DIR [RUN_B_DIR ...] --hash 72be0cf2a4a6
"""
import argparse, json, os, sqlite3, time
import numpy as np, pandas as pd
from . import config as C

FAMILY = {"ash": "level", "clarence": "level", "ob_nf_vgt2": "level", "ob_nf_vmax": "level", "storyline_v2": "level",
          "ict_fvg": "move", "ict_ote": "move", "pa_breakout": "move", "range": "move"}
FAMILY_RU = {"level": "от уровня", "move": "по движению"}


def load_registry(run_dir, tag):
    con = sqlite3.connect(os.path.join(run_dir, "backtest_registry.sqlite"))
    d = pd.read_sql("SELECT * FROM trades", con)
    con.close()
    d["run"] = tag
    return d


def derive(d, code_hash):
    d = d.copy()
    d["family"] = d["strategy"].map(FAMILY)
    d["family_ru"] = d["family"].map(FAMILY_RU)
    d["t_decision"] = d["t_signal"].astype("int64")        # закрытие сигнального 15m бара, мс UTC
    d["stop_original"] = d["stop"]
    d["R_net"] = d["R"]
    d["closed_by_stop"] = (d["exit_reason"] == "stop").astype(np.int8)
    d["stop_time"] = np.where(d["closed_by_stop"] == 1, d["exit_time"], np.nan)   # время бара, где сработал исходный стоп
    d["target1"] = [_target1(t, e, s_, dr) for t, e, s_, dr in zip(d["tps"], d["plan_entry"], d["stop"], d["direction"])]
    d["code_hash"] = code_hash
    return d


def _target1(tps, entry, stop, direction):
    """Первая цель в цене из строки tps ('1.1Rx0.1' — кратное R от плановой цены входа, '38275.1x0.5' — цена)."""
    try:
        first = str(tps).split(";")[0].split("x")[0]
        if first.endswith("R"):
            k = float(first[:-1])
            risk = abs(float(entry) - float(stop))
            return float(entry) + (k * risk if direction == "long" else -k * risk)
        return float(first)
    except (ValueError, TypeError):
        return np.nan


def snapshot(d):
    from . import factory as FX
    s = d[["id", "symbol", "t_decision"]].rename(columns={"symbol": "sym"})
    e = FX.enrich(s, t_col="t_decision", sym_col="sym")
    keep = ["id"] + [c for c in e.columns if c.startswith(("f_", "d_"))]
    return e[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="папки прогонов; метка = имя папки")
    ap.add_argument("--hash", required=True)
    ap.add_argument("--out", default=os.path.join(C.DURABLE, "setups"))
    ap.add_argument("--no-snapshot", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = pd.concat([load_registry(r, os.path.basename(r.rstrip("/"))) for r in a.runs], ignore_index=True, sort=False)
    d = derive(d, a.hash)
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].astype("string")
    d.to_parquet(os.path.join(a.out, "setups.parquet"), index=False)
    meta = dict(built_at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), code_hash=a.hash, runs=a.runs,
                rows=int(len(d)), by_kind=d["kind"].value_counts().to_dict(),
                by_strategy=d[d.kind == "real"]["strategy"].value_counts().to_dict(),
                panel_version=C.PANEL_VERSION)
    if not a.no_snapshot:
        sn = snapshot(d)
        sn.to_parquet(os.path.join(a.out, "setups_snapshot.parquet"), index=False)
        d = d.merge(sn[["id", "f_btc_regime"]].rename(columns={"f_btc_regime": "regime_d4h"}), on="id", how="left")
        d.to_parquet(os.path.join(a.out, "setups.parquet"), index=False)
        meta["snapshot_cols"] = int(sn.shape[1] - 1)
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(meta, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
