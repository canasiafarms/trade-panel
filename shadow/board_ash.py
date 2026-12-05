"""Доска, строка ash лонг в режиме «вверх» (штаб 05.12 19:35 UTC). Читает аудит, код печатает только Z.

Точки чтения — 150 / 300 / 451 день режима «вверх» (дни с контекстной строкой ash_long_up_v1 и rt30_prev = +1).
До точки код печатает только число таких дней. В точке N берутся первые N дней режима «вверх» (выборка фиксирована),
и только если у всех их сигналов исходы уже записаны; иначе — «ждать исходов».
- Б (главная): по дням UTC решения среднее R_net строк ash_long_up_v1 минус среднее R_net строк ash_long_up_ctrl_v1
  (исходы исполнителя тени outcomes.csv; неисполненная лимитка −6 и нет данных −7 в среднее не идут); день, где нет одной из сторон, пропускается.
  Z = t Ньюи–Уэста по дневным разницам, лаг = срок 7 дн. + 5 = 12.
- А (печатью, «как в записи» PH1 H3): по дням UTC среднее R_net движка (shadow/engine_outcomes/), Z против 0, тот же лаг.
Строки А и Б не складываются (правило доски §3).

python -m shadow.board_ash --point N
"""
import argparse, glob, os
import numpy as np, pandas as pd

from panel.factory import nw_t
from shadow import store
from shadow.run_day import ROW_COLS, OUT_COLS

ROOT = "/mnt/project-files/shadow"
POINTS = (150, 300, 451)
LAG = 12
R, C = "ash_long_up_v1", "ash_long_up_ctrl_v1"


def up_days():
    rows = pd.DataFrame(store.verify(os.path.join(ROOT, "rows.csv"), ROW_COLS)[2], columns=ROW_COLS)   # с проверкой цепочки
    x = rows[(rows.row_type == "context") & (rows.rule_id == R)]
    x = x[pd.to_numeric(x.rt30_prev, errors="coerce") == 1]
    return sorted(x.day_utc.unique()), rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--point", type=int, choices=POINTS); a = ap.parse_args()
    days, rows = up_days()
    nxt = next((p for p in POINTS if p > len(days)), None)
    if a.point is None or len(days) < a.point:
        print(f"дней режима «вверх»: {len(days)}; следующая точка чтения: {nxt}")
        return
    use = set(days[:a.point])
    sig = rows[(rows.row_type == "signal") & rows.rule_id.isin([R, C]) & rows.day_utc.isin(use)].copy()
    out = pd.DataFrame(store.verify(os.path.join(ROOT, "outcomes.csv"), OUT_COLS)[2], columns=OUT_COLS)
    k = ["rule_id", "t_decision_ms", "sym", "side"]
    m = sig.merge(out[k + ["exit_code", "R_net"]], on=k, how="left")
    if m.exit_code.isna().any():
        print(f"точка {a.point}: исходы записаны не у всех строк ({int(m.exit_code.isna().sum())} нет) — ждать исходов")
        return
    m["exit_code"] = m.exit_code.astype(float).astype(int); m["R_net"] = m.R_net.astype(float)
    m = m[~m.exit_code.isin([-6, -7]) & np.isfinite(m.R_net)]
    g = m.groupby(["day_utc", "rule_id"]).R_net.mean().unstack()
    g = g.dropna(subset=[c for c in (R, C) if c in g.columns]) if {R, C} <= set(g.columns) else g.iloc[0:0]
    zb = nw_t((g[R] - g[C]).to_numpy(), LAG) if len(g) > LAG + 1 else np.nan
    eo = [pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(ROOT, "engine_outcomes", "*.parquet")))
          if os.path.basename(p)[:10] in use]
    eo = pd.concat(eo, ignore_index=True) if eo else pd.DataFrame(columns=["t_signal", "R_net"])
    eo["R_net"] = pd.to_numeric(eo.R_net, errors="coerce")
    eo = eo[np.isfinite(eo.R_net)]
    ga = eo.groupby(pd.to_datetime(eo.t_signal.astype("int64"), unit="ms", utc=True).dt.strftime("%Y-%m-%d")).R_net.mean()
    za = nw_t(ga.to_numpy(), LAG) if len(ga) > LAG + 1 else np.nan
    print(f"точка {a.point}: Z_Б = {zb:.2f} (дней {len(g)}); Z_А (печать) = {za:.2f} (дней {len(ga)})")


if __name__ == "__main__":
    main()
