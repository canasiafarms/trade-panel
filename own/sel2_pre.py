"""SEL2 до исходов: признаки K6′ (K6а & K6б & топ-40 дня d−1 & mr_untradable пусто), n_ok′, u_prev, c14 (= K1+K2+K3+K4).
Восстановленный код таблицы out/sel2_conditions_pre.parquet (аудит S9): пересчитывает и сверяет с замороженной.
Исходы не читаются. Запуск: python3 -m own.sel2_pre [write]"""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
from . import common as K
from . import sel1_pre as S1

OUT = S1.OUT


def build():
    c1 = pd.read_parquet(f"{OUT}/sel1_conditions_pre.parquet")
    t = pq.read_table(f"{S1.SET}/setups", columns=["uid", "mr_untradable"]).to_pandas()
    m = c1.merge(t, on="uid", how="left")
    D = K.load_daily(["d_turnover_med30"])[["sym", "date", "u_main"]].copy()
    D["date"] = D.date + pd.Timedelta(days=1)                     # вселенная дня d действует на d+1
    m = m.merge(D.rename(columns={"sym": "symbol"}), on=["symbol", "date"], how="left")
    u_prev = m.u_main.fillna(0).astype(int).to_numpy() == 1
    ut = (m.mr_untradable.notna() & (m.mr_untradable.astype(str) == "")).to_numpy()
    k6p = m.K6a.to_numpy() & m.K6b.to_numpy() & u_prev & ut
    c14 = m[["K1", "K2", "K3", "K4"]].sum(axis=1).to_numpy()
    n_ok_p = c14 + m.K5.to_numpy().astype(int) + k6p.astype(int) + m.K7.to_numpy().astype(int)
    return pd.DataFrame({"uid": m.uid, "K6p": k6p, "c14": c14, "n_ok_p": n_ok_p, "u_prev": u_prev})


if __name__ == "__main__":
    X = build()
    F = pd.read_parquet(f"{OUT}/sel2_conditions_pre.parquet")
    J = F.merge(X, on="uid", suffixes=("_frozen", "_new"))
    print("rows", len(F), len(X), len(J))
    for c in ("K6p", "c14", "n_ok_p", "u_prev"):
        a, b = J[f"{c}_frozen"], J[f"{c}_new"]
        print(c, "agree", float((a.astype(float) == b.astype(float)).mean()))
