"""Второй проход SEL (штаб 05.12): сторона REG v1.0 по тексту (V5 = 0 до 12.2021). Только признаки, без исходов.
python3 -m own.sel_text_pre <out_dir> <asbuilt|text_full|text|text_v4min30>
text_full — основная: V5 = 0 до 12.2021 и все окна перцентиля полные (V4, V5 90 дней без пропусков; V7 365) — правило штаба 05.12 п. 1–2;
text — V5 = 0 до 01.12.2021 (буква 00-prereg «с 12.2021; раньше 0»), остальное как в reg_votes.csv;
text_v4min30 — то же и минимум окна перцентиля V4 30 дней вместо 60 (текст минимум не задаёт; так у второго кода).
Сигналы закрытого периода (t_decision ≥ 01.12.2026) удаляются из таблиц условий."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from own import sel1_pre as S1, sel2_pre as S2
SRC = "/mnt/project-files/reports/strategies-2026-12-03/out"
out, mode = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
V = pd.read_csv(mode[5:] if mode.startswith("file:") else f"{SRC}/reg_votes.csv", index_col=0, parse_dates=True)
if mode == "text_full":                   # основная строка (штаб 05.12): каждое окно перцентиля полное, без пропусков
    from own import reg
    _rp = reg._rank_pct
    reg._rank_pct = lambda s_, win, minp: _rp(s_, win, win)
    V = reg.votes().reindex(V.index)
    reg._rank_pct = _rp
elif mode.startswith("text_v4min"):       # описательно: минимум окна V4 (30 — как у второго кода)
    from own import reg
    _rp = reg._rank_pct
    mp = int(mode[len("text_v4min"):])
    reg._rank_pct = lambda s_, win, minp: _rp(s_, win, mp if win == 90 else minp)
    V = reg.votes().reindex(V.index)
    reg._rank_pct = _rp
if mode in ("text", "text_full") or mode.startswith("text_v4min"):
    V.loc[V.index < pd.Timestamp("2021-12-01"), "V5"] = 0
    V["S"] = V[["V1", "V2", "V3", "V4", "V5"]].sum(axis=1)
    V["side"] = np.where(V.S >= 2, 1, np.where(V.S <= -2, -1, 0))
    k = np.where(V.side == 1, V.V6 + V.V7, V.V7)
    V["budget"] = np.where(V.side == 0, 0.0, np.where(k == 0, 1.0, np.where(k == 1, 0.5, 0.0)))
V.to_csv(f"{out}/reg_votes.csv")
S1.OUT = out; S2.OUT = out
s = S1.load()
C, nulls = S1.conditions(s)
X = pd.concat([s[["uid", "symbol", "d", "date", "strategy", "run", "kind"]], C], axis=1)
X["per"] = S1.K.period_of(X.date); X["year"] = X.date.dt.year
n_closed = int((X.date >= pd.Timestamp("2026-12-01")).sum())
X = X[X.date < pd.Timestamp("2026-12-01")]
X.to_parquet(f"{out}/sel1_conditions_pre.parquet", index=False)
Y = S2.build()
Y.to_parquet(f"{out}/sel2_conditions_pre.parquet", index=False)
F1 = pd.read_parquet(f"{SRC}/sel1_conditions_pre.parquet"); F2 = pd.read_parquet(f"{SRC}/sel2_conditions_pre.parquet")
J1 = F1.merge(X, on="uid", suffixes=("_f", "_n")); J2 = F2.merge(Y, on="uid", suffixes=("_f", "_n"))
rep = dict(mode=mode, rows_frozen=(len(F1), len(F2)), rows_new=(len(X), len(Y)), closed_dropped=n_closed,
           side_days_changed=int((pd.read_csv(f"{SRC}/reg_votes.csv", index_col=0).side.to_numpy() != V.side.to_numpy()).sum()),
           diff={c: int((J1[c + "_f"] != J1[c + "_n"]).sum()) for c in ["K1", "K2", "K3", "K4", "K5", "K6", "K7", "n_ok", "A"]},
           diff2={c: int((J2[c + "_f"].astype(float) != J2[c + "_n"].astype(float)).sum()) for c in ["K6p", "c14", "n_ok_p", "u_prev"]})
json.dump(rep, open(f"{out}/pre_compare.json", "w"), ensure_ascii=False, indent=1, default=int)
print(rep)
