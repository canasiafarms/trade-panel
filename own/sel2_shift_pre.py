"""SEL2 до исходов (Fable 18r2 G1, G5): пересечение А″ с А″ при режиме, сдвинутом на 90/180 дней (K1 и голос B3 в K7),
и число единиц А″ без clarence. Только признаки, исходы не читаются.
Запуск: python3 -m own.sel2_shift_pre"""
import json
import numpy as np, pandas as pd
from . import sel1_pre as S1

OUT = S1.OUT


def a2(C, k6p):
    k = C[["K1", "K2", "K3", "K4"]].sum(axis=1)
    return (C.K5 & k6p & C.K7 & (k >= 3)).to_numpy()


def units(s, m):
    x = s[m]
    return set(zip(x.symbol, x.d, x.date))


def main():
    s = S1.load()
    sel2 = pd.read_parquet(f"{OUT}/sel2_conditions_pre.parquet", columns=["uid", "K6p"])
    s = s.merge(sel2, on="uid", how="left")
    assert s.K6p.notna().all()
    k6p = s.K6p.astype(bool).to_numpy()
    base_reg, base_b3 = S1.reg_side, S1.b3_vote
    C0, _ = S1.conditions(s)
    m0 = a2(C0, k6p)
    U0 = units(s, m0)
    res = {"A2_signals": int(m0.sum()), "A2_units": len(U0)}
    for sh in (90, 180):
        def rs(sh=sh):
            r = base_reg(); r.index = r.index + pd.Timedelta(days=sh); return r
        def b3(sh=sh):
            v = base_b3(); v.index = v.index + pd.Timedelta(days=sh); return v
        S1.reg_side, S1.b3_vote = rs, b3
        C, _ = S1.conditions(s)
        S1.reg_side, S1.b3_vote = base_reg, base_b3
        m = a2(C, k6p)
        U = units(s, m)
        res[f"shift{sh}"] = dict(units=len(U), overlap_units=len(U & U0),
                                 share_of_shifted_in_A2=round(len(U & U0) / max(len(U), 1), 3),
                                 share_of_A2_in_shifted=round(len(U & U0) / max(len(U0), 1), 3))
    nc = m0 & (s.strategy != "clarence").to_numpy()
    Unc = units(s, nc)
    per = S1.K.period_of(pd.Series(sorted(d for _, _, d in Unc)))
    res["no_clarence"] = dict(signals=int(nc.sum()), units=len(Unc),
                              P1=int((per == "P1").sum()), P2=int((per == "P2").sum()),
                              mde_R=round(3.84 * 1.7 / np.sqrt(len(Unc)), 3))
    json.dump(res, open(f"{OUT}/sel2_pre_shift.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
