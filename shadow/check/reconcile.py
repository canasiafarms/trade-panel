"""Сверка тени с бэктестом (условие штаба 05.12): shadow.run_day на исторической неделе с тестовым правилом REG2,
затем те же сигналы считаются ядром бэктеста (panel.custom.outcomes, 15m, вход по close бара решения) и, для лимиток,
независимой простой петлёй (второй код). Печать расхождений. python -m shadow.check.reconcile OUT_DIR"""
import hashlib, os, sys
import numpy as np, pandas as pd
from shadow import registry, run_day, store
from panel import custom

M15 = 900_000
F = os.path.join(os.path.dirname(__file__), "rule_reg2_test.py")
DAYS = pd.date_range("2026-11-09", "2026-11-15").strftime("%Y-%m-%d")


def limit_loop(P, t_dec, side, lim, stop, tgt, hz_h):
    """Второй код лимитки: касание лимита в барах (t_dec, t_dec+hz]; бар исполнения: стоп засчитывается, цель нет;
    дальше стоп/цель (одновременно = стоп, гэп за стоп — по open, гэп за цель — по цели), иначе выход по close последнего бара срока."""
    ts, o, h, l, c = P["ts"], P["o"], P["h"], P["l"], P["c"]
    j = int(np.searchsorted(ts, t_dec))
    end = j + int(hz_h * 4)
    e = next((k for k in range(j, end) if (l[k] <= lim if side == 1 else h[k] >= lim)), None)
    if e is None:
        return -6, np.nan
    en = min(o[e], lim) if side == 1 else max(o[e], lim)
    risk = abs(en - stop) / en
    if (l[e] <= stop if side == 1 else h[e] >= stop):
        return -3, (stop / en - 1) * side / risk
    for k in range(e + 1, end):
        hs = l[k] <= stop if side == 1 else h[k] >= stop
        ht = h[k] >= tgt if side == 1 else l[k] <= tgt
        if hs:
            px = o[k] if ((side == 1 and o[k] < stop) or (side == -1 and o[k] > stop)) else stop
            return (-2 if ht else -1), (px / en - 1) * side / risk
        if ht:
            return 1, (tgt / en - 1) * side / risk
    return 0, (c[end - 1] / en - 1) * side / risk


def main(out):
    registry.RULES = [dict(rule_id="reg2_test", file=F, sha256=hashlib.sha256(open(F, "rb").read()).hexdigest(),
                           frozen_utc="test", active_from=DAYS[0])]
    for d in DAYS:
        sys.argv = ["x", "--day", d, "--out", out, "--no-download", "--data-end", "2026-11-30"]
        run_day.main()
    _, _, rows = store.verify(os.path.join(out, "rows.csv"), run_day.ROW_COLS)
    _, _, outs = store.verify(os.path.join(out, "outcomes.csv"), run_day.OUT_COLS)
    s = pd.DataFrame([r for r in rows if r["row_type"] == "signal"])
    o = pd.DataFrame(outs)
    m = s.merge(o, on=["rule_id", "t_decision_ms", "sym", "side", "entry_type"])
    for c_ in ("t_decision_ms", "side"):
        m[c_] = m[c_].astype(np.int64)
    for c_ in ("stop_px", "tgt_px", "entry_px_x", "R_net", "R_gross", "horizon_h"):
        m[c_] = pd.to_numeric(m[c_], errors="coerce")
    mk = m[m.entry_type == "market"].copy()
    ev = pd.DataFrame(dict(sym=mk.sym, t_entry=mk.t_decision_ms, side=mk.side, stop_px=mk.stop_px, tgt_px=mk.tgt_px,
                           horizon_h=mk.horizon_h))
    P = {s_: custom.bar_path(s_, "15m") for s_ in mk.sym.unique()}
    ev["entry_px_given"] = [P[r.sym]["c"][np.searchsorted(P[r.sym]["ts"], r.t_entry) - 1] for r in ev.itertuples()]
    b = custom.outcomes(ev, fee_in=run_day.FT, fee_stop=run_day.FT, fee_tgt=run_day.FM, fee_time=run_day.FT, tf="15m")
    dm = np.abs(b.R_net.to_numpy() - mk.R_net.to_numpy())
    print(f"рынок: сделок {len(mk)}; |ΔR_net| max {np.nanmax(dm):.2e}; коды совпали {np.mean(b.exit_code.to_numpy() == mk.exit_code.astype(float).to_numpy()):.3f}")
    lm = m[m.entry_type == "limit"]
    bad = 0
    for r in lm.itertuples():
        Pp = custom.bar_path(r.sym, "15m")
        cd, G = limit_loop(Pp, r.t_decision_ms, r.side, r.entry_px_x, r.stop_px, r.tgt_px, r.horizon_h)
        ok = (int(r.exit_code) == cd) and (cd == -6 or abs(G - r.R_gross) < 1e-9)
        bad += not ok
        if not ok:
            print("лимит расхождение:", r.sym, r.t_decision_ms, r.exit_code, r.R_gross, "|", cd, G)
    print(f"лимит: сделок {len(lm)}; расхождений {bad}")


if __name__ == "__main__":
    main(sys.argv[1])
