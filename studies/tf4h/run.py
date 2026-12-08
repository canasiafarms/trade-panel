"""Запуск TF4H.
  python -m studies.tf4h.run geometry --out DIR          # шаги до исходов §9 (без исходов)
  python -m studies.tf4h.run outcomes --out DIR --prereg FILE --sha SHA256   # только после заморозки
  python -m studies.tf4h.run report --out DIR
"""
import argparse, hashlib, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from studies.tf4h import tf4h as T     # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cmd_geometry(out):
    os.makedirs(out, exist_ok=True)
    s = T.load_signals()
    log("signals", len(s))
    ev, members = T.merge_events(s)
    log("events", len(ev))
    members.to_parquet(os.path.join(out, "members.parquet"))
    geo = T.geometry(ev, log=log)
    geo.to_parquet(os.path.join(out, "geometry.parquet"))
    summ = {}
    for per, g in geo.groupby("period"):
        st = g.status.value_counts().to_dict()
        ok = g[g.status == "ok"]
        summ[per] = dict(events=int(len(g)), status={k: int(v) for k, v in st.items()},
                         clamped3_share=float(ok.clamped3.mean()) if len(ok) else None,
                         d_bins={b: float(((ok.d >= lo) & (ok.d < hi)).mean()) for b, lo, hi in
                                 (("=3%", 0, 0.0300001), ("3-5%", 0.0300001, 0.05), ("5-8%", 0.05, 0.0800001))},
                         d_median=float(ok.d.median()) if len(ok) else None,
                         cost_R_round_median=float((0.0014 / ok.d).median()) if len(ok) else None,
                         notional_to_depo_median_at_1pct=float((0.01 / ok.d).median()) if len(ok) else None,
                         by_module_first={k: int(v) for k, v in ok.strat_first.value_counts().items()},
                         stop_gt8_by_module={k: int(v) for k, v in g[g.status == "stop_gt_8"].strat_first.value_counts().items()})
    # О4: по модулю (ранний сигнал события) и стороне — доля подтверждений и (close(B) − L)/ATR4h
    base = geo[geo.status.isin(["ok", "no_confirm", "stop_gt_8"])]
    t = base.groupby(["period", "strat_first", "side"]).agg(
        n=("status", "size"), confirm=("status", lambda x: float((x != "no_confirm").mean())),
        q10=("closeL_atr", lambda x: float(x.quantile(0.1))), q50=("closeL_atr", "median"),
        q90=("closeL_atr", lambda x: float(x.quantile(0.9)))).reset_index()
    t.to_csv(os.path.join(out, "confirm_by_module.csv"), index=False)
    t["flag_stop_rule"] = (t.confirm > 0.95) | (t.confirm < 0.05)
    summ["confirm_by_module"] = t.to_dict("records")
    json.dump(summ, open(os.path.join(out, "geometry_summary.json"), "w"), ensure_ascii=False, indent=1)
    log(json.dumps(summ, ensure_ascii=False, indent=1))


def cmd_outcomes(out, prereg, sha):
    h = hashlib.sha256(open(prereg, "rb").read()).hexdigest()
    assert h == sha, f"запись изменилась после заморозки: {h} != {sha}"
    assert "заморожено" in open(prereg, encoding="utf-8").read().lower(), "запись не заморожена"
    geo = pd.read_parquet(os.path.join(out, "geometry.parquet"))
    res, rnd = T.outcomes(geo, log=log)
    res = T.dedupe(res)
    members = pd.read_parquet(os.path.join(out, "members.parquet"))
    res = T.u15_row(members, res)
    res.to_parquet(os.path.join(out, "events_outcomes.parquet"))
    rnd.to_parquet(os.path.join(out, "random.parquet"))
    json.dump(dict(prereg=prereg, sha256=sha, utc=pd.Timestamp.utcnow().isoformat()),
              open(os.path.join(out, "run_meta.json"), "w"))
    log("done", len(res), int(res.taken.sum()), len(rnd))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["geometry", "outcomes"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--prereg")
    ap.add_argument("--sha")
    a = ap.parse_args()
    if a.cmd == "geometry":
        cmd_geometry(a.out)
    else:
        cmd_outcomes(a.out, a.prereg, a.sha)
