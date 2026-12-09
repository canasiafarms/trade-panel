"""Тень: один день E. python -m shadow.run_day [--day YYYY-MM-DD] [--out DIR] [--no-download] [--data-end YYYY-MM-DD]"""
import argparse, hashlib, importlib.util, json, os, subprocess, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from panel import config as C, nb
from shadow import store, registry
from shadow.data import Ctx, D, H, M15
from shadow import data as data_mod

OUT = "/mnt/project-files/shadow"
FT, FM = 0.0005 + 0.0002, 0.0002          # тейкер+проскальзывание; мейкер
ROW_COLS = ["row_type", "day_utc", "rule_id", "rule_sha16", "code_commit", "t_decision_ms", "t_decision_utc", "sym", "side",
            "entry_type", "entry_px", "stop_px", "tgt_px", "horizon_h", "rt30_prev", "rt45_prev", "rt30_episode",
            "box_hi", "box_lo", "sel_stage", "sel_score", "extra", "written_utc"]
OUT_COLS = ["rule_id", "t_decision_ms", "sym", "side", "entry_type", "t_entry_ms", "entry_px", "t_exit_ms", "exit_code",
            "R_gross", "R_net", "cost_R", "funding_known", "written_utc"]
LOG_COLS = ["written_utc", "day_utc", "code_commit", "n_context", "n_signals", "n_outcomes", "note"]


def commit():
    try:
        return subprocess.check_output(["git", "-C", os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "?"


def load_rule(r):
    raw = open(r["file"], "rb").read()
    assert hashlib.sha256(raw).hexdigest() == r["sha256"], f"{r['rule_id']}: файл правила изменён после заморозки"
    spec = importlib.util.spec_from_file_location(r["rule_id"], r["file"])
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def evaluate(ctx, sig):
    """Исход одного сигнала на 15m: вход по рынку — close бара решения (t_decision = закрытие бара), лимит — по entry_px
    при касании в течение горизонта (стоп в баре исполнения засчитывается, цель — нет). Стоп/цель в одном баре = стоп."""
    P = ctx.path(sig["sym"])
    if P is None:
        return dict(exit_code=-7)
    ts = P["ts"]; n = len(ts)
    j = np.searchsorted(ts, int(sig["t_decision_ms"]) - M15)
    if j >= n or ts[j] != int(sig["t_decision_ms"]) - M15:
        return dict(exit_code=-7)
    side = int(sig["side"]); hz_b = int(float(sig["horizon_h"]) * 4)
    stop, tgt = float(sig["stop_px"]), float(sig["tgt_px"]) if sig["tgt_px"] not in ("", None) else np.nan
    if j + 1 + hz_b > n:
        return None                              # срок ещё не закончился
    if sig["entry_type"] == "market":
        e, en, fin = j + 1, P["c"][j], FT
    else:
        lim = float(sig["entry_px"]); e = -1
        for k in range(j + 1, j + 1 + hz_b):
            if (side == 1 and P["l"][k] <= lim) or (side == -1 and P["h"][k] >= lim):
                e = k; break
        if e < 0:
            return dict(exit_code=-6, t_entry_ms=-1)        # лимит не исполнился
        en = min(P["o"][e], lim) if side == 1 else max(P["o"][e], lim)
        fin = FM
        if (side == 1 and P["l"][e] <= stop) or (side == -1 and P["h"][e] >= stop):
            risk = abs(en - stop) / en
            g = (stop / en - 1) * side / risk
            return dict(exit_code=-3, t_entry_ms=int(ts[e]), entry_px=en, t_exit_ms=int(ts[e] + M15),
                        R_gross=g, R_net=g - (fin + FT) / risk, cost_R=(fin + FT) / risk)
        e += 1
    end = j + 1 + hz_b
    R, G, CST, cd, tx, mf, ma = nb.tb_custom_px(P["o"], P["h"], P["l"], P["c"], P["fcum"], n, False,
                                                np.array([e], np.int64), np.array([en]), np.array([side], np.int64),
                                                np.array([stop]), np.array([tgt]), np.array([max(end - e, 1)], np.int64),
                                                fin, FT, FM, FT)
    return dict(exit_code=int(cd[0]), t_entry_ms=int(ts[min(e, n - 1)]), entry_px=float(en),
                t_exit_ms=int(ts[tx[0]] + M15) if tx[0] >= 0 else -1, R_gross=float(G[0]), R_net=float(R[0]), cost_R=float(CST[0]),
                funding_known=int(P["fund_until"] >= ts[min(end, n - 1)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day"); ap.add_argument("--out", default=OUT); ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--data-end")
    a = ap.parse_args()
    now = pd.Timestamp.now(tz="UTC")
    day = pd.Timestamp(a.day, tz="UTC") if a.day else now.normalize() - pd.Timedelta(days=1)
    day_ms = int(day.value // 10**6)
    assert day_ms + D <= int(now.value // 10**6), "день ещё не закончился"
    data_end = int(pd.Timestamp(a.data_end, tz="UTC").value // 10**6) if a.data_end else None
    os.makedirs(a.out, exist_ok=True)
    rows_p, out_p, log_p = (os.path.join(a.out, f) for f in ("rows.csv", "outcomes.csv", "run_log.csv"))
    _, _, old_rows = store.verify(rows_p, ROW_COLS)
    store.verify(out_p, OUT_COLS)
    dstr_ = day.strftime("%Y-%m-%d")
    if not a.no_download and day_ms >= int(pd.Timestamp(C.CLOSED_FROM, tz="UTC").value // 10**6):
        syms = ",".join(x.strip() for x in open(os.path.join(C.ROOT, "shadow_syms.txt")) if x.strip())
        subprocess.run([sys.executable, "-m", "panel.download", "dklines15", "funding", "--symbols", syms,
                        "--workers", "16", "--start", C.CLOSED_FROM], check=True)
        # 1h-свечи и metrics — по всем монетам (продолжение дневной панели shadow/daily_fwd.py)
        subprocess.run([sys.executable, "-m", "panel.download", "dklines", "metrics", "--workers", "32",
                        "--start", C.CLOSED_FROM], check=True)
        subprocess.run([sys.executable, "-m", "panel.build_raw", "klines15", "klines", "funding", "metrics", "--vault"], check=True)
        # метка фазы вперёд: закрытия BTC с 01.12 -> замороженный forward_v1.py (дозапись своего файла)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fw = os.path.join(C.ROOT, "vault", "btc_fwd")
        subprocess.run([sys.executable, os.path.join(root, "tools", "btc_fwd_closes.py"), fw, os.path.join(fw, "closes.csv"),
                        os.path.join(fw, "ohlc.csv")], check=True)
        r = subprocess.run([sys.executable, "forward_v1.py", os.path.join(fw, "closes.csv")], capture_output=True, text=True,
                           cwd=os.path.dirname(data_mod.PHASE_FWD))
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:])
        assert r.returncode == 0, "forward_v1.py: ошибка, тень не пишется"
        # метка RT2 вперёд (с 09.12): хай/лой/закрытие BTC с 01.12 -> замороженный forward_rt2.py (дозапись своего файла)
        r = subprocess.run([sys.executable, "forward_rt2.py", os.path.join(fw, "ohlc.csv")], capture_output=True, text=True,
                           cwd=data_mod.RT2_DIR)
        print("rt2:", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:])
        assert r.returncode == 0, "forward_rt2.py: ошибка, тень не пишется"
        r2 = subprocess.run([sys.executable, "-m", "shadow.daily_fwd"], capture_output=True, text=True, cwd=root)
        print("daily_fwd:", (r2.stdout.strip().splitlines() or [r2.stderr[-300:]])[-1][:300])
        r3 = subprocess.run([sys.executable, "-m", "shadow.engine_day", "--day", dstr_], capture_output=True, text=True, cwd=root)
        print("engine_day:", (r3.stdout.strip().splitlines() or [r3.stderr[-300:]])[-1][:300])
        # R_net движка по ash лонг вперёд (строка А доски), вслепую, когда срок сделок дня прошёл (D + 21 дн.)
        r4 = subprocess.run([sys.executable, "-W", "ignore", "-m", "shadow.engine_outcome"], capture_output=True, text=True, cwd=root)
        print("engine_outcome:", ((r4.stdout.strip().splitlines() or [r4.stderr[-300:]])[-1] if (r4.stdout + r4.stderr).strip() else "дней нет")[:300])
    ctx = Ctx(day_ms, data_end_ms=data_end)
    cm, wt, dstr = commit(), now.strftime("%Y-%m-%dT%H:%M:%SZ"), day.strftime("%Y-%m-%d")
    done_ctx = {(r["day_utc"], r["rule_id"]) for r in old_rows if r["row_type"] == "context"}
    reg = ctx.regime() or {}
    # RT2 (с 09.12) — в extra строк контекста рядом с rt30_prev: заголовок rows.csv в цепочке хэшей не меняется
    rt2 = ctx.regime_rt2() if dstr >= "2026-12-10" else {}
    recs = []
    if (dstr, "context") not in done_ctx:
        recs.append(dict(row_type="context", day_utc=dstr, rule_id="context", code_commit=cm, written_utc=wt, **reg,
                         extra=json.dumps(dict(universe=ctx.universe().sym.tolist(), **rt2), ensure_ascii=False)))
    n_sig = 0
    for r in registry.RULES:
        if dstr < registry.first_day(r) or (dstr, r["rule_id"]) in done_ctx:
            continue
        m = load_rule(r)
        s = m.signals(day_ms, ctx)
        s = s[(s.t_decision_ms >= day_ms) & (s.t_decision_ms < day_ms + D)] if len(s) else s
        recs.append(dict(row_type="context", day_utc=dstr, rule_id=r["rule_id"], rule_sha16=r["sha256"][:16], code_commit=cm,
                         written_utc=wt, **reg, extra=json.dumps(dict(n_signals=int(len(s)), **rt2))))
        for x in s.to_dict("records"):
            recs.append(dict(row_type="signal", day_utc=dstr, rule_id=r["rule_id"], rule_sha16=r["sha256"][:16], code_commit=cm,
                             t_decision_utc=pd.Timestamp(int(x["t_decision_ms"]), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M"),
                             written_utc=wt, **reg, **{k: x.get(k) for k in ROW_COLS if k in x}))
            n_sig += 1
    store.append(rows_p, ROW_COLS, recs)
    # исходы сигналов прошлых дней, чей срок закончился (запись вслепую)
    _, _, all_rows = store.verify(rows_p, ROW_COLS)
    _, _, outs = store.verify(out_p, OUT_COLS)
    have = {(o["rule_id"], o["t_decision_ms"], o["sym"], o["side"]) for o in outs}
    ctx_o = Ctx(day_ms, data_end_ms=data_end)
    new_o = []
    for r in all_rows:
        if r["row_type"] != "signal" or (r["rule_id"], r["t_decision_ms"], r["sym"], r["side"]) in have:
            continue
        res = evaluate(ctx_o, r)
        if res is None:
            continue
        new_o.append(dict(rule_id=r["rule_id"], t_decision_ms=r["t_decision_ms"], sym=r["sym"], side=r["side"],
                          entry_type=r["entry_type"], written_utc=wt, **res))
    store.append(out_p, OUT_COLS, new_o)
    store.append(log_p, LOG_COLS, [dict(written_utc=wt, day_utc=dstr, code_commit=cm, n_context=sum(r["row_type"] == "context" for r in recs),
                                        n_signals=n_sig, n_outcomes=len(new_o), note="")])
    print(f"{dstr}: контекст {reg}; сигналов {n_sig}; исходов дописано {len(new_o)} (не читаются)")


if __name__ == "__main__":
    main()
