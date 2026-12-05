"""Тень, правило ash_long_up_ctrl_v1: контроль к ash_long_up_v1 — случайный момент той же монеты в тот же день.

На каждый сигнал, отобранный ash_long_up_v1 (тот же отбор, код ниже повторён дословно), K = 3 розыгрыша:
- свеча 15m той же монеты с закрытием внутри дня E, равновероятно из свечей дня с торгами (оборот > 0 или объём > 0);
  зерно — sha256("ash_long_up_ctrl_v1|монета|момент сигнала|номер розыгрыша"), от исходов и цен не зависит;
- вход по рынку по закрытию этой свечи; стоп на том же расстоянии в процентах, что у сигнала ((plan_entry − stop) / plan_entry);
  цель 1.1 риска; срок 168 часов. Это геометрия плацебо u7, но свеча берётся из того же дня (вперёд другого выбора нет).
- повтор ключа (момент, монета) внутри правила убирается: остаётся первый.
Каждая строка использует только цену закрытия своей свечи, то есть данные до своего момента решения.
Отличие от контролей PH1: там плацебо движка и u7 «в том же режиме», здесь «та же монета, тот же день». Вперёд плацебо движка нет
(в файлах сигналов тени нет строк kind = placebo). Исходы никто не читает до точек чтения доски.
"""
import hashlib, json
import numpy as np, pandas as pd

RULE_ID = "ash_long_up_ctrl_v1"
D, M15 = 86_400_000, 900_000
TGT_R = 1.1
HORIZON_H = 168
K = 3
COLS = ["t_decision_ms", "sym", "side", "entry_type", "entry_px", "stop_px", "tgt_px", "horizon_h", "sel_stage", "sel_score", "extra"]
NEED = ["strategy", "direction", "author_mode", "kind_hist", "entry_type", "symbol", "variant", "t_signal", "plan_entry", "stop"]


def selected(day_ms, ctx):
    """Тот же отбор, что в ash_long_up_v1.selected (повтор: файл правила хэшируется отдельно)."""
    reg = ctx.regime()
    if not reg or int(reg.get("rt30_prev", 0)) != 1:
        return None
    es = ctx.engine_signals(day_ms)
    if es is None or not len(es):
        return None
    miss = [c for c in NEED if c not in es.columns]
    assert not miss, f"{RULE_ID}: в файле сигналов нет колонок {miss}"
    s = es[(es.strategy == "ash") & (es.direction == "long") & (es.author_mode == 0)
           & es.kind_hist.isin(["real", "rejected"]) & (es.entry_type == "limit")]
    s = s[(s.t_signal >= day_ms) & (s.t_signal < day_ms + D)]
    pe, st = s.plan_entry.to_numpy(float), s.stop.to_numpy(float)
    s = s[np.isfinite(pe) & np.isfinite(st) & (st > 0) & (st < pe)]
    s = s.sort_values(["t_signal", "symbol", "variant"]).drop_duplicates(["t_signal", "symbol"], keep="first")
    return s if len(s) else None


def _seed(sym, t_signal, k):
    return int.from_bytes(hashlib.sha256(f"{RULE_ID}|{sym}|{int(t_signal)}|{k}".encode()).digest()[:8], "little")


def signals(day_ms, ctx):
    s = selected(day_ms, ctx)
    if s is None:
        return pd.DataFrame(columns=COLS)
    rows, seen = [], set()
    for x in s.to_dict("records"):
        sym, pe, st = x["symbol"], float(x["plan_entry"]), float(x["stop"])
        sp = (pe - st) / pe
        b = ctx.bars(sym, "15m", day_ms + D)
        if b is None or not len(b):
            continue
        b = b[(b.ts + M15 >= day_ms) & (b.ts + M15 < day_ms + D)]
        vol = b["qv"] if "qv" in b.columns else b["v"]
        b = b[np.isfinite(b.c.to_numpy(float)) & (vol.to_numpy(float) > 0)]
        if not len(b):
            continue
        ts, cl = b.ts.to_numpy(np.int64), b.c.to_numpy(float)
        for k in range(K):
            j = int(np.random.default_rng(_seed(sym, x["t_signal"], k)).integers(0, len(ts)))
            t_dec, c = int(ts[j] + M15), float(cl[j])
            if (t_dec, sym) in seen:
                continue
            seen.add((t_dec, sym))
            rows.append(dict(t_decision_ms=t_dec, sym=sym, side=1, entry_type="market", entry_px=np.nan, stop_px=c * (1 - sp),
                             tgt_px=c * (1 + TGT_R * sp), horizon_h=HORIZON_H, sel_stage="control", sel_score=np.nan,
                             extra=json.dumps(dict(of_t_signal=int(x["t_signal"]), draw=k, variant=str(x["variant"]),
                                                   kind_hist=str(x["kind_hist"]), stop_pct=round(sp * 100, 4)), ensure_ascii=False)))
    return pd.DataFrame(rows, columns=COLS)
