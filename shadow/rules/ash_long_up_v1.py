"""Тень, правило ash_long_up_v1: сигналы генератора ash в лонг в режиме BTC «тренд вверх» (строка наблюдения, не торговое правило).

Основание: PH1 v1.0, связка H3 «ash лонг в своём режиме» (reports/phase-plan-2026-12-03/10-prereg-PH1-v1.0.md, итог exec/36).
Отбор, как в записи PH1 §2:
- сигнал генератора движка за день E (ctx.engine_signals: shadow/engine_day.py), strategy = ash, direction = long, author_mode = 0;
- kind_hist = real или rejected (классификация «как в setups», без ворот, включённых после 30.11); shadow_rr не берётся;
- метка дня E: rt30_prev = +1 (ctx.regime(), карта v1.0, известна на начале дня). В других режимах правило молчит.
Что пишется: одна строка на сигнал (ключ: момент решения и монета; на истории 2021–11.2026 повторов ключа 0 из 49 529).

УПРОЩЕНИЕ ПРОТИВ ЗАПИСИ (исполнитель тени считает одну заявку, один стоп и одну цель):
- вход: лимитная заявка по plan_entry (средняя цена лесенки движка), действует весь срок;
- стоп: stop сигнала; цель: первая цель движка, TGT_R = 1.1 риска от plan_entry (на истории первая цель у всех ash лонг — 1.1R);
- срок 168 часов. Это геометрия «первая цель, исходный стоп, 7 дней» плацебо u7 (studies/placebo/placebo_u7.py).
Исход этой строки — не R_net движка из PH1 (лесенка, частичные выходы, сопровождение). R_net движка для строки доски «как в записи»
сохраняет ветка панели отдельно. Контроль к этой строке — правило ash_long_up_ctrl_v1.
Исходы никто не читает до точек чтения доски.
"""
import json
import numpy as np, pandas as pd

RULE_ID = "ash_long_up_v1"
D = 86_400_000
TGT_R = 1.1
HORIZON_H = 168
COLS = ["t_decision_ms", "sym", "side", "entry_type", "entry_px", "stop_px", "tgt_px", "horizon_h", "sel_stage", "sel_score", "extra"]
NEED = ["strategy", "direction", "author_mode", "kind_hist", "entry_type", "symbol", "variant", "t_signal", "plan_entry", "stop"]


def selected(day_ms, ctx):
    """Сигналы ash лонг дня E в режиме «вверх»; пусто, если режим другой или сигналов нет."""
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


def signals(day_ms, ctx):
    s = selected(day_ms, ctx)
    if s is None:
        return pd.DataFrame(columns=COLS)
    rows = []
    for x in s.to_dict("records"):
        pe, st = float(x["plan_entry"]), float(x["stop"])
        rows.append(dict(t_decision_ms=int(x["t_signal"]), sym=x["symbol"], side=1, entry_type="limit", entry_px=pe, stop_px=st,
                         tgt_px=pe + TGT_R * (pe - st), horizon_h=HORIZON_H, sel_stage="signal", sel_score=np.nan,
                         extra=json.dumps(dict(variant=str(x["variant"]), kind_hist=str(x["kind_hist"]),
                                               gate_fail_hist=str(x.get("gate_fail_hist", "")), sig_id=str(x.get("id", "")),
                                               stop_pct=round((pe - st) / pe * 100, 4)), ensure_ascii=False)))
    return pd.DataFrame(rows, columns=COLS)
