"""Проверка прогнозов агентов и постановка сделок к счёту (агентские + code_trend + committee)."""
import json
import numpy as np
from . import config as C
from .journal import upsert

H = 3_600_000


def validate(c, price):
    """(valid, reason, fixed) — проверка полей сделки; pass всегда валиден."""
    a = c.get("action")
    fx = dict(c)
    if a == "pass":
        return 1, "", fx
    if a not in ("long", "short"):
        return 0, "action", fx
    side = 1 if a == "long" else -1
    et = c.get("entry_type") or "market"
    fx["entry_type"] = et
    ref = price
    if et == "limit":
        lp = c.get("limit_price")
        if not lp or lp <= 0:
            return 0, "limit_price", fx
        if side * (lp - price) >= 0:          # лимит «хуже рынка» = по рынку
            fx["entry_type"], et = "market", "market"
            fx["reason_note"] = "лимит за рынком -> market"
        else:
            ref = lp
            vh = c.get("limit_valid_h") or C.LIMIT_VALID_MAX_H
            fx["limit_valid_h"] = float(min(max(vh, 0.25), C.LIMIT_VALID_MAX_H))
    st, tg = c.get("stop"), c.get("target")
    if not st or not tg or st <= 0 or tg <= 0:
        return 0, "stop/target", fx
    if side * (ref - st) <= 0 or side * (tg - ref) <= 0:
        return 0, "сторона стопа/цели", fx
    sp = abs(ref - st) / ref
    if not (C.STOP_PCT_MIN <= sp <= C.STOP_PCT_MAX):
        return 0, f"стоп {sp * 100:.2f}% вне 0.5–10%", fx
    hz = c.get("horizon_h")
    if hz is None or not (C.HORIZON_MIN_H <= hz <= C.HORIZON_MAX_H):
        return 0, "horizon_h", fx
    pw = c.get("p_win")
    if pw is None or not (0 < pw < 1):
        return 0, "p_win", fx
    fx["p_win"] = float(min(max(pw, C.PWIN_MIN), C.PWIN_MAX))
    return 1, "", fx


def record(con, slot_ms, school, result, snap, version=C.LEAGUE_VERSION):
    """Записать прогнозы школы и поставить её сделки. Монеты, которых агент не прислал, — пропуск с причиной."""
    feats = snap["features"]
    got = {}
    for c in (result.get("data") or {}).get("coins", []):
        s = str(c.get("sym", "")).upper().strip()
        if s and not s.endswith("USDT"):
            s += "USDT"
        if s in feats and s not in got:
            got[s] = c
    decided = result["finished_ms"]
    n_trades = 0
    for s in snap["coins"]:
        px = feats[s]["price"]
        c = got.get(s)
        if c is None:
            upsert(con, "forecasts", {"slot_ms": slot_ms, "school": school, "sym": s, "version": version,
                                      "action": None, "valid": 0, "reason": "нет ответа по монете",
                                      "price_at_slot": px, "decided_ms": decided})
            continue
        ok, reason, f = validate(c, px)
        upsert(con, "forecasts", {
            "slot_ms": slot_ms, "school": school, "sym": s, "version": version, "bias_24h": c.get("bias_24h"),
            "action": c.get("action"), "entry_type": f.get("entry_type"), "limit_price": c.get("limit_price"),
            "limit_valid_h": f.get("limit_valid_h"), "stop": c.get("stop"), "target": c.get("target"),
            "horizon_h": c.get("horizon_h"), "p_win": f.get("p_win"), "conviction": c.get("conviction"),
            "thesis": c.get("thesis"), "invalidation": c.get("invalidation"), "concepts": c.get("concepts") or [],
            "price_at_slot": px, "decided_ms": decided, "valid": ok, "reason": reason or f.get("reason_note", "")})
        if ok and c["action"] in ("long", "short"):
            add_trade(con, slot_ms, school, s, 1 if c["action"] == "long" else -1, f, decided, version, school)
            n_trades += 1
    return n_trades


def add_trade(con, slot_ms, owner, sym, side, f, decided_ms, version, src_school=None):
    lim = f.get("entry_type") == "limit"
    upsert(con, "trades", {
        "slot_ms": slot_ms, "owner": owner, "sym": sym, "side": side, "entry_type": "limit" if lim else "market",
        "limit_price": f.get("limit_price") if lim else None,
        "valid_until_ms": int(decided_ms + f["limit_valid_h"] * H) if lim else None,
        "stop": f.get("stop"), "target": f.get("target"), "stop_pct": f.get("stop_pct"),
        "target_pct": f.get("target_pct"), "horizon_h": int(f["horizon_h"]), "decided_ms": int(decided_ms),
        "p_win": f.get("p_win"), "conviction": f.get("conviction"), "src_school": src_school, "version": version,
        "status": "open"})


def code_trend(con, slot_ms, snap, decided_ms, version=C.LEAGUE_VERSION):
    """Базовая линия кода: сторона = последний BOS 4h монеты, если она не против режима BTC D+4H.
    Стоп 2×ATR4h (в % от цены слота), цель 3R, срок 72 ч, вход по рынку в ту же минуту, что и агенты."""
    p = C.CODE_TREND
    n = 0
    for s in snap["coins"]:
        fe = snap["features"][s]
        side = int(fe["bos4h"] or 0)
        if side == 0 or (snap["btc_regime"] and snap["btc_regime"] == -side):
            continue
        sp = p["stop_atr"] * fe["atr4h"] / fe["price"]
        if not (C.STOP_PCT_MIN <= sp <= C.STOP_PCT_MAX):
            continue
        add_trade(con, slot_ms, "code_trend", s, side,
                  {"stop_pct": sp, "target_pct": sp * p["target_r"], "horizon_h": p["horizon_h"]}, decided_ms, version)
        n += 1
    return n


def committee(con, slot_ms, snap, decided_ms, version=C.LEAGUE_VERSION):
    """Комитет: сторона, за которую >= 3 школ при 0 против; стоп и цель — медианы расстояний голосовавших (в %),
    срок — медиана, вход по рынку."""
    rows = con.execute("SELECT sym, action, stop, target, horizon_h, price_at_slot, entry_type, limit_price FROM forecasts "
                       "WHERE slot_ms=? AND valid=1 AND action IN ('long','short')", (slot_ms,)).fetchall()
    by = {}
    for sym, a, st, tg, hz, px, et, lp in rows:
        ref = lp if et == "limit" and lp else px
        by.setdefault(sym, []).append((1 if a == "long" else -1, abs(ref - st) / ref, abs(tg - ref) / ref, hz))
    n = 0
    for sym, v in by.items():
        sides = [x[0] for x in v]
        for side in (1, -1):
            pro = [x for x in v if x[0] == side]
            if len(pro) >= C.COMMITTEE_MIN and -side not in sides:
                add_trade(con, slot_ms, "committee", sym, side,
                          {"stop_pct": float(np.median([x[1] for x in pro])),
                           "target_pct": float(np.median([x[2] for x in pro])),
                           "horizon_h": int(np.median([x[3] for x in pro]))}, decided_ms, version)
                n += 1
    return n
