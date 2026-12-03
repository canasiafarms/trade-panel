"""Счёт исходов кодом (SPEC §6). Путь цены — 1m свечи Binance USDT-M.

Правила:
- market: вход = open первой минуты, которая начинается не раньше decided_ms (время записи прогноза);
- limit: исполнение в первой минуте окна действия, где цена дошла до лимита (по min(open, лимит) для лонга);
- стоп и цель в одной минуте = стоп; гэп за стоп = выход по open; в минуту исполнения лимитки цель не засчитывается;
- выход по сроку = close последней минуты срока;
- издержки: вход taker+проскальзывание (лимит maker), стоп и срок taker+проскальзывание, цель maker;
- funding фактический (лонг платит, шорт получает), нет данных — 0.01%/8ч и флаг.
Для агентских сделок стоп и цель — уровни агента; для зеркала и «поля» — те же расстояния в % от входа.
"""
import datetime as dt, os, time
import numpy as np
import pandas as pd
from . import config as C
from .data import MS

H = 3_600_000
FIN, FOUT_T, FOUT_M = C.FEE_TAKER + C.SLIPPAGE, C.FEE_TAKER + C.SLIPPAGE, C.FEE_MAKER


class Minutes:
    """Кэш 1m свечей по (монета, день). Полные дни кэшируются на диске (parquet), текущий — в памяти."""

    def __init__(self, src, cache_dir=os.path.join(C.ROOT, "m1")):
        self.src, self.dir, self.mem = src, cache_dir, {}

    def day(self, sym, d0):
        key = (sym, d0)
        if key in self.mem:
            return self.mem[key]
        p = os.path.join(self.dir, sym, f"{d0}.parquet")
        if os.path.exists(p):
            df = pd.read_parquet(p)
        else:
            df = self.src.klines(sym, "1m", d0, d0 + MS["1d"])
            now = int(time.time() * 1000)
            df = df[df.ts + MS["1m"] <= now]
            if d0 + MS["1d"] <= now - 3 * H and len(df) >= 1440 - 5:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                df.to_parquet(p, index=False)
        self.mem[key] = df
        return df

    def path(self, sym, t0, t1):
        days = range(t0 // MS["1d"] * MS["1d"], t1, MS["1d"])
        parts = [self.day(sym, d) for d in days]
        parts = [p for p in parts if len(p)]
        if not parts:
            return None
        df = pd.concat(parts, ignore_index=True)
        df = df[(df.ts >= t0) & (df.ts < t1)]
        return df.reset_index(drop=True) if len(df) else None


def funding_sum(fund, sym, side, t_in, t_out):
    """Доля notional: + получил, − заплатил. fund — DataFrame(sym, ts, rate) или None."""
    if fund is not None:
        f = fund[(fund.sym == sym) & (fund.ts > t_in) & (fund.ts <= t_out)]
        covered = len(fund[(fund.sym == sym) & (fund.ts >= t_out - 8 * H)]) > 0
        if len(f) or covered:
            return -side * float(f.rate.sum()), 0
    n = sum(1 for h in range(int(t_in // (8 * H)) + 1, int(t_out // (8 * H)) + 1))
    return -side * C.FUNDING_FALLBACK * n, 1


def simulate(m, side, decided_ms, horizon_h, stop_px=None, target_px=None, stop_pct=None, target_pct=None,
             limit_px=None, valid_until_ms=None):
    """m — 1m свечи от decided_ms (ts, o, h, l, c). Возвращает dict исхода или None, если данных мало.
    status: done / open (данных ещё нет до конца) / nofill / void (уровень пройден до входа)."""
    if m is None or not len(m):
        return None
    ts, o, h, l, c = (m[k].values for k in ("ts", "o", "h", "l", "c"))
    i0 = int(np.searchsorted(ts, decided_ms // MS["1m"] * MS["1m"] + (MS["1m"] if decided_ms % MS["1m"] else 0)))
    if i0 >= len(ts):
        return {"status": "open"}
    if limit_px is None:
        fi, epx, fin = i0, float(o[i0]), FIN
    else:
        end = valid_until_ms
        fi = None
        for i in range(i0, len(ts)):
            if ts[i] >= end:
                break
            if (side == 1 and l[i] <= limit_px) or (side == -1 and h[i] >= limit_px):
                fi = i
                break
        if fi is None:
            return {"status": "nofill"} if len(ts) and ts[-1] + MS["1m"] >= end else {"status": "open"}
        epx = float(min(o[fi], limit_px)) if side == 1 else float(max(o[fi], limit_px))
        fin = C.FEE_MAKER
    if stop_px is None:
        stop_px = epx * (1 - side * stop_pct)
        target_px = epx * (1 + side * target_pct)
    sp = side * (epx - stop_px) / epx
    if sp <= 0 or side * (target_px - epx) <= 0:
        return {"status": "void", "entry_ms": int(ts[fi]), "entry_px": epx}
    t_end = int(ts[fi] + horizon_h * H)
    xi, xpx, code, fout = None, None, 0, FOUT_T
    hi_run, lo_run = epx, epx
    for i in range(fi, len(ts)):
        if ts[i] >= t_end:
            break
        hit_stop = (l[i] <= stop_px) if side == 1 else (h[i] >= stop_px)
        hit_tgt = ((h[i] >= target_px) if side == 1 else (l[i] <= target_px)) and not (limit_px is not None and i == fi)
        if hit_stop:
            gap = (o[i] <= stop_px) if side == 1 else (o[i] >= stop_px)
            xi, xpx, code, fout = i, float(o[i]) if (gap and i > fi) else stop_px, -2 if hit_tgt else -1, FOUT_T
            break
        hi_run, lo_run = max(hi_run, h[i]), min(lo_run, l[i])
        if hit_tgt:
            xi, xpx, code, fout = i, target_px, 1, FOUT_M
            break
    if xi is None:
        last = int(np.searchsorted(ts, t_end)) - 1
        if ts[-1] + MS["1m"] < t_end:
            return {"status": "open", "entry_ms": int(ts[fi]), "entry_px": epx}
        xi, xpx, code = last, float(c[last]), 0
        hi_run, lo_run = max(hi_run, float(h[fi:last + 1].max())), min(lo_run, float(l[fi:last + 1].min()))
    gross = side * (xpx / epx - 1)
    mfe = (hi_run / epx - 1) if side == 1 else (1 - lo_run / epx)
    mae = (1 - lo_run / epx) if side == 1 else (hi_run / epx - 1)
    return {"status": "done", "entry_ms": int(ts[fi]), "entry_px": epx, "exit_ms": int(ts[xi] + MS["1m"]),
            "exit_px": xpx, "exit_code": code, "stop_pct": sp, "gross": gross, "fees": fin + fout,
            "mfe_r": mfe / sp, "mae_r": mae / sp}


def finish(res, side, sym, fund):
    f, flag = funding_sum(fund, sym, side, res["entry_ms"], res["exit_ms"])
    net = res["gross"] - res["fees"] + f
    sp = res["stop_pct"]
    return {"r_gross": res["gross"] / sp, "r_net": net / sp, "ret_net_pct": net * 100, "cost_r": (res["fees"] - f) / sp,
            "funding_pct": f * 100, "funding_flag": flag}


def r_of(m, side, decided, hz, sp, tp, fund, sym):
    r = simulate(m, side, decided, hz, stop_pct=sp, target_pct=tp)
    if not r or r["status"] != "done":
        return None
    return finish(r, side, sym, fund)["r_net"]


def resolve(con, src, now_ms=None, log=print):
    """Досчитать открытые сделки, у которых данных хватает. Возвращает число закрытых."""
    now_ms = now_ms or int(time.time() * 1000)
    mins = Minutes(src)
    fund = pd.read_sql("SELECT sym, ts, rate FROM funding", con)
    fund = fund if len(fund) else None
    rows = pd.read_sql("SELECT * FROM trades WHERE status='open' AND decided_ms < ?", con, params=(now_ms - 10 * 60_000,))
    # funding за окна открытых сделок — из источника (REST на ПК; архив — после конца месяца), в таблицу funding
    for sym, g in rows.groupby("sym") if len(rows) else []:
        try:
            f = src.funding(sym, int(g.decided_ms.min()) - 8 * H, min(now_ms, int(g.decided_ms.max()) + 130 * H))
            con.executemany("INSERT OR REPLACE INTO funding VALUES (?,?,?)",
                            [(sym, int(t), float(r)) for t, r in zip(f.ts, f.rate)])
        except Exception as e:
            log(f"funding {sym}: {e}")
    con.commit()
    fund = pd.read_sql("SELECT sym, ts, rate FROM funding", con)
    fund = fund if len(fund) else None
    slot_coins = {}
    done = 0
    for t in rows.itertuples():
        t_end = int(t.decided_ms + (C.LIMIT_VALID_MAX_H + t.horizon_h + 1) * H)
        m = mins.path(t.sym, int(t.decided_ms) - MS["1m"], min(t_end, now_ms))
        lim = t.limit_price if t.entry_type == "limit" else None
        if t.stop is not None and not pd.isna(t.stop):
            r = simulate(m, t.side, t.decided_ms, t.horizon_h, stop_px=t.stop, target_px=t.target, limit_px=lim,
                         valid_until_ms=t.valid_until_ms)
        else:
            r = simulate(m, t.side, t.decided_ms, t.horizon_h, stop_pct=t.stop_pct, target_pct=t.target_pct)
        if r is None or r["status"] == "open":
            continue
        upd = {"status": r["status"], "resolved_ms": now_ms, "filled": int(r["status"] in ("done", "void"))}
        if r["status"] == "done":
            upd.update(entry_ms=r["entry_ms"], entry_px=r["entry_px"], exit_ms=r["exit_ms"], exit_px=r["exit_px"],
                       exit_code=r["exit_code"], mfe_r=r["mfe_r"], mae_r=r["mae_r"], stop_pct=r["stop_pct"],
                       target_pct=abs(t.target / r["entry_px"] - 1) if t.target and not pd.isna(t.target) else t.target_pct)
            upd.update(finish(r, t.side, t.sym, fund))
            # зеркало: та же геометрия в %, обратная сторона, тот же вход (для лимита — симметричный лимит)
            sp, tp = upd["stop_pct"], upd["target_pct"]
            if lim is None:
                upd["r_mirror"] = r_of(m, -t.side, t.decided_ms, t.horizon_h, sp, tp, fund, t.sym)
            else:
                px0 = con.execute("SELECT price_at_slot FROM forecasts WHERE slot_ms=? AND sym=? LIMIT 1",
                                  (t.slot_ms, t.sym)).fetchone()
                mlim = 2 * px0[0] - lim if px0 else None
                rr = simulate(m, -t.side, t.decided_ms, t.horizon_h, stop_pct=sp, target_pct=tp, limit_px=mlim,
                              valid_until_ms=t.valid_until_ms) if mlim and mlim > 0 else None
                upd["r_mirror"] = finish(rr, -t.side, t.sym, fund)["r_net"] if rr and rr["status"] == "done" else None
            # «поле»: та же геометрия по всем монетам слота, обе стороны, вход по рынку в ту же минуту
            if t.slot_ms not in slot_coins:
                q = con.execute("SELECT coins FROM slots WHERE slot_ms=?", (t.slot_ms,)).fetchone()
                import json
                slot_coins[t.slot_ms] = json.loads(q[0]) if q and q[0] else []
            vals = []
            for s2 in slot_coins[t.slot_ms]:
                m2 = m if s2 == t.sym else mins.path(s2, int(t.decided_ms) - MS["1m"], min(t_end, now_ms))
                for sd in (1, -1):
                    v = r_of(m2, sd, t.decided_ms, t.horizon_h, sp, tp, fund, s2)
                    if v is not None:
                        vals.append(v)
            upd["r_field"] = float(np.mean(vals)) if vals else None
            upd["field_n"] = len(vals)
        sets = ", ".join(f"{k}=?" for k in upd)
        con.execute(f"UPDATE trades SET {sets} WHERE id=?", list(upd.values()) + [t.id])
        done += 1
    con.commit()
    log(f"счёт: закрыто {done} из {len(rows)} открытых")
    return done


def moves(con, src, now_ms=None):
    """Ход монет от слота за 4 и 24 ч (для bias_24h и точности направления); цена слота = open первой минуты после
    записи последнего прогноза слота."""
    now_ms = now_ms or int(time.time() * 1000)
    mins = Minutes(src)
    have = {(a, b) for a, b in con.execute("SELECT slot_ms, sym FROM moves WHERE ret24h_pct IS NOT NULL")}
    slots = con.execute("SELECT slot_ms, coins, finished_ms FROM slots WHERE status IN ('ok','partial') AND finished_ms < ?",
                        (now_ms - 24 * H - 10 * 60_000,)).fetchall()
    import json
    for slot_ms, coins, fin in slots:
        coins = json.loads(coins)
        t0 = (fin // MS["1m"] + 1) * MS["1m"]
        out = {}
        for s in set(coins) | {"BTCUSDT"}:
            m = mins.path(s, t0, t0 + 24 * H + MS["1m"])
            if m is None or len(m) < 1400:
                continue
            p0 = float(m.o.iloc[0])
            p4 = float(m[m.ts < t0 + 4 * H].c.iloc[-1])
            p24 = float(m[m.ts < t0 + 24 * H].c.iloc[-1])
            out[s] = (p0, (p4 / p0 - 1) * 100, (p24 / p0 - 1) * 100)
        if "BTCUSDT" not in out:
            continue
        b24 = out["BTCUSDT"][2]
        for s in coins:
            if s in out and (slot_ms, s) not in have:
                p0, r4, r24 = out[s]
                con.execute("INSERT OR REPLACE INTO moves VALUES (?,?,?,?,?,?)",
                            (slot_ms, s, p0, r4, r24, r24 - b24 if s != "BTCUSDT" else r24))
    con.commit()
