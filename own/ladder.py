"""Лесенка лимиток по ступеням (правило Fable §5, п. «лесенка по ступеням»). Формат панели `fills_detail`
(патч движка paper 4e336bc): ступени через «;», каждая «{цена}x{доля}@{fill_t}:{fill_px}» (исполнена),
«{цена}x{доля}@cancel:{t}» (снята) или «…@filled» (исполнена без времени — считается ошибкой данных).
fill_t — закрытие 15m-бара исполнения (как entry_time), значит бар исполнения kf: Y.t[kf + 1] == fill_t.

Правила симуляции (записаны до расчёта):
- каждая ступень входит в свой момент и по своей цене; цена обязана лежать внутри своего бара исполнения;
- ступени, которые движок не исполнил, не исполняются и в вариантах (консервативно: другой стоп мог бы дожить
  до них — этого не моделируем); ступени, исполненные движком ПОСЛЕ нашего выхода, отбрасываются;
- в баре исполнения любой ступени стоп считается (касание = выход всей позиции по стопу), цель — нет;
- после первого исполнения: гэп за стоп = выход по open; стоп раньше цели в одном баре;
- срок n баров от бара первого исполнения, выход по close;
- издержки: вход лимиткой — мейкер (рынок — тейкер + проскальзывание), выход по цели — мейкер, иначе тейкер;
- funding по каждой ступени от её исполнения до выхода;
- размер: «1R» = убыток, если ВСЕ запланированные ступени исполнились и сработал стоп варианта
  (Σ доля_k · |цена_k − стоп|); результат в R и в % депо при риске RISK на сделку.
"""
import numpy as np
from . import sim15 as Z

BAR = 900_000


def parse_fills(s):
    """→ список ступеней dict(p, q, filled, t, px). Пустое/None → []"""
    out = []
    if not isinstance(s, str) or not s:
        return out
    for part in s.split(";"):
        pq_, _, rest = part.partition("@")
        p, _, q = pq_.partition("x")
        st = dict(p=float(p), q=float(q), filled=False, t=None, px=None)
        if rest.startswith("cancel:"):
            tt = rest.split(":", 1)[1]
            st["t"] = int(tt) if tt not in ("None", "") else None
        elif rest == "filled":
            st["filled"] = True                      # без времени — вызывающий решает, пропустить ли сделку
        else:
            t, _, px = rest.partition(":")
            st.update(filled=True, t=int(t), px=float(px))
        out.append(st)
    return out


def ladder_trade(Y, d, steps, stop, target, n_bars, cost_side, cost_maker, market_first=False, tol=1e-6):
    """Возвращает dict(R_g, R_net, exit_px, j_exit, code, n_filled, q_filled, bad) или None (нет исполнений).
    bad = 'price_outside_bar' | 'no_bar' | 'no_time' — сделка не считается (печатать долю)."""
    fl = [s for s in steps if s["filled"]]
    if not fl:
        return None
    if any(s["t"] is None for s in fl):
        return dict(bad="no_time")
    fl = sorted(fl, key=lambda s: s["t"])
    kfs = []
    for s in fl:
        k = int(np.searchsorted(Y.t, s["t"], side="left"))
        if k <= 0 or k >= len(Y.t) or Y.t[k] != s["t"]:
            return dict(bad="no_bar")
        kf = k - 1
        if not (Y.l[kf] - tol * s["px"] <= s["px"] <= Y.h[kf] + tol * s["px"]):
            return dict(bad="price_outside_bar")
        kfs.append(kf)
    risk_plan = sum(s["q"] * abs(s["p"] - stop) for s in steps)
    if not risk_plan > 0:
        return dict(bad="no_risk")
    j0 = kfs[0]
    j_end = min(len(Y.t), j0 + n_bars)
    fill_bars = set(kfs)
    pos = []                                    # (q, px, kf, is_market)
    nxt = 0
    exit_px = code = jx = None
    for j in range(j0, j_end):
        while nxt < len(fl) and kfs[nxt] == j:
            pos.append((fl[nxt]["q"], fl[nxt]["px"], j, market_first and nxt == 0))
            nxt += 1
        if not pos:
            continue
        if j in fill_bars:                     # бар исполнения: стоп да, цель нет
            if (d == 1 and Y.l[j] <= stop) or (d == -1 and Y.h[j] >= stop):
                exit_px, code, jx = stop, -1, j
                break
            continue
        if d == 1:
            if Y.o[j] <= stop:
                exit_px, code, jx = Y.o[j], -1, j; break
            if Y.l[j] <= stop:
                exit_px, code, jx = stop, -1, j; break
            if target == target and Y.h[j] >= target:
                exit_px, code, jx = target, 1, j; break
        else:
            if Y.o[j] >= stop:
                exit_px, code, jx = Y.o[j], -1, j; break
            if Y.h[j] >= stop:
                exit_px, code, jx = stop, -1, j; break
            if target == target and Y.l[j] <= target:
                exit_px, code, jx = target, 1, j; break
    if exit_px is None:
        jx = j_end - 1
        exit_px, code = Y.c[jx], (0 if j0 + n_bars <= len(Y.t) else 2)
    t_exit = Y.t[jx]
    g = net = 0.0
    qf = 0.0
    for q, px, kf, mkt in pos:
        gross = q * d * (exit_px - px)
        c_in = (cost_side if mkt else cost_maker) * q * px
        c_out = (cost_maker if code == 1 else cost_side) * q * (px if Z.EXIT_BASE == "entry" else exit_px)
        fund = Y.fund(Y.t[kf + 1] if kf + 1 < len(Y.t) else Y.t[kf], t_exit) * q * px * d
        g += gross
        net += gross - c_in - c_out - fund
        qf += q
    return dict(R_g=g / risk_plan, R_net=net / risk_plan, exit_px=float(exit_px), j_exit=int(jx), code=int(code),
                n_filled=len(pos), q_filled=qf, bad=None, risk_plan=risk_plan)
