"""Вселенная лиги: 20 USDT-перпов с наибольшей медианой суточного оборота за 30 дней среди монет фильтра проекта
(капа >= $500M по CoinGecko из paper/inputs/mcap.json, возраст >= 90 дней, медиана оборота >= $300M), без стейблов
и золотых токенов. Пересчёт по понедельникам 00:00 UTC; BTC и ETH всегда в списке."""
import json, os
import numpy as np
from . import config as C
from .data import MS

EXCLUDE = C.STABLES | {"PAXG", "XAUT", "WBTC", "STETH", "WETH", "WBETH"}


def base(sym):
    b = sym[:-4] if sym.endswith("USDT") else sym
    return C.ALIAS.get(b, b)


def load_mcap(path=C.MCAP_FILE):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d.get("mcap", {}), d.get("asof")


def week_start(now_ms):
    """Понедельник 00:00 UTC недели, в которую попадает now_ms (1970-01-01 был четвергом)."""
    day = now_ms // MS["1d"]
    return (day - (day + 3) % 7) * MS["1d"]


def select(src, now_ms, mcap=None, log=print):
    mcap, asof = mcap if mcap else load_mcap()
    bases = [b for b, v in mcap.items() if v and v >= C.MIN_MCAP and b.upper() not in EXCLUDE]
    live = src.exchange_symbols() if hasattr(src, "exchange_symbols") else None
    cands = []
    for b in bases:
        for s in (b + "USDT", "1000" + b + "USDT"):
            if live is None or s in live:
                cands.append(s)
    t0 = now_ms - 130 * MS["1d"]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex:
        ks = dict(zip(cands, ex.map(lambda s: src.klines(s, "1d", t0, now_ms), cands)))
    rows = []
    for s in cands:
        k = ks[s]
        k = k[k.ts + MS["1d"] <= now_ms]
        if len(k) < 31:
            continue
        first_trade = k.ts[k.qv > 0].min()
        age = (now_ms - first_trade) / MS["1d"] if len(k) < 125 else 999
        med30 = float(np.median(k.qv.values[-30:]))
        if age >= C.MIN_AGE_DAYS and med30 >= C.MIN_VOL_MED30:
            rows.append((s, med30))
    rows.sort(key=lambda x: -x[1])
    syms = [s for s, _ in rows]
    top = [s for s in C.ALWAYS] + [s for s in syms if s not in C.ALWAYS]
    top = top[: C.N_COINS]
    log(f"вселенная: {len(cands)} кандидатов, прошли фильтр {len(rows)}, взято {len(top)}; капа от {asof}")
    return top, {"mcap_asof": asof, "n_candidates": len(cands), "n_pass": len(rows),
                 "vol_med30": {s: v for s, v in rows}}
