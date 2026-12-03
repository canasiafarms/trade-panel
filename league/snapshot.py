"""Снимок рынка на слот: один и тот же вход для всех школ (SPEC §4).
Только бары, закрытые к slot_ms. Текст (числа считает код) + график по каждой монете (принцип 16) + хеш входа."""
import hashlib, io, json, os
import numpy as np
import pandas as pd
from . import config as C, ta
from .data import MS, ms_to_iso

DAY = MS["1d"]


def fp(x):
    """Цена с 4–5 значащими цифрами без экспоненты (61198 -> 61198, 1655.55 -> 1656, 0.0034861 -> 0.003486)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if x == 0:
        return "0"
    if abs(x) >= 1000:
        return f"{x:.0f}"
    dec = max(0, 3 - int(np.floor(np.log10(abs(x)))))
    return f"{x:.{dec}f}"


def pct(a, b):
    return (a / b - 1) * 100


def _asof(df, col, t):
    d = df[df.ts <= t]
    d = d[d[col].notna()] if col in d else d
    return float(d[col].iloc[-1]) if len(d) else np.nan


def fetch_coin(src, sym, slot_ms):
    """Сырые ряды монеты к слоту (только закрытые бары)."""
    out = {}
    spans = {"1d": 130 * DAY, "4h": 45 * DAY, "1h": 4 * DAY}
    for iv, span in spans.items():
        k = src.klines(sym, iv, slot_ms - span, slot_ms)
        out[iv] = k[k.ts + MS[iv] <= slot_ms].reset_index(drop=True)
    out["metrics"] = src.metrics(sym, slot_ms - 8 * DAY, slot_ms)
    out["metrics"] = out["metrics"][out["metrics"].ts <= slot_ms]
    out["funding"] = src.funding(sym, slot_ms - 4 * DAY, slot_ms + 1)
    return out


def coin_features(sym, raw, btc_raw, slot_ms):
    d, h4, h1 = raw["1d"], raw["4h"], raw["1h"]
    if len(d) < 30 or len(h4) < 60 or len(h1) < 24:
        return None
    c = float(h1.c.iloc[-1])
    f = {"sym": sym, "price": c, "last_bar_ms": int(max(h1.ts.iloc[-1] + MS["1h"], h4.ts.iloc[-1] + MS["4h"]))}
    H, L, Cc = (h4[x].values for x in "hlc")
    f["atr4h"] = ta.atr(H, L, Cc)
    f["atr4h_pct"] = f["atr4h"] / c * 100
    dh, dl, dc = (d[x].values for x in "hlc")
    f["atrd_pct"] = ta.atr(dh, dl, dc) / c * 100
    f["struct_d"] = ta.structure(dh, dl, C.PIVOT_K)
    f["struct_4h"] = ta.structure(H, L, C.PIVOT_K)
    f["bos4h"], f["bos4h_age"], f["bos4h_lvl"] = ta.bos(H, L, Cc, C.PIVOT_K)
    f["bosd"], f["bosd_age"], f["bosd_lvl"] = ta.bos(dh, dl, dc, C.PIVOT_K)
    f["liq4h_up"], f["liq4h_dn"] = ta.unswept(H, L, C.PIVOT_K, C.UNSWEPT_MAX_AGE["4h"], c)
    f["liqd_up"], f["liqd_dn"] = ta.unswept(dh, dl, C.PIVOT_K, C.UNSWEPT_MAX_AGE["1d"], c)
    f["pdh"], f["pdl"] = float(d.h.iloc[-1]), float(d.l.iloc[-1])
    wk = d[d.ts < (slot_ms // DAY - (slot_ms // DAY + 3) % 7) * DAY].tail(7)
    f["pwh"], f["pwl"] = (float(wk.h.max()), float(wk.l.min())) if len(wk) else (np.nan, np.nan)
    r20 = d.tail(20)
    f["rng20_hi"], f["rng20_lo"] = float(r20.h.max()), float(r20.l.min())
    f["rng20_pos"] = (c - f["rng20_lo"]) / (f["rng20_hi"] - f["rng20_lo"]) if f["rng20_hi"] > f["rng20_lo"] else np.nan
    w7 = h4.tail(42)
    f["poc7"] = ta.poc(w7.h.values, w7.l.values, w7.c.values, w7.qv.values)
    f["ema20d"] = float(ta.ema(dc, 20)[-1])
    f["vol24"] = float(h1.qv.tail(24).sum())
    f["vol24_x30"] = f["vol24"] / float(d.qv.tail(30).mean()) if len(d) >= 30 else np.nan
    f["vol_med30"] = float(np.median(d.qv.values[-30:]))
    f["in_project_filter"] = bool(f["vol_med30"] >= C.PROJECT_VOL_MED30)
    f["taker_buy24"] = float(h1.tbq.tail(24).sum() / max(h1.qv.tail(24).sum(), 1)) * 100
    # сила против BTC
    bc = btc_raw["1h"].set_index("ts").c
    cc = h1.set_index("ts").c
    for lbl, hrs in (("1d", 24), ("7d", 168), ("30d", 720)):
        if hrs <= 72:
            a0, b0 = cc.iloc[-hrs - 1] if len(cc) > hrs else np.nan, bc.iloc[-hrs - 1] if len(bc) > hrs else np.nan
        else:
            dd, bd = d.set_index("ts").c, btc_raw["1d"].set_index("ts").c
            n = hrs // 24
            a0 = dd.iloc[-n - 1] if len(dd) > n else np.nan
            b0 = bd.iloc[-n - 1] if len(bd) > n else np.nan
        f[f"ret_{lbl}"] = pct(c, a0)
        f[f"rs_{lbl}"] = pct(c, a0) - pct(float(bc.iloc[-1]), b0) if sym != "BTCUSDT" else np.nan
    # поток
    m, fu = raw["metrics"], raw["funding"]
    t = slot_ms
    oi_now = _asof(m, "oi_usd", t)
    f["oi_usd"] = oi_now
    f["oi_24h"] = pct(oi_now, _asof(m, "oi_usd", t - DAY))
    f["oi_7d"] = pct(oi_now, _asof(m, "oi_usd", t - 7 * DAY))
    f["ls_top_pos"] = _asof(m, "ls_top_pos", t)
    f["ls_all"] = _asof(m, "ls_all", t)
    f["ls_all_24h_ago"] = _asof(m, "ls_all", t - DAY)
    f["funding_last"] = float(fu.rate.iloc[-1]) * 100 if len(fu) else np.nan
    f["funding_3d"] = float(fu[fu.ts > t - 3 * DAY].rate.mean()) * 100 if len(fu) else np.nan
    return f


def _struct_word(x):
    return {1: "вверх (HH/HL)", -1: "вниз (LH/LL)", 0: "диапазон"}.get(x, "мало данных")


def _levels(lst, c):
    return ", ".join(f"{fp(p)} ({pct(p, c):+.1f}%, {a} бар назад)" for p, a in lst) or "нет"


def _candles(full, n, fmt, avgn=20):
    """Последние n баров; v = оборот бара к среднему 20 предыдущих (по всей загруженной истории)."""
    avg = full.qv.rolling(avgn, min_periods=5).mean().shift(1).values
    k = full.tail(n)
    avg = avg[-len(k):]
    lines = []
    for i, r in enumerate(k.itertuples()):
        t = pd.Timestamp(r.ts, unit="ms", tz="UTC").strftime(fmt)
        vx = r.qv / avg[i] if avg[i] and not np.isnan(avg[i]) else np.nan
        lines.append(f"{t} {fp(r.o)} {fp(r.h)} {fp(r.l)} {fp(r.c)} v{vx:.1f}")
    return "\n".join(lines)


def coin_text(f, raw):
    c = f["price"]
    s = [f"### {f['sym']}  цена {fp(c)}  | ATR4h {f['atr4h_pct']:.2f}%  ATR D {f['atrd_pct']:.2f}%  | оборот 24ч "
         f"${f['vol24'] / 1e6:,.0f}M (×{f['vol24_x30']:.2f} к среднему дню 30д), покупки по рынку 24ч {f['taker_buy24']:.0f}%"
         + ("" if f["in_project_filter"] else f"; медиана оборота 30д ${f['vol_med30'] / 1e6:,.0f}M — ниже фильтра проекта $300M")]
    s.append(f"Структура: D {_struct_word(f['struct_d'])}; 4h {_struct_word(f['struct_4h'])}. "
             f"Последний BOS 4h: {'вверх' if f['bos4h'] == 1 else 'вниз' if f['bos4h'] == -1 else 'нет'}"
             + (f" {f['bos4h_age']} бар назад, уровень {fp(f['bos4h_lvl'])}" if f['bos4h'] else "")
             + f"; BOS D: {'вверх' if f['bosd'] == 1 else 'вниз' if f['bosd'] == -1 else 'нет'}"
             + (f" {f['bosd_age']} дн назад, уровень {fp(f['bosd_lvl'])}" if f['bosd'] else ""))
    s.append(f"Неснятые свинги 4h: сверху {_levels(f['liq4h_up'], c)}; снизу {_levels(f['liq4h_dn'], c)}")
    s.append(f"Неснятые свинги D: сверху {_levels(f['liqd_up'], c)}; снизу {_levels(f['liqd_dn'], c)}")
    s.append(f"Уровни: вчера H {fp(f['pdh'])} L {fp(f['pdl'])}; прошлая неделя H {fp(f['pwh'])} L {fp(f['pwl'])}; "
             f"диапазон 20д {fp(f['rng20_lo'])}–{fp(f['rng20_hi'])}, цена на {f['rng20_pos']:.2f} от низа; "
             f"POC 7д {fp(f['poc7'])}; EMA20 D {fp(f['ema20d'])}")
    if f["sym"] != "BTCUSDT":
        s.append(f"Ход: 1д {f['ret_1d']:+.1f}% 7д {f['ret_7d']:+.1f}% 30д {f['ret_30d']:+.1f}%; против BTC: "
                 f"1д {f['rs_1d']:+.1f}% 7д {f['rs_7d']:+.1f}% 30д {f['rs_30d']:+.1f}%")
    else:
        s.append(f"Ход: 1д {f['ret_1d']:+.1f}% 7д {f['ret_7d']:+.1f}% 30д {f['ret_30d']:+.1f}%")
    s.append(f"Поток: funding {f['funding_last']:.4f}% (ср. 3д {f['funding_3d']:.4f}%); OI ${f['oi_usd'] / 1e6:,.0f}M, "
             f"24ч {f['oi_24h']:+.1f}%, 7д {f['oi_7d']:+.1f}%; L/S позиций топ-трейдеров {f['ls_top_pos']:.2f}; "
             f"L/S всех счетов {f['ls_all']:.2f} (сутки назад {f['ls_all_24h_ago']:.2f})")
    s.append("Свечи D (дата O H L C, v = оборот к среднему 20 баров):\n" + _candles(raw["1d"], C.N_D, "%m-%d"))
    s.append("Свечи 4h (UTC):\n" + _candles(raw["4h"], C.N_4H, "%m-%d %H"))
    s.append("Свечи 1h (UTC):\n" + _candles(raw["1h"], C.N_1H, "%m-%d %H"))
    return "\n".join(s)


def macro_text(slot_ms, path=C.MACRO_FILE):
    try:
        cal = pd.read_csv(path)
    except Exception:
        return "Макро-календарь недоступен."
    t = pd.to_datetime(cal.t_utc, utc=True)
    now = pd.Timestamp(slot_ms, unit="ms", tz="UTC")
    sel = cal[(t >= now - pd.Timedelta("24h")) & (t <= now + pd.Timedelta("72h"))]
    if not len(sel):
        return "Макро-события (FOMC, CPI, NFP, PPI) в окне −24…+72 ч: нет."
    rows = [f"{r.event} {pd.Timestamp(r.t_utc).strftime('%m-%d %H:%M')} UTC" for r in sel.itertuples()]
    return "Макро-события в окне −24…+72 ч: " + "; ".join(rows)


def chart_png(sym, raw, f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 5.6), dpi=100, gridspec_kw={"height_ratios": [4, 1]}, sharex="col")
    for col, (iv, n, title) in enumerate((("1d", 90, "D"), ("4h", 90, "4h"))):
        k = raw[iv].tail(n).reset_index(drop=True)
        ax, axv = axes[0, col], axes[1, col]
        up = k.c >= k.o
        x = np.arange(len(k))
        ax.vlines(x, k.l, k.h, color=np.where(up, "#1a9850", "#d73027"), linewidth=0.8)
        ax.bar(x, (k.c - k.o).abs().clip(lower=k.c * 1e-5), bottom=np.minimum(k.o, k.c), width=0.7,
               color=np.where(up, "#1a9850", "#d73027"))
        axv.bar(x, k.qv, width=0.7, color=np.where(up, "#91cf60", "#fc8d59"))
        lv = (f["liqd_up"] + f["liqd_dn"]) if iv == "1d" else (f["liq4h_up"] + f["liq4h_dn"])
        for p, _ in lv:
            ax.axhline(p, color="#4575b4", linewidth=0.6, linestyle="--")
        if iv == "4h":
            for p, cl in ((f["pdh"], "#984ea3"), (f["pdl"], "#984ea3"), (f["poc7"], "#ff7f00")):
                ax.axhline(p, color=cl, linewidth=0.7, linestyle=":")
        lo, hi = k.l.min(), k.h.max()
        ax.set_ylim(lo - (hi - lo) * 0.03, hi + (hi - lo) * 0.03)
        tick = np.linspace(0, len(k) - 1, 6).astype(int)
        axv.set_xticks(tick)
        axv.set_xticklabels([pd.Timestamp(k.ts[i], unit="ms", tz="UTC").strftime("%m-%d" if iv == "1d" else "%m-%d %H")
                             for i in tick], fontsize=7)
        ax.set_title(f"{sym} {title}  (синие — неснятые свинги, фиолет. — вчерашние H/L, оранж. — POC 7д)", fontsize=8)
        ax.tick_params(labelsize=7)
        axv.tick_params(labelsize=6)
        ax.yaxis.tick_right()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def build(src, slot_ms, coins, with_charts=True, log=print):
    raws, feats, skipped = {}, {}, []
    from concurrent.futures import ThreadPoolExecutor
    allc = ["BTCUSDT"] + [s for s in coins if s != "BTCUSDT"]

    def one(s):
        try:
            return s, fetch_coin(src, s, slot_ms)
        except Exception as e:
            log(f"{s}: ошибка данных {e}")
            return s, None
    with ThreadPoolExecutor(4) as ex:
        for s, r in ex.map(one, allc):
            if r is not None:
                raws[s] = r
    if "BTCUSDT" not in raws:
        raise RuntimeError("нет данных BTC — слот не строится")
    btc = raws["BTCUSDT"]
    for s in coins:
        if s not in raws:
            skipped.append(s)
            continue
        fe = coin_features(s, raws[s], btc, slot_ms)
        if fe is None:
            skipped.append(s)
            continue
        if fe["last_bar_ms"] > slot_ms:
            raise AssertionError(f"подсмотр: {s} бар закрыт после слота")
        feats[s] = fe
    # общий фон
    bf = feats.get("BTCUSDT")
    above = [f["price"] > f["ema20d"] for f in feats.values()]
    regime = None
    if bf:
        sd, s4 = bf["struct_d"], bf["struct_4h"]
        regime = 1 if (sd == 1 and s4 == 1) else -1 if (sd == -1 and s4 == -1) else 0
    head = [f"# Снимок рынка {ms_to_iso(slot_ms)} UTC (слот лиги, {C.SNAPSHOT_VERSION})",
            "Все бары закрыты к этому времени. Цены — Binance USDT-M перпетуалы.",
            f"Фон: BTC структура D {_struct_word(bf['struct_d'])}, 4h {_struct_word(bf['struct_4h'])}; "
            f"режим BTC D+4H: {'за лонги' if regime == 1 else 'за шорты' if regime == -1 else 'смешанный'}. "
            f"Ширина: {sum(above)} из {len(above)} монет выше EMA20 D." if bf else "Фон BTC: нет данных.",
            macro_text(slot_ms),
            f"Монеты ({len(feats)}): " + ", ".join(feats)]
    text = "\n".join(head) + "\n\n" + "\n\n".join(coin_text(feats[s], raws[s]) for s in feats)
    images = {}
    if with_charts:
        for s in feats:
            images[s] = chart_png(s, raws[s], feats[s])
    h = hashlib.sha256(text.encode())
    for s in sorted(images):
        h.update(images[s])
    return {"slot_ms": slot_ms, "coins": list(feats), "skipped": skipped, "text": text, "images": images,
            "hash": h.hexdigest(), "features": feats, "btc_regime": regime, "raws": raws}


def save(snap, d=C.SNAP_DIR):
    tag = pd.Timestamp(snap["slot_ms"], unit="ms", tz="UTC").strftime("%Y%m%d_%H")
    p = os.path.join(d, tag)
    os.makedirs(p, exist_ok=True)
    with open(os.path.join(p, "snapshot.md"), "w", encoding="utf-8") as fh:
        fh.write(snap["text"])
    for s, b in snap["images"].items():
        with open(os.path.join(p, f"{s}.png"), "wb") as fh:
            fh.write(b)
    feats = {s: {k: (v if not isinstance(v, (np.floating, np.integer)) else v.item()) for k, v in f.items()}
             for s, f in snap["features"].items()}
    with open(os.path.join(p, "features.json"), "w", encoding="utf-8") as fh:
        json.dump({"hash": snap["hash"], "features": feats}, fh, ensure_ascii=False, default=str)
    return p
