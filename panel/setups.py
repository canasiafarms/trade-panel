"""Выкладка прогонов генераторов сетапов (движок paper, код зафиксирован хэшем) для ветки стратегий (RV1 и др.).

Вход: реестры backtest_registry.sqlite прогонов A (2021–2023) и B (2024–2026).
Выход (DURABLE/setups/):
  setups.parquet          — все записи реестра (real / rejected / shadow_rr / placebo / confluence) + производные поля;
  setups_snapshot.parquet — uid + снимок панелей на момент решения (factory.enrich: f_* последнего закрытого часа,
                            d_* последнего закрытого дня); соединять по uid (id движка не уникален). Пересобирается без перепрогона движка.
Запуск: python -m panel.setups RUN_A_DIR [RUN_B_DIR ...] --hash 72be0cf2a4a6
"""
import argparse, json, os, sqlite3, time
import numpy as np, pandas as pd
from . import config as C

FAMILY = {"ash": "level", "clarence": "level", "ob_nf_vgt2": "level", "ob_nf_vmax": "level", "storyline_v2": "level",
          "ict_fvg": "move", "ict_ote": "move", "pa_breakout": "move", "range": "move"}
FAMILY_RU = {"level": "от уровня", "move": "по движению"}


def load_registry(run_dir, tag):
    con = sqlite3.connect(os.path.join(run_dir, "backtest_registry.sqlite"))
    d = pd.read_sql("SELECT * FROM trades", con)
    con.close()
    d["run"] = tag
    return d


def derive(d, code_hash):
    d = d.copy()
    d["family"] = d["strategy"].map(FAMILY)
    d["family_ru"] = d["family"].map(FAMILY_RU)
    d["t_decision"] = d["t_signal"].astype("int64")        # закрытие сигнального 15m бара, мс UTC
    d["stop_original"] = d["stop"]
    d["R_net"] = d["R"]
    d["closed_by_stop"] = (d["exit_reason"] == "stop").astype(np.int8)
    d["stop_time"] = np.where(d["closed_by_stop"] == 1, d["exit_time"], np.nan)   # время бара, где сработал исходный стоп
    d["target1"] = [_target1(t, e, s_, dr) for t, e, s_, dr in zip(d["tps"], d["plan_entry"], d["stop"], d["direction"])]
    d["code_hash"] = code_hash
    # id движка не уникален (~0.1%: разные сетапы одной стратегии в один момент с разными уровнями) -> uid
    n = d.groupby("id").cumcount()
    d["uid"] = np.where(n == 0, d["id"], d["id"] + "#" + n.astype(str))
    return d


def _target1(tps, entry, stop, direction):
    """Первая цель в цене из строки tps ('1.1Rx0.1' — кратное R от плановой цены входа, '38275.1x0.5' — цена)."""
    try:
        first = str(tps).split(";")[0].split("x")[0]
        if first.endswith("R"):
            k = float(first[:-1])
            risk = abs(float(entry) - float(stop))
            return float(entry) + (k * risk if direction == "long" else -k * risk)
        return float(first)
    except (ValueError, TypeError):
        return np.nan


def snapshot(d):
    from . import factory as FX
    s = d[["uid", "symbol", "t_decision"]].rename(columns={"symbol": "sym"})
    e = FX.enrich(s, t_col="t_decision", sym_col="sym")
    keep = ["uid"] + [c for c in e.columns if c.startswith(("f_", "d_"))]
    return e[keep]


def main():
    """По кускам (реестр всех прогонов в памяти не помещается: A на 198 монет занял 8.3 ГБ): каждый прогон —
    производные поля, снимок, зоны в parts/, затем склейка duckdb в три файла."""
    import duckdb
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="папки прогонов; метка = имя папки")
    ap.add_argument("--hash", required=True)
    ap.add_argument("--out", default=os.path.join(C.DURABLE, "setups"))
    ap.add_argument("--work", default="/home/user/data/setups_parts")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    meta = dict(built_at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), code_hash=a.hash, runs=a.runs,
                panel_version=C.PANEL_VERSION, by_kind={}, by_strategy_real={}, rows=0)
    for r in a.runs:
        tag = os.path.basename(r.rstrip("/"))
        d = derive(load_registry(r, tag), a.hash)
        d["uid"] = tag + ":" + d["uid"].astype(str)
        sn = snapshot(d)
        d = d.merge(sn[["uid", "f_btc_regime"]].rename(columns={"f_btc_regime": "regime_d4h"}), on="uid", how="left")
        for c in d.columns:
            if d[c].dtype == object:
                d[c] = d[c].astype("string")
        d.to_parquet(os.path.join(a.work, f"s_{tag}.parquet"), index=False)
        sn.to_parquet(os.path.join(a.work, f"n_{tag}.parquet"), index=False)
        zone_touches(d).merge(zone_touches_side(d), on="uid", how="left").to_parquet(
            os.path.join(a.work, f"z_{tag}.parquet"), index=False)
        meta["rows"] += int(len(d))
        for k, v in d["kind"].value_counts().items():
            meta["by_kind"][k] = meta["by_kind"].get(k, 0) + int(v)
        for k, v in d[d.kind == "real"]["strategy"].value_counts().items():
            meta["by_strategy_real"][k] = meta["by_strategy_real"].get(k, 0) + int(v)
        print(tag, len(d), flush=True)
        del d, sn
    # хранилище проекта не держит файлы > ~500 МБ: выкладка по прогонам, папка на файл-тип
    import shutil
    con = duckdb.connect()
    nd = con.execute(f"SELECT count(*) - count(DISTINCT uid) FROM '{os.path.join(a.work, 's_*.parquet')}'").fetchone()[0]
    assert nd == 0, "uid не уникален"
    for pre, name in (("s", "setups"), ("n", "snapshot"), ("z", "zones")):
        dd = os.path.join(a.out, name)
        os.makedirs(dd, exist_ok=True)
        for f in sorted(os.listdir(a.work)):
            if f.startswith(pre + "_") and f.endswith(".parquet"):
                shutil.copyfile(os.path.join(a.work, f), os.path.join(dd, f[len(pre) + 1:]))
    meta["layout"] = "setups/<run>.parquet, snapshot/<run>.parquet, zones/<run>.parquet; соединять по uid"
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(meta, ensure_ascii=False, default=str))


# ---------------- касания зоны входа на 4h и D (заявка ветки стратегий 03.12, правила R01/R12 «нетронутый уровень») ----
ZONE_DOC = """Зона Z = m_entry_zone (два числа), иначе [m_key_level, m_key_level]; расширение ±0.25·ATR(14) этого ТФ
(в долях цены, последний закрытый бар). Касание = закрытый бар 4h/D, чей диапазон [low, high] пересекает расширенную
зону; подряд идущие касающиеся бары = один эпизод. Эпизод, который идёт на последнем закрытом баре перед t_decision,
— «текущий подход» (zt_now_*), в счёт касаний НЕ входит. Окно: 4h — 180 баров (30 дн.), D — 90 баров.
Колонки: zt_n_{4h,D} — число прошлых эпизодов в окне (0 = нетронутая в окне), zt_last_ago_* / zt_first_ago_* —
баров от конца последнего / начала первого прошлого эпизода до t_decision, zt_now_* — 1, если цена в зоне сейчас.
Только закрытые бары: бар учитывается, если его закрытие <= t_decision."""
ZONE_TF = {"4h": (4 * 3_600_000, 180), "D": (86_400_000, 90)}


def _zone(row):
    z = row["m_entry_zone"]
    if isinstance(z, str) and z:
        import re
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", z.replace("np.float64", ""))]
        if len(nums) >= 2:
            return min(nums[:2]), max(nums[:2])
    k = row["m_key_level"]
    return (float(k), float(k)) if pd.notna(k) else (np.nan, np.nan)


def zone_touches(d, parq=C.PARQ):
    from . import features as FE
    out = []
    for sym, g in d.groupby("symbol", sort=False):
        p = os.path.join(parq, "klines", f"{sym}.parquet")
        if not os.path.exists(p):
            continue
        k = pd.read_parquet(p, columns=["ts", "o", "h", "l", "c"]).drop_duplicates("ts").sort_values("ts")
        z = np.array([_zone(r) for _, r in g[["m_entry_zone", "m_key_level"]].iterrows()], float).reshape(-1, 2)
        t = g["t_decision"].to_numpy(np.int64)
        res = {"uid": g["uid"].to_numpy()}
        for tf, (P, W) in ZONE_TF.items():
            b = k.assign(b=k.ts // P * P).groupby("b").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
            bt = b.index.to_numpy(np.int64)
            h, l, c = (b[x].to_numpy(float) for x in "hlc")
            ap = FE.atr_pct(h, l, c, 14)
            last = np.searchsorted(bt + P, t, side="right") - 1      # последний бар с закрытием <= t
            n_, la, fa, now = (np.full(len(t), np.nan) for _ in range(4))
            for i in range(len(t)):
                j = last[i]
                if j < 1 or not np.isfinite(z[i, 0]) or not np.isfinite(ap[j]):
                    continue
                tol = 0.25 * ap[j] * z[i, 1]
                a0 = max(0, j - W + 1)
                hit = (l[a0:j + 1] <= z[i, 1] + tol) & (h[a0:j + 1] >= z[i, 0] - tol)
                now[i] = float(hit[-1])
                if hit[-1]:                       # отрезать текущий эпизод
                    k_ = len(hit) - 1
                    while k_ >= 0 and hit[k_]:
                        k_ -= 1
                    hit = hit[:k_ + 1]
                starts = np.where(hit & ~np.r_[False, hit[:-1]])[0]
                ends = np.where(hit & ~np.r_[hit[1:], False])[0]
                n_[i] = len(starts)
                if len(starts):
                    L = j - a0
                    la[i], fa[i] = L - ends[-1], L - starts[0]
            res.update({f"zt_n_{tf}": n_, f"zt_last_ago_{tf}": la, f"zt_first_ago_{tf}": fa, f"zt_now_{tf}": now})
        out.append(pd.DataFrame(res))
    return pd.concat(out, ignore_index=True)



ZONE2_DOC = """Вариант 2 (заявка ветки стратегий для R01/R12, 03.12). Сторона: для лонга зона — опора снизу, для шорта —
сопротивление сверху. Формирование зоны = первый закрытый бар после последнего закрытия на «чужой» стороне (лонг:
close < низ − tol, шорт: close > верх + tol); если в окне чужой стороны не было — формирование раньше окна (возраст =
окно, флаг zt2_age_cens_* = 1). Касание своей стороны = эпизод пересечения зоны, перед которым закрытие было на своей
стороне (лонг: выше верх + tol). Текущий подход не считается. Окна: 4h 540 баров (90 дн.), D 365 баров.
Колонки: zt2_n_{4h,D}, zt2_age_{4h,D} (баров от формирования до t_decision), zt2_age_cens_*, zt2_last_ago_*."""
ZONE2_TF = {"4h": (4 * 3_600_000, 540), "D": (86_400_000, 365)}


def zone_touches_side(d, parq=C.PARQ):
    from . import features as FE
    out = []
    for sym, g in d.groupby("symbol", sort=False):
        p = os.path.join(parq, "klines", f"{sym}.parquet")
        if not os.path.exists(p):
            continue
        k = pd.read_parquet(p, columns=["ts", "h", "l", "c"]).drop_duplicates("ts").sort_values("ts")
        z = np.array([_zone(r) for _, r in g[["m_entry_zone", "m_key_level"]].iterrows()], float).reshape(-1, 2)
        t = g["t_decision"].to_numpy(np.int64)
        lg = (g["direction"].astype(str) == "long").to_numpy()
        res = {"uid": g["uid"].to_numpy()}
        for tf, (P, W) in ZONE2_TF.items():
            b = k.assign(b=k.ts // P * P).groupby("b").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
            bt = b.index.to_numpy(np.int64)
            h, l, c = (b[x].to_numpy(float) for x in "hlc")
            ap = FE.atr_pct(h, l, c, 14)
            last = np.searchsorted(bt + P, t, side="right") - 1
            n_, age, cens, la = (np.full(len(t), np.nan) for _ in range(4))
            for i in range(len(t)):
                j = last[i]
                if j < 1 or not np.isfinite(z[i, 0]) or not np.isfinite(ap[j]):
                    continue
                lo, hi = z[i]
                tol = 0.25 * ap[j] * hi
                a0 = max(0, j - W + 1)
                cc, hh, ll = c[a0:j + 1], h[a0:j + 1], l[a0:j + 1]
                other = (cc < lo - tol) if lg[i] else (cc > hi + tol)
                own = (cc > hi + tol) if lg[i] else (cc < lo - tol)
                w = np.where(other)[0]
                f0 = w[-1] + 1 if len(w) else 0          # формирование
                cens[i] = float(len(w) == 0)
                L = j - a0
                age[i] = L - f0 + 1
                hit = (ll <= hi + tol) & (hh >= lo - tol)
                hit[:f0] = False
                if hit[-1]:
                    k_ = len(hit) - 1
                    while k_ >= 0 and hit[k_]:
                        k_ -= 1
                    hit[k_ + 1:] = False
                st = np.where(hit & ~np.r_[False, hit[:-1]])[0]
                st = st[(st > 0) & own[np.maximum(st - 1, 0)]]   # перед эпизодом закрытие на своей стороне
                n_[i] = len(st)
                if len(st):
                    la[i] = L - st[-1]
            res.update({f"zt2_n_{tf}": n_, f"zt2_age_{tf}": age, f"zt2_age_cens_{tf}": cens, f"zt2_last_ago_{tf}": la})
        out.append(pd.DataFrame(res))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    main()
