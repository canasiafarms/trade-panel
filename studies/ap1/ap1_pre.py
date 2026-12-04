"""AP1, шаги до исходов (запись v1.0 §4 трети и §8). Только признаки; исходы не считаются и не читаются.
Вход: OUT/ap1_events_raw.parquet, OUT/ap1_zones.parquet. Выход: OUT/ap1_events.parquet (с третями и флагами),
OUT/ap1_pre_outcomes.md (таблицы §8).
Трети (§4): по прошлым 365 дням событий той же монеты (обе стороны вместе, строго раньше t2); если прошлых событий
с непустым значением < 30 — по всем событиям сборки (109 монет, когда-либо входивших в топ-40) за прошлые 365 дней.
Нижняя треть: x ≤ q(1/3), верхняя: x > q(2/3). A2 = скорость и откат в нижней трети; быстрый подход = скорость в верхней.
Чистка данных (до исходов): atr1h/L < 1e-4 (ATR из баров без торгов после листинга) -> bad = 1; d_oi = ±inf или −1
(OI на краю = 0) -> пусто."""
import os, sys
import numpy as np, pandas as pd

D = 86_400_000
P1_END = int(pd.Timestamp("2024-01-01", tz="UTC").value // 10**6)
CLOSED = int(pd.Timestamp("2026-12-01", tz="UTC").value // 10**6)
VARS = ["speed", "pullback_atr", "d_oi", "btc_move_atr", "age_h", "height_atr"]


def thirds(e, col, win=365 * D, min_n=30):
    t = e["t2"].to_numpy(np.int64)
    x = e[col].to_numpy(float)
    out = np.full(len(e), np.nan)
    src = np.zeros(len(e), np.int8)          # 1 монета, 2 вселенная
    og = np.argsort(t, kind="stable")
    gt, gx = t[og], x[og]
    for sym, idx in e.groupby("sym").indices.items():
        idx = idx[np.argsort(t[idx], kind="stable")]
        ts, xs = t[idx], x[idx]
        for k, i in enumerate(idx):
            if not np.isfinite(x[i]):
                continue
            a = np.searchsorted(ts, t[i] - win, "left")
            b = np.searchsorted(ts, t[i], "left")             # строго раньше
            ref = xs[a:b]
            ref = ref[np.isfinite(ref)]
            s = 1
            if len(ref) < min_n:
                a2 = np.searchsorted(gt, t[i] - win, "left")
                b2 = np.searchsorted(gt, t[i], "left")
                ref = gx[a2:b2]
                ref = ref[np.isfinite(ref)]
                s = 2
                if len(ref) < min_n:
                    continue
            q1, q2 = np.quantile(ref, [1 / 3, 2 / 3])
            out[i] = 0 if x[i] <= q1 else (2 if x[i] > q2 else 1)
            src[i] = s
    return out, src


def md(t):
    t = t.reset_index()
    rows = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    for r in t.itertuples(index=False):
        rows.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(rows)


def pct(x):
    return f"{100 * x:.1f}%"


def main(out):
    e = pd.read_parquet(os.path.join(out, "ap1_events_raw.parquet"))
    z = pd.read_parquet(os.path.join(out, "ap1_zones.parquet"))
    e["bad"] = ((e["bad"] > 0) | ~(e["atr1h"] / e["L"] >= 1e-4)).astype(int)
    e.loc[~np.isfinite(e["d_oi"]) | (e["d_oi"] <= -1), "d_oi"] = np.nan
    for c in ["speed", "pullback_atr", "height_atr"]:
        e.loc[e["bad"] == 1, c] = np.nan
    for c in VARS:
        e[f"{c}_t3"], e[f"{c}_t3src"] = thirds(e, c)
    e["A2"] = np.where(e.speed_t3.isna() | e.pullback_atr_t3.isna(), np.nan, ((e.speed_t3 == 0) & (e.pullback_atr_t3 == 0)).astype(float))
    e["fast"] = np.where(e.speed_t3.isna(), np.nan, (e.speed_t3 == 2).astype(float))
    e["A3"] = e["a3"]
    e["has_t3"] = (e["t3"] > 0).astype(int)
    e["year"] = pd.to_datetime(e.t2, unit="ms").dt.year
    e["period"] = np.where(e.t2 < P1_END, "P1", "P2")
    e["day"] = e.t2 // D * D
    e.to_parquet(os.path.join(out, "ap1_events.parquet"), index=False)

    L = ["# AP1 — шаги до исходов (§8 записи v1.0)", "",
         f"Собрано {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC, до первого исхода. Исходы не считались. Код studies/ap1/ap1_events.py, ap1_pre.py.",
         f"События: {len(e)} (лонг {int((e.side == 1).sum())}, шорт {int((e.side == -1).sum())}); монет {e.sym.nunique()}; bad {int(e.bad.sum())}.",
         "Трети: по прошлым 365 дням событий той же монеты (обе стороны вместе), при < 30 прошлых — по всем событиям сборки.", ""]
    ev = e[e.bad == 0]
    z["year"] = pd.to_datetime(z.t_conf, unit="ms").dt.year
    z["touched"] = z.t2 > 0
    z["expired"] = z.end == 2                     # end: 1 касание, 2 истекла (30 дней), 3 конец данных
    z["data_end"] = z.end == 3
    # 1
    L += ["## 1. Зоны, касания, истёкшие; T3; бары с несколькими зонами", "",
          "zones — подтверждённые зоны; armed — был взвод (закрытие дальше L ± 2 ATR(1h)); touched — касание за 30 дней; "
          "touched_unarmed — касание без взвода (не событие); expired — 30 дней без касания (база «не торгуем»); data_end — обрезаны концом данных; "
          "events — события после правила «одно на бар» (зоны, снятые тем же баром, не события); t3_share — доля событий с T3; "
          "multi_zone_share — доля событий, где бар T2 снял больше одной зоны.", ""]
    for uni in ("all", "u_main", "d_univ"):
        zz = z if uni == "all" else z[z[uni] == 1]
        ee = ev if uni == "all" else ev[ev[uni] == 1]
        t = zz.groupby(["year", "side"]).agg(zones=("L", "size"), armed=("armed", "sum"), touched=("touched", "sum"),
                                              expired=("expired", "sum"), data_end=("data_end", "sum"),
                                              touched_unarmed=("touched", lambda s: int((s & ~zz.loc[s.index, "armed"]).sum())))
        t2 = ee.groupby(["year", "side"]).agg(events=("L", "size"), t3_share=("has_t3", "mean"), multi_zone_share=("n_zones_bar", lambda s: (s > 1).mean()))
        t = t.join(t2)
        L += [f"### Вселенная {uni} (зоны — по дню подтверждения; события — по дню T2)", "", md(t), ""]
    # 2
    L += ["## 2. Доли A2, A3, «быстрый подход» и пересечения (u_main)", ""]
    for per in ("P1", "P2"):
        x = ev[(ev.u_main == 1) & (ev.period == per)]
        n = len(x)
        r = {"событий": n, "A2=1": pct((x.A2 == 1).mean()), "A2 пусто": pct(x.A2.isna().mean()), "A3=1": pct((x.A3 == 1).mean()),
             "A3=0": pct((x.A3 == 0).mean()), "A3 пусто": pct(x.A3.isna().mean()), "быстрый": pct((x.fast == 1).mean()),
             "A2&A3": pct(((x.A2 == 1) & (x.A3 == 1)).mean()), "быстрый&T3": pct(((x.fast == 1) & (x.has_t3 == 1)).mean()),
             "A2&быстрый": pct(((x.A2 == 1) & (x.fast == 1)).mean())}
        L += [f"- {per}: " + "; ".join(f"{k} {v}" for k, v in r.items())]
    L += [""]
    # 3
    L += ["## 3. Высота и длина подхода; сдвинутое начало", ""]
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    for c, nm in (("height_atr", "высота, ATR(1h)"), ("appr_bars", "длина, баров 15m")):
        s = ev.loc[ev.u_main == 1, c]
        L += [f"- {nm} (u_main): " + ", ".join(f"p{int(k * 100)} {v:.2f}" for k, v in zip(q, s.quantile(q)))]
    L += [f"- доля сдвинутого начала подхода (u_main): {pct(ev.loc[ev.u_main == 1, 'start_shifted'].mean())}", ""]
    # 4
    L += ["## 4. Дни с событиями и единицы «монета, сторона, день» (u_main)", "", "| период | группа | событий | дней | единиц |", "|---|---|---|---|---|"]
    groups = {"H-AP-1 (все, A2 не пусто)": lambda x: x[x.A2.notna()], "H-AP-1: A2=1": lambda x: x[x.A2 == 1],
              "H-AP-2 (A3 не пусто)": lambda x: x[x.A3.notna()], "H-AP-2: A3=1": lambda x: x[x.A3 == 1],
              "H-AP-3 (быстрый)": lambda x: x[x.fast == 1], "H-AP-3: быстрый и T3": lambda x: x[(x.fast == 1) & (x.has_t3 == 1)]}
    weak = []
    for per in ("P1", "P2"):
        base = ev[(ev.u_main == 1) & (ev.period == per)]
        for g, f in groups.items():
            x = f(base)
            L += [f"| {per} | {g} | {len(x)} | {x.day.nunique()} | {len(x.drop_duplicates(['sym', 'side', 'day']))} |"]
            if per == "P1" and len(x) < 300:
                weak.append(g)
    L += [""]
    # 5
    L += ["## 5. Доля пустых A6 (изменение OI) по годам", ""]
    L += ["| год | все | u_main |", "|---|---|---|"]
    for y, x in ev.groupby("year"):
        L += [f"| {y} | {pct(x.d_oi.isna().mean())} | {pct(x.loc[x.u_main == 1, 'd_oi'].isna().mean())} |"]
    L += [""]
    # 6
    L += ["## 6. Слабые группы (< 300 событий на P1, u_main)", "",
          ("- " + "; ".join(weak) + " — проверка заранее помечается «очень слабая»; определения не меняются.") if weak else "- нет: во всех группах утверждений на P1 ≥ 300 событий.", ""]
    L += ["## Источник третей", ""]
    for c in ["speed", "pullback_atr", "d_oi"]:
        s = ev[f"{c}_t3src"]
        L += [f"- {c}: по монете {pct((s == 1).mean())}, по вселенной {pct((s == 2).mean())}, пусто {pct((s == 0).mean())}"]
    open(os.path.join(out, "ap1_pre_outcomes.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
