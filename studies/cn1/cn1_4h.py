"""CN1, вторичная строка «ТФ 1H против 4H» (запись 13-prereg-CN1-v1.0 §Вторичное): те же правила на f_c4h_*.
Сигнальный бар — закрытый 4h-бар; в часовой панели это строки, где ts + 1ч кратно 4 ч (f_c4h_* обновляются на них).
Зона: условие f_liq_dn_4h ≤ 0.5 или f_liq_dn_D ≤ 0.5 (шорт — up) на закрытии любого из трёх предыдущих 4h-баров
(память три бара сигнального ТФ). Классы: fig4_zone (молот / поглощение / просвет 4h в сторону сделки) и K1_4 (зона, без фигуры).
Одно событие на (монета, сторона, класс) за 24 ч. Вселенная u_main по дню решения (закрытие 4h-бара), как у 1h.
Вход open следующего 4h-бара (= open часа ts + 1ч); стоп ряда А: min(low двух 4h-баров) − 0.1·ATR14(4h)
(шорт: max(high) + 0.1·ATR4h); цель 3R; срок 10 дней (240 ч), выход по close последнего часа; путь 1h (стоп и цель
в одном часе = стоп). Ряд Б 4h (печать): стоп 1·ATR4h, цель 3·ATR4h. Издержки как у CN1 (0.07% на вход и выход), funding.
python cn1_4h.py OUT_DIR [--events-only] [--dry]"""
import os, sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/user/trade-panel"); sys.path.insert(0, os.path.dirname(__file__))
from cn1_events import universe, dedup, PANEL, PARQ, CLOSED
from cn1_outcomes import run_geom
from panel.custom import bar_path

H, D, H4 = 3_600_000, 86_400_000, 14_400_000
COLS = ["ts", "f_tradable", "close", "f_atr4h_pct", "f_liq_dn_4h", "f_liq_dn_D", "f_liq_up_4h", "f_liq_up_D",
        "f_c4h_hammer", "f_c4h_engulf", "f_c4h_pierce", "f_c4h_vol_rel"]


def one(args):
    sym, days, outcomes, dry = args
    P = bar_path(sym, "1h", PARQ)
    ts, o, h, l, c = P["ts"], P["o"], P["h"], P["l"], P["c"]
    n = len(ts)
    g = pd.read_parquet(os.path.join(PANEL, "sym", f"{sym}.parquet"), columns=COLS).drop_duplicates("ts").set_index("ts").reindex(ts)
    rows = np.flatnonzero((ts + H) % H4 == 0)                     # закрытия 4h-баров
    rows = rows[(rows >= 7) & (rows + 1 < n)]
    if not len(rows):
        return None
    t = ts[rows]
    inu = np.isin(((t + H) // D) * D, days)
    ok = inu & (g.f_tradable.to_numpy()[rows] == 1) & np.isfinite(o[rows + 1]) & (t + H < CLOSED)
    lo4 = np.array([np.nanmin(l[i - 3:i + 1]) for i in rows]); lo4p = np.array([np.nanmin(l[i - 7:i - 3]) for i in rows])
    hi4 = np.array([np.nanmax(h[i - 3:i + 1]) for i in rows]); hi4p = np.array([np.nanmax(h[i - 7:i - 3]) for i in rows])
    a4 = g.f_atr4h_pct.to_numpy()[rows] * g.close.to_numpy()[rows]
    out = []
    for side, s in (("L", 1), ("S", -1)):
        la, lb = (g.f_liq_dn_4h.to_numpy()[rows], g.f_liq_dn_D.to_numpy()[rows]) if s == 1 else (g.f_liq_up_4h.to_numpy()[rows], g.f_liq_up_D.to_numpy()[rows])
        pz = ((la <= 0.5) | (lb <= 0.5)).astype(float)
        sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]
        # предыдущие три 4h-закрытия: строки rows соседние по 4h, если без пропусков сетки
        cont = lambda k: np.r_[np.full(k, False), (t[k:] - t[:-k]) == k * H4]
        zone = ((sh(pz, 1) == 1) & cont(1)) | ((sh(pz, 2) == 1) & cont(2)) | ((sh(pz, 3) == 1) & cont(3))
        fig = (g.f_c4h_hammer.to_numpy()[rows] == s) | (g.f_c4h_engulf.to_numpy()[rows] == s) | (g.f_c4h_pierce.to_numpy()[rows] == s)
        for name, m in (("fig4_zone", ok & zone & fig), ("K1_4", ok & zone & ~fig)):
            k = np.flatnonzero(dedup(t, m))
            if not len(k):
                continue
            if dry:     # проверка кода: случайные 4h-закрытия той же монеты вместо событий (исходы записи не читаются)
                k = np.sort(np.random.default_rng(len(k) + s).choice(np.flatnonzero(ok), len(k)))
            i = rows[k]; e = i + 1; en = o[e]; A4 = a4[k]
            df = pd.DataFrame(dict(sym=sym, ts=t[k], side=s, cls=name, vol15=g.f_c4h_vol_rel.to_numpy()[i] >= 1.5))
            if outcomes:
                sd = np.full(len(k), s, np.int64)
                stopA = np.where(s == 1, np.minimum(lo4[k], lo4p[k]) - 0.1 * A4, np.maximum(hi4[k], hi4p[k]) + 0.1 * A4)
                riskA = (en - stopA) * s
                hz = np.full(len(k), 240, np.int64)
                RA, GA, CA, cdA = run_geom(P, e.astype(np.int64), sd, stopA, en + s * 3 * riskA, hz, en)
                RB, GB, CB, cdB = run_geom(P, e.astype(np.int64), sd, en - s * A4, en + s * 3 * A4, hz, en)
                df = df.assign(R_A=RA, G_A=GA, cost_A=CA, code_A=cdA, R_B=RB, code_B=cdB, risk_pct_A=riskA / en)
                bad = ~np.isfinite(A4) | ~(riskA > 0)
                df.loc[bad, ["R_A", "R_B"]] = np.nan
            out.append(df)
    return pd.concat(out) if out else None


def main(outd, outcomes=True, dry=False):
    u = universe()
    days = u.groupby("sym")["day_active"].apply(lambda x: np.sort(x.to_numpy())).to_dict()
    with ProcessPoolExecutor(3) as ex:
        parts = [r for r in ex.map(one, [(s, days[s], outcomes, dry) for s in sorted(days)]) if r is not None]
    ev = pd.concat(parts, ignore_index=True)
    ev["P"] = np.where(pd.to_datetime(ev.ts, unit="ms").dt.year <= 2023, "P1", "P2")
    os.makedirs(outd, exist_ok=True)
    ev.to_parquet(os.path.join(outd, "cn1_4h" + ("" if outcomes else "_events") + ("_dry" if dry else "") + ".parquet"), index=False)
    print(len(ev), "событий 4h;", ev.groupby(["cls", "P"]).size().to_dict())


if __name__ == "__main__":
    main(sys.argv[1], outcomes="--events-only" not in sys.argv, dry="--dry" in sys.argv)
