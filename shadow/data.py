"""Данные для тени: история (PARQ) + сейф (PARQ/_vault, дни с 01.12). Все выборки обрезаются по моменту решения:
ctx.bars(sym, tf, upto_ms) отдаёт только бары, ЗАКРЫТЫЕ к upto_ms (ts + шаг <= upto_ms)."""
import os
import numpy as np, pandas as pd
from panel import config as C
from panel.features import cut_frozen

H, D, M15 = 3_600_000, 86_400_000, 900_000
STEP = {"15m": M15, "1h": H}
FOLDER = {"15m": "klines15", "1h": "klines"}
PHASE_HIST = "/mnt/project-files/reports/phase-plan-2026-12-03/map-v1.0/btc-regime-days-v1.0.csv"
PHASE_FWD = "/mnt/project-files/reports/phase-plan-2026-12-03/map-v1.0/btc-regime-days-forward.csv"
RT2_DIR = "/mnt/project-files/reports/phase-plan-2026-12-03/shadow-rules-rt2"
RT2_HIST, RT2_FWD = RT2_DIR + "/btc-rt2-days-v1.csv", RT2_DIR + "/btc-rt2-days-forward.csv"


class Ctx:
    def __init__(self, day_ms, parq=C.PARQ, data_end_ms=None):
        self.day = day_ms                         # открытие дня E (мс UTC)
        self.day_end = day_ms + D
        self.data_end = data_end_ms or self.day_end
        self.parq = parq
        self._cache = {}

    def _load(self, sym, tf):
        k = (sym, tf)
        if k not in self._cache:
            parts = []
            for base in (self.parq, os.path.join(self.parq, "_vault")):
                f = os.path.join(base, FOLDER[tf], f"{sym}.parquet")
                if os.path.exists(f):
                    parts.append(pd.read_parquet(f))
            if not parts:
                self._cache[k] = None
            else:
                df = pd.concat(parts).sort_values("ts").drop_duplicates("ts", keep="last")
                df = cut_frozen(df)
                self._cache[k] = df[df.ts + STEP[tf] <= self.data_end].reset_index(drop=True)
        return self._cache[k]

    def bars(self, sym, tf="15m", upto_ms=None):
        df = self._load(sym, tf)
        if df is None:
            return None
        u = upto_ms if upto_ms is not None else self.data_end
        return df[df.ts + STEP[tf] <= u]

    def universe(self, n=40):
        """Топ-n по медиане дневного оборота за 30 закрытых дней до дня E (из 1h свечей), возраст >= 90 дней,
        без BTC и TradFi. Тот же смысл, что u_main панели (d_turnover_med30 прошлого дня)."""
        syms = [x.strip() for x in open(os.path.join(C.ROOT, "shadow_syms.txt")) if x.strip()]
        tradfi = set()
        try:
            d = pd.read_parquet(os.path.join(C.ROOT, "panel", "daily.parquet"), columns=["sym", "d_tradfi"])
            tradfi = set(d[d.d_tradfi == 1].sym)
        except Exception:
            pass
        rows = []
        for s in syms:
            if s == "BTCUSDT" or s in tradfi:
                continue
            b = self.bars(s, "1h", self.day)
            if b is None or not len(b):
                continue
            if (self.day - b.ts.iloc[0]) < 90 * D:
                continue
            dq = b.assign(day=b.ts // D * D).groupby("day").qv.sum()
            dq = dq[dq.index >= self.day - 30 * D]
            if len(dq) < 20 or dq.index.max() < self.day - D:
                continue
            rows.append((s, float(dq.median())))
        u = pd.DataFrame(rows, columns=["sym", "turnover_med30"]).sort_values("turnover_med30", ascending=False)
        return u.head(n).reset_index(drop=True)

    def regime(self):
        """Метка фазы для дня E: rt30_prev, rt45_prev, эпизод и коридор строки E−1 (карта v1.0, вперёд — forward_v1)."""
        t = pd.read_csv(PHASE_HIST)
        if os.path.exists(PHASE_FWD):
            t = pd.concat([t, pd.read_csv(PHASE_FWD)], ignore_index=True)
        t["day"] = pd.to_datetime(t["date"], utc=True).dt.as_unit("ms").astype("int64")
        r = t.set_index("day")
        if self.day - D not in r.index:
            return None
        p = r.loc[self.day - D]
        return dict(rt30_prev=int(p.rt30), rt45_prev=int(p.rt45), rt30_episode=int(p.rt30_episode),
                    box_hi=None if pd.isna(p.box_hi) else float(p.box_hi), box_lo=None if pd.isna(p.box_lo) else float(p.box_lo))

    def regime_rt2(self):
        """Метка RT2 для дня E: rt2_prev, rt2_box_prev = фаза и «коробка» на закрытии E−1 (rt2 и rt2_box строки E−1). Нет строки — None."""
        t = pd.read_csv(RT2_HIST, usecols=["date", "rt2", "rt2_box"])
        if os.path.exists(RT2_FWD):
            t = pd.concat([t, pd.read_csv(RT2_FWD, usecols=["date", "rt2", "rt2_box"])], ignore_index=True)
        t["day"] = pd.to_datetime(t["date"], utc=True).dt.as_unit("ms").astype("int64")
        r = t.set_index("day")
        if self.day - D not in r.index:
            return dict(rt2_prev=None, rt2_box_prev=None)
        p = r.loc[self.day - D]
        return dict(rt2_prev=int(p.rt2), rt2_box_prev=int(p.rt2_box))

    def path(self, sym, tf="15m"):
        """Путь для исходов: сетка без пропусков, накопленный funding (история; вперёд funding неизвестен — 0, флаг)."""
        df = self._load(sym, tf)
        if df is None or not len(df):
            return None
        step = STEP[tf]
        ts = np.arange(df.ts.iloc[0], df.ts.iloc[-1] + step, step, dtype=np.int64)
        g = df.set_index("ts").reindex(ts)
        fps = [os.path.join(b, "funding", f"{sym}.parquet") for b in (self.parq, os.path.join(self.parq, "_vault"))]
        fps = [x for x in fps if os.path.exists(x)]
        if fps:   # история + месячный архив сейфа (за декабрь появится в начале января; до того funding вперёд = 0, флаг)
            f = pd.concat([pd.read_parquet(x) for x in fps]).sort_values("ts").drop_duplicates("ts")
            cum = np.r_[0.0, np.cumsum(np.nan_to_num(f.rate.to_numpy(float)))]
            fcum = cum[np.searchsorted(f.ts.to_numpy(np.int64), ts, side="right")]
            fund_until = int(f.ts.max())
        else:
            fcum, fund_until = np.zeros(len(ts)), 0
        return dict(ts=ts, o=g.o.to_numpy(float), h=g.h.to_numpy(float), l=g.l.to_numpy(float), c=g.c.to_numpy(float),
                    fcum=fcum, n_valid=len(ts), delisted=False, fund_until=fund_until, step=step)


def _btc_regime_series(ctx):
    """Простой режим BTC D+4H (как f_btc_regime панели и запись REG2): структура HH/HL на D и на 4h (пивоты ±2, nb.structure);
    +1 обе вверх, −1 обе вниз, 0 расходятся/диапазон. Возвращает (ts часа-строки, значение на закрытии этого часа)."""
    from panel import nb
    from panel.features import resample, map_closed
    b = ctx.bars("BTCUSDT", "1h", ctx.data_end)
    ts = np.arange(b.ts.iloc[0], b.ts.iloc[-1] + H, H, dtype=np.int64)
    g = b.set_index("ts").reindex(ts).reset_index().rename(columns={"index": "ts"})
    h4, dd = resample(g, 4 * H), resample(g, D)
    s4 = map_closed(ts, 4 * H, h4.index.to_numpy(np.int64), nb.structure(h4.h.to_numpy(float), h4.l.to_numpy(float), 2))
    sd = map_closed(ts, D, dd.index.to_numpy(np.int64), nb.structure(dd.h.to_numpy(float), dd.l.to_numpy(float), 2))
    reg = np.where(np.isnan(sd) | np.isnan(s4), np.nan, np.where(sd == s4, sd, 0))
    return ts, reg


def btc_regime_at(ctx, t_ms):
    """Режим BTC D+4H, известный в момент t_ms (кратно часу): строка часа t_ms − 1ч (её f_* — на закрытии в t_ms)."""
    if "_btcreg" not in ctx._cache:
        ctx._cache["_btcreg"] = _btc_regime_series(ctx)
    ts, reg = ctx._cache["_btcreg"]
    i = np.searchsorted(ts, (t_ms // H) * H - H)
    return float(reg[i]) if i < len(ts) and ts[i] == (t_ms // H) * H - H else float("nan")


Ctx.btc_regime_at = btc_regime_at


def engine_signals(ctx, day_ms=None):
    """Сигналы генераторов движка за день (shadow/engine_day.py); пусто, если файла дня нет. Только поля сигнала."""
    import os
    day_ms = ctx.day if day_ms is None else day_ms
    p = os.path.join("/mnt/project-files/shadow/engine_signals", pd.Timestamp(day_ms, unit="ms", tz="UTC").strftime("%Y-%m-%d") + ".parquet")
    return pd.read_parquet(p) if os.path.exists(p) else pd.DataFrame()


Ctx.engine_signals = engine_signals
