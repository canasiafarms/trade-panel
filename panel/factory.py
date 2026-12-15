"""Фабрика проверок: любой сетап = условие (SQL WHERE) по панели; ответ — с журналом, базой сравнения,
статистикой по дням и поправкой на число попыток.

    from panel import factory as FX
    r = FX.evaluate("пример", where="f_swl_168h = 1 AND f_btc_regime = 1", side="L",
                    outcome="y_tb_L_s2_t30_h72", who="ветка X", hypothesis="H-...")

Открытый период — только строки ts < CLOSED_FROM (физически другого в открытой панели нет).
Закрытый период — только final_check(prereg_id): нужна запись до прогона, доступ журналируется.
"""
import glob, math, os, re
import numpy as np, pandas as pd
import duckdb
from scipy import stats
from . import config as C, ledger as L, phase as PH, structure as ST, dxy as DX

H = 3_600_000
SPLIT = "2024-01-01"     # два периода разведки: 2021–2023 и 2024–11.2026
BASE_WHERE = "f_univ = 1 AND f_tradable = 1"


def _ms(s):
    return int(pd.Timestamp(s, tz="UTC").value // 10**6)


class Panel:
    kind = "hourly"

    def __init__(self, panel_dir=C.PANEL, final=False):
        pat = "panel_final_*.parquet" if final else "panel_*.parquet"
        files = sorted(f for f in glob.glob(os.path.join(panel_dir, pat)) if final or "final" not in f)
        if not files:
            raise FileNotFoundError(f"нет файлов панели в {panel_dir}")
        self.con = duckdb.connect()
        self.con.execute("SET threads=4")
        inner = f"SELECT * FROM read_parquet({files!r}, union_by_name=true)"
        ph = PH.find(panel_dir, C.PANEL, C.DURABLE)   # фаза BTC v1.0 «в моменте» (f_rt30 ...), см. panel/phase.py
        inner = PH.hourly_select(ph).format(inner=inner) if ph else inner
        dx = DX.find(panel_dir, C.PANEL, C.DURABLE)   # DXY (f_dxy*), см. panel/dxy.py
        inner = DX.hourly_select(dx).format(inner=inner) if dx else inner
        sd = ST.find(panel_dir, C.PANEL, C.DURABLE)   # структура v0.2 (f_st_*), см. panel/structure.py
        self._views(inner, ST.hourly_select(sd) if sd else None)
        if not final:   # страховка: открытая панель не должна содержать закрытый период
            mx = self.con.execute("SELECT max(ts) FROM p").fetchone()[0]
            assert mx < _ms(C.CLOSED_FROM), "в открытой панели строки закрытого периода"

    def _views(self, inner, st_select):
        """p0 — панель без структуры; p — с колонками *_st_* (присоединение таблиц структуры стоит ~15 с на запрос
        по всей панели, поэтому запрос без *_st_* идёт по p0; результат тот же — колонки p0 ⊂ p, строки те же)."""
        self.con.execute("CREATE VIEW p0 AS " + inner)
        self.con.execute("CREATE VIEW p AS " + (st_select.format(inner="SELECT * FROM p0") if st_select else "SELECT * FROM p0"))

    def sql(self, q):
        if "_st_" not in q and not q.lstrip().upper().startswith("DESCRIBE"):
            q = re.sub(r"\b(FROM|JOIN)\s+p\b(?!\.)", r"\1 p0 AS p", q)
        return self.con.execute(q).df()

    def rows(self, where, cols):
        return self.sql(f"SELECT {', '.join(cols)} FROM p WHERE {where}")

    def columns(self):
        return self.sql("DESCRIBE p")["column_name"].tolist()


class DailyPanel(Panel):
    """Дневная панель тем же интерфейсом: ts = day (открытие дня, мс UTC), режим BTC = структура BTC на D
    (d_btc_struct, подставляется как f_btc_regime), база по умолчанию DAILY_BASE."""
    kind = "daily"

    def __init__(self, path=None):
        path = path or os.path.join(C.PANEL, "daily.parquet")
        if not os.path.exists(path):
            path = os.path.join(C.DURABLE, "daily.parquet")
        self.con = duckdb.connect()
        self.con.execute("SET threads=4")
        inner = f"SELECT *, day AS ts, d_btc_struct AS f_btc_regime FROM read_parquet('{path}')"
        ph = PH.find(os.path.dirname(path), C.PANEL, C.DURABLE)
        inner = PH.daily_select(ph).format(inner=inner) if ph else inner
        dx = DX.find(os.path.dirname(path), C.PANEL, C.DURABLE)
        inner = DX.daily_select(dx).format(inner=inner) if dx else inner
        sd = ST.find(os.path.dirname(path), C.PANEL, C.DURABLE)
        self._views(inner, ST.daily_select(sd) if sd else None)
        mx = self.con.execute("SELECT max(ts) FROM p").fetchone()[0]
        assert mx < _ms(C.CLOSED_FROM), "в открытой панели строки закрытого периода"


DAILY_BASE = "d_univ = 1 AND d_tradable = 1"
_PANEL = None
_DPANEL = None


def daily_panel():
    global _DPANEL
    if _DPANEL is None:
        _DPANEL = DailyPanel()
    return _DPANEL


def evaluate_daily(name, where, side, outcome, who, hypothesis="", base_where=DAILY_BASE, cooldown_h=24, **kw):
    """evaluate() на дневной панели: исходы dy_*, признаки d_*, режим BTC = структура D."""
    return evaluate(name, where, side, outcome, who, hypothesis, base_where=base_where, cooldown_h=cooldown_h,
                    P=kw.pop("P", None) or daily_panel(), **kw)


def panel():
    global _PANEL
    if _PANEL is None:
        _PANEL = Panel()
    return _PANEL


def thin(df, cooldown_h):
    """Сигнал, держащийся несколько часов подряд, = одна сделка: по монете берём строку, только если
    с прошлой взятой прошло >= cooldown_h часов."""
    if cooldown_h <= 0 or not len(df):
        return df
    keep = []
    for _, g in df.sort_values("ts").groupby("sym", sort=False):
        last = -10**18
        t = g["ts"].to_numpy()
        m = np.zeros(len(g), bool)
        for i, x in enumerate(t):
            if x - last >= cooldown_h * H:
                m[i] = True
                last = x
        keep.append(g[m])
    return pd.concat(keep).sort_values(["ts", "sym"])


def day_t(r, ts):
    """t-статистика по дням: среднее R за каждый день (UTC) — одно наблюдение; t = mean / (sd / sqrt(дней))."""
    d = pd.Series(np.asarray(r, float)).groupby(np.asarray(ts) // (24 * H)).mean()
    n = len(d)
    if n < 3 or d.std(ddof=1) == 0:
        return float(d.mean()) if n else float("nan"), n, float("nan")
    return float(d.mean()), n, float(d.mean() / (d.std(ddof=1) / math.sqrt(n)))


def nw_t(x, lag):
    """t среднего ряда x с поправкой Ньюи–Уэста (лаги 1..lag, веса Бартлетта): дневные средние соседних дней
    коррелированы, когда окна исходов (72 ч, 168 ч) перекрываются."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    v = (e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def horizon_days(outcome):
    """Срок исхода в днях по имени колонки (y_..._h72 -> 3, y_ret_24h -> 1, dy_..._h10d -> 10)."""
    import re
    m = re.search(r"_h(\d+)d$", outcome) or re.search(r"_(\d+)d$", outcome)
    if m:
        return int(m.group(1))
    m = re.search(r"_h?(\d+)h?$", outcome)
    return max(1, math.ceil(int(m.group(1)) / 24)) if m else 1


def day_series(r, ts):
    d = pd.Series(np.asarray(r, float)).groupby(np.asarray(ts) // (24 * H)).mean()
    full = d.reindex(np.arange(d.index.min(), d.index.max() + 1))   # дни без сигналов = пропуск (NaN)
    return full


def t_required(n_trials, alpha=0.05):
    """Порог |t| с поправкой Бонферрони на n_trials двусторонних проверок."""
    return float(stats.norm.ppf(1 - alpha / (2 * max(n_trials, 1))))


def _stats(sig, ycol, base_mean, lag=1):
    r = sig[ycol].to_numpy(float)
    ex = r - sig["regime"].map(base_mean).fillna(0).to_numpy(float)
    m_day, n_day, t_day = day_t(r, sig["ts"])
    mx, _, t_ex = day_t(ex, sig["ts"])
    # Главная t: Ньюи–Уэст по ряду дневных средних с лагом (срок исхода + 5 дней). Плацебо «стойкого условия»
    # (placebo_block, 03.12.2026): без поправки при сроке 7 дней |t| > 3 случайно в 7% случаев, с поправкой ≈ 0%.
    ds = day_series(ex, sig["ts"].to_numpy()).dropna().to_numpy()
    t_nw = nw_t(ds, lag + 5)
    by = sig.groupby("sym")[ycol].sum().sort_values(ascending=False)
    top3 = by.head(3).index.tolist()
    rest = sig[~sig.sym.isin(top3)][ycol]
    return dict(n=int(len(r)), n_days=int(n_day), n_syms=int(sig.sym.nunique()),
                mean_R=float(np.mean(r)), median_R=float(np.median(r)), win=float(np.mean(r > 0)),
                day_mean_R=m_day, t_day=t_day, excess_vs_base=float(np.mean(ex)), t_excess_day=t_ex, t_main=t_nw, nw_lag=lag + 5,
                top3_syms=top3, top3_share=float(by.head(3).sum() / by.abs().sum()) if by.abs().sum() else None,
                mean_R_wo_top3=float(rest.mean()) if len(rest) else None)


def evaluate(name, where, side, outcome, who, hypothesis="", base_where=BASE_WHERE, cooldown_h=24,
             kind="explore", note="", P=None, log=True, regime_col="f_btc_regime"):
    """Разведка на открытом периоде. Возвращает словарь итогов и пишет попытку в журнал.
    regime_col: колонка, по которой расслаивается база (по умолчанию режим BTC D+4H; для фаз v1.0 — "f_rt30",
    на дневной панели "d_rt30"). Пишется в журнал вместе с итогом."""
    assert side in ("L", "S")
    P = P or panel()
    sgn = 1 if side == "L" else -1
    ycol = outcome
    yexpr = outcome if not outcome.startswith(("y_ret", "dy_ret")) else f"{sgn} * {outcome}"
    cols = f"sym, ts, {regime_col} AS f_btc_regime, {yexpr} AS y"
    q_sig = f"SELECT {cols} FROM p WHERE ({base_where}) AND ({where}) AND {outcome} IS NOT NULL"
    sig = thin(P.sql(q_sig), cooldown_h).rename(columns={"y": ycol})
    # база: случайный вход на любой строке той же базы, в том же режиме BTC D+4H, тот же исход
    base = P.sql(f"SELECT coalesce({regime_col}, -9) AS regime, avg({yexpr}) AS m, count(*) AS n FROM p "
                 f"WHERE ({base_where}) AND {outcome} IS NOT NULL GROUP BY 1")
    base_mean = dict(zip(base.regime, base.m))
    sig["regime"] = sig["f_btc_regime"].fillna(-9)
    res = dict(name=name, side=side, outcome=outcome, where=where, base_where=base_where, cooldown_h=cooldown_h,
               regime_col=regime_col, base_by_regime={str(k): float(v) for k, v in base_mean.items()})
    if len(sig) < 10:
        res["all"] = dict(n=int(len(sig)))
    else:
        lag = horizon_days(outcome)
        res["all"] = _stats(sig, ycol, base_mean, lag)
        cut = _ms(SPLIT)
        for nm, part in (("p1_2021_2023", sig[sig.ts < cut]), ("p2_2024_2026", sig[sig.ts >= cut])):
            res[nm] = _stats(part, ycol, base_mean, lag) if len(part) >= 10 else dict(n=int(len(part)))
        s1, s2 = res["p1_2021_2023"].get("mean_R"), res["p2_2024_2026"].get("mean_R")
        res["sign_same_both"] = bool(s1 is not None and s2 is not None and np.sign(s1) == np.sign(s2))
    N = L.n_trials() + (1 if log else 0)
    res["n_trials_total"] = N
    res["t_required_bonferroni"] = t_required(N)
    res["t_required_fable"] = 3.0
    spec = dict(where=where, side=side, outcome=outcome, base_where=base_where, cooldown_h=cooldown_h,
                panel=getattr(P, "kind", "hourly"))
    if log:
        res["trial_id"] = L.log_trial(kind, spec, res, who=who, hypothesis=hypothesis, note=note)
    return res


def placebo(n=20, seed=0, outcome="y_tb_L_s2_t30_h72", side="L", frac=0.002, P=None):
    """Самопроверка статистики: случайные подвыборки должны давать t около N(0, 1) по превышению базы."""
    P = P or panel()
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        s = int(rng.integers(1, 2**31 - 1))
        where = f"hash(sym || CAST(ts AS VARCHAR) || '{s}') % 1000000 < {int(frac * 1e6)}"
        r = evaluate(f"placebo-{k}", where, side, outcome, who="selftest", kind="placebo", P=P)
        out.append(r["all"].get("t_excess_day"))
    return out


def final_check(prereg_id, who):
    """Итоговая проверка записи до прогона на ЗАКРЫТОМ периоде. Только по существующей записи; журналируется."""
    pr = L.get_prereg(prereg_id)
    P = Panel(final=True)
    sp = pr["spec"]
    where = f"({sp['where']}) AND ts >= {_ms(C.CLOSED_FROM)}"
    r = evaluate(pr["name"], where, sp["side"], sp["outcome"], who=who, hypothesis=pr.get("hypothesis", ""),
                 base_where=sp.get("base_where", BASE_WHERE), cooldown_h=sp.get("cooldown_h", 24),
                 kind="final", note=f"prereg {prereg_id}", P=P)
    r["prereg_id"] = prereg_id
    return r


def placebo_fast(outcomes, n=2000, frac=0.003, seed=0, cooldown_h=24, base_where=BASE_WHERE, P=None):
    """Самопроверка калибровки t на случайных подвыборках (в журнал не пишется: это не гипотезы).
    Возвращает таблицу: исход, доля |t| > 2 и > 3 по дням (без поправки и с Ньюи–Уэстом)."""
    P = P or panel()
    rng = np.random.default_rng(seed)
    rows = []
    for oc in outcomes:
        side = "S" if "_S_" in oc else "L"
        sg = -1 if (side == "S" and oc.startswith(("y_ret", "dy_ret"))) else 1
        df = P.sql(f"SELECT sym, ts, coalesce(f_btc_regime, -9) AS regime, {sg} * {oc} AS y FROM p "
                   f"WHERE ({base_where}) AND {oc} IS NOT NULL")
        base = df.groupby("regime")["y"].mean()
        ex_all = (df["y"] - df["regime"].map(base)).to_numpy()
        ts_all, sym_all = df["ts"].to_numpy(), df["sym"].to_numpy()
        lag = horizon_days(oc)
        ts_, tn_ = [], []
        for k in range(n):
            m = rng.random(len(df)) < frac
            sub = df[m]
            if cooldown_h > 0:
                sub = thin(sub, cooldown_h)
            idx = sub.index.to_numpy()
            _, _, t = day_t(ex_all[idx], ts_all[idx])
            ds = day_series(ex_all[idx], ts_all[idx])
            tn = nw_t(ds.fillna(0).to_numpy(), lag) if lag > 1 else t
            ts_.append(t)
            tn_.append(tn)
        a, b = np.abs(np.array(ts_)), np.abs(np.array(tn_))
        rows.append(dict(outcome=oc, n_placebo=n, nw_lag=lag, sd_t=float(np.nanstd(ts_)), sd_t_nw=float(np.nanstd(tn_)),
                         fp_t2=float(np.mean(a > 2)), fp_t3=float(np.mean(a > 3)),
                         fp_t2_nw=float(np.mean(b > 2)), fp_t3_nw=float(np.mean(b > 3))))
    return pd.DataFrame(rows)


def placebo_block(outcomes, n=500, on_share=0.08, mean_days=5, seed=0, cooldown_h=24, base_where=BASE_WHERE, P=None):
    """Плацебо «стойкого условия»: у каждой монеты случайное состояние вкл/выкл по дням (марковская цепь,
    средняя длина включения mean_days, доля включённых дней on_share). Так ведут себя реальные признаки
    (тренд, режим, перекос толпы держатся днями), и t по дням у них раздувается сильнее, чем у разбросанных
    случайных строк. Возвращает доли |t| > 2 и > 3."""
    P = P or panel()
    rng = np.random.default_rng(seed)
    rows = []
    p_off = 1.0 / mean_days                         # выход из «вкл»
    p_on = p_off * on_share / (1 - on_share)        # вход во «вкл», чтобы доля вкл была on_share
    for oc in outcomes:
        side = "S" if "_S_" in oc else "L"
        sg = -1 if (side == "S" and oc.startswith(("y_ret", "dy_ret"))) else 1
        df = P.sql(f"SELECT sym, ts, coalesce(f_btc_regime, -9) AS regime, {sg} * {oc} AS y FROM p "
                   f"WHERE ({base_where}) AND {oc} IS NOT NULL ORDER BY sym, ts")
        base = df.groupby("regime")["y"].mean()
        ex = (df["y"] - df["regime"].map(base)).to_numpy()
        day = (df["ts"].to_numpy() // (24 * H)).astype(np.int64)
        codes, uniq = pd.factorize(df["sym"])
        d0, d1 = day.min(), day.max()
        nd = d1 - d0 + 1
        lag = horizon_days(oc)
        tt, tn = [], []
        for k in range(n):
            st = np.zeros((len(uniq), nd), bool)
            u = rng.random((len(uniq), nd))
            cur = rng.random(len(uniq)) < on_share
            for j in range(nd):
                cur = np.where(cur, u[:, j] > p_off, u[:, j] < p_on)
                st[:, j] = cur
            m = st[codes, day - d0]
            sub = df[m]
            if cooldown_h > 0:
                sub = thin(sub, cooldown_h)
            idx = sub.index.to_numpy()
            if len(idx) < 30:
                continue
            _, _, t = day_t(ex[idx], df["ts"].to_numpy()[idx])
            ds = day_series(ex[idx], df["ts"].to_numpy()[idx]).dropna().to_numpy()
            tt.append(t)
            tn.append(nw_t(ds, lag + 5))
        a, b = np.abs(np.array(tt)), np.abs(np.array(tn))
        rows.append(dict(outcome=oc, kind="block", n_placebo=len(tt), sd_t=float(np.nanstd(tt)),
                         fp_t2=float(np.mean(a > 2)), fp_t3=float(np.mean(a > 3)),
                         sd_t_nw=float(np.nanstd(tn)), fp_t2_nw=float(np.nanmean(b > 2)), fp_t3_nw=float(np.nanmean(b > 3))))
    return pd.DataFrame(rows)


def enrich(signals, t_col="t_decision", sym_col="sym", hourly=True, daily=True, P=None, daily_path=None):
    """Стандарт фабрики (решение Серёги 03.12): любой прогон пишет сигналы с ключом (монета, момент решения, мс UTC),
    а снимок рынка берётся из панелей присоединением, без пересчёта. Добавили колонку в панель — старые прогоны
    обогащаются заново этим же вызовом.
    Часовая строка: последний час, ЗАКРЫТЫЙ к моменту решения (ts = floor(t/1ч)·1ч − 1ч);
    дневная: последний закрытый день (day = floor(t/сутки)·сутки − сутки). Исходы y_*/dy_* не присоединяются.
    Поиск по этим признакам — только через evaluate() (журнал попыток) и на открытом периоде."""
    s = signals.copy()
    t = s[t_col].astype("int64").to_numpy()
    s["_ts"] = t // H * H - H
    s["_day"] = t // (24 * H) * (24 * H) - 24 * H
    con = duckdb.connect()
    con.register("sig", s[[sym_col, "_day"]].drop_duplicates())   # по одному ключу (монета, день): без размножения строк
    out = s
    if hourly:
        P = P or panel()
        cols = [c for c in P.columns() if c.startswith("f_")]
        P.con.register("sig", s[[sym_col, "_ts"]].drop_duplicates().rename(columns={sym_col: "sym_", "_ts": "ts_"}))
        h = P.sql(f"SELECT sig.sym_, sig.ts_, {', '.join('p.' + c for c in cols)} FROM sig "
                  f"JOIN p ON p.sym = sig.sym_ AND p.ts = sig.ts_")
        out = out.merge(h.rename(columns={"sym_": sym_col, "ts_": "_ts"}), on=[sym_col, "_ts"], how="left")
    if daily:
        dp = daily_path or os.path.join(C.PANEL, "daily.parquet")
        if not os.path.exists(dp):
            dp = os.path.join(C.DURABLE, "daily.parquet")
        src = f"SELECT * FROM read_parquet('{dp}')"
        ph = PH.find(os.path.dirname(dp), C.PANEL, C.DURABLE)
        if ph:
            src = PH.daily_select(ph).format(inner=src)
        dx = DX.find(os.path.dirname(dp), C.PANEL, C.DURABLE)
        if dx:
            src = DX.daily_select(dx).format(inner=src)
        sd = ST.find(os.path.dirname(dp), C.PANEL, C.DURABLE)
        if sd:
            src = ST.daily_select(sd).format(inner=src)
        dcols = [c for c in con.execute(f"DESCRIBE {src}").df()["column_name"] if c.startswith("d_")]
        d = con.execute(f"SELECT sig.{sym_col} AS sym_, sig._day, {', '.join('d.' + c for c in dcols)} FROM sig "
                        f"JOIN ({src}) d ON d.sym = sig.{sym_col} AND d.day = sig._day").df()
        out = out.merge(d.rename(columns={"sym_": sym_col}), on=[sym_col, "_day"], how="left")
    assert len(out) == len(s), "enrich размножил строки"
    return out.drop(columns=["_ts", "_day"])
