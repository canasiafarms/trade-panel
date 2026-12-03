"""Фабрика проверок: любой сетап = условие (SQL WHERE) по панели; ответ — с журналом, базой сравнения,
статистикой по дням и поправкой на число попыток.

    from panel import factory as FX
    r = FX.evaluate("пример", where="f_swl_168h = 1 AND f_btc_regime = 1", side="L",
                    outcome="y_tb_L_s2_t30_h72", who="ветка X", hypothesis="H-...")

Открытый период — только строки ts < CLOSED_FROM (физически другого в открытой панели нет).
Закрытый период — только final_check(prereg_id): нужна запись до прогона, доступ журналируется.
"""
import glob, math, os
import numpy as np, pandas as pd
import duckdb
from scipy import stats
from . import config as C, ledger as L

H = 3_600_000
SPLIT = "2024-01-01"     # два периода разведки: 2021–2023 и 2024–11.2026
BASE_WHERE = "f_univ = 1 AND f_tradable = 1"


def _ms(s):
    return int(pd.Timestamp(s, tz="UTC").value // 10**6)


class Panel:
    def __init__(self, panel_dir=C.PANEL, final=False):
        pat = "panel_final_*.parquet" if final else "panel_*.parquet"
        files = sorted(f for f in glob.glob(os.path.join(panel_dir, pat)) if final or "final" not in f)
        if not files:
            raise FileNotFoundError(f"нет файлов панели в {panel_dir}")
        self.con = duckdb.connect()
        self.con.execute("SET threads=4")
        self.con.execute(f"CREATE VIEW p AS SELECT * FROM read_parquet({files!r}, union_by_name=true)")
        if not final:   # страховка: открытая панель не должна содержать закрытый период
            mx = self.con.execute("SELECT max(ts) FROM p").fetchone()[0]
            assert mx < _ms(C.CLOSED_FROM), "в открытой панели строки закрытого периода"

    def sql(self, q):
        return self.con.execute(q).df()

    def rows(self, where, cols):
        return self.sql(f"SELECT {', '.join(cols)} FROM p WHERE {where}")

    def columns(self):
        return self.sql("DESCRIBE p")["column_name"].tolist()


_PANEL = None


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


def t_required(n_trials, alpha=0.05):
    """Порог |t| с поправкой Бонферрони на n_trials двусторонних проверок."""
    return float(stats.norm.ppf(1 - alpha / (2 * max(n_trials, 1))))


def _stats(sig, ycol, base_mean):
    r = sig[ycol].to_numpy(float)
    ex = r - sig["regime"].map(base_mean).fillna(0).to_numpy(float)
    m_day, n_day, t_day = day_t(r, sig["ts"])
    mx, _, t_ex = day_t(ex, sig["ts"])
    by = sig.groupby("sym")[ycol].sum().sort_values(ascending=False)
    top3 = by.head(3).index.tolist()
    rest = sig[~sig.sym.isin(top3)][ycol]
    return dict(n=int(len(r)), n_days=int(n_day), n_syms=int(sig.sym.nunique()),
                mean_R=float(np.mean(r)), median_R=float(np.median(r)), win=float(np.mean(r > 0)),
                day_mean_R=m_day, t_day=t_day, excess_vs_base=float(np.mean(ex)), t_excess_day=t_ex,
                top3_syms=top3, top3_share=float(by.head(3).sum() / by.abs().sum()) if by.abs().sum() else None,
                mean_R_wo_top3=float(rest.mean()) if len(rest) else None)


def evaluate(name, where, side, outcome, who, hypothesis="", base_where=BASE_WHERE, cooldown_h=24,
             kind="explore", note="", P=None, log=True):
    """Разведка на открытом периоде. Возвращает словарь итогов и пишет попытку в журнал."""
    assert side in ("L", "S")
    P = P or panel()
    sgn = 1 if side == "L" else -1
    ycol = outcome
    yexpr = outcome if not outcome.startswith("y_ret") else f"{sgn} * {outcome}"
    cols = f"sym, ts, f_btc_regime, {yexpr} AS y"
    q_sig = f"SELECT {cols} FROM p WHERE ({base_where}) AND ({where}) AND {outcome} IS NOT NULL"
    sig = thin(P.sql(q_sig), cooldown_h).rename(columns={"y": ycol})
    # база: случайный вход на любой строке той же базы, в том же режиме BTC D+4H, тот же исход
    base = P.sql(f"SELECT coalesce(f_btc_regime, -9) AS regime, avg({yexpr}) AS m, count(*) AS n FROM p "
                 f"WHERE ({base_where}) AND {outcome} IS NOT NULL GROUP BY 1")
    base_mean = dict(zip(base.regime, base.m))
    sig["regime"] = sig["f_btc_regime"].fillna(-9)
    res = dict(name=name, side=side, outcome=outcome, where=where, base_where=base_where, cooldown_h=cooldown_h,
               base_by_regime={str(k): float(v) for k, v in base_mean.items()})
    if len(sig) < 10:
        res["all"] = dict(n=int(len(sig)))
    else:
        res["all"] = _stats(sig, ycol, base_mean)
        cut = _ms(SPLIT)
        for nm, part in (("p1_2021_2023", sig[sig.ts < cut]), ("p2_2024_2026", sig[sig.ts >= cut])):
            res[nm] = _stats(part, ycol, base_mean) if len(part) >= 10 else dict(n=int(len(part)))
        s1, s2 = res["p1_2021_2023"].get("mean_R"), res["p2_2024_2026"].get("mean_R")
        res["sign_same_both"] = bool(s1 is not None and s2 is not None and np.sign(s1) == np.sign(s2))
    N = L.n_trials() + (1 if log else 0)
    res["n_trials_total"] = N
    res["t_required_bonferroni"] = t_required(N)
    res["t_required_fable"] = 3.0
    spec = dict(where=where, side=side, outcome=outcome, base_where=base_where, cooldown_h=cooldown_h)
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
