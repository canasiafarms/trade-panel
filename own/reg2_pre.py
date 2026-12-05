"""REG2, шаги до исходов (04-prereg-REG2-v1.0): детектор диапазона по Данику на 4h-барах BTC — только признаки.
Число подтверждённых диапазонов, доля времени внутри, медиана длительности, доля дней с голосом B4 по периодам;
10 случайных диапазонов на графике (только цена в пределах жизни диапазона, без исходов). Исходы не читаются."""
import os, json, numpy as np, pandas as pd
from panel import range_lexx as RL
from . import common as K

REP = "/mnt/project-files/reports/strategies-2026-12-03"
OUT = f"{REP}/out"


def btc_bars(rule="4h"):
    d = pd.read_parquet("/mnt/project-files/data/panel/klines15/BTCUSDT.parquet")
    d.index = pd.to_datetime(d.ts, unit="ms")
    # бар 4h помечен ВРЕМЕНЕМ ЗАКРЫТИЯ, чтобы снимок на момент t брал только закрытые бары
    b = d.resample(rule, label="right", closed="left").agg(dict(h="max", l="min", c="last", v="sum")).dropna()
    return b


def _px_overlap(A, B):
    lo, hi = max(A["bot"], B["bot"]), min(A["top"], B["top"])
    w = min(A["top"] - A["bot"], B["top"] - B["bot"])
    return (hi - lo) / w if w > 0 else 0.0


def _confirmed_at(A, t):
    return A["status"] == "confirmed"      # снимок active_at уже несёт статус на баре t


def _is_dup(A, B):
    """Условие Fable (а), 03.12 15:07Z: дубль только при ширине узкого ≥ 50% ширины широкого и пересечении по цене
    ≥ 50% ширины узкого. Иначе узкий — вложенный диапазон другого уровня, дублем не считается."""
    wa, wb = A["top"] - A["bot"], B["top"] - B["bot"]
    if wa <= 0 or wb <= 0:
        return False
    return min(wa, wb) / max(wa, wb) >= 0.5 and _px_overlap(A, B) >= 0.5


def b4_series(b, P=RL.DEFAULT, edge=None, dedupe=False, max_width=None):
    """dedupe (правка 1 после графиков, 06 §«Правки»): дубль = более ранний действующий диапазон, пересекающийся
    с главным больше чем на 50% по цене (от более узкого); тогда берётся более ранний. Причинная форма правила
    «пересечение по времени жизни > 50%»: оба действуют на t, значит пересекаются по времени; цена отличает
    дубль от вложенного диапазона другого уровня. max_width: вторичный вариант «ширина ≤ 20%» (top/bot − 1)."""
    h, l, c, v = (b[x].to_numpy(float) for x in "hlcv")
    R = RL.detect(h, l, c, v, P)
    if max_width is not None:
        R = [r for r in R if r["top"] / r["bot"] - 1 <= max_width]
    n = len(c)
    vote = np.zeros(n, int); inside = np.zeros(n, bool); conf = np.zeros(n, bool); main_tf = np.full(n, -1)
    for t in range(n):
        S = RL.main_range(R, t)
        if S is None:
            continue
        if dedupe:
            # условие Fable (б): главный = самый ранний действующий ПОДТВЕРЖДЁННЫЙ среди S и его дублей на баре t;
            # трети по его границам; подтверждённого нет — голос 0
            grp = [S] + [A for A in RL.active_at(R, t)
                         if (A["t_form"], A["bot"], A["top"]) != (S["t_form"], S["bot"], S["top"]) and _is_dup(A, S)]
            confd = [A for A in grp if _confirmed_at(A, t)]
            inside[t] = True
            if not confd:
                continue
            tf0 = min(A["t_form"] for A in confd)
            if sum(A["t_form"] == tf0 for A in confd) > 1:
                continue                    # уточнение штаба 05.12 до исходов: два главных с одним временем формирования — голоса нет
            S = min(confd, key=lambda A: A["t_form"])
        else:
            inside[t] = True
            if S["status"] != "confirmed":
                continue
        conf[t] = True
        main_tf[t] = S["t_form"]
        pos = (c[t] - S["bot"]) / (S["top"] - S["bot"])
        lo, hi = (1 / 3, 2 / 3) if edge is None else (edge, 1 - edge)
        if 0 <= pos < lo:                  # уточнение штаба 05.12 до исходов: ровно на границе трети — не крайняя треть
            vote[t] = 1
        elif hi < pos <= 1:
            vote[t] = -1
    return R, pd.DataFrame(dict(vote=vote, inside=inside, conf=conf, main_tf=main_tf), index=b.index)


def summarize(R, S, b, bar_h):
    out = {}
    idx = b.index
    for per, (a, z) in (("P1", K.P1), ("P2", K.P2)):
        a, z = pd.Timestamp(a), pd.Timestamp(z) + pd.Timedelta(days=1)
        m = (idx >= a) & (idx <= z)
        conf_in = [r for r in R if r["t_confirm"] is not None and a <= idx[r["t_confirm"]] <= z]
        dur = [((r["t_end"] if r["t_end"] is not None else len(idx) - 1) - r["t_form"]) * bar_h / 24 for r in conf_in]
        daily = S[m].vote.resample("1D").first()          # голос на 00:00 UTC = последний закрытый бар к 00:00
        out[per] = dict(n_ranges_all=int(sum(a <= idx[r["t_form"]] <= z for r in R)), n_confirmed=len(conf_in),
                        share_time_in_any=float(S[m].inside.mean()), share_time_in_confirmed=float(S[m].conf.mean()),
                        median_days_confirmed=float(np.median(dur)) if dur else None,
                        share_days_vote_long=float((daily == 1).mean()), share_days_vote_short=float((daily == -1).mean()),
                        share_days_vote_nonzero=float((daily != 0).mean()))
        out[per]["nonsense"] = bool(len(conf_in) < 15 or out[per]["share_time_in_confirmed"] > 0.80)
    return out


def charts(R, b, n=10, seed=7):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    C = [r for r in R if r["t_confirm"] is not None]
    pick = sorted(rng.choice(len(C), size=min(n, len(C)), replace=False))
    files = []
    for j, k in enumerate(pick):
        r = C[k]
        t1 = r["t_end"] if r["t_end"] is not None else len(b) - 1
        a0 = max(0, min(r["p_bot"], r["p_top"]) - 30)
        x = b.iloc[a0:t1 + 1]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(x.index, x.c, lw=0.8, color="k"); ax.fill_between(x.index, x.l, x.h, color="0.8", lw=0)
        ax.axhline(r["bot"], color="g"); ax.axhline(r["top"], color="r")
        for nm, tt, col in (("form", r["t_form"], "b"), ("confirm", r["t_confirm"], "m")):
            ax.axvline(b.index[tt], color=col, ls="--", lw=0.8)
        ax.set_title(f"BTC 4h, диапазон {b.index[r['t_form']]:%Y-%m-%d} — {b.index[t1]:%Y-%m-%d}, ширина {100*r['width']:.1f}%, конец: {r['end_reason']}")
        f = f"{OUT}/reg2_b4_charts/b4_{j+1:02d}.png"; fig.savefig(f, dpi=90, bbox_inches="tight"); plt.close(fig); files.append(f)
    return files


def run():
    assert os.path.exists(f"{REP}/04-prereg-REG2-v1.0.md")
    res = {}
    b4 = btc_bars("4h"); R4, S4 = b4_series(b4)
    res["B4_4h_default"] = summarize(R4, S4, b4, 4)
    R4e, S4e = b4_series(b4, edge=0.15)
    res["B4_4h_edge15_secondary"] = summarize(R4e, S4e, b4, 4)
    b1 = btc_bars("1h"); R1, S1 = b4_series(b1)
    res["B4_1h_secondary"] = summarize(R1, S1, b1, 1)
    R4d, S4d = b4_series(b4, dedupe=True)
    res["B4_4h_dedupe_main"] = summarize(R4d, S4d, b4, 4)
    R4w, S4w = b4_series(b4, dedupe=True, max_width=0.20)
    res["B4_4h_dedupe_width20_secondary"] = summarize(R4w, S4w, b4, 4)
    S4d.to_csv(f"{OUT}/reg2_b4_4h_votes_dedupe.csv.gz")
    res["charts"] = charts(R4, b4)
    json.dump(res, open(f"{OUT}/reg2_pre_b4.json", "w"), indent=1, ensure_ascii=False)
    S4.to_csv(f"{OUT}/reg2_b4_4h_votes.csv.gz")
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, ensure_ascii=False))


def b3_share():
    """B3: BTC за день ≤ −8% или за 3 дня ≤ −15% (по закрытиям 00:00 UTC) → голос −1 на 7 дней после шока (с дня D+1)."""
    b = btc_bars("1D")
    r1 = b.c.pct_change(); r3 = b.c.pct_change(3)
    shock = (r1 <= -0.08) | (r3 <= -0.15)
    vote = pd.Series(0, index=b.index)
    for d in b.index[shock.fillna(False).to_numpy()]:
        vote[(vote.index >= d) & (vote.index < d + pd.Timedelta(days=7))] = -1   # метка = закрытие: решения D+1…D+7
    out = {}
    for per, (a, z) in (("P1", K.P1), ("P2", K.P2)):
        m = (vote.index >= pd.Timestamp(a)) & (vote.index <= pd.Timestamp(z) + pd.Timedelta(days=1))
        out[per] = dict(share_days_vote=float((vote[m] != 0).mean()), n_days=int((vote[m] != 0).sum()),
                        n_shock_days=int(shock[m].sum()))
    return out


BG = "/mnt/project-files/data/background"


def b1_b2_votes():
    """B1: среднее индекса страха и жадности за D−7…D−1 ≤ 25 → −1, ≥ 75 → +1.
    B2: изменение общего объёма стейблкоинов за 30 дней на конец D−1, перцентиль среди своих значений за 365 дней
    (включая текущее) ≥ 0.80 → +1, ≤ 0.20 → −1. Вторичное: запаздывание 3 дня."""
    days = pd.date_range("2020-12-01", "2026-12-03", freq="D")
    f = pd.read_csv(f"{BG}/fng.csv", parse_dates=["date"]).set_index("date").value.reindex(
        pd.date_range("2018-02-01", "2026-12-03"))
    f7 = f.shift(1).rolling(7, min_periods=7).mean()          # правило штаба 05.12: окно полное
    b1 = pd.Series(np.select([f7 <= 25, f7 >= 75], [-1, 1], 0), index=f7.index).reindex(days)
    s = pd.read_csv(f"{BG}/stables.csv", parse_dates=["date"]).set_index("date").total_usd
    ch = s.pct_change(30)
    pr = ch.rolling(365, min_periods=365).apply(        # правило штаба 05.12: окно полное
        lambda x: (x <= x[-1]).mean(), raw=True)
    out = {}
    for lag, nm in ((1, "B2"), (3, "B2_lag3_secondary")):
        p_ = pr.shift(lag)
        out[nm] = pd.Series(np.select([p_ >= 0.8, p_ <= 0.2], [1, -1], 0), index=p_.index).reindex(days).fillna(0)
    out["B1"] = b1.fillna(0)
    return out


def shares(votes):
    res = {}
    for nm, v in votes.items():
        r = {}
        for per, (a, z) in (("P1", K.P1), ("P2", K.P2)):
            x = v[(v.index >= pd.Timestamp(a)) & (v.index <= pd.Timestamp(z))]
            r[per] = dict(nonzero=float((x != 0).mean()), plus=float((x == 1).mean()), minus=float((x == -1).mean()), n=int(len(x)))
        res[nm] = r
    return res


def charts_main(R, S, b, n=10, seed=11):
    """Условие Fable (г): 10 случайных ГЛАВНЫХ подтверждённых диапазонов после правки (выбор по случайному бару с голосом
    подтверждённого), цена от формирования диапазона до этого бара; видно, не устаревший ли он."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    d = f"{OUT}/reg2_b4_dedupe_charts"
    os.makedirs(d, exist_ok=True)
    mt = S.main_tf.to_numpy()
    forms = np.unique(mt[S.conf.to_numpy()])
    forms = rng.choice(forms, min(n, len(forms)), replace=False)       # 10 разных главных диапазонов
    picks = sorted(int(rng.choice(np.flatnonzero(mt == f))) for f in forms)
    byform = {r["t_form"]: r for r in R}
    out = []
    for j, t in enumerate(picks):
        r = byform[int(S.main_tf.iloc[t])]
        a = max(0, r["t_form"] - 30)
        w = b.iloc[a:t + 1]
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ax.plot(w.index, w.c, lw=0.8, color="k")
        ax.fill_between(w.index, w.l, w.h, color="gray", alpha=0.25)
        ax.axhline(r["top"], color="#e76f51", lw=0.8); ax.axhline(r["bot"], color="#2a9d8f", lw=0.8)
        ax.axvline(b.index[r["t_form"]], ls="--", color="gray", lw=0.6)
        age_d = (t - r["t_form"]) * 4 / 24
        ax.set_title(f"B4 главный: {b.index[r['t_form']].date()}…{b.index[t]} возраст {age_d:.0f} дн., "
                     f"{r['bot']:.0f}–{r['top']:.0f} ({100 * (r['top'] / r['bot'] - 1):.1f}%), голос {S.vote.iloc[t]}")
        fn = f"{d}/b4d_{j:02d}.png"
        fig.savefig(fn, dpi=80, bbox_inches="tight"); plt.close(fig)
        out.append(dict(file=os.path.basename(fn), t=str(b.index[t]), t_form=str(b.index[r["t_form"]]), age_d=age_d,
                        bot=r["bot"], top=r["top"], vote=int(S.vote.iloc[t])))
    return out


def truncation_test(b, n=20, seed=3, P=RL.DEFAULT):
    """Условие Fable (в): голоса B4 с dedupe на истории, обрезанной в n случайных точках, совпадают с полными до точки
    обрезки — все до одного."""
    rng = np.random.default_rng(seed)
    _, full = b4_series(b, P, dedupe=True)
    pts = sorted(rng.integers(len(b) // 10, len(b) - 1, size=n))
    res = []
    for p in pts:
        _, part = b4_series(b.iloc[:p + 1], P, dedupe=True)
        a, z = full.iloc[:p + 1], part
        bad = int((a.vote.to_numpy() != z.vote.to_numpy()).sum() + (a.conf.to_numpy() != z.conf.to_numpy()).sum())
        res.append(dict(cut=str(b.index[p]), n_bars=int(p + 1), mismatches=bad))
    return res
