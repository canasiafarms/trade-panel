"""PH1 — стратегия в своём режиме BTC (запись phase-plan-2026-12-03/10-prereg-PH1-v1.0.md, sha256 1633a01c…).

    PH1_SYNTH=<seed> python3 -m own.ph1 run     # проверка кода: R_net НЕ читается, вместо него синтетика
    PH1_RUN=journal  python3 -m own.ph1 run     # реальные исходы: после строки trials_ledger и не раньше 05.12 12:00 BKK

Прочтения исполнителя (exec/30-executor-questions-PH1-HOLD1.md, П1–П7) и ответы автора v2
(exec/33-author-answers-v2.md, sha256 6faac528…; заменяет exec/31), до исходов.
- П7 (v2): ряд «подобное с подобным» real_u7.parquet (sha256 1f545bf3…), row = 'fill', hz_fits = 1, по uid тех же
  сигналов (real и rejected с непустым R_net), дата и режим — сигнала. Δ′_b = (среднее 'fill' в своём режиме) −
  (среднее u7 там же); H3 range засчитывается, только если Δ′_b > 0 и §4 с обоими плацебо; 'dec' — печать.
- Данные: kind real и rejected, author_mode 0, R_net не пуст; дни 01.02.2021…30.11.2026 (t_decision < 01.12.2026).
  Плацебо движка — kind placebo той же стратегии и стороны, по своему t_decision; u7 — row u7, все 3 розыгрыша,
  strategy/side из файла, по t_entry. Режим — rt30_prev строки дня UTC записи.
- Единица — день UTC: S_bd, P_bd — средние дня. Оценки — линейные комбинации средних рядов; ошибка — ψ_d на
  календаре из N дней периода, NW лаг 15, se = √(LRV/N) (§4).
- Веса (§4): H1 w ∝ n_S/s²_S; H2 w ∝ 1/(s²_S/n_S + s²_P/n_P) по каждому плацебо; s² — дисперсия дневных средних
  связки в своём режиме на P1+P2 (ddof 1); доля ≤ 30% итеративно; равный вес — второй строкой.
"""
import json, math, os, sys, hashlib, datetime as dt
import numpy as np, pandas as pd, pyarrow.parquet as pq
from . import common as K

PP = "/mnt/project-files/reports/phase-plan-2026-12-03"
REC = f"{PP}/10-prereg-PH1-v1.0.md"
REC_SHA = "1633a01c3b9ea675151a15b0bc4f6f2e1ab674993117b2fe1addaaf3e3550d11"
MAP = f"{PP}/map-v1.0/btc-regime-days-v1.0.csv"
MAP_SHA = "2f5644350991f028e589d91804e611cc1819b15854594db939e3144944d99228"
SET = "/mnt/project-files/data/panel/setups/setups"
PU7 = "/mnt/project-files/data/panel/setups/placebo_u7/placebo_u7.parquet"
RU7 = "/mnt/project-files/data/panel/setups/real_u7/real_u7.parquet"
RU7_SHA = "1f545bf39e09b4fa59d9eaf6684a49b185b34ee08a93d6726362e9a958d5a98c"
ANS = f"{PP}/exec/33-author-answers-v2.md"
ANS_SHA = "6faac528fced93a8bc24f65b2f457cced147712166af864594d4194d8545171e"
LEDGER = "/mnt/project-files/paper/out/trials_ledger.csv"
OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out") + "/ph1"
RUN_FROM = dt.datetime(2026, 12, 5, 5, 0, tzinfo=dt.timezone.utc)
D0, D1 = pd.Timestamp("2021-02-01"), pd.Timestamp("2026-11-30")
LAG = 15
CAP = 0.30
TREND6 = ["storyline_v2", "ict_fvg", "ict_ote", "pa_breakout", "ob_nf_vgt2", "ob_nf_vmax"]
BIND = {(g, 1): 1 for g in TREND6} | {(g, -1): -1 for g in TREND6} | {("ash", 1): 1, ("range", 1): 0, ("range", -1): 0}
H3_LIST = [("ash", 1), ("ict_fvg", 1), ("ict_ote", 1), ("ob_nf_vgt2", 1), ("ob_nf_vgt2", -1), ("ob_nf_vmax", 1),
           ("ob_nf_vmax", -1), ("range", 1), ("range", -1), ("storyline_v2", 1)]
LABELS = {"rt30_prev": "зачёт", "rt45_prev": "второй вариант (печать)", "rt60_prev": "печать", "map30": "потолок (печать)"}


CLOSED_MS = 1796083200000                                   # 01.12.2026 00:00 UTC
NOEXIT = {}


def bname(b):
    return f"{b[0]}_{'long' if b[1] == 1 else 'short'}"


def sha(fn):
    return hashlib.sha256(open(fn, "rb").read()).hexdigest()


# ---------------------------------------------------------------- данные
def load(synth):
    cols = ["uid", "kind", "strategy", "direction", "symbol", "t_decision", "entry_time", "exit_time", "stop_pct", "m_scale", "author_mode"]
    if synth is None:
        cols.append("R_net")
    s = pq.read_table(SET, columns=cols, filters=[("kind", "in", ["real", "rejected", "placebo"]),
                                                   ("author_mode", "==", 0)]).to_pandas()
    s["date"] = pd.to_datetime(s.t_decision, unit="ms").dt.normalize()
    s = s[(s.date >= D0) & (s.date <= D1)]
    if synth is not None:
        s["R_net"] = np.where(s.entry_time.notna(), np.random.default_rng(int(synth)).normal(-0.06, 1.8, len(s)), np.nan)
    s["side"] = np.where(s.direction == "long", 1, -1)
    # штаб 05.12 (правило п. 1): вход в закрытом периоде (≥ 01.12.2026) — исключается всегда; сигналы с входом без
    # настоящего выхода (status open: обрыв P1 движка 12.2023 и открытые на конец данных, R_net оценён) — вне главной
    # строки при PH1_DROP_NOEXIT=1; «как заморожено» — без этого флага. Значения R_net для отбора не читаются.
    closed = s.entry_time.notna() & (s.entry_time >= CLOSED_MS)
    ne = s.entry_time.notna() & s.exit_time.isna() & ~closed
    NOEXIT.update(entry_in_closed_dropped=int(closed.sum()),
                  n=int(ne.sum()), by_kind={k: int(v) for k, v in s[ne].groupby("kind").size().items()},
                  ash_long={k: int(v) for k, v in s[ne & (s.strategy == "ash") & (s.side == 1)].groupby("kind").size().items()},
                  dropped=bool(os.environ.get("PH1_DROP_NOEXIT") == "1"))
    s = s[~closed]
    if NOEXIT["dropped"]:
        s = s[~ne.loc[s.index]]
    sig_all = s[s.kind.isin(["real", "rejected"])].copy()                   # включая неисполненные (для 0R второго ряда)
    sig = sig_all[sig_all.R_net.notna()].copy()
    pla = s[(s.kind == "placebo") & s.R_net.notna()].copy()
    u = pq.read_table(PU7, columns=["uid", "row", "draw", "strategy", "side", "t_entry", "R_net"],
                      filters=[("row", "==", "u7")]).to_pandas()
    u["date"] = pd.to_datetime(u.t_entry, unit="ms").dt.normalize()
    u = u[(u.date >= D0) & (u.date <= D1)].copy()
    if synth is not None:
        u["R_net"] = np.random.default_rng(int(synth) + 1).normal(-0.12, 1.8, len(u))
    return sig, sig_all, pla, u


def load_like(sig, synth):
    """П7 v2: ряд real_u7 по uid сигналов зачёта. Возвращает {'fill': df, 'dec': df} или None (нет файла / другой хэш)."""
    if not os.path.exists(RU7) or sha(RU7) != RU7_SHA:
        return None
    cols = ["uid", "row", "hz_fits"] + (["R_net"] if synth is None else [])
    r = pq.read_table(RU7, columns=cols, filters=[("hz_fits", "==", 1)]).to_pandas()
    if synth is not None:
        r["R_net"] = np.random.default_rng(int(synth) + 2).normal(-0.1, 1.8, len(r))
    base = sig[["uid", "strategy", "side", "date", "kind"]]
    out = {}
    for row in ("fill", "dec"):
        x = r[(r.row == row) & r.R_net.notna()].drop_duplicates("uid")
        out[row] = base.merge(x[["uid", "R_net"]], on="uid", how="inner")
    return out


def load_map():
    m = pd.read_csv(MAP, parse_dates=["date"]).set_index("date")
    assert m.rt30_prev.notna().all()
    m["ep_prev"] = m.rt30_episode.shift(1)                     # эпизод дня E = rt30_episode строки E−1
    first = m.groupby("ep_prev").cumcount() + 1                # номер дня внутри эпизода (по дням E)
    m["ep_day"] = first.where(m.ep_prev.notna())
    return m


def attach(df, m, label):
    df = df.copy()
    df["reg"] = m[label].reindex(df.date).to_numpy()
    df["ep"] = m["ep_prev"].reindex(df.date).to_numpy()
    df["ep_day"] = m["ep_day"].reindex(df.date).to_numpy()
    return df


def daily(df, b, regs):
    g = df[(df.strategy == b[0]) & (df.side == b[1]) & df.reg.isin(regs)]
    return g.groupby("date").R_net.mean()


# ---------------------------------------------------------------- оценки: линейная комбинация средних рядов
def calendar(per):
    if per == "P1":
        return pd.date_range(D0, "2023-12-31")
    if per == "P2":
        return pd.date_range("2024-01-01", D1)
    return pd.date_range(D0, D1)


def lincomb(terms, cal, episodes=None):
    """terms: [(a_k, ряд дневных средних)]. Возвращает оценку, se (NW 15 по ψ на календаре), t, se кластеров по эпизодам."""
    N = len(cal)
    psi = np.zeros(N)
    est = 0.0
    for a, x in terms:
        x = x[x.index.isin(cal)].dropna()
        n = len(x)
        if n == 0 or a == 0:
            continue
        xm = float(x.mean())
        est += a * xm
        pos = cal.get_indexer(x.index)
        psi[pos] += a * (N / n) * (x.to_numpy() - xm)
    v = psi @ psi / N
    for k in range(1, min(LAG, N - 1) + 1):
        v += 2 * (1 - k / (LAG + 1)) * (psi[k:] @ psi[:-k]) / N
    se = math.sqrt(v / N) if v > 0 else float("nan")
    out = dict(est=est, se=se, t=est / se if se and se == se else float("nan"), mde=3.84 * se if se == se else None)
    if episodes is not None:
        ep = episodes.reindex(cal).to_numpy()
        ok = ~pd.isna(ep)
        sums = pd.Series(psi[ok]).groupby(ep[ok]).sum()
        sec = math.sqrt(float(sums @ sums)) / N
        out["t_cluster_ep"] = est / sec if sec > 0 else float("nan")
    return out


def cap_weights(w):
    w = pd.Series(w, dtype=float)
    w = w / w.sum()
    for _ in range(100):
        over = w > CAP + 1e-12
        if not over.any():
            break
        excess = float((w[over] - CAP).sum())
        w[over] = CAP
        free = ~over & (w < CAP)
        w[free] += excess * w[free] / w[free].sum()
    return (w / w.sum()).to_dict()


def weights(sig_r, pla_r, binds):
    """До взгляда на средние: только дисперсии и числа дней в своём режиме (P1+P2).
    Ответ автора П3: связка, у которой в любой из четырёх ячеек H2 меньше 2 дней, в H2 с этим плацебо не входит
    (печатается отдельно), веса остальных перенормируются."""
    h1, h2 = {}, {}
    info, excluded = {}, []
    for b in binds:
        own = [BIND[b]]
        S = daily(sig_r, b, own)
        P = daily(pla_r, b, own)
        sS, nS = float(S.var(ddof=1)), len(S)
        sP, nP = float(P.var(ddof=1)), len(P)
        cells = [nS, nP, len(daily(sig_r, b, other(BIND[b]))), len(daily(pla_r, b, other(BIND[b])))]
        info[bname(b)] = dict(n_S=nS, s2_S=sS, n_P=nP, s2_P=sP, h2_cells_days=cells)
        h1[b] = nS / sS if sS > 0 else 0.0
        if min(cells) < 2:
            excluded.append(bname(b))
            continue
        h2[b] = 1 / (sS / nS + sP / nP)
    info["H2_excluded"] = excluded
    return cap_weights(h1), cap_weights(h2), info


def other(r):
    return [x for x in (-1, 0, 1) if x != r]


# ---------------------------------------------------------------- гипотезы
def h1(sig_r, w, cal, m, renorm=False):
    """renorm — для срезов (ТФ, ширина стопа): веса перенормируются на связки, у которых в срезе есть сделки."""
    if renorm:
        have = {b: wb for b, wb in w.items() if len(daily(sig_r, b, [BIND[b]]).loc[lambda x: x.index.isin(cal)])}
        tot = sum(have.values())
        w = {b: wb / tot for b, wb in have.items()} if tot > 0 else {}
    terms = [(w[b], daily(sig_r, b, [BIND[b]])) for b in w]
    return lincomb(terms, cal, m.ep_prev)


def h2(sig_r, pla_r, w, cal, m):
    terms = []
    for b, wb in w.items():
        r = BIND[b]
        terms += [(wb, daily(sig_r, b, [r])), (-wb, daily(pla_r, b, [r])),
                  (-wb, daily(sig_r, b, other(r))), (wb, daily(pla_r, b, other(r)))]
    return lincomb(terms, cal, m.ep_prev)


def h3(sig_r, pla_r, b, cal, regs=None):
    regs = regs or [BIND[b]]
    return lincomb([(1, daily(sig_r, b, regs)), (-1, daily(pla_r, b, regs))], cal)


def h1_episodes(sig_r, w, m):
    """П1: эпизоды своего режима; оценка в эпизоде, счёт эпизодов, наибольший вклад, без него."""
    rows = []
    full = {b: daily(sig_r, b, [BIND[b]]) for b in w}
    nb = {b: len(full[b]) for b in w}
    for e, g in m[m.index.isin(calendar("all"))].groupby("ep_prev"):    # v2 П1: в пределах дней расчёта
        days = g.index
        reg_e = int(g.rt30_prev.iloc[0]) if len(g) else None
        bs = [b for b in w if BIND[b] == reg_e]
        parts, contrib, ndays = {}, 0.0, set()
        for b in bs:
            x = full[b][full[b].index.isin(days)]
            if len(x):
                parts[b] = float(x.mean())
                contrib += w[b] * len(x) / nb[b] * float(x.mean()) if nb[b] else 0.0
                ndays |= set(x.index)
        if not parts:
            continue
        ws = sum(w[b] for b in parts)
        est = sum(w[b] * parts[b] for b in parts) / ws
        rows.append(dict(episode=int(e), regime=reg_e, start=str(days.min().date()), end=str(days.max().date()),
                         days_with_trades=len(ndays), est=est, contrib=contrib, counted=len(ndays) >= 10))
    E = pd.DataFrame(rows)
    if not len(E):
        return dict(rows=[], share_pos=float("nan"))
    C = E[E.counted]
    share = float((C.est > 0).mean()) if len(C) else float("nan")
    tot = float(E.contrib.sum())          # = H1 (аддитивно); «наибольший вклад» — по знаку H1 (ответ автора П1)
    top = int(E.loc[(E.contrib if tot >= 0 else -E.contrib).idxmax(), "episode"]) if len(E) else None
    return dict(rows=E.to_dict("records"), n_counted=int(len(C)), share_pos=share, top_episode=top)


def h1_without_episode(sig_r, w, cal, m, ep):
    keep = m.index[m.ep_prev != ep]
    return lincomb([(w[b], daily(sig_r, b, [BIND[b]])) for b in w], cal.intersection(keep))


# ---------------------------------------------------------------- прогон одной метки
def evaluate(sig, pla, u7, m, label, sig0=None, full=False, like=None):
    S, P, U = attach(sig, m, label), attach(pla, m, label), attach(u7, m, label)
    L = {k: attach(v, m, label) for k, v in like.items()} if like else None
    binds = list(BIND)
    w1, w2e, info = weights(S, P, binds)
    _, w2u, info_u = weights(S, U, binds)
    eq = {b: 1 / len(binds) for b in binds}
    eq2e = {b: 1 / len(w2e) for b in w2e}
    eq2u = {b: 1 / len(w2u) for b in w2u}
    res = {"label": label, "role": LABELS[label]}
    res["weights"] = dict(H1={bname(b): v for b, v in w1.items()}, H2_engine={bname(b): v for b, v in w2e.items()},
                          H2_u7={bname(b): v for b, v in w2u.items()}, info_engine=info,
                          info_u7={k: (dict(n_P=v["n_P"], s2_P=v["s2_P"], h2_cells_days=v["h2_cells_days"]) if isinstance(v, dict) else v)
                                   for k, v in info_u.items()})
    for per in ("all", "P1", "P2"):
        cal = calendar(per)
        r = dict(H1=h1(S, w1, cal, m), H1_equal=h1(S, eq, cal, m),
                 H2_engine=h2(S, P, w2e, cal, m), H2_u7=h2(S, U, w2u, cal, m),
                 H2_engine_equal=h2(S, P, eq2e, cal, m), H2_u7_equal=h2(S, U, eq2u, cal, m),
                 H3={bname(b): dict(engine=h3(S, P, b, cal), u7=h3(S, U, b, cal)) for b in binds})
        if L:                                                    # П7 v2: «подобное с подобным» рядом с u7
            for row, X in L.items():
                r[f"H2_u7_like_{row}"] = h2(X, U, w2u, cal, m)
                for b in binds:
                    r["H3"][bname(b)][f"like_{row}_minus_u7"] = h3(X, U, b, cal)
        res[per] = r
    if not full:
        return res
    # обязательная печать
    cal = calendar("all")
    res["placebo_own_regime"] = {bname(b): dict(engine=lincomb([(1, daily(P, b, [BIND[b]]))], cal),
                                                u7=lincomb([(1, daily(U, b, [BIND[b]]))], cal)) for b in binds}
    res["by_regime"] = {bname(b): {str(r): dict(engine=h3(S, P, b, cal, [r]), u7=h3(S, U, b, cal, [r]))
                                   for r in (-1, 0, 1)} for b in binds + [("clarence", 1), ("clarence", -1)]}
    res["H1_episodes"] = h1_episodes(S, w1, m)
    te = res["H1_episodes"].get("top_episode")
    res["H1_without_top_episode"] = h1_without_episode(S, w1, cal, m, te) if te is not None else None
    res["by_tf"] = {}
    for tf in ("1h", "4h", "1D", "нет ТФ"):
        msk = (S.m_scale.isna() if tf == "нет ТФ" else (S.m_scale == tf))
        res["by_tf"][tf] = h1(S[msk], w1, cal, m, renorm=True)
    sp = S.stop_pct.abs()
    sp = sp * 100 if sp.median() < 1 else sp
    res["by_stop"] = {nm: h1(S[msk], w1, cal, m, renorm=True) for nm, msk in
                      (("до 2%", sp < 2), ("2–4%", (sp >= 2) & (sp <= 4)), ("шире 4%", sp > 4))}
    if sig0 is not None:
        Z = attach(sig0.assign(R_net=sig0.R_net.fillna(0.0)), m, label)
        res["unfilled_as_0R"] = dict(H1=h1(Z, w1, cal, m), H2_engine=h2(Z, P, w2e, cal, m), H2_u7=h2(Z, U, w2u, cal, m))
    first = S.ep_day <= 25
    res["trend_first25_vs_rest"] = {}
    for nm, msk in (("first25", first), ("rest", ~first)):
        Ss = S[msk | (S.reg == 0)]       # диапазон не делится
        res["trend_first25_vs_rest"][nm] = dict(H1=h1(Ss, w1, cal, m), H2_engine=h2(Ss, P, w2e, cal, m))
    Sr = S[S.kind == "real"]
    res["only_real"] = dict(H1=h1(Sr, w1, cal, m), H2_engine=h2(Sr, P, w2e, cal, m), H2_u7=h2(Sr, U, w2u, cal, m),
                            H3={bname(b): dict(engine=h3(Sr, P, b, cal), u7=h3(Sr, U, b, cal)) for b in H3_LIST})
    # знак по эпизодам с числом сделок (по связкам)
    rows = []
    for b in binds:
        g = S[(S.strategy == b[0]) & (S.side == b[1]) & (S.reg == BIND[b])]
        for e, x in g.groupby("ep"):
            rows.append(dict(binding=bname(b), episode=int(e), n=int(len(x)), mean=float(x.R_net.mean())))
    res["episodes_sign"] = rows
    return res


# ---------------------------------------------------------------- критерии
def verdicts(R, like_ok=False):
    a, p1, p2 = R["all"], R["P1"], R["P2"]
    ep = R["H1_episodes"]
    wo = R["H1_without_top_episode"] or {}
    H1 = dict(est_ge_005=a["H1"]["est"] >= 0.05, t_gt_3=(a["H1"]["t"] or 0) > 3,
              P1_pos=p1["H1"]["est"] > 0, P2_pos=p2["H1"]["est"] > 0,
              episodes_2_3=bool(ep.get("share_pos", 0) >= 2 / 3),
              without_top_episode=bool(wo and np.sign(wo.get("est", 0)) == np.sign(a["H1"]["est"])
                                       and abs(wo.get("est", 0)) >= abs(a["H1"]["est"]) / 2))
    out = {"H1": dict(conditions=H1, pass_=bool(all(H1.values())))}
    pe, pu = a["H2_engine"], a["H2_u7"]
    h2e, h2u = (pe["t"] or 0) > 3 and pe["est"] > 0, (pu["t"] or 0) > 3 and pu["est"] > 0
    word = "около нуля или ниже" if (pe["est"] + 1.645 * pe["se"] < 0.05 and pu["est"] + 1.645 * pu["se"] < 0.05) else "не знаем"
    out["H2"] = dict(engine=bool(h2e), u7=bool(h2u), pass_=bool(h2e and h2u), word=None if (h2e and h2u) else word,
                     controls_diverge=bool(h2e != h2u))
    out["H3"] = {}
    for b in H3_LIST:
        x = a["H3"][bname(b)]
        e = (x["engine"]["t"] or 0) > 3 and x["engine"]["est"] > 0
        u = (x["u7"]["t"] or 0) > 3 and x["u7"]["est"] > 0
        ok = bool(e and u)
        note = None
        if b[0] == "range":
            if not like_ok:
                note = "ряда «подобное с подобным» с правилом бара исполнения нет — по записи «не знаем»"
                ok = False
            else:
                dl = x.get("like_fill_minus_u7", {}).get("est")
                cond = dl is not None and dl > 0
                note = f"Δ′ (fill − u7) = {dl}: {'> 0' if cond else 'не > 0'}"
                ok = bool(ok and cond)
        out["H3"][bname(b)] = dict(engine=bool(e), u7=bool(u), pass_=ok, controls_diverge=bool(e != u), note=note)
    return out


def ledger_ok():
    if not os.path.exists(LEDGER):
        return False
    s = open(LEDGER, encoding="utf-8").read()
    return REC_SHA[:16] in s and ANS_SHA[:16] in s


def ndays(df, b, regs):
    g = df[(df.strategy == b[0]) & (df.side == b[1]) & df.reg.isin(regs) & df.R_net.notna()]
    return int(g.date.nunique())


def pre():
    """П3 v2, до первой свечи: число дней в четырёх ячейках H2 (сигнал/плацебо × свой/вне своего) по 15 связкам и обоим
    плацебо, список исключённых (< 2 дней). Только наличие R_net, значения не читаются в оценки."""
    sig, sig0, pla, u7 = load(None)
    m = load_map()
    S, P, U = attach(sig, m, "rt30_prev"), attach(pla, m, "rt30_prev"), attach(u7, m, "rt30_prev")
    out, exc = {}, {"engine": [], "u7": []}
    for b in BIND:
        r = BIND[b]
        row = {}
        for nm, X in (("engine", P), ("u7", U)):
            cells = dict(signal_own=ndays(S, b, [r]), placebo_own=ndays(X, b, [r]),
                         signal_other=ndays(S, b, other(r)), placebo_other=ndays(X, b, other(r)))
            row[nm] = cells
            if min(cells.values()) < 2:
                exc[nm].append(bname(b))
        out[bname(b)] = row
    like = os.path.exists(RU7) and sha(RU7) == RU7_SHA
    return dict(stage="до первой свечи: число дней, не средние", period=f"{D0.date()}..{D1.date()}", label="rt30_prev",
                h2_cells_days=out, h2_excluded=exc, like_series_present=bool(like), like_series_sha256=RU7_SHA if like else None)


def run():
    synth = os.environ.get("PH1_SYNTH")
    assert sha(REC) == REC_SHA, "запись PH1 изменена после заморозки"
    assert sha(MAP) == MAP_SHA, "метка режима изменена"
    assert sha(ANS) == ANS_SHA, "ответы автора v2 изменены"
    if synth is None:
        assert os.environ.get("PH1_RUN") == "journal", "исходы только после строки журнала: PH1_RUN=journal"
        assert dt.datetime.now(dt.timezone.utc) >= RUN_FROM, "записи недели 50: не раньше 05.12 12:00 BKK"
        assert ledger_ok(), "нет строки PH1 в trials_ledger с sha256 записи — вносится до первой свечи"
    sig, sig0, pla, u7 = load(synth)
    like = load_like(sig, synth)
    m = load_map()
    res = {"mode": "synthetic" if synth is not None else "real", "record_sha256": REC_SHA, "map_sha256": MAP_SHA,
           "n": dict(signals=int(len(sig)), signals_incl_unfilled=int(len(sig0)), placebo_engine=int(len(pla)), u7=int(len(u7))),
           "header": [
               "Различимый эффект (t > 3, мощность 80%) = 3.84 × se — первой строкой по H1, H2 и связкам H3.",
               "u7 — упрощённый выход (первая цель, 7 дней): сдвиг от разницы выходов в H2 сокращается, только если не "
               "зависит от режима (допущение); в H3 сдвиг остаётся.",
               "Подобного сравнения нет (ряд «вход сигнала + выход u7» к прогону не выдан): H3 по range — «не знаем».",
               "Оба плацебо построены от real с исполненным входом, в зачёт идут real и rejected; строка «только real» рядом.",
               "Лесенки: R движка = pnl исполненных ступеней / плановый риск всей лестницы (paper/sim.py); R у u7 и у "
               "ряда real_u7 — в единице одного входа: исходный стоп stop_pct от цены входа (одна позиция, без ступеней).",
               ("Ряд «подобное с подобным» real_u7 (fill, hz_fits = 1, sha256 1f545bf3…) есть: печать рядом с u7, "
                "условие знака Δ′ > 0 для H3 range." if like else
                "Ряда «подобное с подобным» с правилом бара исполнения нет (файл отсутствует или другой хэш): H3 по range — «не знаем»."),
               "Holm по семье спринта — у штаба; внутри записи не считается."]}
    # счёт строк до исходов для сверки с ph1_counts (с 01.02.2021)
    Sm = attach(sig, m, "rt30_prev"); Pm = attach(pla, m, "rt30_prev"); Um = attach(u7, m, "rt30_prev")
    res["h3_counts_own_regime"] = {bname(b): dict(engine=int(((Pm.strategy == b[0]) & (Pm.side == b[1]) & (Pm.reg == BIND[b])).sum()),
                                                  u7=int(((Um.strategy == b[0]) & (Um.side == b[1]) & (Um.reg == BIND[b])).sum()))
                                   for b in BIND}
    res["main"] = evaluate(sig, pla, u7, m, "rt30_prev", sig0=sig0, full=True, like=like)
    exc = sorted(set(res["main"]["weights"]["info_engine"]["H2_excluded"]) | set(res["main"]["weights"]["info_u7"]["H2_excluded"]))
    if exc:
        res["header"].append("отклонение от §3: исключены из H2 (меньше 2 дней в ячейке) — " + ", ".join(
            [f"{b} (плацебо движка)" for b in res["main"]["weights"]["info_engine"]["H2_excluded"]] +
            [f"{b} (u7)" for b in res["main"]["weights"]["info_u7"]["H2_excluded"]]))
    res["noexit_signals"] = dict(NOEXIT)
    res["header"].append(f"Сигналы с входом без настоящего выхода (status open): {NOEXIT['n']} "
                         f"({NOEXIT['by_kind']}; ash_long {NOEXIT['ash_long']}) — "
                         + ("исключены из этой строки (штаб 05.12, правило п. 1)." if NOEXIT["dropped"] else "в строке, как заморожено.")
                         + f" Вход в закрытом периоде исключён: {NOEXIT['entry_in_closed_dropped']}.")
    res["like_series"] = dict(present=bool(like), sha256=RU7_SHA if like else None,
                              n={k: int(len(v)) for k, v in like.items()} if like else None)
    res["verdicts"] = verdicts(res["main"], like_ok=bool(like))
    a = res["main"]["all"]
    res["first_line_mde"] = dict(H1=a["H1"]["mde"], H2_engine=a["H2_engine"]["mde"], H2_u7=a["H2_u7"]["mde"],
                                 H3={bname(b): dict(engine=a["H3"][bname(b)]["engine"]["mde"], u7=a["H3"][bname(b)]["u7"]["mde"])
                                     for b in H3_LIST})
    res["print_labels"] = {}
    for lb in ("rt45_prev", "rt60_prev", "map30"):
        e = evaluate(sig, pla, u7, m, lb, like=like)
        res["print_labels"][lb] = {k: e["all"][k] for k in ("H1", "H2_engine", "H2_u7", "H3")}
    res["hypotheses_in_count"] = 12
    res["t_for_sprint_holm"] = dict(H1=a["H1"]["t"], H2_engine=a["H2_engine"]["t"], H2_u7=a["H2_u7"]["t"],
                                    H3={k: [a["H3"][bname(b)]["engine"]["t"], a["H3"][bname(b)]["u7"]["t"]]
                                        for k, b in ((bname(b), b) for b in H3_LIST)})
    os.makedirs(OUT, exist_ok=True)
    fn = f"{OUT}/ph1_result{'_synth' + synth if synth is not None else ''}.json"
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=float)
    print(fn)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    elif sys.argv[1] == "pre":
        r = pre()
        os.makedirs(OUT, exist_ok=True)
        json.dump(r, open(f"{OUT}/ph1_pre_cells.json", "w"), ensure_ascii=False, indent=1)
        print(json.dumps(r, ensure_ascii=False, indent=1))
