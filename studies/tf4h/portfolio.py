"""TF4H §8.8 — счёт на одном депо по месяцам (вторичное, не в зачёт).
Риск 0.5% текущего депо на сделку; ≤ 1.5% риска в одну сторону; монета занята — пропуск; без входов в макро-окнах;
rules/risk.md: день (00:00 UTC = 07:00 BKK) −3% или 3 убытка — до конца дня без входов; неделя −6% — до конца недели;
месяц −10% — риск вдвое, −15% — без входов до конца месяца; пауза 1 ч после стопа (любой монеты).
Одновременные входы — случайный порядок (n_draws розыгрышей); выход учитывается раньше входа при равном времени.
Вход: t_entry (мс), выход: t_exit (мс, закрытие свечи выхода), R (после издержек), side, symbol, stopped (bool).
"""
import os
import numpy as np, pandas as pd

H = 3_600_000
DAY = 24 * H
PAPER_MACRO = "/mnt/project-files/paper/inputs/macro/macro_calendar.csv"
POST = {"FOMC": 120, "CPI": 60, "NFP": 30}
PRE = 120


def macro_mask(t_ms, path=PAPER_MACRO):
    """[В4] Вход в окне: за 2 ч до FOMC/CPI/NFP и после (FOMC +2 ч, CPI +1 ч, NFP +30 мин)."""
    c = pd.read_csv(path)
    c = c[c.event.isin(POST)]
    ev = ((pd.to_datetime(c.t_utc, utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(np.int64)
    post = c.event.map(POST).to_numpy() * 60_000
    t = np.asarray(t_ms, np.int64)
    m = np.zeros(len(t), bool)
    for e, p in zip(ev, post):
        m |= (t >= e - PRE * 60_000) & (t <= e + p)
    return m


def run(tr, risk=0.005, side_cap=0.015, n_draws=20, seed=0):
    tr = tr.sort_values("t_entry").reset_index(drop=True)
    out = []
    for d in range(n_draws):
        rng = np.random.default_rng(seed + d)
        order = np.lexsort((rng.random(len(tr)), tr.t_entry.to_numpy()))
        out.append(_one(tr.iloc[order].reset_index(drop=True), risk, side_cap))
    return out


def _period_keys(t):
    ts = pd.Timestamp(int(t), unit="ms", tz="UTC")
    return ts.floor("D").value, (ts - pd.Timedelta(days=ts.weekday())).floor("D").value, ts.year * 12 + ts.month


def _one(tr, risk, side_cap):
    eq = 100.0
    open_pos = []          # dict(t_exit, side, symbol, r_amt, R, stopped)
    hist = []              # (t, eq)
    dkey = wkey = mkey = None
    d0 = w0 = m0 = eq
    d_losses = 0
    block_day = block_week = block_month = False
    last_stop = -10**18
    taken = 0
    ent = tr.t_entry.to_numpy(); ext = tr.t_exit.to_numpy()

    def close_until(t):
        nonlocal eq, d_losses, last_stop, open_pos
        open_pos.sort(key=lambda p: p["t_exit"])
        keep = []
        for p in open_pos:
            if p["t_exit"] <= t:
                pnl = p["r_amt"] * p["R"]
                eq += pnl
                hist.append((p["t_exit"], eq))
                if pnl < 0 and _period_keys(p["t_exit"])[0] == dkey:
                    d_losses += 1
                if p["stopped"]:
                    last_stop = max(last_stop, p["t_exit"])
            else:
                keep.append(p)
        open_pos = keep

    for j in range(len(tr)):
        t = int(ent[j])
        close_until(t)
        dk, wk, mk = _period_keys(t)
        if dk != dkey:
            dkey, d0, d_losses, block_day = dk, eq, 0, False
        if wk != wkey:
            wkey, w0, block_week = wk, eq, False
        if mk != mkey:
            mkey, m0, block_month = mk, eq, False
        if eq / d0 - 1 <= -0.03 or d_losses >= 3:
            block_day = True
        if eq / w0 - 1 <= -0.06:
            block_week = True
        mret = eq / m0 - 1
        if mret <= -0.15:
            block_month = True
        if block_day or block_week or block_month or t - last_stop < H:
            continue
        r = tr.iloc[j]
        if any(p["symbol"] == r.symbol for p in open_pos):
            continue
        rk = risk * (0.5 if mret <= -0.10 else 1.0)
        side_risk = sum(p["risk_frac"] for p in open_pos if p["side"] == r.side)
        if side_risk + rk > side_cap + 1e-12:
            continue
        open_pos.append(dict(t_exit=int(ext[j]), side=r.side, symbol=r.symbol, r_amt=eq * rk, risk_frac=rk,
                             R=float(r.R), stopped=bool(r.stopped)))
        taken += 1
    close_until(2**62)
    h = pd.DataFrame(hist, columns=["t", "eq"]).sort_values("t")
    if not len(h):
        return dict(taken=0)
    h["month"] = pd.to_datetime(h.t, unit="ms", utc=True).dt.strftime("%Y-%m")
    eqs = np.r_[100.0, h["eq"].to_numpy()]
    dd = eqs / np.maximum.accumulate(eqs) - 1
    me = h.groupby("month")["eq"].last()
    mstart = me.shift(1).fillna(100.0)
    mret = (me / mstart - 1) * 100
    # просадка внутри месяца от максимума месяца
    mdd = h.groupby("month").apply(lambda g: float((np.r_[mstart[g.name], g["eq"].to_numpy()] /
                                                    np.maximum.accumulate(np.r_[mstart[g.name], g["eq"].to_numpy()]) - 1).min() * 100))
    pn = np.sign(h["eq"].diff().fillna(h["eq"].iloc[0] - 100).to_numpy())
    streak = cur = 0
    for x in pn:
        cur = cur + 1 if x < 0 else 0
        streak = max(streak, cur)
    return dict(taken=taken, final_eq=float(h["eq"].iloc[-1]), max_dd_pct=float(dd.min() * 100),
                worst_month_pct=float(mret.min()), months=int(len(mret)), months_neg_share=float((mret < 0).mean()),
                months_dd_gt10=float((mdd < -10).mean()), months_dd_gt15=float((mdd < -15).mean()),
                worst_loss_streak=int(streak), monthly=mret.round(2).to_dict())


def summarize(draws):
    keys = ["taken", "final_eq", "max_dd_pct", "worst_month_pct", "months_neg_share", "months_dd_gt10", "months_dd_gt15",
            "worst_loss_streak"]
    df = pd.DataFrame([{k: d.get(k) for k in keys} for d in draws])
    return dict(median={k: float(df[k].median()) for k in keys}, worst={k: float(df[k].min()) for k in keys if k != "worst_loss_streak"},
                monthly_draw0=draws[0].get("monthly"))
