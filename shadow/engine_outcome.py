"""Тень: R_net движка вперёд по сигналам ash лонг (строка А доски «как в записи» PH1 H3), запись вслепую.

Поручение штаба 05.12 19:35 UTC. Для дня сигналов D, когда все его сделки движка закрыты (D + HOLD_D дней закрыты в сейфе):
прогон движка в режиме «как в setups» (engine_hist_run, тот же код по хэшу, тот же кэш тени) D−60 … D+HOLD_D+1,
отбор сигналов дня D: strategy = ash, direction = long, author_mode = 0, kind (= kind_hist) real или rejected;
к строке — rt30_prev дня D (метка карты v1.0). R_net = R движка (как panel/setups.py). Ключ сверяется с файлом сигналов дня
shadow/engine_signals/D.parquet (HKEY engine_day): набор обязан совпасть, иначе остановка.
Файл дня /mnt/project-files/shadow/engine_outcomes/ГГГГ-ММ-ДД.parquet пишется один раз; хэш — в write_log.csv.
Никто не читает до точек чтения доски (150 / 300 / 451 день режима «вверх»); код печатает только число строк.
Срок: у ash сетка живёт 120 ч, удержание до 168 ч после полного набора; на истории 2021–11.2026 от сигнала до выхода
не больше 456 ч (19 дней) — HOLD_D = 21 с запасом. Сделка, не закрытая к концу прогона, пишется со status open (не ждём).

python -m shadow.engine_outcome [--day YYYY-MM-DD]   (без --day: все дни с 08.12, у которых срок прошёл и файла нет)
"""
import argparse, hashlib, os
import numpy as np, pandas as pd

from shadow import engine_day as E, registry
from shadow.data import Ctx

D = 86_400_000
HOLD_D = 21
OUT = "/mnt/project-files/shadow/engine_outcomes"
FIRST = "2026-12-08"
SIG = ["id", "strategy", "variant", "symbol", "direction", "t_signal", "plan_entry", "stop", "tps", "kind", "gate_fail"]
RES = ["status", "entry_time", "exit_time", "exit_reason", "fill_share", "avg_entry", "R", "cost_R", "fees_R", "funding_R"]


def select(df, day_ms):
    s = df[(df.t_signal >= day_ms) & (df.t_signal < day_ms + D) & (df.strategy == "ash") & (df.direction == "long")
           & (df.author_mode == 0) & df.kind.isin(["real", "rejected"])]
    return s


def one(day, out=OUT):
    day = pd.Timestamp(day, tz="UTC"); ds = day.strftime("%Y-%m-%d"); dms = int(day.value // 10**6)
    path = os.path.join(out, f"{ds}.parquet")
    if os.path.exists(path):
        return f"{ds}: уже записан"
    sp = os.path.join(E.OUT, f"{ds}.parquet")
    assert os.path.exists(sp), f"{ds}: нет файла сигналов движка"
    reg = Ctx(dms).regime() or {}
    if reg.get("rt30_prev") != 1:          # правило ash_long_up_v1 в этот день молчит — прогон не нужен, пустой файл
        return _write(pd.DataFrame(columns=SIG + RES + ["R_net", "rt30_prev"]), path, ds, reg, "-")
    h = E.code_hash()
    assert h == E.CODE_HASH, f"код движка {h} ≠ {E.CODE_HASH}"
    end = day + pd.Timedelta(days=HOLD_D + 1)
    k = pd.read_pickle(os.path.join(E.CACHE_FWD, "k15", "BTCUSDT.pkl"))
    assert int(k.index.max()) + 900_000 >= int(end.value // 10**6), f"{ds}: срок {HOLD_D} дн. ещё не закрыт в сейфе"
    S = E.syms()
    E.build_cache(S)
    w0 = (day - pd.Timedelta(days=E.WARMUP_D)).strftime("%Y-%m-%d")
    df = E.run_engine(w0, end.strftime("%Y-%m-%d"), S, E.CACHE_FWD, hist=True)
    x = select(df[df.kind != "placebo"], dms)
    sig = pd.read_parquet(sp)
    sig = sig[(sig.strategy == "ash") & (sig.direction == "long") & (sig.author_mode.astype(int) == 0)
              & sig.kind_hist.isin(["real", "rejected"])]
    key = lambda t: t[E.HKEY].astype(str).agg("|".join, axis=1)
    assert sorted(key(x)) == sorted(key(sig)), f"{ds}: сигналы прогона и файла дня разные"
    o = x[[c for c in SIG + RES if c in x.columns]].copy()
    o["R_net"] = o["R"]
    o["rt30_prev"] = reg.get("rt30_prev", np.nan)
    o["code_hash"] = h; o["inputs_sha16"] = E.inputs_hash(); o["run_to"] = end.strftime("%Y-%m-%d")
    return _write(o, path, ds, reg, h)


def _write(o, path, ds, reg, h):
    out = os.path.dirname(path)
    o["written_utc"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    for c in o.columns:
        if o[c].dtype == object:
            o[c] = o[c].astype(str)
    os.makedirs(out, exist_ok=True)
    (o.sort_values(["t_signal", "symbol", "variant"]) if len(o) else o).to_parquet(path, index=False)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    lp = os.path.join(out, "write_log.csv")
    pd.DataFrame([dict(written_utc=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
                       day=ds, rows=len(o), rt30_prev=reg.get("rt30_prev"), code_hash=h, sha256=sha)]
                 ).to_csv(lp, mode="a", header=not os.path.exists(lp), index=False)
    return f"{ds}: строк {len(o)} (исходы не печатаются)"


def due_days(now=None):
    now = now or pd.Timestamp.now(tz="UTC")
    last = now.normalize() - pd.Timedelta(days=HOLD_D + 2)
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(pd.Timestamp(FIRST, tz="UTC"), last, freq="D")
            if not os.path.exists(os.path.join(OUT, d.strftime("%Y-%m-%d") + ".parquet"))
            and os.path.exists(os.path.join(E.OUT, d.strftime("%Y-%m-%d") + ".parquet"))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--day"); a = ap.parse_args()
    for d in ([a.day] if a.day else due_days()):
        print(one(d))


if __name__ == "__main__":
    main()
