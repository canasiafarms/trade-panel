"""Тень: сигналы генераторов движка paper вперёд, по закрытым барам дня D (штаб 05.12, к пн 08.12).

Движок берётся как есть; код сверяется по хэшу (md5 списка md5 всех *.py, как в paper_code_manifest.txt).
Данные: кэш движка (pickle) = история + сейф (15m и funding) по монетам тени (shadow_syms.txt, 111) и BTC.
Прогон: backtest.py D−60 дн. … D+1 (разогрев состояния генераторов), в файл — только сигналы с t_signal в дне D; всё, что движок посчитал после сигнала
(исполнение, выход, R), НЕ пишется: только поля сигнала. Исходов и сравнений здесь нет.
Файл дня /mnt/project-files/shadow/engine_signals/ГГГГ-ММ-ДД.parquet пишется один раз; хэш — в write_log.csv.
К строке добавлены rt30_prev (метка фазы дня D, известная на его начале) и reg_d4h (режим BTC D+4H на t_signal).

python -m shadow.engine_day [--day YYYY-MM-DD] [--code DIR] [--out DIR] [--window-start YYYY-MM-DD]
"""
import argparse, glob, hashlib, os, shutil, sqlite3, subprocess, sys, tempfile
import numpy as np, pandas as pd

from panel import config as C
from shadow.data import Ctx, btc_regime_at

D = 86_400_000
CODE_DIR = os.environ.get("SHADOW_ENGINE_DIR", "/home/user/run/paper")
CODE_HASH = "72be0cf2a4a6"           # = код setups.parquet (сверка окна 25–30.11: см. отчёт ветки панели 05.12)
WARMUP_D = 60                         # разогрев: с окном ≥ 30 дн. сигналы 25–30.11 = setups.parquet один в один (с 1 днём — нет)
CACHE_MAIN = "/home/user/run/cache"
CACHE_FWD = "/home/user/run/cache_fwd"
OUT = "/mnt/project-files/shadow/engine_signals"
STRATS = "ash,clarence,ob_nf_vgt2,ob_nf_vmax,storyline_v2,ict_fvg,ict_ote,pa_breakout,range"
KEEP = ["id", "kind", "strategy", "variant", "symbol", "direction", "entry_type", "plan_entry", "orders", "stop", "tps",
        "final_target", "stop_pct", "rr_final", "rr_net", "est_cost_R", "gate_pass", "gate_fail", "soft_fails",
        "author_mode", "t_signal", "time_utc"]


def code_hash(d=CODE_DIR):
    files = sorted(os.path.relpath(p, d) for p in glob.glob(os.path.join(d, "**", "*.py"), recursive=True)
                   if "__pycache__" not in p and not os.path.relpath(p, d).startswith("out" + os.sep))
    man = "".join(f"{hashlib.md5(open(os.path.join(d, f), 'rb').read()).hexdigest()}  ./{f}\n" for f in files)
    return hashlib.md5(man.encode()).hexdigest()[:12]


def inputs_hash(d=CODE_DIR):
    """Входные таблицы движка (inputs/: ev_table.csv и др.) в хэш кода не входят — фиксируются отдельно."""
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(d, "inputs", "**", "*"), recursive=True)):
        if os.path.isfile(p):
            h.update(os.path.relpath(p, d).encode()); h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


def syms():
    s = [x.strip() for x in open(os.path.join(C.ROOT, "shadow_syms.txt")) if x.strip()]
    return sorted(set(s) | {"BTCUSDT"})


def _merged(kind, sym):
    parts = []
    for root in (C.PARQ, os.path.join(C.PARQ, "_vault")):
        p = os.path.join(root, kind, f"{sym}.parquet")
        if os.path.exists(p):
            parts.append(pd.read_parquet(p))
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True).drop_duplicates("ts", keep="last").sort_values("ts")


def build_cache(symbols, out=CACHE_FWD):
    """Кэш движка: 15m и funding из истории + сейфа (формат panel/paper_cache.py). metrics и ls — как в основном кэше."""
    for k in ("k15", "funding"):
        os.makedirs(os.path.join(out, k), exist_ok=True)
    for k in ("metrics", "ls"):
        dst = os.path.join(out, k)
        if not os.path.exists(dst):
            os.symlink(os.path.join(CACHE_MAIN, k), dst)
    for s in symbols:
        k = _merged("klines15", s)
        if k is not None:
            d = k.set_index("ts")[["o", "h", "l", "c", "v", "qv", "n", "tbq"]].astype(float)
            d.index = d.index.astype("int64"); d.index.name = "t"
            d.to_pickle(os.path.join(out, "k15", f"{s}.pkl"))
        f = _merged("funding", s)
        if f is not None:
            x = pd.Series(f["rate"].to_numpy(float), index=f["ts"].to_numpy(np.int64)).sort_index()
            x.index.name = "t"
            x.to_pickle(os.path.join(out, "funding", f"{s}.pkl"))


def run_engine(t_from, t_to, symbols, cache, code_dir=CODE_DIR, workers=4, hist=False):
    """hist=True — классификация «как в setups.parquet» (shadow/engine_hist_run.py: без эр после 30.11)."""
    tmp = tempfile.mkdtemp(prefix="eng_")
    env = dict(os.environ, PAPER_CACHE=cache)
    entry = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_hist_run.py") if hist else "backtest.py"
    r = subprocess.run([sys.executable, "-W", "ignore", entry, t_from, t_to, "--symbols", ",".join(symbols),
                        "--strategies", STRATS, "--workers", str(workers), "--out", tmp,
                        "--ledger", os.path.join(tmp, "ledger.csv")], cwd=code_dir, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("движок: " + r.stderr[-800:])
    con = sqlite3.connect(os.path.join(tmp, "backtest_registry.sqlite"))
    tab = [x[0] for x in con.execute("SELECT name FROM sqlite_master WHERE type='table'")][0]
    df = pd.read_sql(f"SELECT * FROM {tab}", con)
    con.close()
    shutil.rmtree(tmp, ignore_errors=True)
    return df


HKEY = ["strategy", "variant", "symbol", "direction", "t_signal", "plan_entry", "stop", "tps"]


def attach_hist(out, hd):
    """kind_hist / gate_fail_hist — классификация того же сигнала без эр после 30.11 (как в setups.parquet).
    Генераторы от ворот не зависят: набор сигналов обоих прогонов обязан совпасть (иначе — остановка)."""
    hd = hd[hd.kind != "confluence"]
    o = out[out.kind != "confluence"]
    k = lambda x: x[HKEY].astype(str).agg("|".join, axis=1)
    a, b = k(o), k(hd)
    assert sorted(a) == sorted(b), f"наборы сигналов разные: {len(set(a) ^ set(b))} ключей"
    assert not b.duplicated().any(), "ключ сигнала не уникален"
    m = dict(zip(b, zip(hd.kind.astype(str), hd.gate_fail.astype(str))))
    out["kind_hist"] = [m[x][0] if x in m else "" for x in k(out)]          # confluence — пусто
    out["gate_fail_hist"] = [m[x][1] if x in m else "" for x in k(out)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day"); ap.add_argument("--code", default=CODE_DIR); ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    h = code_hash(a.code)
    assert h == CODE_HASH, f"код движка {h} ≠ {CODE_HASH}"
    now = pd.Timestamp.now(tz="UTC")
    day = pd.Timestamp(a.day, tz="UTC") if a.day else now.normalize() - pd.Timedelta(days=1)
    day_ms = int(day.value // 10**6)
    ds = day.strftime("%Y-%m-%d")
    assert day_ms >= int(pd.Timestamp(C.CLOSED_FROM, tz="UTC").value // 10**6), "тень пишет только дни с 01.12"
    path = os.path.join(a.out, f"{ds}.parquet")
    if os.path.exists(path):
        print(f"{ds}: уже записан"); return
    S = syms()
    build_cache(S)
    k = pd.read_pickle(os.path.join(CACHE_FWD, "k15", "BTCUSDT.pkl"))
    n_day = int(((k.index >= day_ms) & (k.index < day_ms + D)).sum())
    assert n_day == 96, f"{ds}: у BTC {n_day} баров 15m из 96 — день не закрыт в сейфе"
    w0, w1 = (day - pd.Timedelta(days=WARMUP_D)).strftime("%Y-%m-%d"), (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    sel = lambda x: x[(x.t_signal >= day_ms) & (x.t_signal < day_ms + D) & (x.kind != "placebo")]
    df = sel(run_engine(w0, w1, S, CACHE_FWD, a.code))
    hd = sel(run_engine(w0, w1, S, CACHE_FWD, a.code, hist=True))
    out = attach_hist(df[[c for c in KEEP if c in df.columns]].copy(), hd)
    ctx = Ctx(day_ms)
    reg = ctx.regime() or {}
    out["rt30_prev"] = reg.get("rt30_prev", np.nan)
    r2 = ctx.regime_rt2()                      # метка RT2 рядом (с 09.12), не ворот
    out["rt2_prev"] = np.nan if r2["rt2_prev"] is None else r2["rt2_prev"]
    out["rt2_box_prev"] = np.nan if r2["rt2_box_prev"] is None else r2["rt2_box_prev"]
    out["reg_d4h"] = [btc_regime_at(ctx, int(t)) for t in out.t_signal]
    out["code_hash"] = h
    out["inputs_sha16"] = inputs_hash(a.code)
    out["written_utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].astype(str)
    os.makedirs(a.out, exist_ok=True)
    out.sort_values(["t_signal", "strategy", "symbol"]).to_parquet(path, index=False)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    lp = os.path.join(a.out, "write_log.csv")
    pd.DataFrame([dict(written_utc=out["written_utc"].iloc[0] if len(out) else now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                       day=ds, rows=len(out), real=int((out.kind == "real").sum()) if len(out) else 0,
                       symbols=len(S), code_hash=h, inputs_sha16=inputs_hash(a.code), sha256=sha)]).to_csv(lp, mode="a", header=not os.path.exists(lp), index=False)
    print(f"{ds}: сигналов {len(out)} (по генераторам {out.strategy.value_counts().to_dict() if len(out) else {}})")


if __name__ == "__main__":
    main()
