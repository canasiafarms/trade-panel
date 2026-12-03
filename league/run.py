"""Точка входа лиги.

  python -m league.run slot              # прогон текущего слота (Планировщик, 00:05 и 12:05 UTC); источник REST
  python -m league.run slot --at "2026-11-30 12:00" --source vision --test
                                         # проверка механики на прошлом слоте: отдельная база *_test.sqlite, в итоги не идёт
  python -m league.run score             # досчитать исходы и ходы монет
  python -m league.run report            # недельная сводка (файл + текст для Telegram)
  python -m league.run freeze            # заморозить промпты и знания версии (один раз перед сезоном)
"""
import argparse, json, os, sys, time, traceback
import pandas as pd
from . import config as C, journal, universe, snapshot, agents, forecast, score
from .data import get_source, to_ms, ms_to_iso, MS

H = 3_600_000


def log_to(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(*a):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def write_daily(db, log, test=False):
    """Дневной блок для вечернего отчёта (только агрегаты и закрытые сделки); ошибка здесь не ломает слот."""
    try:
        from . import daily
        p = daily.write(db, os.path.join(C.ROOT, "daily_test" if test else "daily"), evening_file=not test)
        log(f"дневной блок: {p}")
    except Exception as e:
        log(f"дневной блок: ошибка {e}")


def slot_of(t_ms):
    return t_ms // (4 * H) * (4 * H)


def run_slot(src, slot_ms, now_ms, db, log, schools=C.SCHOOLS, test=False):
    if not test and (slot_ms // H) % 24 not in C.SLOT_HOURS:
        log(f"{ms_to_iso(slot_ms)} — не слот лиги (слоты {C.SLOT_HOURS} UTC), выходим")
        return
    con = journal.connect(db)
    if con.execute("SELECT status FROM slots WHERE slot_ms=?", (slot_ms,)).fetchone():
        log(f"слот {ms_to_iso(slot_ms)} уже есть — выходим")
        return
    delay_min = (now_ms - slot_ms) / 60_000
    if not test and delay_min > C.SLOT_MAX_DELAY_MIN:
        journal.upsert(con, "slots", {"slot_ms": slot_ms, "version": C.LEAGUE_VERSION, "status": "skipped",
                                      "started_ms": now_ms, "source": src.name,
                                      "note": f"опоздание {delay_min:.0f} мин > {C.SLOT_MAX_DELAY_MIN}"})
        con.commit()
        log(f"слот {ms_to_iso(slot_ms)} пропущен: опоздание {delay_min:.0f} мин")
        return
    man = agents.freeze()                       # если уже заморожено — читает манифест
    shift = now_ms - journal.now_ms() if test else 0     # проверка механики на прошлом слоте: время сдвинуто к слоту

    def clock():
        return journal.now_ms() + shift
    started = clock()
    journal.upsert(con, "slots", {"slot_ms": slot_ms, "version": C.LEAGUE_VERSION, "status": "running",
                                  "started_ms": started, "source": src.name})
    con.commit()
    # вселенная недели
    wk = universe.week_start(slot_ms)
    row = con.execute("SELECT coins FROM universe WHERE week_ms=?", (wk,)).fetchone()
    if row:
        coins = json.loads(row[0])
    else:
        coins, meta = universe.select(src, wk, log=log)
        journal.upsert(con, "universe", {"week_ms": wk, "coins": coins, "meta": meta})
        con.commit()
    snap = snapshot.build(src, slot_ms, coins, log=log)
    built = clock()
    p = snapshot.save(snap, os.path.join(C.ROOT, "snapshots_test" if test else "snapshots"))
    log(f"снимок {len(snap['coins'])} монет, {len(snap['text'])} симв., хеш {snap['hash'][:12]}, {p}")
    for s, fe in snap["features"].items():
        ts = int(fe["struct_d"]) if fe["struct_d"] in (1, -1) else int(fe["bosd"] or 0)
        journal.upsert(con, "feats", {"slot_ms": slot_ms, "sym": s, "trend_side": ts,
                                      "data": {k: v for k, v in fe.items() if not isinstance(v, list)}})
        for t, r in zip(snap["raws"][s]["funding"].ts, snap["raws"][s]["funding"].rate):
            con.execute("INSERT OR REPLACE INTO funding VALUES (?,?,?)", (s, int(t), float(r)))
    journal.upsert(con, "slots", {"slot_ms": slot_ms, "version": C.LEAGUE_VERSION, "status": "running",
                                  "started_ms": started, "built_ms": built, "snapshot_hash": snap["hash"],
                                  "coins": snap["coins"], "skipped": snap["skipped"], "btc_regime": snap["btc_regime"],
                                  "source": src.name, "note": "test" if test else ""})
    con.commit()
    # агенты
    res = {}
    first, rest = schools[0], list(schools[1:])

    def one(s):
        log(f"{s}: думает…")
        r = agents.call(snap, s)
        r["finished_ms"] = clock()
        log(f"{s}: ответ за {r['duration_s']} с" if r["ok"] else f"{s}: нет ответа ({r['error']})")
        return s, r
    log(f"школы: {', '.join(schools)}; {first} первой (пишет общий кэш), остальные параллельно")
    res.update([one(first)])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, len(rest))) as ex:
        res.update(ex.map(one, rest))
    n_ok = 0
    for s in schools:
        r = res[s]
        u = r.get("usage") or {}
        journal.upsert(con, "calls", {
            "slot_ms": slot_ms, "school": s, "version": C.LEAGUE_VERSION, "prompt_hash": agents.prompt_hash(s),
            "model": r["model"], "ok": int(r["ok"]), "error": r["error"], "duration_s": r["duration_s"],
            "input_tokens": u.get("input_tokens"), "cache_write": u.get("cache_creation_input_tokens"),
            "cache_read": u.get("cache_read_input_tokens"), "output_tokens": u.get("output_tokens"),
            "thinking_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens"),
            "cost_usd": r["cost_usd"], "finished_ms": r["finished_ms"],
            "market_view": (r.get("data") or {}).get("market_view")})
        raw_p = os.path.join(C.ROOT, "raw_test" if test else "raw", pd.Timestamp(slot_ms, unit="ms").strftime("%Y%m%d_%H"))
        os.makedirs(raw_p, exist_ok=True)
        with open(os.path.join(raw_p, f"{s}.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=1)
        if r["ok"]:
            n = forecast.record(con, slot_ms, s, r, snap)
            n_ok += 1
            log(f"{s}: {r['duration_s']} с, сделок {n}, токены вход {u.get('cache_creation_input_tokens')}+"
                f"{u.get('cache_read_input_tokens')} кэш, выход {u.get('output_tokens')}")
        else:
            log(f"{s}: ОШИБКА {r['error']}")
    con.commit()
    decided = max((res[s]["finished_ms"] for s in schools), default=clock())
    nc = forecast.code_trend(con, slot_ms, snap, decided)
    nm = forecast.committee(con, slot_ms, snap, decided)
    status = "ok" if n_ok == len(schools) else "partial" if n_ok else "failed"
    con.execute("UPDATE slots SET status=?, finished_ms=? WHERE slot_ms=?", (status, decided, slot_ms))
    con.commit()
    log(f"слот {ms_to_iso(slot_ms)}: {status}, школ {n_ok}/{len(schools)}, код {nc}, комитет {nm}, "
        f"всего {(clock() - started) / 1000:.0f} с")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["slot", "score", "report", "freeze"])
    ap.add_argument("--at", help="время слота (UTC), только с --test")
    ap.add_argument("--source", default="rest", choices=["rest", "vision"])
    ap.add_argument("--test", action="store_true", help="проверка механики: отдельная база, в итоги не идёт")
    ap.add_argument("--schools", default=",".join(C.SCHOOLS))
    ap.add_argument("--telegram", action="store_true", help="report: отправить короткую сводку в Telegram")
    a = ap.parse_args(argv)
    db = C.DB.replace(".sqlite", "_test.sqlite") if a.test else C.DB
    log = log_to(os.path.join(C.ROOT, "logs", "league_test.log" if a.test else "league.log"))
    src = get_source(a.source)
    lock = os.path.join(C.ROOT, f"run_{a.cmd}.lock")
    if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < 50 * 60:
        log(f"{a.cmd}: уже идёт (lock) — выходим")
        return
    os.makedirs(C.ROOT, exist_ok=True)
    open(lock, "w").close()
    try:
        if a.cmd == "freeze":
            m = agents.freeze()
            log(f"заморожено {len(m['files'])} файлов, {m['frozen_at']}")
        elif a.cmd == "slot":
            now = journal.now_ms()
            if a.at:
                if not a.test:
                    raise SystemExit("--at допустим только с --test (задним числом слоты не догоняем)")
                slot = slot_of(to_ms(a.at))
                now = slot + 5 * 60_000
            else:
                slot = slot_of(now)
            run_slot(src, slot, now, db, log, schools=tuple(a.schools.split(",")), test=a.test)
            con = journal.connect(db)
            try:
                from . import report
                report.write_usage(db, C.USAGE_FILE.replace(".md", "_test.md") if a.test else C.USAGE_FILE, log=log)
            except Exception as e:
                log(f"расход: ошибка {e}")
            score.resolve(con, src, log=log)
            score.moves(con, src)
            write_daily(db, log, test=a.test)
        elif a.cmd == "score":
            con = journal.connect(db)
            score.resolve(con, src, log=log)
            score.moves(con, src)
            write_daily(db, log, test=a.test)
        elif a.cmd == "report":
            from . import report
            path, tg_text = report.main(db, log=log)
            if a.telegram:
                from . import tg
                log(f"telegram: {'отправлено' if tg.send(tg_text + chr(10) + 'Файл: ' + path) else 'ошибка'}")
    except Exception:
        log("ОШИБКА\n" + traceback.format_exc())
        raise
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass


if __name__ == "__main__":
    main()
