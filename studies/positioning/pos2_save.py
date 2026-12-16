"""POS2: сохранение дневного сбора (памятка reports/positioning-2026-12-05/04-collection-spec.md).

Сырые ответы инструментов берутся дословно из журнала сессии агента (jsonl Claude Code), а не перепечатываются моделью:
tool_use (live_cohort_bias / data_coverage / get_flows_summary) после --since и его tool_result.
Пишет: hl_cohort_raw/ДАТА/<символ>.json, etf_raw/ДАТА.json, дозапись hl_cohort_daily.csv (без полей цен),
hl_collect_log.csv (поздние ответы, нет рынка, смена версии сервера или описания), hl_coin_list.csv, копию таблицы в backup/.
python studies/positioning/pos2_save.py ДАТА --since ISO --coins BTC,ETH,... [--transcript PATH]
Запасной путь (журнал сессии не пишется, напр. после перезапуска контейнера): --calls-file F.jsonl --request-utc ISO;
поля сверяются с суммами и долями самого сервера, расхождение = стоп.
"""
import argparse, csv, glob, hashlib, json, os, shutil
import pandas as pd

ROOT = "/mnt/project-files/data/positioning"
COLS = ["request_utc", "snapshot_ts", "server_version", "tool_description_sha256", "binance", "hyperliquid", "tier",
        "long_notional", "short_notional", "long_accounts", "short_accounts"]
LATE = "00:50"


def transcript_calls(path, since):
    uses, out, desc = {}, [], None
    for line in open(path):
        try:
            o = json.loads(line)
        except Exception:
            continue
        if "attachment" in o and "mcp__Coinversa_Pulse__live_cohort_bias" in line:
            st = [o["attachment"]]
            while st:                         # описание инструмента из списка схем, последнее по журналу
                x = st.pop()
                if isinstance(x, dict):
                    if x.get("name") == "mcp__Coinversa_Pulse__live_cohort_bias" and isinstance(x.get("description"), str):
                        desc = x["description"]
                    st.extend(x.values())
                elif isinstance(x, list):
                    st.extend(x)
        c = (o.get("message") or {}).get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if b.get("type") == "tool_use" and ("Coinversa" in b.get("name", "") or "CryptoETF" in b.get("name", "")):
                uses[b["id"]] = (b["name"].split("__")[-1], b["input"], o.get("timestamp"))
            if b.get("type") == "tool_result":
                txt = b.get("content")
                txt = "".join(x.get("text", "") for x in txt) if isinstance(txt, list) else (txt or "")
                if b.get("tool_use_id") in uses and (uses[b["tool_use_id"]][2] or "") >= since:
                    name, inp, ts = uses[b["tool_use_id"]]
                    out.append(dict(tool=name, args=inp, request_utc=ts, response_text=txt))
    return out, desc


def check_transcribed(calls):
    """Каждое число ответа участвует в двух проверках сервера: сумма по группам = totals, доли netBias = (L-S)/(L+S)."""
    for c in calls:
        r = json.loads(c["response_text"])
        if c["tool"] == "live_cohort_bias":
            for k in ["longNotional", "shortNotional", "longCount", "shortCount"]:
                assert abs(sum(x[k] for x in r["tiers"]) - r["totals"][k]) < 1e-3, (r["coin"], k)
            for x in r["tiers"]:
                for a_, b_, k in [("longNotional", "shortNotional", "netBiasByNotional"), ("longCount", "shortCount", "netBiasByCount")]:
                    L, S = x[a_], x[b_]
                    assert abs((L - S) / (L + S) - x[k]) < 1e-9, (r["coin"], x["tier"], k)
        if c["tool"] == "get_flows_summary":
            # сервер округляет каждую сумму и итог до 0.1 млн: допуск 0.05 на каждое ненулевое слагаемое и на итог
            vals = [v["netFlowUsdM"] for v in r["assets"] if v["netFlowUsdM"] is not None]
            tol = 0.05 * (sum(1 for v in vals if v != 0) + 1) + 1e-9
            assert abs(sum(vals) - r["totalUsdM"]) <= tol, ("ETF", sum(vals), r["totalUsdM"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day"); ap.add_argument("--since", required=True); ap.add_argument("--coins", required=True)
    ap.add_argument("--transcript", default=None)
    ap.add_argument("--calls-file", default=None,
                    help="запасной путь, если журнал сессии не пишется: JSONL {tool,args,response}, переписанный моделью; "
                         "сверка полей по суммам и долям сервера обязательна (иначе стоп)")
    ap.add_argument("--request-utc", default=None, help="для --calls-file: время запроса")
    a = ap.parse_args()
    if a.calls_file:
        calls, desc = [], None
        for line in open(a.calls_file):
            o = json.loads(line)
            calls.append(dict(tool=o["tool"], args=o["args"], request_utc=a.request_utc, response_text=json.dumps(o["response"])))
        check_transcribed(calls)
    else:
        tr = a.transcript or max(glob.glob("/root/.claude/projects/-home-user/*.jsonl"), key=os.path.getmtime)
        calls, desc = transcript_calls(tr, a.since)
    dsha = hashlib.sha256(desc.encode()).hexdigest() if desc else ""
    cov = [c for c in calls if c["tool"] == "data_coverage"]
    ver = json.loads(cov[-1]["response_text"])["server"]["version"] if cov else ""
    sym = pd.read_csv(os.path.join(ROOT, "hl_symbols.csv"), dtype=str).fillna("")
    hl2bn = {r.hyperliquid.upper(): r.binance for r in sym.itertuples() if r.hyperliquid}
    raw_dir = os.path.join(ROOT, "hl_cohort_raw", a.day); os.makedirs(raw_dir, exist_ok=True)
    log, rows, got = [], [], set()
    for c in calls:
        if c["tool"] != "live_cohort_bias":
            continue
        coin = c["args"]["coin"]
        p = os.path.join(raw_dir, f"{coin}.json")
        assert not os.path.exists(p), f"{p} уже есть (дозапись)"
        resp = json.loads(c["response_text"])
        rec = dict(request_utc=c["request_utc"], tool="live_cohort_bias", args=c["args"], server_version=ver,
                   tool_description_sha256=dsha, response=resp,
                   source="transcribed_checked" if a.calls_file else "session_transcript")
        json.dump(rec, open(p, "w"), ensure_ascii=False)
        got.add(coin.upper())
        if c["request_utc"][11:16] > LATE:
            log.append((c["request_utc"], coin, "поздний ответ (после 00:50 UTC) — день пропущен"))
            continue
        for t in resp["tiers"]:
            rows.append([c["request_utc"], resp.get("asOf", ""), ver, dsha, hl2bn.get(coin.upper(), ""), coin, t["tier"],
                         t["longNotional"], t["shortNotional"], t["longCount"], t["shortCount"]])
        lag = (pd.Timestamp(c["request_utc"]) - pd.Timestamp(resp.get("asOf"))).total_seconds() if resp.get("asOf") else None
        if lag is not None and abs(lag) > 60:
            log.append((c["request_utc"], coin, f"снимок asOf отстаёт от запроса на {lag:.0f} с"))
    for coin in ([] if a.coins in ("", "-") else a.coins.split(",")):   # "-" = только ETF (с 16.12 Coinversa не собираем)
        if coin.upper() not in got:
            log.append((a.since, coin, "нет ответа (пропуск)"))
    etf = [c for c in calls if c["tool"] == "get_flows_summary"]
    if etf:
        os.makedirs(os.path.join(ROOT, "etf_raw"), exist_ok=True)
        ep = os.path.join(ROOT, "etf_raw", f"{a.day}.json")
        assert not os.path.exists(ep)
        json.dump(dict(request_utc=etf[-1]["request_utc"], tool="get_flows_summary", args={},
                       response=json.loads(etf[-1]["response_text"])), open(ep, "w"), ensure_ascii=False)
    tp = os.path.join(ROOT, "hl_cohort_daily.csv")
    prev = pd.read_csv(tp, dtype=str) if os.path.exists(tp) else None
    if prev is not None and len(prev):
        if prev.server_version.iloc[-1] != ver:
            log.append((a.since, "*", f"смена версии сервера {prev.server_version.iloc[-1]} -> {ver}"))
        if dsha and prev.tool_description_sha256.iloc[-1] != dsha:
            log.append((a.since, "*", "смена описания инструмента live_cohort_bias"))
    with open(tp, "a", newline="") as f:
        w = csv.writer(f)
        if prev is None:
            w.writerow(COLS)
        w.writerows(rows)
    lp = os.path.join(ROOT, "hl_collect_log.csv")
    new = not os.path.exists(lp)
    with open(lp, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["utc", "coin", "event"])
        w.writerows(log)
    os.makedirs(os.path.join(ROOT, "backup"), exist_ok=True)
    shutil.copy(tp, os.path.join(ROOT, "backup", f"hl_cohort_daily_{a.day}.csv"))
    print(f"{a.day}: монет {len(got)}, строк {len(rows)}, версия {ver}, описание {dsha[:12]}, событий журнала {len(log)}; ETF {'есть' if etf else 'нет'}")


if __name__ == "__main__":
    main()
