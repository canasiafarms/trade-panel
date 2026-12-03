"""Вызов агентов-школ через Claude Code CLI (`claude -p`, вход по подписке, без ключей API).

Порядок частей запроса (для кэша промпта: общая часть одинакова у всех шести школ):
  system  = prompts/common.md + READER_BRIEF + словарь понятий (замороженные копии) + снимок-текст слота
  user    = графики по монетам + школа (prompts/<школа>.md + вкладки брифа) + финальная просьба
Первая школа идёт одна (пишет кэш), остальные параллельно (читают кэш)."""
import base64, hashlib, json, os, shutil, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from . import config as C

PROMPTS = os.path.join(C.HERE, "prompts")

# вкладки брифа каждой школы (пути внутри knowledge/)
SCHOOL_TABS = {
    "ict": ["brief/ict.md"],
    "range": ["brief/ranges-phases.md"],
    "volume": ["brief/volume.md"],
    "trend": ["books/turtles.md"],
    "crowd": [],
    "lexx": ["brief/ash-jay.md", "brief/nataly.md"],
}
COMMON_KNOWLEDGE = ["READER_BRIEF.md", "deep-read/concepts.jsonl"]

SCHEMA = {
    "type": "object",
    "properties": {
        "market_view": {"type": "string", "description": "общий взгляд на рынок, 2-4 фразы"},
        "coins": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "sym": {"type": "string"},
                "bias_24h": {"type": "integer", "minimum": -2, "maximum": 2},
                "action": {"type": "string", "enum": ["long", "short", "pass"]},
                "entry_type": {"type": "string", "enum": ["market", "limit"]},
                "limit_price": {"type": ["number", "null"]},
                "limit_valid_h": {"type": ["number", "null"]},
                "stop": {"type": ["number", "null"]},
                "target": {"type": ["number", "null"]},
                "horizon_h": {"type": ["integer", "null"]},
                "p_win": {"type": ["number", "null"]},
                "conviction": {"type": ["integer", "null"], "minimum": 1, "maximum": 5},
                "thesis": {"type": "string"},
                "invalidation": {"type": "string"},
                "concepts": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["sym", "bias_24h", "action", "thesis"],
        }},
    },
    "required": ["market_view", "coins"],
}


def frozen_dir(version=C.LEAGUE_VERSION):
    return os.path.join(C.ROOT, "frozen", version)


def freeze(src=C.KNOWLEDGE, version=C.LEAGUE_VERSION, force=False):
    """Скопировать знания и промпты версии в frozen/<версия>/ и записать манифест с sha256.
    Сезон идёт на замороженных копиях: обновление брифа проекта не меняет агентов (правка = новая версия)."""
    d = frozen_dir(version)
    man_p = os.path.join(d, "manifest.json")
    if os.path.exists(man_p) and not force:
        return json.load(open(man_p, encoding="utf-8"))
    os.makedirs(d, exist_ok=True)
    files = set(COMMON_KNOWLEDGE) | {t for v in SCHOOL_TABS.values() for t in v}
    man = {"version": version, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": {}}
    for rel in sorted(files):
        dst = os.path.join(d, "knowledge", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(src, rel), dst)
        man["files"]["knowledge/" + rel] = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    for fn in sorted(os.listdir(PROMPTS)):
        dst = os.path.join(d, "prompts", fn)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(PROMPTS, fn), dst)
        man["files"]["prompts/" + fn] = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return man


def _read(rel, version):
    with open(os.path.join(frozen_dir(version), rel), encoding="utf-8") as f:
        return f.read()


def concepts_text(version):
    rows = [json.loads(l) for l in _read("knowledge/deep-read/concepts.jsonl", version).splitlines() if l.strip()]
    out = []
    for r in rows:
        al = ", ".join(r.get("aliases", [])[:4])
        out.append(f"{r['id']} {r['name']}" + (f" ({al})" if al else ""))
    return "\n".join(out)


def system_prompt(version=C.LEAGUE_VERSION):
    return (_read("prompts/common.md", version)
            + "\n\n---\n\n# Бриф знаний проекта (READER_BRIEF, замороженная копия)\n\n"
            + _read("knowledge/READER_BRIEF.md", version)
            + "\n\n---\n\n# Словарь понятий проекта (код, название, синонимы)\n\n" + concepts_text(version))


def school_text(school, version=C.LEAGUE_VERSION):
    parts = [_read(f"prompts/{school}.md", version)]
    for rel in SCHOOL_TABS[school]:
        parts.append(f"\n\n## Вкладка брифа: {rel} (замороженная копия)\n\n" + _read("knowledge/" + rel, version))
    return "\n".join(parts)


def prompt_hash(school, version=C.LEAGUE_VERSION):
    h = hashlib.sha256((system_prompt(version) + "\n||\n" + school_text(school, version)).encode())
    return h.hexdigest()


def user_content(snap, school, version=C.LEAGUE_VERSION):
    """Снимок-текст лежит в system (кэшируется CLI и общий для шести школ); здесь — графики и школа."""
    order = [s for s in snap["coins"] if s in snap["images"]]
    content = [{"type": "text", "text": "Графики D и 4h к снимку (тикер в заголовке), порядок: " + ", ".join(order)}]
    for s in order:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                    "data": base64.b64encode(snap["images"][s]).decode()}})
    content.append({"type": "text", "text": "\n---\n\n" + school_text(school, version) + (
        f"\n\n---\n\nСделай прогноз по каждой из {len(snap['coins'])} монет снимка ({', '.join(snap['coins'])}) "
        "строго по своей школе и по правилам лиги. Ответ — JSON по схеме.")})
    return content


def slot_system_file(snap, version=C.LEAGUE_VERSION):
    """system = правила + бриф + словарь + снимок-текст; один файл на слот, одинаковый для всех школ."""
    d = os.path.join(C.ROOT, "sysprompts")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{version}_{snap['slot_ms']}_{snap['hash'][:12]}.txt")
    if not os.path.exists(p):
        with open(p, "w", encoding="utf-8") as f:
            f.write(system_prompt(version) + "\n\n---\n\n" + snap["text"])
    return p


def call(snap, school, version=C.LEAGUE_VERSION, model=C.MODEL, effort=C.EFFORT, timeout=C.AGENT_TIMEOUT_S):
    """Один вызов агента. Возвращает dict: ok, data, usage, cost_usd, model, duration_s, error, raw."""
    sp_file = slot_system_file(snap, version)
    msg = {"type": "user", "message": {"role": "user", "content": user_content(snap, school, version)}}
    cmd = [C.CLAUDE_BIN, "-p", "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config",
           "--setting-sources", "", "--no-session-persistence", "--system-prompt-file", sp_file,
           "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
           "--json-schema", json.dumps(SCHEMA, ensure_ascii=False)]
    t0 = time.time()
    last_err = None
    for attempt in range(C.AGENT_RETRIES + 1):
        try:
            p = subprocess.run(cmd, input=json.dumps(msg, ensure_ascii=False) + "\n", capture_output=True,
                               text=True, encoding="utf-8", timeout=timeout)
            events = [json.loads(l) for l in p.stdout.splitlines() if l.strip().startswith("{")]
            res = [e for e in events if e.get("type") == "result"]
            if not res:
                last_err = f"нет result; rc={p.returncode}; stderr={p.stderr[-400:]}"
                continue
            r = res[-1]
            data = r.get("structured_output")
            if r.get("is_error") or not isinstance(data, dict):
                last_err = f"ошибка модели: {str(r.get('result'))[:400]}"
                continue
            mu = r.get("modelUsage") or {}
            return {"ok": True, "data": data, "usage": r.get("usage", {}), "cost_usd": r.get("total_cost_usd"),
                    "model": ",".join(mu) or model, "duration_s": round(time.time() - t0, 1), "error": None,
                    "attempts": attempt + 1}
        except subprocess.TimeoutExpired:
            last_err = f"таймаут {timeout} с"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
    return {"ok": False, "data": None, "usage": {}, "cost_usd": None, "model": model,
            "duration_s": round(time.time() - t0, 1), "error": last_err, "attempts": C.AGENT_RETRIES + 1}


def run_all(snap, schools=C.SCHOOLS, version=C.LEAGUE_VERSION, log=print):
    """Первая школа одна (пишет кэш общей части), остальные параллельно."""
    out = {}
    first, rest = schools[0], list(schools[1:])
    out[first] = call(snap, first, version)
    log(f"{first}: ok={out[first]['ok']} {out[first]['duration_s']} с {out[first]['error'] or ''}")
    with ThreadPoolExecutor(max(1, len(rest))) as ex:
        for s, r in zip(rest, ex.map(lambda s: call(snap, s, version), rest)):
            out[s] = r
            log(f"{s}: ok={r['ok']} {r['duration_s']} с {r['error'] or ''}")
    return out
