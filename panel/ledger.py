"""Единый журнал попыток (ARCHITECTURE-v2 §4.5: «каждая попытка в журнале испытаний», поправка на число попыток).

Хранение — файлы в общей папке проекта, по файлу на запись (без гонок между ветками на сетевой папке):
  LEDGER_DIR/trials/{utc}_{id}.json      каждая проверка: разведка, запись до прогона, итог, плацебо
  LEDGER_DIR/prereg/{id}.json            записи до прогона (неизменяемые: хэш спецификации)
  LEDGER_DIR/hypotheses/{id}.json        гипотезы и ступень лестницы
  LEDGER_DIR/legacy/                     старые журналы (paper/out/trials_ledger.csv) — входят в счёт попыток
"""
import glob, hashlib, json, os, subprocess, time, uuid
import pandas as pd
from . import config as C

LEDGER_DIR = os.environ.get("PANEL_LEDGER_DIR", os.path.join(C.DURABLE, "ledger"))
# Ревью 02.12 и ARCHITECTURE-v2 §1: «проверено вариантов > 3 000, журнал вёлся не полностью».
# Для поправки берём оценку 3000 (записанных строк в paper/out/trials_ledger.csv — 1217 на 03.12.2026).
LEGACY_TRIALS_EST = 3000
WEEK_BUDGET = 10          # записей до прогона в неделю (ISO-неделя, UTC)
COUNTED_KINDS = ("explore", "prereg", "final")   # плацебо и самопроверки в счёт не идут


def _dir(sub):
    p = os.path.join(LEDGER_DIR, sub)
    os.makedirs(p, exist_ok=True)
    return p


def _git_sha():
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(["git", "-C", here, "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def spec_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:16]


def _write(sub, rid, rec):
    path = os.path.join(_dir(sub), f"{rid}.json")
    if os.path.exists(path):
        raise FileExistsError(path)
    with open(path, "w") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1, default=str)
    return path


def log_trial(kind, spec, result, who="", hypothesis="", prereg_id="", note=""):
    assert kind in ("explore", "prereg", "final", "placebo", "selftest")
    now = pd.Timestamp.utcnow()
    rid = now.strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]
    rec = dict(id=rid, utc=now.isoformat(), kind=kind, who=who, hypothesis=hypothesis, prereg_id=prereg_id,
               spec=spec, spec_hash=spec_hash(spec), result=result, note=note, code=_git_sha(),
               panel=C.PANEL_VERSION)
    if kind in COUNTED_KINDS:
        _write("trials", rid, rec)
    else:   # плацебо и самопроверки — одной строкой в общий файл, чтобы не плодить файлы в папке проекта
        os.makedirs(LEDGER_DIR, exist_ok=True)
        with open(os.path.join(LEDGER_DIR, "selftest.jsonl"), "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rid


def trials(kinds=None):
    rows = []
    for p in sorted(glob.glob(os.path.join(_dir("trials"), "*.json"))):
        with open(p) as f:
            rows.append(json.load(f))
    df = pd.DataFrame(rows)
    if kinds and len(df):
        df = df[df.kind.isin(kinds)]
    return df


def n_trials(include_legacy=True):
    """Число попыток для поправки: все проверки разведки/записей/итогов + оценка старых."""
    t = trials(COUNTED_KINDS)
    return len(t) + (LEGACY_TRIALS_EST if include_legacy else 0)


def preregs():
    rows = []
    for p in sorted(glob.glob(os.path.join(_dir("prereg"), "*.json"))):
        with open(p) as f:
            rows.append(json.load(f))
    return pd.DataFrame(rows)


def prereg(name, spec, criteria, hypothesis, who, explanation, override_reason=""):
    """Запись до прогона: одна конфигурация и критерии ЗАРАНЕЕ. Неизменяема. Бюджет WEEK_BUDGET в неделю."""
    now = pd.Timestamp.utcnow()
    p = preregs()
    if len(p):
        wk = pd.to_datetime(p["utc"]).dt.isocalendar()
        cur = now.isocalendar()
        same = ((wk["year"] == cur[0]) & (wk["week"] == cur[1])).sum()
        if same >= WEEK_BUDGET and not override_reason:
            raise RuntimeError(f"бюджет записей до прогона исчерпан: {same}/{WEEK_BUDGET} на этой неделе")
    rid = "PR-" + now.strftime("%Y%m%d") + "-" + spec_hash(spec)[:8]
    rec = dict(id=rid, utc=now.isoformat(), name=name, hypothesis=hypothesis, who=who, explanation=explanation,
               spec=spec, criteria=criteria, spec_hash=spec_hash(spec), override_reason=override_reason,
               code=_git_sha(), panel=C.PANEL_VERSION)
    _write("prereg", rid, rec)
    return rid


def get_prereg(rid):
    with open(os.path.join(_dir("prereg"), f"{rid}.json")) as f:
        return json.load(f)


def hypothesis(hid, name, who_pays, why, source, stage=0, note=""):
    """Гипотеза и ступень лестницы (0 идея, 1 разведка, 2 запись, 3 тень, 4 бумага, 5 малые живые, 6 масштаб).
    Новая ступень = новый файл с суффиксом времени (история не переписывается)."""
    now = pd.Timestamp.utcnow()
    rec = dict(id=hid, utc=now.isoformat(), name=name, who_pays=who_pays, why=why, source=source,
               stage=stage, note=note)
    _write("hypotheses", f"{hid}__{now.strftime('%Y%m%dT%H%M%S')}", rec)


def import_legacy(path="/mnt/project-files/paper/out/trials_ledger.csv"):
    dst = os.path.join(_dir("legacy"), "paper_trials_ledger_" + time.strftime("%Y-%m-%d") + ".csv")
    if os.path.exists(path) and not os.path.exists(dst):
        pd.read_csv(path).to_csv(dst, index=False)
    return dst
