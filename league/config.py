"""Константы лиги агентов (league-v0.1, запись до прогона: league/SPEC.md).
Любое изменение правил, промптов или снимка = новая LEAGUE_VERSION; статистика версий раздельно."""
import os

LEAGUE_VERSION = "league-v0.1"
SNAPSHOT_VERSION = "snap-v0.1"

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = os.name == "nt"
PC = r"C:\Users\serge\Claude"                    # ноутбук Serg_CAF
ROOT = os.environ.get("LEAGUE_HOME", os.path.join(PC, "league_data") if WIN else os.path.join(HERE, "..", "league_data"))
DB = os.environ.get("LEAGUE_DB", os.path.join(ROOT, "league.sqlite"))
CACHE = os.path.join(ROOT, "cache")              # zip архива data.binance.vision
SNAP_DIR = os.path.join(ROOT, "snapshots")        # снимки (текст) по слотам — для разбора и аудита
RAW_DIR = os.path.join(ROOT, "raw")               # сырые ответы агентов
KNOWLEDGE = os.environ.get("LEAGUE_KNOWLEDGE", "/mnt/project-files/knowledge")   # нужен только для freeze (в облаке)
_PAPER = os.path.join(PC, "paper") if WIN else "/mnt/project-files/paper"
MCAP_FILE = os.environ.get("LEAGUE_MCAP", os.path.join(_PAPER, "inputs", "mcap.json"))           # обновляет бумага
MACRO_FILE = os.environ.get("LEAGUE_MACRO", os.path.join(_PAPER, "inputs", "macro", "macro_calendar.csv"))

# ---- расписание ----
SLOT_HOURS = (0, 12)                    # ревью Fable 03.12: 2 слота в сутки (бюджет ≤5% недели); 1 слот при >5%, 3 при <3%
SLOT_MAX_DELAY_MIN = 60                 # позже — пропуск, задним числом не догоняем

# ---- вселенная ----
N_COINS = 20
ALWAYS = ("BTCUSDT", "ETHUSDT")
MIN_MCAP = 500e6
MIN_AGE_DAYS = 90
MIN_VOL_MED30 = 50e6                    # пол; топ-20 по обороту. Фильтр проекта v3 ($300M) на 30.11 дал бы 8 монет -> флаг в снимке
PROJECT_VOL_MED30 = 300e6               # фильтр бумаги v3: монеты ниже помечаются в снимке
STABLES = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "USDE", "PYUSD", "EUR", "XUSD", "USD1"}
ALIAS = {"1000PEPE": "PEPE", "1000SHIB": "SHIB", "1000BONK": "BONK", "1000FLOKI": "FLOKI", "1000SATS": "SATS",
         "1000LUNC": "LUNC", "1000XEC": "XEC", "1000CAT": "CAT", "1MBABYDOGE": "BABYDOGE"}

# ---- снимок ----
N_D, N_4H, N_1H = 20, 36, 24            # свечей каждого ТФ в тексте (длинная история — на графике); 15m убраны (Fable)
PIVOT_K = 2                             # фрактал 2+2 (как mr-v0.2 и panel/nb.py)
UNSWEPT_MAX_AGE = {"4h": 180, "1d": 120}

# ---- агенты ----
SCHOOLS = ("ict", "range", "volume", "trend", "crowd", "lexx")
MODEL = os.environ.get("LEAGUE_MODEL", "claude-sonnet-5-5")   # точный id: алиас мог бы смениться посреди сезона
EFFORT = os.environ.get("LEAGUE_EFFORT", "high")
import shutil as _sh
_CLAUDE_NATIVE = os.path.join(os.path.expanduser("~"), ".local", "bin", "claude.exe" if WIN else "claude")  # установщик claude.ai/install
CLAUDE_BIN = (os.environ.get("LEAGUE_CLAUDE") or _sh.which("claude")
              or (_CLAUDE_NATIVE if os.path.exists(_CLAUDE_NATIVE) else "claude"))
TG_CONFIG = os.environ.get("LEAGUE_TG_CONFIG", r"C:\Users\serge\Claude\telegram\telegram.config.json")
AGENT_TIMEOUT_S = 600
AGENT_RETRIES = 1

# ---- допустимые значения прогноза ----
STOP_PCT_MIN, STOP_PCT_MAX = 0.01, 0.10   # мин. 1%: издержки круга 0.14% <= 0.15R (ревью Fable)
HORIZON_MIN_H, HORIZON_MAX_H = 4, 120
LIMIT_VALID_MAX_H = 8
PWIN_MIN, PWIN_MAX = 0.05, 0.95

# ---- издержки (panel/config.py, проверено 24.11.2026 на binance.com/en/fee/futureFee, VIP0 без BNB) ----
FEE_TAKER = 0.0005
FEE_MAKER = 0.0002
SLIPPAGE = 0.0002
FUNDING_FALLBACK = 0.0001                # 0.01% за 8 ч, с пометкой

# ---- базовые линии ----
N_RANDOM = 200
RANDOM_SEED = 20261203
CODE_TREND = {"stop_atr": 2.0, "target_r": 3.0, "horizon_h": 72}
COMMITTEE_MIN = 3

# ---- решение (SPEC §7) ----
T_MAIN = 2.25          # две главные метрики (M1 и M2 вместе), поправка на две
T_MAIN_12W = 2.5       # продление до 12 недель — второй взгляд
USAGE_FILE = os.environ.get("LEAGUE_USAGE", os.path.join(ROOT, "usage.md"))
