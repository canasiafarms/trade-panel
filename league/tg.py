"""Недельная сводка лиги в Telegram (только текст, без сигналов). Токен и chatId — из telegram.config.json на ПК
(поля botToken, chatId), не печатаются и в журнал не пишутся."""
import json
import requests
from . import config as C


def send(text, cfg_path=C.TG_CONFIG):
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    r = requests.post(f"https://api.telegram.org/bot{cfg['botToken']}/sendMessage",
                      data={"chat_id": cfg["chatId"], "text": text[:4000]}, timeout=30)
    return r.status_code == 200
