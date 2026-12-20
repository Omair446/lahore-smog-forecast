"""Health alerts in English and Urdu, optionally pushed to a Telegram channel.

Telegram setup (free): talk to @BotFather -> /newbot -> copy the token. Create a public channel,
add the bot as an admin, then use "@yourchannel" as TELEGRAM_CHAT_ID.
"""
from __future__ import annotations

import logging

import requests

from . import aqi

log = logging.getLogger(__name__)

DAY_UR = {0: "آج", 1: "کل", 2: "پرسوں"}
DAY_EN = {0: "Today", 1: "Tomorrow", 2: "Day after"}


def _fmt_day_en(d: dict) -> str:
    aqi_txt = "500+" if d.get("beyond_index") else str(d["aqi"])
    return f"{DAY_EN[d['h']]}: {d['category_en']} (AQI {aqi_txt}, PM2.5 ~{d['pm25']:.0f} µg/m³)"


def _fmt_day_ur(d: dict) -> str:
    aqi_txt = "500+" if d.get("beyond_index") else str(d["aqi"])
    return f"{DAY_UR[d['h']]}: {d['category_ur']} (AQI {aqi_txt})"


def build_alert(forecast: dict, cfg: dict) -> dict:
    """Decide whether today/tomorrow is bad enough to alert, and write the messages."""
    days = [d for d in forecast["days"] if d["h"] in (0, 1) and d.get("category")]
    if not days:
        return {"level": None, "should_send": False}
    worst = max(days, key=lambda d: aqi.category_index(d["category"]))
    threshold = aqi.category_index(cfg["alerts"]["min_category"])
    should = aqi.category_index(worst["category"]) >= threshold
    city, city_ur = cfg["city"]["name"], cfg["city"]["name_ur"]
    url = cfg["alerts"].get("dashboard_url") or ""

    en = [f"{city} smog forecast - {forecast['issued_for']}"] + [_fmt_day_en(d) for d in days]
    en += ["", worst["advice_en"]]
    ur = [f"{city_ur} اسموگ کی پیشگوئی"] + [_fmt_day_ur(d) for d in days] + ["", worst["advice_ur"]]
    footer = ["", url] if url else []
    footer += ["Not an official warning - follow Punjab EPD advisories."]
    return {
        "level": worst["category"],
        "should_send": should,
        "message_en": "\n".join(en),
        "message_ur": "\n".join(ur),
        "text": "\n".join(en) + "\n\n" + "\n".join(ur) + "\n" + "\n".join(footer),
    }


def send_telegram(token: str, chat_id: str, text: str) -> bool:
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
                          timeout=30)
        if r.ok:
            log.info("Telegram alert sent")
            return True
        log.warning("Telegram said %s: %s", r.status_code, r.text[:200].replace(token, "***"))
    except requests.RequestException as e:
        log.warning("Telegram failed: %s", type(e).__name__)
    return False
