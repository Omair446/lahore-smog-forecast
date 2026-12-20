"""US EPA Air Quality Index for PM2.5 (2024 breakpoints) with health advice in English and Urdu.

Breakpoints (24-hour PM2.5, µg/m³), effective 6 May 2024:
    Good                            0.0 - 9.0     AQI   0 - 50
    Moderate                        9.1 - 35.4    AQI  51 - 100
    Unhealthy for Sensitive Groups 35.5 - 55.4    AQI 101 - 150
    Unhealthy                      55.5 - 125.4   AQI 151 - 200
    Very Unhealthy                125.5 - 225.4   AQI 201 - 300
    Hazardous                     225.5 - 325.4   AQI 301 - 500  (above 325.4 is "beyond the index")
"""
from __future__ import annotations

import math

# (low conc, high conc, low AQI, high AQI, key)
BREAKPOINTS = [
    (0.0, 9.0, 0, 50, "good"),
    (9.1, 35.4, 51, 100, "moderate"),
    (35.5, 55.4, 101, 150, "unhealthy_sensitive"),
    (55.5, 125.4, 151, 200, "unhealthy"),
    (125.5, 225.4, 201, 300, "very_unhealthy"),
    (225.5, 325.4, 301, 500, "hazardous"),
]

CATEGORY_ORDER = [b[4] for b in BREAKPOINTS]

CATEGORIES = {
    "good": {
        "en": "Good",
        "ur": "اچھی",
        "color": "#00e400",
        "advice_en": "Air is clean. A good day to be active outside.",
        "advice_ur": "ہوا صاف ہے۔ باہر کی سرگرمیوں کے لیے اچھا دن ہے۔",
    },
    "moderate": {
        "en": "Moderate",
        "ur": "معتدل",
        "color": "#ffff00",
        "advice_en": "Air is acceptable. Unusually sensitive people should limit long or intense outdoor activity.",
        "advice_ur": "ہوا قابلِ قبول ہے۔ بہت حساس افراد طویل یا سخت بیرونی سرگرمی کم کریں۔",
    },
    "unhealthy_sensitive": {
        "en": "Unhealthy for Sensitive Groups",
        "ur": "حساس افراد کے لیے مضر",
        "color": "#ff7e00",
        "advice_en": "Children, older adults and people with heart or lung disease (such as asthma) "
                     "should reduce long or intense outdoor activity.",
        "advice_ur": "بچے، بزرگ اور دل یا پھیپھڑوں کے مریض (جیسے دمہ) طویل یا سخت بیرونی سرگرمی کم کریں۔",
    },
    "unhealthy": {
        "en": "Unhealthy",
        "ur": "مضرِ صحت",
        "color": "#ff0000",
        "advice_en": "Everyone should cut down outdoor exertion; sensitive groups should avoid it. "
                     "Keep windows closed and wear an N95 mask outdoors.",
        "advice_ur": "سب لوگ باہر کی سخت سرگرمی کم کریں، حساس افراد اس سے گریز کریں۔ "
                     "کھڑکیاں بند رکھیں اور باہر N95 ماسک پہنیں۔",
    },
    "very_unhealthy": {
        "en": "Very Unhealthy",
        "ur": "انتہائی مضرِ صحت",
        "color": "#8f3f97",
        "advice_en": "Avoid outdoor activity and keep children indoors. Use an air purifier if you have one, "
                     "and wear an N95 mask if you must go out.",
        "advice_ur": "باہر کی سرگرمی سے گریز کریں اور بچوں کو گھر کے اندر رکھیں۔ ایئر پیوریفائر ہو تو استعمال کریں، "
                     "اور باہر جانا ضروری ہو تو N95 ماسک پہنیں۔",
    },
    "hazardous": {
        "en": "Hazardous",
        "ur": "خطرناک",
        "color": "#7e0023",
        "advice_en": "Health emergency conditions. Everyone should stay indoors with windows closed. "
                     "Get medical help quickly for trouble breathing or chest pain.",
        "advice_ur": "صحت کے لیے ہنگامی صورتحال۔ سب لوگ کھڑکیاں بند کر کے گھر کے اندر رہیں۔ "
                     "سانس لینے میں دشواری یا سینے میں درد ہو تو فوراً ڈاکٹر سے رجوع کریں۔",
    },
}


def truncate_pm25(conc: float) -> float:
    """EPA truncates PM2.5 to one decimal place before computing the AQI."""
    return math.floor(conc * 10) / 10


def pm25_to_aqi(conc: float | None) -> int | None:
    """Convert a 24-hour PM2.5 concentration to the US AQI number (capped at 500)."""
    if conc is None or (isinstance(conc, float) and math.isnan(conc)):
        return None
    c = max(0.0, truncate_pm25(float(conc)))
    for c_lo, c_hi, i_lo, i_hi, _ in BREAKPOINTS:
        if c <= c_hi:
            # concentrations between two ranges (e.g. 9.05) fall into the upper one
            c_lo_eff = min(c_lo, c)
            return round((i_hi - i_lo) / (c_hi - c_lo) * (c - c_lo_eff) + i_lo)
    return 500  # beyond the index


def category_key(conc: float | None) -> str | None:
    if conc is None or (isinstance(conc, float) and math.isnan(conc)):
        return None
    c = max(0.0, truncate_pm25(float(conc)))
    for _, c_hi, _, _, key in BREAKPOINTS:
        if c <= c_hi:
            return key
    return "hazardous"


def category_index(key: str) -> int:
    return CATEGORY_ORDER.index(key)


def describe(conc: float | None) -> dict:
    """Everything the dashboard and alerts need for one PM2.5 value."""
    key = category_key(conc)
    if key is None:
        return {"pm25": None, "aqi": None, "category": None}
    info = CATEGORIES[key]
    return {
        "pm25": round(float(conc), 1),
        "aqi": pm25_to_aqi(conc),
        "beyond_index": truncate_pm25(float(conc)) > 325.4,
        "category": key,
        "category_en": info["en"],
        "category_ur": info["ur"],
        "color": info["color"],
        "advice_en": info["advice_en"],
        "advice_ur": info["advice_ur"],
    }
