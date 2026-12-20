import pytest

from smogcast import aqi


@pytest.mark.parametrize("pm25, expected_aqi, category", [
    (0.0, 0, "good"),
    (9.0, 50, "good"),
    (9.1, 51, "moderate"),
    (35.4, 100, "moderate"),
    (35.5, 101, "unhealthy_sensitive"),
    (55.4, 150, "unhealthy_sensitive"),
    (55.5, 151, "unhealthy"),
    (125.4, 200, "unhealthy"),
    (125.5, 201, "very_unhealthy"),
    (225.4, 300, "very_unhealthy"),
    (225.5, 301, "hazardous"),
    (325.4, 500, "hazardous"),
])
def test_epa_2024_breakpoints(pm25, expected_aqi, category):
    assert aqi.pm25_to_aqi(pm25) == expected_aqi
    assert aqi.category_key(pm25) == category


def test_truncation_and_beyond_index():
    assert aqi.pm25_to_aqi(9.09) == 50          # truncated to 9.0
    assert aqi.pm25_to_aqi(600) == 500
    d = aqi.describe(600)
    assert d["beyond_index"] and d["category"] == "hazardous"
    assert aqi.describe(None)["aqi"] is None


def test_every_category_has_urdu_and_advice():
    for key in aqi.CATEGORY_ORDER:
        info = aqi.CATEGORIES[key]
        assert info["ur"] and info["advice_ur"] and info["advice_en"] and info["color"].startswith("#")
