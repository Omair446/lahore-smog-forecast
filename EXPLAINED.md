# SmogCast Lahore, explained

This file explains every part of the project in plain English, so you can present it and answer any question about it.

---

## 1. The problem in one paragraph

In winter, Lahore's air fills with PM2.5: tiny particles less than 2.5 micrometres wide that go deep into the lungs and blood. Most of it comes from traffic, industry, brick kilns, and smoke from burning crop stubble across Punjab. Weather decides how bad it gets. Cold, calm nights trap the pollution near the ground, while wind and rain clear it. People need to know **before** a bad day comes, so parents can keep children inside and people with asthma can prepare. SmogCast gives a 3-day forecast with clear advice in English and Urdu.

## 2. Key words

| Word | Meaning |
|---|---|
| **PM2.5** | mass of fine particles in the air, in micrograms per cubic metre (µg/m³) |
| **AQI** | Air Quality Index. It turns PM2.5 into a 0–500 score with colours. We use the US EPA scale with its **2024** breakpoints (Good ≤ 9.0, Moderate ≤ 35.4, Unhealthy for Sensitive Groups ≤ 55.4, Unhealthy ≤ 125.4, Very Unhealthy ≤ 225.4, Hazardous above) |
| **CAMS** | Copernicus Atmosphere Monitoring Service, a European physics model that forecasts air quality for the whole world on a ~45 km grid |
| **Mixing height / boundary-layer height** | how high the air near the ground mixes. A low value (e.g. 150 m on a winter night) is like a lid that traps smog |
| **Horizon** | how far ahead we forecast: 0 = today, 1 = tomorrow, 2 = the day after |
| **MAE** | Mean Absolute Error, the average size of the mistake in µg/m³. Lower is better |

## 3. The big picture

```
data sources ──► features ──► LightGBM models ──► forecast.json ──► website + Telegram
   (daily)       (no leakage)   (+ uncertainty)        │
                                                       └──► history.json ──► live accuracy
```

Two programs do all the work:
- `smogcast/train.py` runs **weekly**. It downloads about 4 years of data, tests the model honestly, and saves the final models.
- `smogcast/forecast.py` runs **daily**. It downloads the last 3 weeks plus the forecasts, predicts, explains, publishes and alerts.

GitHub Actions runs both on a schedule. The website is a single HTML file on GitHub Pages that reads the JSON files. No server is needed.

## 4. The data sources and why each one is there

1. **OpenAQ (ground sensors).** These are the *truth*: real PM2.5 measured in Lahore. The model learns to predict these readings. We search within 25 km of the city centre and keep up to 15 sensors with enough clean data.
   *Quality control:* we drop values below 1 or above 1500 µg/m³ (sensor errors) and days where the sensor reported less than half of its hours.
2. **CAMS via Open-Meteo.** This is a physics forecast of PM2.5, PM10, desert dust and aerosol optical depth (how hazy the whole air column is). It already knows a lot, such as where pollution comes from and how winds carry it, but it is coarse and can miss local extremes. So we give it to the model as an *input*, and the model learns to correct it.
3. **Weather via Open-Meteo.** Wind speed and direction, mixing height, rain, humidity and temperature *for the target day*. These decide whether smog gets trapped.
   *Smart detail:* for training we use **archived weather forecasts** (the Historical Forecast API), not what actually happened. In real use we only ever have a forecast, so training on forecasts keeps training and real use the same.
4. **NASA FIRMS (fires).** Satellites (VIIRS on NOAA-20) detect fires. We count fires across Punjab on **both sides of the border**, split into east and west of Lahore, because smoke only matters if the wind brings it to the city. The model can learn the link between fire side and wind direction.

## 5. Features: what the model sees

One training example = **one station × one issue day × one horizon**. The model predicts that station's average PM2.5 on the target day.

| Group | Features | Why |
|---|---|---|
| Recent readings | yesterday, 2 and 3 days ago, last-7-day mean and max, number of readings | smog builds up over days ("persistence") |
| CAMS | target-day PM2.5 (mean and worst hour), PM10, dust, AOD, yesterday's level | the physics model's opinion |
| CAMS error | CAMS's average error at this station over the last 7 days | if CAMS was 40% too low all week, it probably still is |
| Weather (target day) | wind, calmest hour, wind direction (east-west and north-south parts), mixing height (mean and lowest), rain, humidity, temperature, rain yesterday | trapping and cleaning |
| Fires | yesterday's count east, west and total, fire intensity, last 3 days | crop-burning smoke |
| Season | day of year as sine and cosine | so 31 December and 1 January count as close |
| Station | station ID | some stations always read higher (traffic, industry) |

### No data leakage (very important)

**Leakage** means the model sees information it would not have in real life. That makes test scores look great while real forecasts fail. We prevent it in three ways:
- Every station feature is **shifted by at least one day**, so for a forecast made on day T, the newest reading is from day T-1.
- Weather and CAMS for the target day come from **forecasts**, which do exist on the morning of day T.
- `tests/test_features.py` deliberately corrupts all readings from day T onwards and checks that the features do not change. If someone breaks this later, the test fails.

The same function (`make_examples`) builds both training rows and today's forecast rows, so the two can never drift apart.

## 6. The model

**LightGBM** (gradient-boosted decision trees). It builds many small decision trees, each one fixing the mistakes of the ones before.

Why LightGBM and not a neural network?
- The data is **tabular** (numbers in columns) and small (thousands of rows). Boosted trees are usually the best tool for that.
- It **handles missing values natively**. Sensors go offline all the time, and the model learns what to do when a value is missing.
- It is fast, so training takes seconds on GitHub's free computers.
- It can **explain each prediction** (SHAP, below).

**Log transform.** PM2.5 is skewed: most days are 50–200, a few are 500+. We train on `log(1 + PM2.5)` so the model focuses on relative errors (being 20% off) instead of being dominated by the few extreme days.

**Three models per horizon** (9 in total):
- **point:** the central forecast
- **q10 and q90:** quantile models that predict the 10th and 90th percentiles, which give the 80% range

**Feature dropout.** In training we randomly hide yesterday's reading for 20% of rows, and *all* station history for 10%. Live sensors often report late or break, so this teaches the model to still give a sensible forecast in those cases.

## 7. Honest uncertainty: conformal prediction

Quantile models are often **overconfident**. In testing on simulated data, the "80%" range only contained about 65% of the real values. We fix this with **conformal prediction**:

1. On a validation period the model did not train on, measure how far each real value fell outside the range.
2. Find how much to widen the range so that 80% of validation values fit inside.
3. Apply that widening to every future forecast.

After calibration, the test-year coverage on simulated data went from 65% to **81%**. It's a simple, well-founded statistical method, and few student projects use it.

## 8. Testing it honestly: backtest and baselines

- The **last 12 months** are the **test set**. The model never trains on them.
- Inside the training period, the last 15% is used only for **early stopping** (deciding how many trees to build).
- We then compare against three **baselines**, because a model is only useful if it beats simple alternatives:

| Baseline | Idea |
|---|---|
| Persistence | "tomorrow will be like yesterday" |
| Raw CAMS | the physics model as it is |
| CAMS + bias fix | CAMS plus its average error at the station over the last week |

**Metrics reported:**
- **MAE** and **RMSE** (RMSE punishes big misses more)
- **Winter MAE**: November to January only, the season that matters
- **Category accuracy**: how often the forecast lands in the correct AQI colour
- **Detection** of Unhealthy and Very Unhealthy days: precision (when we warn, are we right?) and recall (do we catch the bad days?)
- **Range coverage**: should be about 80%

After testing, the models are **retrained on all data**, including the test year, for real use. This is standard practice.

## 9. Explaining each forecast: SHAP

For every forecast, LightGBM can split the prediction into contributions from each feature (`pred_contrib=True`, which gives SHAP values). The dashboard shows the top four, for example:

> ↑ Wind speed 0.8 m/s: raises smog, 18%
> ↑ Lowest mixing height 140 m: raises smog, 15%
> ↓ Rain 6 mm: lowers smog, 9%

This builds trust, and it helps people understand what makes smog worse.

## 10. Live scorecard

Training scores can be misleading, so the system also keeps grading itself in real use. Every forecast is saved in `docs/data/history.json`. A few days later, when the real readings arrive, each run fills in the actual value and computes the error over the last 30 days. The dashboard shows this **live** score beside the test-year score.

## 11. Automation (GitHub Actions)

| Workflow | When | What |
|---|---|---|
| `forecast.yml` | daily, 05:40 PKT | forecast → commit `docs/data` → website updates |
| `train.yml` | weekly (Monday 02:10 PKT) + by hand | retrain → forecast → commit models and reports |
| `tests.yml` | when code changes | run the 26 tests |

API keys live in **GitHub Secrets**, never in the code. `sources/http.py` also blanks keys out of any error message. It retries automatically when an API is busy (HTTP 429) or down (5xx).

If there is no trained model yet, the forecast falls back to the **raw CAMS forecast** and the website says so clearly.

## 12. Alerts

When today or tomorrow reaches **Unhealthy for Sensitive Groups** or worse (set in `config.yaml`), a bilingual message is sent to a Telegram channel, at most once per day. Alerts are never sent from simulated data.

## 13. Simulated data (and why it is labelled everywhere)

`simulate.py` creates fake but realistic Lahore data: winter peaks, wind and mixing-height effects, crop-fire seasons, and a CAMS that underestimates. It lets the whole pipeline run and be tested without internet or keys. Everything made from it is marked `"simulated": true`, the website shows a yellow **SIMULATED** banner, and simulated models are refused for real forecasts. **Never present simulated numbers as real results.**

## 14. Limitations (say these before anyone asks)

- Low-cost sensors in OpenAQ can read high in humid air, and stations come and go.
- Historical CAMS values are short-range forecasts, so CAMS looks slightly better in training than it is 2 days ahead in real use.
- Fires on the target day itself are unknown at forecast time.
- One city-average number hides big differences between neighbourhoods; the station list helps with that.
- It is not an official warning.

**Ideas for version 2:** add satellite AOD maps, give fires a weight based on wind direction (an "upwind fire" feature), forecast hour-by-hour, offer a WhatsApp bot, or cover other Punjab cities (Faisalabad, Multan, Gujranwala).

## 15. Questions you may be asked, with answers

**Q: Why not just use CAMS?**
A: CAMS is global and coarse (~45 km), so it can miss Lahore's local extremes. We use it as an input and learn its errors from local sensors. The backtest shows exactly how much better the model is than raw CAMS.

**Q: How do you know the model isn't cheating?**
A: Every station feature is shifted by at least one day, target-day inputs come from forecasts only, and a unit test corrupts future data to prove the features don't change. Testing uses a held-out year the model never trained on.

**Q: Why the log transform?**
A: PM2.5 is right-skewed. In log space the model optimises relative error, and a few extreme days don't dominate training.

**Q: What does the 80% range mean, and how do you know it's right?**
A: It's the range where the real value should fall 80% of the time. Quantile models are often overconfident, so we calibrate them with conformal prediction and report the measured coverage on the test year.

**Q: What if a sensor goes offline?**
A: LightGBM handles missing values, and we trained with random feature dropout, so the model has learned to rely more on CAMS and weather when readings are missing.

**Q: What matters most for Lahore's smog?**
A: Check the "What drives Lahore's smog" chart after training on real data. Expect CAMS, recent readings, wind, mixing height and fires to rank high, but report what the real data shows.

**Q: How much does it cost to run?**
A: Nothing. It uses free APIs, GitHub Actions and GitHub Pages.

**Q: Why GitHub Actions instead of a server?**
A: The job runs once a day for a minute or two. A scheduled workflow is free, needs no maintenance, and keeps a full history of every forecast in git.
