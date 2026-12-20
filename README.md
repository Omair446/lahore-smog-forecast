# SmogCast Lahore 🌫️

**A machine-learning smog forecast for Lahore. It predicts PM2.5 for today, tomorrow and the day after, gives health advice in English and Urdu, and runs by itself every day for free on GitHub.**

🔗 **Live dashboard:** `https://omair446.github.io/lahore-smog-forecast/` *(after setup, step 5)*

<img src="assets/preview-simulated.png" alt="Dashboard preview" width="720">

*Preview made with simulated data. Replace it with a screenshot of your live site after the first real run.*

---

## The problem

Every winter Lahore ranks among the most polluted cities on Earth. Schools close, hospitals fill with breathing problems, and people find out how bad the air is only when they are already in it. Official air-quality models such as CAMS (Copernicus) cover the whole planet at about 45 km resolution, so they can miss the size of Lahore's worst smog days, which are the days that matter most. SmogCast measures exactly how far off CAMS is and corrects it.

## What SmogCast does

| | |
|---|---|
| 🔮 **3-day forecast** | PM2.5 and US AQI for today, tomorrow and the day after, city-wide and per station |
| 📏 **Honest uncertainty** | an 80% range for every forecast, calibrated with *conformal prediction* so it really holds ~80% of outcomes |
| 🧠 **Explains itself** | SHAP values show *why* (e.g. "calm wind 0.8 m/s ↑", "low mixing height ↑", "crop fires east of Lahore ↑") |
| 🗣️ **English + Urdu** | health advice from the US EPA AQI scale (2024 breakpoints), translated for local readers |
| 📊 **Proves its accuracy** | backtested on a held-out year against 3 baselines, **plus** a live scorecard that checks every published forecast against real readings |
| 🤖 **Fully automatic** | GitHub Actions forecasts every morning, retrains every week, publishes to GitHub Pages and can push Telegram alerts |
| 💸 **Free to run** | no server, no paid API |

## How it works

```mermaid
flowchart LR
    A[OpenAQ<br/>ground sensors] --> F[Feature builder<br/>station × day × horizon]
    B[Open-Meteo<br/>CAMS air-quality model] --> F
    C[Open-Meteo<br/>weather forecast] --> F
    D[NASA FIRMS<br/>crop fires] --> F
    F --> M[LightGBM<br/>point + 10%/90% quantiles<br/>+ conformal calibration]
    M --> J[forecast.json]
    J --> W[GitHub Pages dashboard<br/>EN / اردو]
    J --> T[Telegram alert]
    J --> H[history.json<br/>live accuracy check]
```

**The core idea:** CAMS is a physics model that usually gets the *pattern* of smog right but can miss its *size* in Lahore. SmogCast uses CAMS as one input and learns, from real ground sensors, how to correct it. Over four years of data the model learns that calm winds, a low mixing height (pollution trapped near the ground), no rain, and crop fires across Punjab make it worse, and by how much.

**Inputs for each forecast (all known on the morning it is made):**
- Station readings for the last 1–7 days (with random "dropout" in training so it still works when sensors report late)
- CAMS PM2.5, PM10, dust and aerosol optical depth forecast for the target day, plus CAMS's recent error at that station
- Weather forecast for the target day: wind speed and direction, mixing (boundary-layer) height, rain, humidity, temperature
- Satellite fire counts across Punjab yesterday and over the last 3 days, split into east and west of Lahore
- Time of year

**Testing:** the most recent 12 months are kept aside and never used for training. The model must beat:
1. **Persistence:** "tomorrow = yesterday"
2. **Raw CAMS:** the physics model as it is
3. **CAMS + bias fix:** CAMS plus its average error over the last week (a strong, simple baseline)

Results are written automatically to [`reports/model_card.md`](reports/model_card.md) and shown on the dashboard.

## Setup (works from a phone)

1. **Create the repo.** On GitHub, create a public repository called `lahore-smog-forecast` and upload these files, keeping the folders. The `.github/workflows` folder must be included.
2. **Get free API keys:**
   - **OpenAQ** (required): sign up at <https://explore.openaq.org>, then copy the API key from your account settings
   - **NASA FIRMS** (recommended, adds fire data): <https://firms.modaps.eosdis.nasa.gov/api/map_key/>
   - **Telegram** (optional, for alerts): message **@BotFather** → `/newbot` → copy the token. Create a public channel, add the bot as an admin, and use `@yourchannel` as the chat ID.
3. **Add the keys as secrets:** repo **Settings → Secrets and variables → Actions → New repository secret**:
   `OPENAQ_API_KEY`, `FIRMS_MAP_KEY`, and optionally `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`
4. **Train the first model:** **Actions → Train model → Run workflow**. It takes about 10–30 minutes; downloading four years of fire data is the slow part. It also makes the first forecast.
5. **Turn on the website:** **Settings → Pages → Deploy from a branch → `main` / `/docs` → Save**. After a minute your dashboard is live at `https://<username>.github.io/lahore-smog-forecast/`.
6. Put that link in `config.yaml` → `alerts.dashboard_url` so Telegram alerts link to it.

After that it runs by itself: a forecast every morning at 05:40 PKT and retraining every Monday.

> If a workflow fails at "Publish", go to **Settings → Actions → General → Workflow permissions** and choose **Read and write permissions**.

## Run it on a computer

```bash
pip install -r requirements.txt
python -m pytest -q                       # 27 tests, simulated data, no internet needed
python -m smogcast.train --offline        # full pipeline on SIMULATED data
python -m smogcast.forecast --offline
python -m http.server -d docs 8000        # open http://localhost:8000

# real data
export OPENAQ_API_KEY=...  FIRMS_MAP_KEY=...
python -m smogcast.train
python -m smogcast.forecast
```

Anything produced from simulated data is labelled **SIMULATED** on the dashboard, and simulated models are never used for real forecasts.

## Project structure

```
smogcast/
  sources/        openmeteo.py · openaq.py · firms.py · http.py (retries, key redaction)
  features.py     builds leak-free training rows (station × issue day × horizon)
  model.py        LightGBM point + quantile models, feature dropout
  train.py        backtest vs baselines, conformal calibration, final fit, model card
  forecast.py     daily forecast, SHAP "why", live scorecard, alerts
  alerts.py       English/Urdu messages, Telegram
  aqi.py          US EPA AQI (2024) + advice in English and Urdu
  simulate.py     realistic fake data for offline tests
docs/index.html   the dashboard (no framework, works on any phone)
tests/            AQI breakpoints, no-leakage tests, end-to-end pipeline
config.yaml       every setting in one place
EXPLAINED.md      plain-English guide to every part of the project
```

## Limitations

- OpenAQ stations in Lahore are a mix of reference monitors and low-cost sensors. Low-cost sensors can read high in humid air, and some stations go offline for weeks.
- Past CAMS values are short-range forecasts, so the CAMS input is slightly more accurate in training than it is 2–3 days ahead in live use.
- Fires on the target day itself can't be known in advance; the model uses fires up to yesterday.
- **This is not an official warning.** Always follow Punjab EPD and government advisories.

## Data & credits

- Ground measurements: [OpenAQ](https://openaq.org) (data owners as listed by OpenAQ)
- Air-quality model: Copernicus Atmosphere Monitoring Service, via [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0)
- Weather: [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0)
- Fires: [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov) (VIIRS NOAA-20)
- AQI scale: US EPA, 2024 PM2.5 breakpoints

Built by **Muhammad Umair**, BS Artificial Intelligence, University of Management and Technology, Lahore · [GitHub](https://github.com/Omair446)
