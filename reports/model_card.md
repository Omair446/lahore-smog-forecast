# Model card - SmogCast Lahore

Trained: 2026-12-28T01:03:39+00:00  
Data: 2022-08-05 to 2026-12-27, 15 stations, 23547 examples  
Test period (never used for training): 2025-12-28 to 2026-12-27

## Accuracy on the test year (PM2.5, µg/m³ - lower MAE is better)

| Day | Model MAE | Persistence | CAMS raw | CAMS + bias fix | Winter MAE | Category acc. | 80% range hit rate |
|---|---|---|---|---|---|---|---|
| Today | **20.35** | 22.79 | 40.2 | 24.02 | 42.05 | 63% | 64% |
| Tomorrow | **23.09** | 28.96 | 40.2 | 25.7 | 49.02 | 59% | 64% |
| Day after | **23.79** | 31.92 | 40.2 | 26.55 | 49.82 | 59% | 62% |

## Most important inputs (tomorrow's model)

1. Season - 61.3%
2. Last week's average smog - 8.0%
3. Last week's worst day - 7.1%
4. CAMS air-quality model forecast - 6.2%
5. CAMS worst-hour forecast - 2.6%
6. Wind speed - 2.4%
7. Recent CAMS error at this station - 2.0%
8. Mixing height (how high smog can spread) - 1.7%
9. Station location - 1.7%
10. Desert dust forecast - 1.3%

## Known limits

- Ground sensors in OpenAQ are a mix of reference monitors and low-cost sensors; low-cost sensors can read high in humid air.
- Historical CAMS values are short-range forecasts, so the CAMS input is slightly better in training than 2-3 days ahead live.
- Fire smoke on the target day itself is unknown at forecast time; the model uses fires up to yesterday.
- Not a medical or official warning. Follow Punjab EPD / government advisories.
