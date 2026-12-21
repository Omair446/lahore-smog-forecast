# Model card - SmogCast Lahore

Trained: 2026-12-21T00:32:43+00:00  
Data: 2022-08-05 to 2026-12-19, 15 stations, 23523 examples  
Test period (never used for training): 2025-12-20 to 2026-12-19

## Accuracy on the test year (PM2.5, µg/m³ - lower MAE is better)

| Day | Model MAE | Persistence | CAMS raw | CAMS + bias fix | Winter MAE | Category acc. | 80% range hit rate |
|---|---|---|---|---|---|---|---|
| Today | **20.23** | 23.54 | 42.47 | 24.25 | 39.45 | 64% | 67% |
| Tomorrow | **23.16** | 29.95 | 42.47 | 25.9 | 46.83 | 61% | 65% |
| Day after | **24.23** | 33.02 | 42.47 | 26.74 | 49.29 | 59% | 68% |

## Most important inputs (tomorrow's model)

1. Season - 60.3%
2. Last week's average smog - 8.2%
3. Last week's worst day - 7.1%
4. CAMS air-quality model forecast - 6.0%
5. CAMS worst-hour forecast - 3.0%
6. Wind speed - 2.4%
7. Recent CAMS error at this station - 2.0%
8. Station location - 1.7%
9. Desert dust forecast - 1.4%
10. Mixing height (how high smog can spread) - 1.3%

## Known limits

- Ground sensors in OpenAQ are a mix of reference monitors and low-cost sensors; low-cost sensors can read high in humid air.
- Historical CAMS values are short-range forecasts, so the CAMS input is slightly better in training than 2-3 days ahead live.
- Fire smoke on the target day itself is unknown at forecast time; the model uses fires up to yesterday.
- Not a medical or official warning. Follow Punjab EPD / government advisories.
