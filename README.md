
# Climate-induced health shocks and their economic implications

Do hot years damage health and slow economic growth? How much of the economic damage runs through health? Are poorer countries hit harder? And can machine learning predict growth from climate and health shocks?

This analysis uses a country-year panel of **201 countries, 1990–2023**, built from the GloHEAD database: ERA5 climate, plus World Bank GDP, life expectancy and under-5 mortality.

## How to run

```bash
pip install numpy pandas scipy scikit-learn matplotlib xgboost tensorflow
python code/00_extract_panel.py /path/to/glohead_v1.0.db   # builds data/panel_climate_health_gdp.csv
python code/01_panel_analysis.py                           # causal-style panel estimates
python code/02_hybrid_model.py                             # ML prediction (needs xgboost + tensorflow)
python code/run_ml_with_standins.py                        # same, with scikit-learn stand-ins
```

## Design

**Variables**
- **Health shocks:** the annual % change in under-5 mortality, and the annual change in life expectancy.
- **Economy:** annual growth of GDP per capita, in constant 2015 US$.
- **Climate:** annual mean temperature (linear and squared), extreme-heat days above 35 °C, and precipitation (linear and squared).

**Panel models (`01_panel_analysis.py`)**
- **Method:** two-way fixed effects, with country and year fixed effects and standard errors clustered by country. Effects are identified from each country's year-to-year weather deviations from its own average, the approach of Burke, Hsiang & Miguel (2015).
- **Stage 1, climate → health:** health shocks regressed on climate.
- **Stage 2, climate → economy:** growth regressed on climate, then with health shocks added. How much the temperature effect shrinks gives a descriptive estimate of the health channel.
- **Stage 3, inequality:** interactions with below-median baseline GDP per capita.
- **Robustness checks:** country-specific trends, growth not winsorised, excluding 2020–21, and lagged temperature.

**ML prediction (`02_hybrid_model.py`)**
- **Inputs:** 5-year windows of climate (up to year *t*), plus health shocks and growth up to *t−1*.
- **Split by year:** train ≤2010, validation 2011–15, test 2016–23.
- **Comparison:** the hybrid LSTM + XGBoost-on-residuals is compared with persistence, country-mean, ridge, XGBoost and LSTM models on the same windows.
- **Block importance:** each block of inputs (climate, health, economy) is shuffled in turn, to show which ones the hybrid relies on.

## Main results

**Panel estimates (real data; `outputs/`)**

| Finding | Estimate (95% CI) |
|---|---|
| Growth–temperature relationship | Inverted U, peaking at **≈17.9 °C** (T and T² both p < 0.001) |
| +1 °C in a hot year, country at 25 °C | Growth **−0.61 pp** (−1.15 to −0.07) |
| +1 °C in a hot year, country at 27 °C | Growth **−0.78 pp** (−1.39 to −0.17) |
| +1 °C in a cool year, country at 10 °C | Growth **+0.68 pp** (+0.22 to +1.15) |
| +10 extreme-heat days → under-5 mortality | **+0.13%** faster rise (p = 0.03) |
| Temperature → life expectancy | No detectable effect |
| +1% rise in under-5 mortality ↔ growth | **−0.28 pp** (p < 0.001), an association, not causal |
| Share of the temperature–growth effect (at 22 °C) that disappears once health shocks are added | **≈28%**, descriptive only |
| Rich vs poor difference | Not statistically detectable (wide confidence intervals) |

The inverted U holds with country trends, unwinsorised growth, excluding COVID years, and with lagged temperature (`panel_coefficients.csv`, models R1–R4). It is weaker with country trends (T = 0.56, T² = −0.025), but still significant.

**ML prediction** (scikit-learn stand-ins; run `02_hybrid_model.py` for real XGBoost and LSTM numbers)
- Excluding 2020–21, ridge regression did best (RMSE 3.43 pp, R² 0.21), and XGBoost was similar (3.52).
- The stand-in LSTM and hybrid were worse (3.75–3.76) but beat persistence (4.12) and country means (4.19).
- Past growth drives most predictions. Climate adds a modest, consistent amount (+0.10 pp RMSE when shuffled), and lagged health shocks add almost nothing.

## How to interpret this

- **Hot countries suffer in hot years.** Warmer-than-usual years reduce growth in hot countries and raise it in cool ones, consistent with the published literature.
- **The health link is weaker.** Extreme heat is linked to slightly worse child-mortality trends, but annual national health indicators are blunt measures of climate-induced health shocks.
- **The "health channel" is descriptive, not causal.** Health shocks are partly caused by recessions (reverse causality), so adding them to the growth model is a "bad control". The ≈28% should be read as an upper-bound, descriptive estimate.
- **ML adds little here.** With 34 years per country, flexible models add little over a linear model. That's a real finding about annual macro data, not a failure of the method.

## Limitations

- **Climate measurement:** ERA5 values come from one reference city per country, not population-weighted national averages.
- **Health measures:** annual national indicators (under-5 mortality, life expectancy) are only rough proxies for climate-induced health shocks. Better outcomes would be cause-specific mortality or DALYs (e.g. from GBD).
- **Precision:** growth effects have wide confidence intervals for individual country groups.
- **ML results:** the numbers above come from stand-in models until the real script is run.

## Data and citation

Shi Z, Jin H, Li Y, Cai L. *GloHEAD: A Global Health & Environment Aggregated Dataset (1990–2023).* Mendeley Data, 2026. Also cite the original sources: ERA5 (Hersbach et al. 2020) and World Bank WDI. Licences differ by source; see GloHEAD's `docs/DATA_PROVENANCE.md`.

Reference: Burke M, Hsiang SM, Miguel E. Global non-linear effect of temperature on economic production. *Nature* 2015;527:235–9.
