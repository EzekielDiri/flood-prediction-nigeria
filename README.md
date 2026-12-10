# Predicting flood days in Nigerian cities

Can the day of a reported flood in a Nigerian city be predicted from conditions observed up to the day before? This repository holds the code, data tables and figures of a study of the 36 state capitals and Abuja, 2016 to 2025.

![Study cities and reported flood areas](Figures/fig01_study_area.png)

## Design

- **Flood records:** news-based events from [Groundsource](https://doi.org/10.5281/zenodo.24553440), matched to a city within 25 km.
- **Predictors:** rainfall, soil moisture and air conditions (ERA5) and river discharge (GloFAS), retrieved through [Open-Meteo](https://open-meteo.com).
- **Models:** logistic regression, random forest, XGBoost.
- **Split by time:** trained on 2016-2021, settings chosen on 2022, tested on 2023-2025.
- **Baseline:** how often each city has flooded in each month, with no weather data.

## Results on 2023-2025

| Model | ROC-AUC | Average precision |
|---|---|---|
| Climatology (city and month only) | 0.831 | 0.029 |
| Three-day rainfall | 0.756 | 0.015 |
| Logistic regression | 0.831 | 0.025 |
| Random forest | 0.842 | 0.029 |
| XGBoost | 0.844 | 0.029 |

The models did not clearly beat the baseline. When flood days are compared only with other days from the same city and month, the random forest's ROC-AUC falls to 0.549. A random train-test split would have reported an average precision of 0.072.

![Skill within the same city and month](Figures/fig14_within_month.png)

## Running it

```
pip install -r requirements.txt
```

Download `groundsource.parquet` from the Zenodo record into `Data/groundsource_download/`, then run in order:

```
python Code/01_extract_floods.py
python Code/02_cities.py
python Code/03_fetch_weather.py
python Code/04_build_dataset.py
python Code/05_models.py
python Code/05b_within_season.py
python Code/06_figures.py
```

The weather download waits whenever Open-Meteo's request limit is reached and resumes where it stopped.

## Contents

| Folder | What is in it |
|---|---|
| `Code/` | The scripts above |
| `Data/` | City list and the matched flood records |
| `Results/` | All reported numbers (`results.json`) and the test-period predictions |
| `Figures/` | Every figure |

## Data credit

Groundsource (Mayo et al., 2026) and Open-Meteo (Zippenfenig) data are used under CC BY 4.0. Weather data derive from the ERA5 reanalysis and river discharge from GloFAS, both of the Copernicus services.
