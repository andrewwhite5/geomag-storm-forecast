# Geomagnetic storm forecast audit

How well do the NOAA MagNet competition models forecast the Dst index during the big storms of solar cycle 25 (2021 to 2026)? This repo retrains the models, scores them storm by storm, and compares them with simple baselines.

**Status:** setup. The rules below were written before any model was scored. Any later change is logged under "Changes to these rules", with the reason.

## Question

The MagNet winners (2021) were only tested publicly up to May 2022 (Nair et al. 2023). Since then, solar maximum brought much larger storms: April 2023 (about -213 nT), May 2024 (about -412 nT) and October 2024 (about -335 nT). This project asks:

1. How large are the models' errors during these storms, especially at the storm peak?
2. Do they beat persistence and a simple physics formula when it matters?

## Models

| Model | Source | Notes |
|---|---|---|
| Tutorial LSTM | DrivenData benchmark blog post | Validation split fixed (it overlapped the test set in the original post) |
| 2nd place CNN ensemble | `drivendataorg/magnet-geomagnetic-field` | Ported to current TensorFlow/Keras, then retrained |
| 1st place, others | same repo | Later, if time allows |

**Port check.** Before scoring new data, each ported model is retrained on the original MagNet data and scored on the original test set. It must land within about 5% of its published RMSE (2nd place: 11.25 nT). If it doesn't, the port is fixed before going further.

**Seeds.** Each model is trained 5 times with different random seeds. Results report the mean and the spread.

## Data

- **Truth:** Kyoto WDC hourly Dst, provisional values for 2021 onward (final values only reach 2020). The download date is recorded, because provisional values can be revised.
- **Model inputs:** NASA OMNI solar wind (hourly and 1-minute) for 2021 onward. The models were trained on raw real-time L1 data, so OMNI's cleaned, time-shifted data is a known mismatch. See Limitations.
- **Training data:** the MagNet dataset (Zenodo, DOI 10.5281/zenodo.8329880), used as in the competition.
- **Evaluation period:** 2021-01-01 to the last month of provisional Dst available at download time.

## Forecasts

As in MagNet: the Dst for the current hour (t0) and the next hour (t+1), from the previous 7 days of solar wind.

## Baselines

- **Persistence:** next hour equals the latest observed hour.
- **O'Brien and McPherron (2000):** the empirical Dst equation driven by OMNI solar wind.

## Storm list (fixed rule, not hand-picked)

The script builds the list from provisional Dst:

- A **storm** is any period whose minimum Dst is -100 nT or lower (intense or stronger).
- Minima closer than 72 hours count as one storm, timed at the lower minimum.
- The **storm window** runs from 24 hours before the minimum to 72 hours after it.

The generated list is committed to the repo before any model is scored on it.

## Metrics

Overall, for 2021 onward:
- RMSE over all hours (comparable with MagNet).
- RMSE on storm hours: Dst at or below -50 nT, and at or below -100 nT.
- Skill against persistence: 1 - MSE(model) / MSE(persistence). Above 0 means better than persistence.

Per storm:
- **Peak error:** the forecast minimum minus the observed minimum, in nT.
- **Timing error:** hours between the forecast minimum and the observed minimum.
- RMSE within the storm window.

Missing data: hours with missing truth are dropped. Hours with missing inputs use each model's own gap handling, and the count of such hours is reported.

## Limitations (known in advance)

- Truth is provisional Dst and may change slightly.
- Inputs are OMNI, not the real-time data the models saw in operation, so these results show the models' skill under ideal inputs, not live performance.
- The horizon is one hour. These models can't warn about a storm days ahead.
- Only a few intense storms exist, so per-storm results are case studies, not statistics.

## Changes to these rules

None yet.

## Data credits

- Dst: World Data Center for Geomagnetism, Kyoto. Provisional Dst is for non-commercial use with citation. (Add the exact citation text from the WDC site.)
- OMNI: NASA GSFC SPDF, OMNIWeb.
- MagNet data and models: NOAA NCEI, CIRES and DrivenData. Nair et al. 2023, Space Weather, doi:10.1029/2023SW003514.

## Running

```
uv run jupyter lab
```
