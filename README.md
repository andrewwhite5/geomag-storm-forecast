# Geomagnetic storm forecast audit

How well do the NOAA MagNet competition models forecast the Dst index during the big storms of solar cycle 25 (2021 to 2026)? This repo retrains the models, scores them storm by storm, and compares them with simple baselines.

**Status:** the 1st place model, the 2nd place CNN, a storm-focused version of it and the tutorial LSTM are scored on 2021 to October 2026. See [Results](#results). The 3rd and 4th place models are not done. The rules below were written before any model was scored. Any later change is logged under "Changes to these rules", with the reason.

## Results

Scored on 51,118 hours from 2021-01-01 to 2026-10-31, including 27 storms. Figures for the trained models are averages over 5 seeds, in nT. RMSE pools the t0 and t+1 forecasts.

| Model | RMSE, all hours | RMSE, Dst > -50 | RMSE, Dst <= -50 | RMSE, Dst <= -100 | Average size of peak error (t+1) |
|---|---|---|---|---|---|
| Persistence | 6.4 | 5.4 | 17.8 | 33.4 | 0 (see note) |
| O'Brien-McPherron | 5.8 | 5.1 | 14.5 | 27.8 | 10.7 |
| 1st place LSTM-GRU | 12.6 | 11.1 | 30.8 | 58.4 | 36.9 |
| 2nd place CNN, original | 13.3 | 12.4 | 27.1 | 44.3 | 27.2 |
| 2nd place CNN, storm-focused (3x) | 13.6 | 12.8 | 26.3 | 40.1 | 25.0 |
| Tutorial LSTM | 14.8 | 11.6 | 46.6 | 79.3 | 70.1 |

**Both baselines beat all the trained models, but they use information the models don't have.** The baselines start each forecast from the latest observed Dst, which the competition didn't provide to the models. So this shows that the models are less accurate than simple methods that can use recent Dst. It doesn't show that they use the solar wind less well.

**The competition winner does worse than 2nd place in big storms.** Over all hours, the 1st place model has the lowest RMSE of the trained models (12.6 nT against 13.3 for 2nd place). But its average peak error is 9.7 nT larger, and the 95% interval for that difference (1.1 to 19.2) excludes zero, so this counts as a clear difference under the rule set in advance. It came closer to the peak than 2nd place in 9 of 27 storms. This result is borderline: when OMNI's time shift is undone, the gap is 8.5 nT and its interval (-0.6 to 18.5) just includes zero. On real-time satellite data, like the data the models were trained on, the gap is 6.3 nT (-1.9 to 15.2), which is not a clear difference. See [Found later: an hour of lag](#found-later-an-hour-of-lag) and [Live satellite test](#live-satellite-test).

**The competition data didn't show this gap.** On the 38 storms in the competition test file, found with the same storm rules, the two models are about even: the average t+1 peak error is 38 nT for the winner and 39 for 2nd place, and each came closer to the peak in 19 storms. The winner's RMSE at or below -100 nT is lower there (52 against 58 nT), but that comes from one storm (-383 nT) that 2nd place forecast badly. Without it, both score about 47. These checks were added on 18 and 19 December 2026, after seeing the 2021 onward results, and use all five training runs of each model. They don't show why a gap appears on newer storms. The winner may carry over less well, it may be more sensitive to OMNI's cleaned inputs, or the mix of storms may play a part.

**The storm-focused version is not a clear improvement under the rule set in advance.** Its average peak error is 2.1 nT smaller, but the 95% interval for the difference runs from 5.0 smaller to 0.7 larger, which includes zero. It came closer to the peak in 16 of 27 storms. Its RMSE is lower at or below -100 nT and slightly higher on quiet hours.

**The tutorial LSTM misses most of the strength of big storms.** Its overall RMSE is only about 1.5 nT above the CNN's, and it does slightly better on quiet hours. At or below -100 nT, its RMSE is 79 nT against the CNN's 44. For May 2024, its deepest t+1 forecast is about 201 nT short. It has the same weakness on the competition's own test data (93 nT RMSE at or below -100 nT), so this doesn't come from using OMNI inputs. That last check was added after seeing the result.

**The biggest storms are mostly forecast too weak.** For May 2024 (-406 nT), the 1st place model's deepest t+1 forecast is about 125 nT short, the original 2nd place model's about 55 and the storm-focused version's about 47.

Note: persistence repeats the observed values two hours late at t+1, so it always reaches the observed minimum. Its peak error is zero by construction and says nothing about skill. Its timing error and RMSE are the fair measures.

In 2,107 of the hours, the trained models had some missing input and used their own gap handling. Full tables: `results/overall_all_models.csv`, `results/per_storm_all_models.csv`, `results/first_vs_second_place.json` and `results/storm_version_result.json`. Tuning scores: `results/storm_version_tuning.json`.

## Question

The MagNet winners (2021) were only tested publicly up to May 2022 (Nair et al. 2023). Since then, solar maximum brought much larger storms: April 2023 (-213 nT), May 2024 (-406 nT) and October 2024 (-333 nT). This project asks:

1. How large are the models' errors during these storms, especially at the storm peak?
2. Do they beat persistence and a simple physics formula when it matters?

## Models

| Model | Source | Notes |
|---|---|---|
| Tutorial LSTM | [DrivenData benchmark blog post](https://drivendata.co/blog/model-geomagnetic-field-benchmark/) | Rewritten for current TensorFlow/Keras, then retrained. No validation set. See [Tutorial LSTM](#tutorial-lstm) |
| 2nd place CNN ensemble | `drivendataorg/magnet-geomagnetic-field` | Ported to current TensorFlow/Keras, then retrained |
| 2nd place CNN, storm-focused | this repo | An added experiment, not a competition model. See [Storm-focused version](#storm-focused-version) |
| 1st place LSTM-GRU | `drivendataorg/magnet-geomagnetic-field` | Rewritten for current TensorFlow/Keras, then retrained. See [1st place model](#1st-place-model) |
| 3rd and 4th place | same repo | Later, if time allows |

**Port check.** Before scoring new data, each ported model is retrained on the original MagNet data and scored on the original test set. It must land within about 5% of its published RMSE (2nd place: 11.25 nT). If it doesn't, the port is fixed before going further. **Result: missed (5.3% above).** See [Port check result](#port-check-result).

**Seeds.** Each model is trained 5 times with different random seeds. Results report the mean and the spread.

## Data

- **Truth:** Kyoto WDC hourly Dst, provisional values for 2021 onward (final values only reach 2020). The download date is recorded, because provisional values can be revised.
- **Model inputs:** NASA OMNI solar wind (hourly and 1-minute) for 2021 onward. The models were trained on raw real-time L1 data, so OMNI's cleaned, time-shifted data is a known mismatch. See Limitations.
- **Training data:** the MagNet dataset (Zenodo, DOI 10.5281/zenodo.8197443): `public.zip` (train_a, train_b, train_c) for training and `private.zip` (test_a, test_b, test_c, the competition's private test set) for the port check, used as in the competition.
- **Model code:** the MagNet winners' code (Zenodo, DOI 10.5281/zenodo.8329880, mirrored at `drivendataorg/magnet-geomagnetic-field`).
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

### Found later: an hour of lag

**The trained models run about an hour late on 2021 onward.** Forecasts from all three fit the observed Dst best when moved one hour earlier (average of five runs, t+1 RMSE over all hours: 1st place 12.67 to 12.24 nT, 2nd place 13.57 to 13.07, tutorial LSTM 14.83 to 14.62). On the competition test file, the 1st and 2nd place models fit best at the labelled hour, so a general labelling error in the code is unlikely. The likely cause (tested and confirmed below) is that OMNI's 1-minute data is time-shifted to when the solar wind reaches Earth's bow shock, while the models were trained on measurements stamped at the L1 satellites. The published scores use the labelled hours and are unchanged. With the hour removed, 2nd place is still better than 1st at or below -100 nT (t0 and t+1 averaged: about 38 against 55 nT). About an hour of the models' peak timing errors may come from this. This check was added on 19 December 2026, after seeing the results.

**Testing the cause (written on 19 December 2026, before running it).** OMNI records the time shift it applied to each minute: 56 minutes on average, and about 38 minutes in hours at or below -100 nT. The test undoes that shift and reruns the same trained models, without retraining. Undoing uneven shifts leaves some minutes empty, so gaps of up to 5 minutes are filled by interpolation.

- **Measure:** the lag is the shift that gives the lowest RMSE over all hours, t0 and t+1 pooled, averaged over five runs. A curve through the best whole hour and its neighbours gives fractions of an hour.
- **Expected if the time shift is the cause:** the lag falls by about 0.9 hours in all three models.
- **Confirmed** if, in all three, the lag falls by at least 0.5 hours and ends within 0.5 hours of zero. **Partly** if it falls by at least 0.5 hours in all three but ends further from zero. **Not supported** otherwise.
- The published scores stay as they are, whatever the result. Scores with the shift undone are reported next to them, as an addition made after seeing the results.

**Result: confirmed.** The lag falls by about 0.8 hours in all three models and ends close to zero.

| Model | Lag before | Lag after | RMSE, all hours | RMSE at or below -100 nT | Average t+1 peak error |
|---|---|---|---|---|---|
| 1st place | 1.03 h | 0.19 h | 12.6 to 12.2 nT | 58.4 to 55.6 nT | 36.9 to 35.6 nT |
| 2nd place | 1.12 h | 0.32 h | 13.3 to 12.9 nT | 44.3 to 41.6 nT | 27.2 to 27.2 nT |
| Tutorial LSTM | 0.95 h | 0.12 h | 14.8 to 14.7 nT | 79.3 to 78.0 nT | 70.1 to 70.8 nT |

Two things to know alongside it, both seen after the run:

- **1st against 2nd place becomes less certain.** With the shift undone, the winner's average peak error is still 8.5 nT larger, but the 95% interval (-0.6 to 18.5) now just includes zero, so it wouldn't count as a clear difference. The winner is closer to the peak in 12 of 27 storms instead of 9. The published comparison (9.7 nT, 1.1 to 19.2) followed the rules set in advance and stays, but it is a borderline result. The gap at or below -100 nT barely changes (58 against 44 nT before, 56 against 42 after).
- **Some lag remains in storms.** In hours at or below -100 nT, the forecasts still fit best about 0.9 to 1.4 hours early. On the competition's storm hours, the 1st and 2nd place models show almost no lag. The time shift doesn't explain this part.

Run with `uv run python -m geomag_storm_forecast.lag_test`. Full numbers: `results/lag_test.json`.

### Live satellite test

**Written on 21 December 2026, before any model was run on this data.** The models were trained on real-time satellite measurements. OMNI differs from that in two ways: its times are shifted, and its values are cleaned up afterwards. This test reruns the same trained models, without retraining, on archived real-time data for the 27 storms (each scoring window, plus the days before it that the models need as input).

It asks two things: does 2nd place still beat 1st place at storm peaks, and does the lag that remained in strong storm hours go away?

- **Data:** DSCOVR 1-minute files from NOAA's archive and ACE real-time 1-minute files from NASA's archive. ACE's magnetic field comes in one coordinate system (GSM); the other (GSE) is computed. On DSCOVR, which has both, the computed values match to about 0.1 nT.
- **Which satellite:** one per hour, never mixed within an hour. DSCOVR if the hour has at least 30 unflagged minutes of both magnetic field and plasma, else ACE if it does, else the one with more unflagged minutes. The competition data also used one satellite at a time, but switched far less often (25 times in all).
- **Flagged readings** are kept in the main version. A strict version drops them.
- **Checked before scoring, without looking at Dst or forecasts:** in the 24 hours before each peak, plasma data covers 88% or more of minutes in every storm. In the 2024 storm periods, OMNI's magnetic field fits this data best about 50 minutes late, and about 10 minutes or less with its time shift undone.

How the results will be read:

- **1st against 2nd place:** the same measure as before (average size of the t+1 peak error, 95% interval from resampling storms). It is a clear difference only if the interval excludes zero in the main version for all 27 storms. It counts as robust only if the interval also excludes zero for the 21 storms with good DSCOVR data and in the strict version.
- **Leftover lag:** measured at or below -100 nT, on the same hours for every input. If it ends within 0.5 hours of zero in all three models, OMNI's processing explains it. If it falls by less than 0.25 hours in all three compared with OMNI with the shift undone, OMNI's processing doesn't explain it. Anything else is a partial or mixed answer.
- **Storm by storm:** the share of good data is listed next to each storm's error.
- The published scores stay as they are, whatever the result.

**Result: no clear difference between 1st and 2nd place, and most of the leftover lag goes away.** Average of five runs per model:

| Input | Model | RMSE at or below -100 nT | Lag at or below -100 nT | Average t+1 peak error |
|---|---|---|---|---|
| OMNI (published) | 1st place | 59.1 | 1.48 h | 36.9 |
| | 2nd place | 44.7 | 1.99 h | 27.2 |
| | Tutorial LSTM | 79.3 | 1.70 h | 70.1 |
| OMNI, shift undone | 1st place | 56.3 | 0.94 h | 35.6 |
| | 2nd place | 41.9 | 1.43 h | 27.2 |
| | Tutorial LSTM | 77.9 | 1.09 h | 70.8 |
| Real-time satellites | 1st place | 49.1 | 0.29 h | 34.2 |
| | 2nd place | 37.9 | 0.78 h | 27.9 |
| | Tutorial LSTM | 81.3 | 0.43 h | 75.6 |

RMSE and peak error are in nT. All rows use the same hours (the storm windows, less a few hours the lag check needs), so the OMNI rows differ slightly from the main results.

- **1st against 2nd place:** 2nd place is still 6.3 nT closer on average, but the 95% interval (-1.9 to 15.2) includes zero. The same holds for the 21 storms with good DSCOVR data (3.9 nT, -5.5 to 14.1) and with flagged readings dropped (6.1 nT, -2.1 to 14.9). The winner is closer in 13 of 27 storms. This doesn't show the two are equal: 27 storms are too few to rule out a gap of up to about 15 nT.
- **Leftover lag: a partial answer.** It falls by about 0.65 hours in all three models compared with OMNI with the shift undone. The 1st place and tutorial models end within 0.5 hours of zero, but 2nd place ends at 0.78, so the rule for a full explanation isn't met.
- **Storm errors fall for both top models** (1st place 59 to 49, 2nd place 45 to 38) but not for the tutorial LSTM.
- **The biggest storms, looked at after the fact:** in the six storms at -200 nT or lower, the average peak error is 66 nT for 1st place and 40 for 2nd. In the other 21 it is 25 for both. The same split appeared with OMNI. It wasn't a pre-set comparison, and six storms are few.
- **Correction to the plan above:** counting only up to the peak hour, plasma coverage in the 1 January 2025 storm is 87%, not 88%.

Run with `uv run python -m geomag_storm_forecast.live`, then `live_test --run` for each model and `live_test --score`. Full numbers: `results/live_test.json` and `results/live_test_per_storm.csv`.

## Changes to these rules

- 2026-12-11, before any scoring: the training data DOI was corrected. 10.5281/zenodo.8329880 is the winners' code; the data is 10.5281/zenodo.8197443. No rule changed.
- 2026-12-11, before any model was scored on 2021 onward (clarifications, no rule changed):
  - The CNN also needs the monthly smoothed sunspot number. Source: SILSO (WDC-SILSO, Royal Observatory of Belgium, Brussels), 13-month smoothed total sunspot number. SILSO's smoothed values lag about 6 months, so a month without one uses the latest value published.
  - OMNI 1-minute data for 2020 is downloaded only as the 7-day lead-in the CNN needs to forecast from 2021-01-01.
  - At issue time t, a forecast knows Dst up to hour t-1 and solar wind up to t, as in MagNet. Persistence forecasts both t0 and t+1 as Dst(t-1).
  - O'Brien-McPherron starts from the observed Dst(t-1) and steps the equation forward one hour at a time, driven by the OMNI hourly solar wind of hour t-1 (held for the second step). Constants: a = -4.4 nT/h per mV/m, Ec = 0.49 mV/m, tau = 2.40 exp(9.74/(4.69+VBs)) h, b = 7.26 nT/sqrt(nPa), c = 11 nT. Where the driver is missing it falls back to persistence, and those hours are counted.
  - Storm metrics line forecasts up by target hour and are reported for t0 and t+1 separately. Hours are scored only where truth exists and every model has a forecast.
  - The port check copies the competition harness (drivendataorg/noaa-runtime): every hourly label from 7 days into each test period except the last hour, inputs from t-7 days to t-1 minute, RMSE pooling t0 and t+1. The competition reports 11.1 to 11.5 nT for the top four on the private test set.

- 2026-12-13, after seeing the port check result, but before any CNN was scored on 2021 onward: the original port check stays as written and is recorded as missed. Two checks were added afterwards. See [Port check result](#port-check-result).

- 2026-12-15, before any CNN was scored on 2021 onward: the storm-focused version was added as a second model. The original is still scored unchanged. See [Storm-focused version](#storm-focused-version).

- 2026-12-16, before the LSTM was trained: its validation set is dropped instead of fixed, and its port check uses the tutorial's own test hours. Reasons are in [Tutorial LSTM](#tutorial-lstm). This was after the CNN results were known, but no rule for scoring 2021 onward changed.

- 2026-12-16, before the 1st place model was trained: its plan was added. This was after the CNN and LSTM results were known, but no rule for scoring 2021 onward changed. See [1st place model](#1st-place-model).

## Port check result

**The original check was missed.** The ported 2nd place CNN averages 11.85 nT over 5 seeds (standard deviation 0.06), which is 5.3% above the published 11.25 nT. The 5% limit was a rule of thumb, chosen without a source.

**Likely reason: the target covers different hours.** The competition split its test hours into two groups and scored them separately. Nair et al. 2023 (Figure 9) give the 2nd place model 11.25 nT on the private group and 12.0 nT on the public group, which had more storms. The published test file appears to contain both groups together, and this repo scores all of it. The size of each group isn't published, so this explanation isn't confirmed. An even split would give about 11.6 nT.

**Checks added on 2026-12-13, after seeing the result above:**

| Check | Limit | Result |
|---|---|---|
| Is the port faithful? Port against the author's unmodified code, run in its original software versions and scored the same way | Averages of 5 runs each within 1% | **Passed.** Both average 11.85 nT, less than 0.1% apart. Single runs of the original range from 11.70 to 11.96 nT, and of the port from 11.77 to 11.92 nT |
| Does the score fit the published ones? | Between 11.25 and 12.0 nT | Consistent: 11.85 nT. This is a weak check, because the size of each group is unknown |

The 1% limit is about twice the port's seed-to-seed variation (0.5%). It was set after the first original run (11.90 nT) and before the other four. The scripts are in `scripts/original_code/`.

## Tutorial LSTM

DrivenData published this model in 2020 as a starting point for competitors. It reads the last 32 hours of hourly solar wind averages and forecasts t0 and t+1 together. This plan was written before the model was trained here.

**The post's code doesn't match the run behind its scores.** The printed outputs show an earlier version, which this repo follows:

| | Code shown in the post | The run that was scored (from the printed outputs) |
|---|---|---|
| Labels | t0 is the Dst one hour later. With the later alignment step, the model would learn to forecast an hour too far ahead | t0 is the Dst for the current hour, as the competition asks |
| Training hours | 112,872 | 121,872 |
| Validation hours | Separate from the test hours | Inside the test hours |

**No validation set.** The tutorial only used it to draw a curve, not to stop training or choose a model, so dropping it removes the overlap without changing the trained model.

**Port check.** The tutorial gives two scores, 14.24 nT on its own test hours and 16.33 nT on the competition leaderboard. The check uses 14.24, because those hours are known exactly: the last 6,000 of each training period. The average of 5 seeds must be within 5% (13.53 to 14.95 nT). The leaderboard used an unpublished subset of hours, so the score on the competition test file is reported without a pass mark. If the check is missed, the cause is looked for before scoring 2021 onward.

**Port check result: passed.** The average of 5 seeds is 14.32 nT, 0.6% above the published 14.24. Single seeds range from 14.03 to 15.09. On the competition test file it averages 16.35 nT, next to 16.33 on the leaderboard. See `results/port_check_lstm.json`.

**Scoring.** It is scored on 2021 onward with the same metrics, storms and baselines as the CNN. Like the CNN, it doesn't see recent Dst.

**Kept from the original:** the scaling uses all of the public data, including the tutorial's test hours, and the settings are unchanged (512 units, dropout 0.4, 20 epochs, batches of 32 in time order).

## 1st place model

The winning model, by Ammar Ali, reads the last 128 hours of hourly solar wind averages and forecasts t0 and t+1 together. It is a two-way LSTM followed by a two-way GRU, with about 43 million weights. This plan was written before the model was trained here.

**Trained as the winner trained it.** DrivenData's reviewer left two notes in the winner's code. Both parts are kept as they were, because they produced the winning score:

- **Labels.** The reviewer says the labels are one hour behind. In this repo's reading they are correct, because the later alignment step already moves them forward by one hour. Comparing a training window with its target confirms it: the first target is the hour right after the window, as the competition asks.
- **Validation hours.** The validation set (the first 10,000 hours of each training period) contains the winner's own test hours (the first 6,000). It is used to lower the learning rate and to pick the best of the 30 passes. So the winner's own test score (12.22 nT) is flattering and isn't used as the target here. The competition test file is separate.

**Differences from the original**

- The winner first built a larger dummy model, only to change the random starting weights. That step is skipped, because the 5 seeds already vary them.
- The values that fill data gaps are copied from the winner's saved files. Recomputing them gives different values for 14 of 29 columns, because they depend on rounding that varies between software versions.

**Checked before training.** The scaling matches the winner's saved files to 14 digits. The number of weights, the batch counts (854, 231 and 135) and the learning rate steps also match the winner's log.

**Port check.** The average of 5 seeds on the competition test file must be within 5% of the published 11.13 nT (10.57 to 11.69 nT).

- The first seed is looked at before the other four are trained. If it is outside that range, errors are looked for first. The pass or fail is still judged on the average of all 5.
- Two things could push the average above 11.13. It was the winner's best submission, and the test file appears to include the public leaderboard's hours too, where this model scored 11.44 nT (see [Port check result](#port-check-result)).
- If the check is missed, that is reported, and the cause is looked for before scoring 2021 onward.

**Port check result: passed, narrowly.** The average of 5 seeds is 11.67 nT, 4.9% above the published 11.13, against a limit of 5%. Single seeds score 11.43, 11.41, 11.88, 11.42 and 12.21. The spread between seeds (standard deviation 0.36 nT) is about six times that of the 2nd place model, and two of the five seeds would have missed the limit on their own. See `results/port_check_bilstm.json`.

**Scoring.** It is scored on 2021 onward with the same metrics, storms and baselines as the other models. Like them, it doesn't see recent Dst. The result is published either way.

**Compared with 2nd place.** Added on 2026-12-18, after the port check and before this model was scored on 2021 onward. The question is whether the winner also forecasts big storms better than the original 2nd place model. The measure is the one used for the storm-focused version: the size of the t+1 peak error, averaged over the 5 seeds for each storm, then over all storms in the list. The two count as clearly different only if a 95% bootstrap interval for the difference, resampling storms, excludes zero.

**Field angles.** The model also reads the direction of the magnetic field as angles, which OMNI's 1-minute files don't include. They are computed from the field components. On the MagNet data, that matches its own angle columns to about 0.1 degrees.

**Where it runs.** One run would take about 29 hours on the PC used for the other models, so all 5 seeds are trained on a Google Colab GPU with `notebooks/train_1st_place_colab.ipynb`.

## Storm-focused version

**Why:** on the MagNet test data, the 2nd place model forecasts the biggest storms (Dst at or below -200 nT) about 105 nT too weak. Only about 3% of its training hours reach -50 nT. This experiment asks whether seeing storm hours more often helps. The original model stays the main result.

This plan was written before any CNN was scored on 2021 onward. The CNN forecasts for that period had been generated, but not compared with observations.

1. **One change.** A storm hour is a training hour whose target Dst is at or below -50 nT. In the storm-focused version, each storm hour is 3, 10 or 30 times as likely to be drawn as any other hour. Hours are drawn at random with replacement, and the number drawn per epoch stays the same. Everything else matches the original.
2. **Tuning uses the MagNet training data only.** Each model is scored on the months left out of its own training, pooling the 5 folds and both horizons. Each setting is trained with seeds 0 to 2, and the scores are averaged.
3. **Choosing a setting.** A setting qualifies if its RMSE over all hours is at most 10% above the original's, and its RMSE at or below -100 nT is lower than the original's. The qualifying setting with the lowest RMSE at or below -100 nT is used. If none qualifies, that is reported and only the original is scored.
4. **Locking.** The chosen setting is trained with seeds 0 to 4. The tuning scores and model checksums are committed before scoring.
5. **Scoring.** Both versions are scored at the same time on 2021 onward, with the metrics above.
   - **Main measure:** the size of the peak error for the t+1 forecast, averaged over the 5 seeds for each storm, then over all storms in the list.
   - **Counts as a clear improvement** only if the storm-focused average is lower and a 95% bootstrap interval for the difference, resampling storms, excludes zero.
   - The cost on quiet hours (Dst above -50 nT) is reported too. The result is published either way.

The weights (3, 10, 30), the -50 nT cutoff and the 10% limit are judgment calls. The idea came from looking at errors on the MagNet test data, so that data is not used to judge this version.

## Data credits

- Dst: The Dst index used in this project was provided by the WDC for Geomagnetism, Kyoto (https://wdc.kugi.kyoto-u.ac.jp/wdc/Sec3.html). Provisional Dst is for non-commercial use only. We thank the geomagnetic observatories (Kakioka [JMA], Honolulu and San Juan [USGS], Hermanus [RSA], Alibag [IIG]), NiCT, INTERMAGNET, and many others for their cooperation in making the provisional Dst index available.
  - Reference: World Data Center for Geomagnetism, Kyoto, M. Nose, T. Iyemori, M. Sugiura, T. Kamei, A. Matsuoka, S. Imajo, and T. Kotani (2015), Geomagnetic Dst index, doi:10.17593/14515-74000.
- OMNI: NASA GSFC SPDF, OMNIWeb.
- Sunspot number: WDC-SILSO, Royal Observatory of Belgium, Brussels.
- MagNet data and models: NOAA NCEI, CIRES and DrivenData. Nair et al. 2023, Space Weather, doi:10.1029/2023SW003514. Data: doi:10.5281/zenodo.8197443 (CC BY 4.0). Code: doi:10.5281/zenodo.8329880 (MIT); the 1st place model is by Ammar Ali and the 2nd place model is by Belinda Trotta.

## License

Code in this repo is MIT licensed (see `LICENSE`). The data keeps its providers' terms above; in particular provisional Dst is for non-commercial use.

## Running

```
uv run python -m geomag_storm_forecast.download      # data into data/raw/ (about 1.5 GB)
uv run python -m geomag_storm_forecast.storms        # storm list -> results/storm_list.csv
uv run python -m geomag_storm_forecast.port_check --seeds 0 1 2 3 4   # retrain CNN, score on MagNet private test
uv run python -m geomag_storm_forecast.port_check_lstm --seeds 0 1 2 3 4   # train and check the tutorial LSTM
uv run python -m geomag_storm_forecast.port_check_bilstm --seeds 0 1 2 3 4   # train and check the 1st place model (slow without a GPU)
uv run python -m geomag_storm_forecast.storm_version                  # tune and train the storm-focused version
uv run python -m geomag_storm_forecast.evaluate --cnn2 0 1 2 3 4 --lstm 0 1 2 3 4 --bilstm 0 1 2 3 4   # score 2021 onward
uv run jupyter lab
```

Training uses every CPU core by default. To leave the PC free, cap the cores (slower, same results) and run at low priority, in PowerShell:

```
$env:GEOMAG_THREADS = 6
cmd /c "start /belownormal /b /wait uv run python -m geomag_storm_forecast.port_check --seeds 1 2 3 4"
```
