# Time-series forecasting under concept drift

Lab problem 9: forecast demand where seasonal patterns change mid-series. Detect drift, retrain adaptively, and compare static with rolling models.

| Task | Where it is solved |
|---|---|
| Detect drift | Section 3: four detectors, calibrated and tested on invented series with known changes |
| Retrain adaptively | Section 4: retraining after an alarm, with only the weekly part learned anew |
| Static versus rolling | Section 5: five strategies on the same 4,437 days, with significance tests |

## 1. Data

**Fremont Bridge, Seattle.** Bicycles per hour from 2012-10-02 to 2026-11-30, added up to 5,173 days. 7 days without a usable count are left out. Before 2020 the bridge had a commuter week: weekends reached about half of a normal day. In March 2020 this pattern disappeared, and a new one formed later.

**Consumer complaints, USA.** Complaints per day for four product groups, 2018-01-01 to 2026-10-31.

**Invented series.** Level, yearly wave, weekly shape, rough seasons and odd days. The weekly shape changes on a known day. Only these series can show if a detector is right.

## 2. Forecasting model

All strategies share one model, so that only the training data differs. It is a ridge regression on the logarithm of demand, relative to the average of the last four weeks. Its inputs are the weekday, a yearly wave, and the recent trend. Odd days count less in training. Boosted trees can be chosen instead.

The average of the last four weeks is known on the day of the forecast. So even the static model follows the level. What it cannot follow is a change of the pattern, and that is the question here.

Every forecast is made at the start of a week for the next 7 days. A test replaces all later values with nonsense and confirms that the earlier forecasts do not change.

## 3. Detecting drift

| Detector | Idea |
|---|---|
| Weekly shape | Do the errors of the last four weeks depend on the weekday? Each week is left out once and the smallest result counts, so one holiday week cannot raise the alarm. |
| Page-Hinkley | The sum of error increases passes a limit. |
| ADWIN | Two parts of the error history have different means. |
| KS windows | Recent errors are larger in distribution than earlier ones. |

The limits were set on 40 invented series without a change, for about one false alarm in ten years. Then the detectors were tested on other invented series, 60 of each kind. A change counts as found when the alarm comes within 120 days.

| Detector | Sudden changes found | Gradual changes found | Median delay, sudden | False alarms per year |
|---|---:|---:|---:|---:|
| Weekly shape (ours) | 95% | 88% | 23 days | 0.11 |
| Page-Hinkley | 48% | 30% | 56 days | 0.07 |
| ADWIN | 70% | 45% | 40 days | 0.06 |
| KS windows | 62% | 48% | 28 days | 0.07 |

The weekly shape detector is made for this problem, so it is no surprise that it wins here. It also had slightly more false alarms than the others. For a change of the level it is the wrong tool (7% found, KS 53%), but the model follows the level by itself.

Changes found on the bridge:

| | Began about | Alarm | Largest move | Score (limit 4.5) |
|---|---|---|---|---:|
| 1 | 2015-10-10 | 2015-11-12 | Sunday: 57% to 46% | 4.5 |
| 2 | 2020-03-05 | 2020-04-02 | Sunday: 53% to 108% | 6.8 |
| 3 | 2021-02-18 | 2021-03-18 | Sunday: 108% to 81% | 4.6 |

The second change is clear. The first one only just passes the limit. With one false alarm per ten years and 12 tested years, one false alarm is expected, and this may be it.

## 4. Retraining adaptively

The adaptive strategy trains every four weeks like the others. After an alarm it also:

1. finds the day after which a new weekly shape explains the errors best,
2. gives each weekday a correction that is learned only from the days after that day,
3. keeps the yearly wave from the whole history, because that did not change,
4. trains every week for the first four weeks, because these teach the most.

One number sets how much evidence the old shape is worth: seven days. It was chosen on invented series.

**What did not work.** The first version gave all old days a small weight after an alarm. On the bridge it was worse than rolling (22.0% against 21.1%), because it forgot the yearly wave together with the week. The version above solves that. This means the design was improved after looking at the bridge data, so the bridge result is not fully independent. The rule that leaves each week out once was also added after holidays had raised alarms on the bridge. The limits and the seven days were set on invented series only.

## 5. Comparing the strategies

Error is WAPE: the sum of all errors as a share of all demand. The best of each row is bold.

| Series | Adaptive | Rolling | Growing | Static | Last week again | Changes found |
|---|---:|---:|---:|---:|---:|---:|
| Fremont Bridge, 7 days ahead | **20.3%** | 21.1% | 21.5% | 22.4% | 24.8% | 3 |
| Fremont Bridge, 28 days ahead | **21.2%** | 22.3% | 22.2% | 23.0% | 26.4% | 4 |
| Fremont Bridge, boosted trees | **20.9%** | 22.2% | 20.9% | 22.1% | 24.8% | 4 |
| Complaints, all | **15.7%** | 16.2% | 16.9% | 20.6% | 20.8% | 1 |
| Complaints, mortgage | 15.1% | **14.6%** | 15.5% | 18.3% | 18.5% | 1 |
| Complaints, cards | 12.7% | **12.7%** | 12.7% | 13.1% | 14.9% | 0 |
| Complaints, savings | **16.3%** | 17.2% | 19.4% | 27.0% | 21.9% | 2 |
| Complaints, transfers | 40.1% | 40.8% | **40.1%** | 41.6% | 61.5% | 0 |
| Invented orders | **13.6%** | 18.8% | 24.5% | 30.1% | 18.0% | 2 |

Fremont Bridge, 7 days ahead:

| Strategy | Before the first change | After | MAE | MASE |
|---|---:|---:|---:|---:|
| Adaptive | 16.5% | 20.6% | 534 | 0.86 |
| Rolling | 17.3% | 21.5% | 556 | 0.89 |
| Growing | 16.5% | 21.9% | 565 | 0.91 |
| Static | 16.4% | 22.9% | 589 | 0.94 |
| Last week again | 21.1% | 25.2% | 653 | 1.05 |

| Comparison | Smaller error by | 95% range | p (Holm) |
|---|---:|---:|---:|
| Adaptive instead of static | 9.4% | 6.7% to 12.1% | < 0.0001 |
| Rolling instead of static | 5.6% | 2.9% to 8.3% | < 0.0001 |
| Adaptive instead of rolling | 4.0% | 2.3% to 5.7% | < 0.0001 |
| Adaptive instead of growing | 5.5% | 2.9% to 8.1% | < 0.0001 |

The test is Diebold-Mariano on the mean error of each weekly round, with weights for errors that stick together in time.

On all complaints together, adaptive is ahead of rolling by 2.6%, which could be luck (p = 0.39). On mortgage complaints rolling is better. Its weekly pattern moves slowly rather than breaking, which suits a moving window.

Invented series, error after the change (or over the whole test, where nothing changes):

| 60 series of each kind | Adaptive | Rolling | Growing | Static |
|---|---:|---:|---:|---:|
| Sudden change | **14.0%** | 17.6% | 24.3% | 28.4% |
| Gradual change | **14.2%** | 17.3% | 23.4% | 27.0% |
| Only the level changes | 13.8% | 14.2% | **13.8%** | 13.8% |
| No change | 13.1% | 13.4% | **13.1%** | 13.1% |

Adaptive was the best of the four in 95% of the sudden and 90% of the gradual changes. When nothing changes it costs almost nothing.

## 6. Which one to use

- **The pattern can break:** adaptive. It gains most when the change is sudden.
- **The pattern moves slowly all the time:** rolling.
- **The pattern is stable:** growing. More data is better, and there is nothing to forget.
- **Static** was never the best on real data. It becomes worse with every change.

The app gives this advice for each series. When a strategy with at most half of the trainings is within 3% and the difference could be luck, it prefers the cheaper one.

## 7. Range of the forecast

The 80% range comes from the last 182 errors of the same strategy, known on the day of the forecast. On the bridge it held 79.2% of the days.

## 8. Limits

- No holidays and no weather. On a bridge for bicycles, rain probably explains a good part of the remaining error.
- The advice is given on the same days on which the strategies were compared, so the error of the chosen one is slightly optimistic.
- The invented series were made by us. Real changes can look different.

## 9. Repeat it

```bash
python run.py --test
python scripts/calibrate.py
```

## Sources

- F. X. Diebold, R. S. Mariano (1995). Comparing predictive accuracy. Journal of Business and Economic Statistics 13(3).
- D. Harvey, S. Leybourne, P. Newbold (1997). Testing the equality of prediction mean squared errors. International Journal of Forecasting 13(2).
- E. S. Page (1954). Continuous inspection schemes. Biometrika 41.
- A. Bifet, R. Gavalda (2007). Learning from time-changing data with adaptive windowing. SIAM International Conference on Data Mining.
- J. Gama and others (2014). A survey on concept drift adaptation. ACM Computing Surveys 46(4).
