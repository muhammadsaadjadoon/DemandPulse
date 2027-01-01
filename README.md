<p align="center"><img src="demandpulse/assets/logo.png" width="112" alt=""></p>

<h1 align="center">DemandPulse</h1>

<p align="center">A desktop app that forecasts daily demand, and notices when the week itself changes.</p>

<p align="center">
<a href="https://github.com/muhammadsaadjadoon/DemandPulse/actions/workflows/checks.yml"><img src="https://github.com/muhammadsaadjadoon/DemandPulse/actions/workflows/checks.yml/badge.svg" alt="Checks"></a>
<img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/Qt-Desktop%20app-41CD52?style=flat-square&logo=qt&logoColor=white" alt="Qt">
<img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/pandas-Data-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas">
</p>

![DemandPulse: forecasts that notice when the week changes](docs/screenshots/readme-feature.png)

A shop that was busy on Saturdays starts to be busy on Mondays. A commuter bridge loses its commuters. The forecast still draws the old week, and nobody sees why it is wrong.

DemandPulse lives through the history of a series week by week. It compares four ways to keep a forecast up to date, finds the days on which the weekly rhythm changed, and says which strategy to use. Then it forecasts the next 7, 14 or 28 days.

It is a real desktop program made with Python and Qt. There is no browser, no server and no account, and your files never leave your computer.

## Result on a real series

Seattle counts every bicycle on the Fremont Bridge. The app tested 4,437 days, each forecast up to 7 days ahead.

| Strategy | When it is trained | Error | Trainings |
|---|---|---:|---:|
| **Adaptive** | on schedule, and at once after a drift alarm | **20.3%** | 167 |
| Rolling | every 4 weeks, on the last year | 21.1% | 159 |
| Growing | every 4 weeks, on everything | 21.5% | 159 |
| Static | once | 22.4% | 1 |
| Last week again | never, no model | 24.8% | 0 |

- The detector dated the biggest change to **2020-03-05**. Nobody told it about the pandemic.
- Adaptive has a 9.4% smaller error than static and 4.0% smaller than rolling. Both differences are significant (Diebold-Mariano test, Holm-corrected).
- Adaptive does not win everywhere. On mortgage complaints, rolling is better (14.6% against 15.1%), and the app says so.

All results, including the weak ones, are in [docs/REPORT.md](docs/REPORT.md).

## Start

You need Python 3.11 or newer.

**Windows:** double-click `start_windows.bat`.

**Any system:**

```bash
git clone https://github.com/muhammadsaadjadoon/DemandPulse.git
cd DemandPulse
python run.py
```

The first start creates its own environment and installs the packages, which takes a few minutes. Later starts take seconds.

On Ubuntu or Debian, Qt also needs `sudo apt install libxcb-cursor0 libegl1`.

In VS Code, open the folder, run `python run.py` once, and then press F5.

## Use your own data

Press **Ctrl+O** or drop a file on the window. CSV, TSV and Excel work. The file needs a date column. The demand can be a number column, or simply the number of rows per day (one row per order, for example). Hourly data and single orders are added up to days.

- At least 420 days are needed.
- Missing days are skipped, never filled in.
- Weekly or monthly data is refused, because it has no weekly rhythm.

## Three series to start with

### Fremont Bridge, Seattle

![14 years of daily bicycle counts on the Fremont Bridge](docs/screenshots/readme-fremont.png)

**In March 2020 the commuter week disappeared.** The detector dated the biggest change to 2020-03-05, and nobody told it about the pandemic.

### Consumer complaints, USA

![Nine years of daily consumer complaints, with one change in the weekly rhythm](docs/screenshots/readme-complaints.png)

**The weekly rhythm changed once.** Adaptive has the smallest error of the four strategies, 15.7% of demand.

### Invented orders, answer known

![Six invented years where the week changes twice, on known days](docs/screenshots/readme-invented.png)

**Made by a formula, so the right answer is known.** Both changes are found, and Adaptive wins again at 13.9%.

## The five workspaces

| | |
|---|---|
| ![Rhythm](docs/screenshots/02-rhythm.png) **Rhythm.** Every month as a column, every weekday as a row. Click two months to compare them. | ![Changes](docs/screenshots/03-changes.png) **Changes.** What the detector saw, where it raised the alarm, and what changed. |
| ![Strategies](docs/screenshots/04-strategies.png) **Strategies.** The error over time, and which differences are more than luck. | ![Forecast](docs/screenshots/05-forecast.png) **Forecast.** The next days with a range that is checked against the past. |
| ![Start](docs/screenshots/06-start.png) **Start.** Three series are ready to try. | ![Light](docs/screenshots/08-light.png) **Light colours,** here with the weeks around March 2020. |

The strip at the bottom shows every month as the shape of its week. All charts share one time range and one pointer. Settings on the right change the result at once.

| Key | |
|---|---|
| Ctrl+K | find any command |
| Ctrl+1 to Ctrl+5 | change the workspace |
| N, Shift+N | next and previous change |
| Ctrl+E, Ctrl+P | export the forecast (CSV) or the [report (PDF)](docs/example-report.pdf) |
| Ctrl+S | save the study as a `.dpulse` file |
| Ctrl+L | light or dark colours |

## Without a window

```bash
python -m demandpulse.cli sales.csv --date day --value units --csv forecast.csv
```

Run this with the Python of the project: `.venv\Scripts\python` on Windows, `.venv/bin/python` elsewhere.

## Folders

```text
demandpulse/
├── engine/          the calculations, without any window code
│   ├── data.py      reads files, finds the columns, builds one daily series
│   ├── learn.py     the forecasting model that all strategies share
│   ├── drift.py     four drift detectors, and the search for the first day of a change
│   ├── walk.py      lives through the history with each strategy
│   ├── stats.py     error measures, Diebold-Mariano test, Holm correction
│   ├── study.py     puts one complete study together
│   └── invent.py    invented demand with changes on known days
├── app/             the window: charts, workspaces, inspector, filmstrip, import, PDF
├── samples/         three series to start with
└── cli.py           the same study on the command line
scripts/calibrate.py sets the alarm limits and measures the detectors
tests/               35 tests, including the real window driven by clicks
```

```bash
python run.py --test     # all tests
python run.py --exe      # a program that runs without Python, in dist/DemandPulse
```

On GitHub, the workflow in `.github/workflows/checks.yml` runs the tests and builds the Windows program.

## Limits

- Public holidays and the weather are not part of the model. Expect larger errors around holidays.
- The detector looks for changes of the weekly shape. It rarely reports a change of the level alone, because every strategy follows the level anyway.
- About one false alarm in ten years is normal. A small change, like the first one on the bridge, can be one.

## Data

- Fremont Bridge counter: [City of Seattle open data](https://data.seattle.gov/Transportation/Fremont-Bridge-Bicycle-Counter/65db-xm6k), public domain.
- Consumer complaints: [Consumer Financial Protection Bureau](https://www.consumerfinance.gov/data-research/consumer-complaints/), counted per day for four product groups.

## Author

**Muhammad Saad Jadoon**, University of Haripur
[Portfolio](https://muhammadsaadjadoon.netlify.app) | [LinkedIn](https://www.linkedin.com/in/muhammad-saad-jadoon) | [GitHub](https://github.com/muhammadsaadjadoon)

© 2027 Muhammad Saad Jadoon. All rights reserved. This project is not open source.

Qt for Python is used under the LGPL. The font is based on Libre Franklin (SIL Open Font License), the icons are from Lucide (ISC). Their licences are in `demandpulse/assets`.
