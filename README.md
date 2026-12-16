# Call demand prediction

This project is part of the ETH course Data Science Lab 2026, in collaboration with Zürcher Kantonalbank (ZKB). It forecasts the hourly calls offered to a ZKB call centre in Zurich, so the roster can be set before the day starts. The target is `Entered`, the calls that arrived in that hour.

## Scope

The forecast is issued the morning before the day. At that moment the model may use the calendar, Zurich public and school holidays, how the line is staffed on that day, call history from earlier days, and the weather for the hour being forecast. It may not use anything that only exists once the day has started, such as that hour's abandon rate or how the queue was staffed.

The work covers the whole path from the raw hourly export to a forecast that can be compared with a planner's current rule:

- Build the features and drop broken partial days.
- Choose one score. Models are kept only if they beat a simple reference: the average calls at that weekday and hour in the training history. The score is WAPE, total absolute error divided by total calls.
- Compare that reference with statistical and tree-based models on a fixed chronological split.
- Ask how low the hourly error can still go, including after calls are added up to half-days and days, which is closer to how staff are rostered.
- Check what remains possible when the forecast has to be fixed earlier: on Monday morning for the whole week, or about a month ahead.

The call-history spreadsheets are not in this repository. Notebooks are stored without outputs.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Put the raw export at `data/historical_call_data.xlsx`, then run `expand_data.ipynb` from the project root. It writes `data/historical_call_data_extended.xlsx`, which the other notebooks read. That notebook also fetches Zurich school holidays and weather, so it needs network access.

Run every notebook from the project root.

## Split

| Period | Hours |
| --- | --- |
| Training | 2024 |
| Validation | January–June 2025 |
| Test | 1 July 2025 onward |

Validation fits on 2024 only. The test score refits on everything before 1 July 2025. The test period is not used to choose the model.

## Files

`src/` holds the shared code: loading and splits (`data.py`), preprocessing (`prepare.py`), the weekday-hour baseline (`baseline.py`), and the scores (`metrics.py`).

| Notebook | What it does |
| --- | --- |
| `expand_data.ipynb` | Builds the extended table from the raw file. |
| `evaluation_metrics.ipynb` | Chooses WAPE as the score. |
| `baseline.ipynb` | Compares simple forecasts made only from past calls. |
| `split_check.ipynb` | Checks the morning-before cutoff. |
| `train.ipynb` | Compares the first models and selects one. |
| `experiments.ipynb` | Tries other model structures on the same split. |
| `floor.ipynb` | Asks how low the error can go. |
| `results_analysis.ipynb` | Studies the forecast that can be fixed before the week starts. |

`floor.py` is an earlier one-off script. Use `floor.ipynb` instead.

## License

Released under the [MIT License](LICENSE).
