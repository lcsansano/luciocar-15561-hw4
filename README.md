# Forecasting no-shows at student parties in Basel (MIT 15.561, HW4)

A machine learning project that estimates, for each sold ticket, the probability that nobody shows up with it. Adding up those probabilities gives the expected number of no-shows for a party. The organizer can then sell a **cautious** number of extra tickets at the door and plan security for the real crowd.

**Webpage with the results:** https://lcsansano.github.io/luciocar-15561-hw4/

Every number, table, chart and the webpage itself is produced by the Python code in this repository from one input file, `data/processed/tickets.csv`. Nothing is typed in by hand.

## Results at a glance

Main model: **logistic regression** with ticket type, price, purchase timing, order size, buyer history and how early the party sold out (no weather, no gender). Learned on parties 1–6 (7,082 tickets), tested on parties 7–8 (1,910 tickets).

| | Party 7 (normal test) | Party 8 (Halloween special case) | Average miss per party |
|---|---|---|---|
| Real no-shows | 65 | 89 | – |
| Organizer's rule: assume 10% | 147 | 44 | 63 |
| Average rate per ticket type (no AI) | 122 | 47 | 49 |
| **Logistic regression (ML)** | **96** | **48** | **36** |
| Random forest (ML alternative) | 120 | 38 | 53 |

- Ranking quality (AUC) on parties 7–8: ML 0.74, ticket-type rule 0.69, random forest 0.58. Party by party it is lower: 0.63 (party 7) and 0.67 (party 8).
- Door tickets: selling the full ML forecast would have put 31 people over capacity at party 7, so the page recommends a **cautious** number (safety factor learned on parties 3–6): 48 door tickets at party 7 and 23 at party 8, nobody over capacity.
- Honest caveats (on the page): the test parties were looked at several times during development; "days sold out" was added after seeing the party 7 error, so party 7 is not a clean test for it; on the learning parties alone the simple ticket-type rule was not beaten.

## What is in this project

| Question | Answer on the page |
|---|---|
| Problem and why it suits ML | Section 1 (a prediction problem: the door decision doesn't change who comes) |
| Data and its source | Section 2 (organizer's Eventfrog export, 8 parties; weather from Open-Meteo) |
| Inputs and outputs | Section 3 (7 inputs known before doors open → probability of no-show) |
| Model choice vs alternative | Section 3 (logistic regression vs random forest) |
| Evaluation on unseen data | Sections 4–5 (learn from parties 1–6, test on 7–8; party 7 = normal test, party 8 = special case; confusion matrix; honest caveats) |
| Comparison with non-AI approaches | Section 5 ("assume 10%" and "average rate per ticket type") |
| Where it fails | Section 8 (irreducible vs learning error) |
| Handling bad input | Section 10 (`src/validate.py`, tests) |

## Reproduce everything, step by step

You need **Python 3.11 or newer** (tested with 3.13.1). No database, no account and no API key are needed.

### 1. Get the code

```bash
git clone https://github.com/lcsansano/luciocar-15561-hw4.git
cd luciocar-15561-hw4
```

Or on GitHub click **Code → Download ZIP**, unzip it and open a terminal in that folder. Run every command below from this folder (the one with `run_all.py`).

### 2. Create a virtual environment and install the pinned packages

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

### 3. Run the whole pipeline

macOS / Linux:

```bash
.venv/bin/python run_all.py
```

Windows: `.venv\Scripts\python run_all.py`

This takes about two minutes. It rebuilds every table in `results/tables/`, every chart in `docs/figures/` and the page `docs/index.html`. Open `docs/index.html` in a browser to see the result.

### 4. Run the tests

```bash
.venv/bin/python -m pytest
```

All 48 tests should pass. They cover bad input (unknown ticket types, missing or impossible prices, purchases after the party, bad dates, missing columns, empty files, excluded guest tickets), leakage guards (no check-in time, history only from earlier parties, sell-out timing only from sales before 18:00 on the party day), the train/test split and the privacy rules for publishing.

The results are bit-for-bit reproducible: the random forest runs on one thread with a fixed seed, and a clean copy of this repository rebuilds identical tables, charts and page.

## Which script produces what

| Step | Script | Output |
|---|---|---|
| Public data (organizer only, needs the private raw export) | `src/prepare.py` | `data/processed/tickets.csv`, `data/processed/prepare_report.json` |
| Input checks | `src/validate.py` | used by every step |
| Features | `src/features.py` | used by every step |
| Models | `src/models.py` | ticket-type rule, logistic regression, random forest |
| Train, test, compare | `src/evaluate.py` | `results/tables/<setup>/test_metrics.csv`, `party_counts.csv`, `ablation_*.csv`, `fairness_gender.csv`, `missed_*.csv`, `test_predictions.csv`, `summary.json` |
| Learning-party checks, variables, party swings | `src/explain.py` | `dev_selection.csv`, `variable_alone.csv`, `variable_importance.csv`, `variable_rates.csv`, `party_swings.csv`, `weather_by_party.csv`, `gender_rates.csv` |
| Door-ticket decision | `src/decision.py` | `door_safety.csv`, `door_policy.csv` |
| Webpage, charts, confusion matrices | `src/build_site.py` | `docs/index.html`, `docs/figures/*.png` |
| Page photos (organizer only, needs the private originals) | `tools/prepare_photos.py` | `docs/img/night-1.jpg`, `docs/img/night-2.jpg` (metadata removed) |

Setups (`src/config.py`, run by `run_all.py`):

- **A (main):** learn from parties 1–6, test on 7–8.
- **B:** party 8 left out, learn from 1–5, test on 6–7.
- **C:** the two parties at a different venue (4 and 6) left out, learn from 1, 2, 3, 5, test on 7–8.

Results for each setup are in `results/tables/A`, `B` and `C`.

| Webpage chart | File | Data |
|---|---|---|
| No-show rate per party, with the organizer's 10% rule | `docs/figures/party_rates.png` | `data/processed/tickets.csv` |
| Sell-out timing vs no-show rate (party 7 marked as test party) | `docs/figures/sellout.png` | `src/features.py: party_demand` |
| Predicted vs real no-shows | `docs/figures/forecasts.png` | `results/tables/A/party_counts.csv` |
| Rates by ticket type and buyer history | `docs/figures/rates.png` | `results/tables/A/variable_rates.csv` |
| Door tickets per policy | `docs/figures/door_party7.png` | `results/tables/A/door_policy.csv` |

## The data

`data/processed/tickets.csv` has one row per ticket (8,992 tickets, 8 parties, September 2024 – October 2026):

| Column | Meaning |
|---|---|
| `buyer_id`, `order_no` | random numbers (same buyer = same number); not linked to any real ID |
| `party` | 1–8 in date order |
| `event_date`, `purchase_date`, `purchase_hour` | dates; purchase time rounded down to the hour |
| `ticket_group`, `price_chf` | ticket type and price paid |
| `buyer_gender` | guessed from the buyer's first name by the organizer (not used by the main model) |
| `prior_events` | number of earlier parties the buyer bought tickets for |
| `rain_23_01`, `precip_23_01_mm` | any precipitation in Basel between 23:00 and 01:00 on the party night (hourly values at 00:00 and 01:00) |
| `temp_evening_c` | average temperature of the hourly values at 20:00, 21:00, 22:00 and 23:00 |
| `y_noshow` | 1 = ticket never scanned at the door, 0 = scanned |

How it was made from the organizer's Eventfrog export:

- names, emails, addresses and Eventfrog IDs were removed;
- guest-list and organizer-guest tickets (Guestlist, Giveaway, Special Guest Release, Crew, Other: 266 tickets) were excluded, because those guests sometimes enter without a scan;
- purchase times were rounded to the hour, buyers and orders renumbered at random, and check-in times dropped.

This is **pseudonymized**, not fully anonymous: someone with access to the organizer's ticketing account could try to match rows. The raw export is not published.

The two photos on the page (`docs/img/`) are real pictures from the analysed parties in Basel, published by the organizer with all file metadata removed.

Weather data: [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (archive-api.open-meteo.com), Basel city centre (47.56° N, 7.59° E), local time, default ERA5 reanalysis by Copernicus/ECMWF, licensed CC BY 4.0. Modelled grid values, not station data; both rainy nights were light drizzle (0.1–0.3 mm) after midnight, which reanalysis can miss.

## AI use

- **Claude Code** (MIT Claude Enterprise, Claude Opus 5.5), main coding agent: planned the pipeline, profiled the data, wrote and tested the code, ran the evaluations, built the page.
- **Claude** (personal account), separate chat with read-only Eventfrog API access: exported and pseudonymized the ticket data and added the Open-Meteo weather columns.
- **Claude** (personal account), separate planning chat: explained the assignment and course concepts, helped choose the problem, suggested checks, reviewed results and the page, suggested prompts. It did not write the code or the reflection.
- **Student's own decisions:** the problem and data, excluding guest tickets, dropping gender, party 8 as a special case, the sell-out/resale idea, testing alternative splits as robustness checks and keeping the original setup, the cautious door rule. Prompts are in the appendix of the reflection report.
