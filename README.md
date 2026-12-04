# AI-Powered Elder Fraud Detection Pipeline

Detection pipeline for elder financial exploitation, using behavioral anomaly detection to flag account takeover, romance and grandparent scams, tech support scams, and phishing enabled credential resets before funds leave the account.

## Why

Elder financial exploitation costs older adults billions of dollars a year, and most cases go undetected until the money is already gone. Community banks, credit unions, and Adult Protective Services offices rarely have the enterprise fraud tooling that large banks use. This project applies the same class of unsupervised anomaly detection used in enterprise security operations centers to a domain where it can directly protect a vulnerable population.

## What it does

- **Log ingestion** — parses account activity logs (login, password reset, contact change, add payee, transfer)
- **Feature engineering** — new device or IP paired with sensitive actions, contact change followed by a transfer, new payee followed by a transfer, transfer amount relative to account history, rapid succession of sensitive actions, login failure bursts
- **Anomaly detection** — Isolation Forest (scikit-learn) flags statistically anomalous account activity
- **Fraud typology mapping** — classifies flagged events against four recognized elder fraud patterns: account takeover, romance or grandparent scam, tech support scam, phishing enabled credential reset
- **SOAR ready alert output** — structured JSON alerts with severity and recommended action, suitable for a fraud team queue or caseworker review
- **Visualization** — normal versus anomalous activity plotted over time with matplotlib

## Tech stack

scikit-learn, pandas, numpy, matplotlib

## Fraud typology coverage

| Typology | Signal |
|---|---|
| Account Takeover | Login failure burst followed by success from a new device |
| Romance / Grandparent Scam Transfer | New payee added shortly before an unusually large transfer |
| Tech Support Scam Remote Access Change | Off hours, rapid succession of sensitive account changes |
| Phishing-Enabled Credential Reset | Contact info change followed shortly by a large transfer |

## Quick start

```
git clone https://github.com/Sreenidhi15/AI-Powered-Elder-Fraud-Detection-Pipeline
cd AI-Powered-Elder-Fraud-Detection-Pipeline
pip install -r requirements.txt
python generate_sample_data.py --output logs/sample.csv
python detect_fraud.py --input logs/sample.csv     --output results/scored.csv     --json results/alerts.json     --plot results/timeline.png
```

Run the tests:

```
pip install pytest
pytest -q
```

## Screenshots

A full end-to-end run is captured in [`docs/screenshots/`](docs/screenshots/),
including the detection output, the alert format, the activity chart, the
contamination sweep and the test suite.

![Detection run](docs/screenshots/04-detection.png)

## Modules

| File | Role |
|---|---|
| `generate_sample_data.py` | Synthetic elder account activity log with four seeded scam patterns |
| `features.py` | Behavioral feature engineering, computed from prior activity only |
| `detect_fraud.py` | Isolation Forest scoring, CLI, and SOAR-ready JSON alert output |
| `fraud_typology.py` | Maps flagged events to recognized elder fraud typologies |
| `episodes.py` | Groups events into incidents so alerts are per case, not per event |
| `evaluate.py` | Measures recall and precision against ground truth; sweeps contamination |
| `visualize.py` | Activity timeline and typology breakdown figure |
| `tests/test_pipeline.py` | Unit tests per feature plus an end-to-end run |

## Features

Each event is scored against features derived only from that account's earlier
activity, so a batch run and a live stream produce the same values:

| Feature | Meaning |
|---|---|
| `new_device` / `new_ip` | First time this device or IP has been seen on the account |
| `is_off_hours` | Event fell outside 7am–10pm |
| `is_sensitive_action` | Password reset, contact change, add payee, or transfer |
| `login_fail_rate_recent` | Share of the account's last hour of activity that failed login |
| `login_fail_burst` | Failed logins for the account in the last 10 minutes |
| `rapid_sensitive_actions` | Sensitive actions for the account in the last 30 minutes |
| `contact_change_then_transfer` | Transfer within an hour of a contact info change |
| `new_payee_then_transfer` | Transfer within an hour of a new payee being added |
| `amount_vs_history_ratio` | Transfer amount over the account's typical transfer amount, once it has at least 5 prior transfers |

## Alerting on episodes, not events

An account takeover is a burst of failed logins followed by a success. Scored
event by event that is ten alerts for one incident. Events are grouped into
episodes per account (activity separated by more than two hours starts a new
one), and the queue is one case per episode.

Grouping also fixes a blind spot. Every feature is computed from prior activity
only, so the *first* sensitive action in a scam sequence has no context to match
a typology against — the contact change that opens a phishing-enabled reset is
unclassifiable until the transfer after it exists. Typologies are matched across
the whole episode, so the sequence explains its own opening move.

Severity reflects what the evidence supports: `high` for a matched typology where
money moved, `medium` for a matched typology caught before funds left, `low` for
an episode the model found unusual but no known pattern explains.

## Choosing contamination

`contamination` is a budget, not a sensitivity dial. Isolation Forest flags that
proportion of events whatever the data looks like, so asking for 5% on a log
where ~1% of events are scam activity forces roughly 45 benign flags per 1,500
events. That, not model quality, is what drives the unclassified rate.

`evaluate.py` measures it against the generator's ground-truth labels:

```
python evaluate.py --input logs/sample.csv
```

| contamination | episodes | recall | precision | unclassified |
|---|---|---|---|---|
| 0.05 | 48 | 100% | 8% | 92% |
| 0.02 | 17 | 100% | 24% | 76% |
| **0.01 (default)** | **7** | **100%** | **57%** | **43%** |
| 0.0075 | 4 | 100% | 100% | 0% |

Stable across six seeds. The default is 0.01 rather than 0.0075 on purpose:
0.0075 scores perfectly here only because it is tuned to a base rate this
generator defines, and that number will not transfer to a real portfolio.
**Re-run the sweep on your own data** and set it to the queue volume your team
can actually work.

## On the synthetic data

The generator deliberately gives benign accounts the same *kinds* of behavior the
scams use: several devices per account, occasional off-hours banking, routine
password resets and new payees, a few failed logins, and the odd large but
legitimate transfer. Without that, `is_off_hours` and the sensitive event types
would appear only inside the injected scams, and the model would be scoring
label leakage rather than behavior.

On a 1,517 event sample it flags roughly 3% of events, catches all four seeded
scams, and labels the money-movement step of each with the right typology. Most
flagged events are still `Unclassified` — that is the expected cost of an
unsupervised model, and it is why the output is a review queue for a fraud
analyst rather than an automated account hold.

## Status

- [x] Project structure and data schema defined
- [x] Sample scam pattern data generator
- [x] Feature engineering pipeline
- [x] Isolation Forest model and scoring
- [x] Fraud typology mapping
- [x] JSON alert output
- [x] Matplotlib visualization
- [x] Unit and end-to-end tests
- [x] Episode-level alerting
- [x] Ground-truth evaluation and contamination sweep
