# Zomato Order Intelligence Platform

A reproducible Python capstone repository for synthetic food-delivery data: data quality, ETA prediction, cancellation risk, customer intelligence, policy support and API/MLOps.



## Environment

Use Python 3.11 or 3.12. Create and activate a virtual environment, then install:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Reproduction commands (run from repository root)

```bash
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support_assistant.py
PYTHONPATH=. python scripts/partE_verify.py
```


## API

After training Parts A and B:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open the local API root at `http://127.0.0.1:8000/`; `/docs` provides the interactive API documentation. The service loads saved model artefacts once during startup.

## Repository structure

- `data/`: original generator and generated synthetic CSV/JSON data plus Part A splits.
- `src/`: reusable cleaning, feature engineering, preprocessing and evaluation.
- `scripts/`: one executable entry point per assessment stage.
- `models/`: saved pipelines, threshold and neural checkpoint.
- `reports/`: Markdown reports; update them with the actual output from each run.
- `prompts/`, `guardrails/`: support prompts and safety filters.
- `app/`, `mlops/`, `tests/`: API, release gates, monitoring, drift and checks.
- `docs/`: verification log, model cards and decision records.

## Data dictionary

`orders.csv`: order_id, customer_id, restaurant_id, order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used, delivery_time_min, cancelled, refund_issued.

Other generated files:
- `restaurants.csv`: restaurant attributes and preparation/rating information.
- `customers.csv`: customer-level behavioural features.
- `anomaly_truth.csv`: known injected anomalous order IDs for evaluation only.
- `interactions.csv`: separate user–restaurant ratings panel (user_id is not customer_id).
- `tickets.csv`: synthetic support tickets and categories.
- `help_center.json`: 18 synthetic policy documents.
- `golden_set.json`: 16 retrieval evaluation questions and expected policy IDs.

## Reproducibility and academic integrity
