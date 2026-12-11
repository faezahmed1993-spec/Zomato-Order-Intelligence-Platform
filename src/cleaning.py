import pandas as pd
import numpy as np

MISSING_AUDIT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]

def _snapshot(df, step):
    return {"step": step, "rows": len(df),
            "missing_audit_cells": int(df[MISSING_AUDIT_COLS].isna().sum().sum())}

def clean_orders(df):
    """Apply the four assignment cleaning steps in the required order."""
    audit = []
    out = df.copy()
    out = out.drop_duplicates(keep="first")
    audit.append(_snapshot(out, "1. Remove exact duplicate rows"))
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].str.strip()
    if "city" in out:
        out["city"] = out["city"].str.title().replace({"Bangalore": "Bengaluru"})
    if "weather" in out:
        out["weather"] = out["weather"].replace("NA", np.nan)
    audit.append(_snapshot(out, "2. Standardise strings and missing marker"))
    out["order_value_inr"] = (out["order_value_inr"].astype(str)
        .str.replace(r"[^0-9.]", "", regex=True).replace("", np.nan).astype(float))
    def parse_ts(value):
        value = str(value)
        for fmt in ("%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M"):
            try:
                return pd.to_datetime(value, format=fmt)
            except (ValueError, TypeError):
                pass
        return pd.NaT
    out["order_ts"] = out["order_ts"].map(parse_ts)
    for c in ["items", "distance_km", "prep_time_min", "rider_load",
              "delivery_time_min", "cancelled", "refund_issued", "promo_used"]:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    audit.append(_snapshot(out, "3. Correct numeric and datetime types"))
    return out, audit

def append_audit(path, rows):
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines = ["| Cleaning step | Rows | Missing cells (four audit columns) |",
             "|---|---:|---:|"]
    lines += [f"| {x['step']} | {x['rows']} | {x['missing_audit_cells']} |" for x in rows]
    Path(path).write_text("# Part A data audit\n\n" + "\n".join(lines) +
        "\n\nUpdate this report with outlier/imputation and statistical-test results from the full assessment.\n", encoding="utf-8")
