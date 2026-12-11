import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from src.cleaning import clean_orders, append_audit
from pathlib import Path

raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
clean, audit = clean_orders(raw)
# Keep same deterministic holdout for all Part B stages.
train, test = train_test_split(clean, test_size=0.20, random_state=42,
                               stratify=clean["cancelled"])
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
# Imputed copies for the descriptive data-quality deliverable.
for name, frame in [("train", train), ("test", test)]:
    copy = frame.copy()
    for c in copy.select_dtypes(include="number").columns:
        copy[c] = copy[c].fillna(copy[c].median())
    for c in copy.select_dtypes(include="object").columns:
        copy[c] = copy[c].fillna(copy[c].mode().iloc[0] if not copy[c].mode().empty else "missing")
    copy.to_csv(f"data/{name}_imputed.csv", index=False)
append_audit("reports/partA_data_audit.md", audit)
print(f"Part A complete: {len(clean)} cleaned rows; train={len(train)}; test={len(test)}")
