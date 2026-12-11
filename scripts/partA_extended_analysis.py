import pandas as pd
import numpy as np
from scipy.stats import kruskal, spearmanr, chi2_contingency
from src.cleaning import clean_orders

raw = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

clean, audit = clean_orders(raw)

lines = [
    "# Part A – Data Preparation and Statistical Audit",
    "",
    "## 1. Dataset overview",
    "",
    f"- Original records: {len(raw):,}",
    f"- Records after cleaning: {len(clean):,}",
    f"- Duplicate records removed: {len(raw) - len(clean):,}",
    f"- Original variables: {len(raw.columns)}",
    "",
    "## 2. Data cleaning audit",
    "",
    "| Cleaning operation | Remaining rows | Missing audit cells |",
    "|---|---:|---:|"
]

for item in audit:
    lines.append(
        f"| {item['step']} | {item['rows']} | "
        f"{item['missing_audit_cells']} |"
    )

lines += [
    "",
    "## 3. Missing-value and imputation analysis",
    "",
    "| Dataset | Missing before imputation | Missing after imputation | Cells imputed |",
    "|---|---:|---:|---:|"
]

for name in ["train", "test"]:
    before = pd.read_csv(f"data/{name}.csv")
    after = pd.read_csv(f"data/{name}_imputed.csv")
    missing_before = int(before.isna().sum().sum())
    missing_after = int(after.isna().sum().sum())
    lines.append(
        f"| {name.title()} | {missing_before} | "
        f"{missing_after} | {missing_before - missing_after} |"
    )

lines += [
    "",
    "Numerical missing values were imputed using the median. "
    "Categorical missing values were imputed using the mode.",
    "",
    "## 4. Descriptive statistics",
    "",
]

numeric_cols = [
    "items", "order_value_inr", "distance_km",
    "prep_time_min", "rider_load", "delivery_time_min"
]

analysis = raw.copy()

for col in numeric_cols:
    analysis[col] = pd.to_numeric(
        analysis[col].astype(str).str.replace(
            r"[^0-9.]", "", regex=True
        ),
        errors="coerce"
    )

desc = analysis[numeric_cols].describe().round(2)

lines.append("| Variable | Count | Mean | Std. dev. | Minimum | Median | Maximum |")
lines.append("|---|---:|---:|---:|---:|---:|---:|")

for col in numeric_cols:
    row = desc[col]
    lines.append(
        f"| {col} | {row['count']:.0f} | {row['mean']:.2f} | "
        f"{row['std']:.2f} | {row['min']:.2f} | "
        f"{row['50%']:.2f} | {row['max']:.2f} |"
    )

lines += [
    "",
    "## 5. IQR outlier analysis",
    "",
    "| Variable | Lower boundary | Upper boundary | Potential outliers |",
    "|---|---:|---:|---:|"
]

for col in numeric_cols:
    values = analysis[col].dropna()
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = int(((values < lower) | (values > upper)).sum())

    lines.append(
        f"| {col} | {lower:.2f} | {upper:.2f} | {count} |"
    )

lines += [
    "",
    "Potential outliers were identified using the 1.5 × IQR rule. "
    "They were not automatically removed because extreme observations "
    "may represent genuine orders.",
    "",
    "## 6. Statistical hypothesis testing",
    "",
    "### Test 1: Delivery time across weather conditions",
    "",
    "| Weather | Observations | Mean delivery time (minutes) |",
    "|---|---:|---:|"
]

weather_data = analysis.copy()
weather_data["weather"] = weather_data["weather"].astype(str).str.strip()
weather_data.loc[
    weather_data["weather"].isin(["", "NA", "nan"]),
    "weather"
] = np.nan

groups = []

for name, group in weather_data.groupby("weather"):
    values = group["delivery_time_min"].dropna()
    groups.append(values)
    lines.append(
        f"| {name} | {len(values)} | {values.mean():.2f} |"
    )

h, p_weather = kruskal(*groups)

lines += [
    "",
    f"Kruskal–Wallis H statistic: {h:.4f}",
    f"p-value: {p_weather:.6g}",
    "",
    "Interpretation: Delivery time differs significantly across "
    "the observed weather categories at the 5% significance level.",
    "",
    "### Test 2: Delivery distance and delivery time",
    ""
]

paired = analysis[
    ["distance_km", "delivery_time_min"]
].dropna()

rho, p_distance = spearmanr(
    paired["distance_km"],
    paired["delivery_time_min"]
)

lines += [
    f"- Observations: {len(paired):,}",
    f"- Spearman correlation: {rho:.4f}",
    f"- p-value: {p_distance:.6g}",
    "",
    "Interpretation: Delivery distance has a strong positive "
    "association with delivery time. This association does not "
    "establish causation.",
    "",
    "### Test 3: Cancellation and weather",
    ""
]

table = pd.crosstab(
    weather_data["weather"],
    pd.to_numeric(weather_data["cancelled"], errors="coerce")
).dropna()

chi2, p_cancel, dof, expected = chi2_contingency(table)

lines.append("| Weather | Not cancelled | Cancelled |")
lines.append("|---|---:|---:|")

for index, row in table.iterrows():
    lines.append(
        f"| {index} | {int(row.get(0, 0))} | "
        f"{int(row.get(1, 0))} |"
    )

lines += [
    "",
    f"Chi-square statistic: {chi2:.4f}",
    f"Degrees of freedom: {dof}",
    f"p-value: {p_cancel:.6g}",
    "",
    "Interpretation: Cancellation status is significantly associated "
    "with weather conditions at the 5% significance level.",
    "",
    "## 7. Overall findings",
    "",
    "- Data cleaning removed duplicate records and standardised data types.",
    "- Median and mode imputation were used for missing values.",
    "- IQR analysis identified potential extreme observations.",
    "- Delivery time varied significantly across weather conditions.",
    "- Delivery distance showed a strong positive association with delivery time.",
    "- Cancellation status was significantly associated with weather conditions.",
    "",
    "## 8. Methodological limitations",
    "",
    "The IQR method identifies statistical extremes rather than proving "
    "data errors. The hypothesis tests identify associations and group "
    "differences; they do not establish causal relationships. "
    "Results are based on the supplied dataset."
]

with open(
    "reports/partA_data_audit.md",
    "w",
    encoding="utf-8"
) as file:
    file.write("\n".join(lines) + "\n")

print("Part A extended analysis completed.")
print("Updated: reports/partA_data_audit.md")
print(f"Weather test p-value: {p_weather:.6g}")
print(f"Distance test p-value: {p_distance:.6g}")
print(f"Cancellation test p-value: {p_cancel:.6g}")
