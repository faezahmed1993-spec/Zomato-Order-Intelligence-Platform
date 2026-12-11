# Part A – Data Preparation and Statistical Audit

## 1. Dataset overview

- Original records: 12,400
- Records after cleaning: 12,000
- Duplicate records removed: 400
- Original variables: 16

## 2. Data cleaning audit

| Cleaning operation | Remaining rows | Missing audit cells |
|---|---:|---:|
| 1. Remove exact duplicate rows | 12000 | 1200 |
| 2. Standardise strings and missing marker | 12000 | 1440 |
| 3. Correct numeric and datetime types | 12000 | 1440 |

## 3. Missing-value and imputation analysis

| Dataset | Missing before imputation | Missing after imputation | Cells imputed |
|---|---:|---:|---:|
| Train | 1175 | 0 | 1175 |
| Test | 265 | 0 | 265 |

Numerical missing values were imputed using the median. Categorical missing values were imputed using the mode.

## 4. Descriptive statistics

| Variable | Count | Mean | Std. dev. | Minimum | Median | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| items | 12400 | 3.78 | 3.34 | 0.00 | 4.00 | 39.00 |
| order_value_inr | 12400 | 1021.85 | 2732.56 | 60.00 | 710.00 | 39937.00 |
| distance_km | 11907 | 4.17 | 2.77 | 0.40 | 3.55 | 18.00 |
| prep_time_min | 12024 | 18.21 | 6.04 | 4.00 | 18.20 | 40.40 |
| rider_load | 12024 | 1.99 | 1.43 | 0.00 | 2.00 | 9.00 |
| delivery_time_min | 12400 | 53.86 | 14.56 | 15.20 | 52.00 | 146.00 |

## 5. IQR outlier analysis

| Variable | Lower boundary | Upper boundary | Potential outliers |
|---|---:|---:|---:|
| items | -2.50 | 9.50 | 126 |
| order_value_inr | -582.00 | 2050.00 | 163 |
| distance_km | -3.04 | 10.72 | 349 |
| prep_time_min | 1.55 | 34.75 | 53 |
| rider_load | -2.00 | 6.00 | 55 |
| delivery_time_min | 15.80 | 90.20 | 243 |

Potential outliers were identified using the 1.5 × IQR rule. They were not automatically removed because extreme observations may represent genuine orders.

## 6. Statistical hypothesis testing

### Test 1: Delivery time across weather conditions

| Weather | Observations | Mean delivery time (minutes) |
|---|---:|---:|
| clear | 8535 | 51.45 |
| heavy_rain | 971 | 65.52 |
| rain | 2648 | 57.30 |

Kruskal–Wallis H statistic: 1034.2974
p-value: 2.542e-225

Interpretation: Delivery time differs significantly across the observed weather categories at the 5% significance level.

### Test 2: Delivery distance and delivery time

- Observations: 11,907
- Spearman correlation: 0.7479
- p-value: 0

Interpretation: Delivery distance has a strong positive association with delivery time. This association does not establish causation.

### Test 3: Cancellation and weather

| Weather | Not cancelled | Cancelled |
|---|---:|---:|
| clear | 8022 | 513 |
| heavy_rain | 829 | 142 |
| rain | 2498 | 150 |

Chi-square statistic: 109.6175
Degrees of freedom: 2
p-value: 1.57349e-24

Interpretation: Cancellation status is significantly associated with weather conditions at the 5% significance level.

## 7. Overall findings

- Data cleaning removed duplicate records and standardised data types.
- Median and mode imputation were used for missing values.
- IQR analysis identified potential extreme observations.
- Delivery time varied significantly across weather conditions.
- Delivery distance showed a strong positive association with delivery time.
- Cancellation status was significantly associated with weather conditions.

## 8. Methodological limitations

The IQR method identifies statistical extremes rather than proving data errors. The hypothesis tests identify associations and group differences; they do not establish causal relationships. Results are based on the supplied dataset.
