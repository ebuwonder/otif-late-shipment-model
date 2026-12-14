# Results

## Data quality checks
- rows loaded: 5015
- duplicates removed: 15
- missing distance filled: 20
- rows clean: 5000
- late rate: 0.189

## Model comparison (higher is better)
| model                        |   cv_auc_mean |   test_auc |   test_avg_precision |
|:-----------------------------|--------------:|-----------:|---------------------:|
| Baseline (guess the average) |         0.5   |      0.5   |                0.19  |
| Logistic regression          |         0.757 |      0.711 |                0.389 |
| Random forest                |         0.746 |      0.697 |                0.363 |

## Top drivers of lateness (statsmodels logistic regression)
|                            |   odds_ratio |   ci_low |   ci_high |   p_value |
|:---------------------------|-------------:|---------:|----------:|----------:|
| Inventory short            |        7.586 |    5.749 |    10.01  |     0     |
| Carrier C (vs. Carrier A)  |        2.492 |    1.954 |     3.178 |     0     |
| LTL (vs. FTL)              |        2.475 |    1.824 |     3.358 |     0     |
| Peak season (Nov-Dec)      |        1.947 |    1.558 |     2.432 |     0     |
| Carrier B (vs. Carrier A)  |        1.723 |    1.373 |     2.163 |     0     |
| Reno DC (vs. Dallas DC)    |        1.529 |    1.204 |     1.94  |     0     |
| Parcel (vs. FTL)           |        1.505 |    1.12  |     2.021 |     0.007 |
| Memphis DC (vs. Dallas DC) |        1.306 |    1.065 |     1.602 |     0.01  |

## Expedite plan
Expediting the riskiest 10% of orders (125 orders) would catch 63 late shipments, versus about 24 if the same number of orders were picked at random.

|   expedite_top_pct |   orders_expedited |   late_caught_model |   late_caught_random |   share_of_late_caught |
|-------------------:|-------------------:|--------------------:|---------------------:|-----------------------:|
|                  5 |                 62 |                  33 |                   12 |                   0.14 |
|                 10 |                125 |                  63 |                   24 |                   0.27 |
|                 15 |                187 |                  79 |                   36 |                   0.33 |
|                 20 |                250 |                  95 |                   47 |                   0.4  |
|                 30 |                375 |                 126 |                   71 |                   0.53 |
|                 40 |                500 |                 149 |                   95 |                   0.63 |
|                 50 |                625 |                 173 |                  118 |                   0.73 |