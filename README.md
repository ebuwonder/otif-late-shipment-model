# Predicting Late Shipments (OTIF Risk Model)

A Python project that predicts which outbound orders will ship late, explains what drives lateness,
and tests a simple business plan: **expedite the riskiest orders first.**

Built by Odilile Amayah, Supply Chain Analyst (8+ years in logistics and fulfillment analytics).

> **About the data:** the dataset is synthetic (made up) and built to mimic patterns I have seen in real
> outbound logistics work: slow carriers, Friday orders waiting over the weekend, peak season, and stock
> shortages. No company data is used.

## The business question

Late shipments hurt OTIF (On Time In Full) scores and customer trust. Expediting every order is too
expensive. **Can a model tell us which orders to expedite so we catch the most late shipments for the
least cost?**

## Key results

| Model | Test AUC |
|---|---|
| Baseline (guess the average) | 0.50 |
| **Logistic regression** | **0.71** |
| Random forest | 0.70 |

- **Expediting the riskiest 10% of orders catches about 2.6x as many late shipments as picking 10% at
  random** (63 vs. 24 on the test set).
- **Inventory shortages are the biggest driver.** They raise the odds of a late shipment about 7.6x.
- Carrier C, LTL freight, and peak season each roughly double the odds of being late.
- The simpler logistic regression did as well as the random forest, so it was chosen. It is easier to
  explain to operations teams.

![What drives late shipments](outputs/late_drivers_odds_ratios.png)
![Expedite plan](outputs/expedite_tradeoff.png)

## What the code does

1. **Cleans the data:** removes duplicate orders, fixes inconsistent carrier names, fills missing distances.
2. **Compares three models** with 5-fold cross-validation and a held-out test set (scikit-learn pipelines).
3. **Explains the drivers** with a statsmodels logistic regression (odds ratios, 95% confidence
   intervals, p-values) and permutation importance for the random forest.
4. **Tests the expedite plan:** how many late shipments are caught at 5% to 50% of orders expedited,
   compared with random selection.

## Tools

Python, pandas, NumPy, scikit-learn, statsmodels, Matplotlib, Seaborn

## How to run it

```bash
pip install -r requirements.txt
python data/make_data.py      # builds data/shipments.csv
python src/train_model.py     # trains models, writes charts and results to outputs/
```

Full numbers are in [outputs/results.md](outputs/results.md).

A GitHub Actions workflow (`.github/workflows/run-model.yml`) reruns the whole pipeline on every code change and saves the fresh charts and results to `outputs/`.

## Next steps

- Add a cost per expedite and a cost per late shipment to find the best cutoff in dollars.
- Try gradient boosting and calibrate the risk scores.
- Run the same steps on real shipment data with an order-date split (train on past, test on future).
