"""
Predict which shipments will be late, explain why, and test a simple
"expedite the riskiest orders" plan.

Steps
  1. Load and clean the data (duplicates, missing values, messy labels)
  2. Split into training and test sets
  3. Compare three models: a baseline, logistic regression, random forest
  4. Explain the drivers of lateness with statsmodels (odds ratios + p-values)
  5. Test the plan: if we expedite the top X% riskiest orders, how many
     late shipments do we catch?

Run:  python src/train_model.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, average_precision_score,
                             roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shipments.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

NUMERIC = ["distance_miles", "promised_days", "order_qty"]
CATEGORICAL = ["carrier", "mode", "warehouse", "order_weekday"]
FLAGS = ["inventory_short", "peak_season"]
FEATURES = NUMERIC + CATEGORICAL + FLAGS


BASELINES = {"carrier": "Carrier A", "mode": "FTL", "warehouse": "Dallas DC",
             "order_weekday": "Friday"}


def clean_label(term):
    """Turn statsmodels names like C(mode)[T.LTL] into plain English."""
    if term.startswith("C("):
        col = term[2:term.index(")")]
        level = term[term.index("[T.") + 3:-1]
        return f"{level} (vs. {BASELINES[col]})"
    return {"I(distance_miles / 100)": "Each extra 100 miles",
            "promised_days": "Each extra promised day",
            "order_qty": "Each extra unit ordered",
            "inventory_short": "Inventory short",
            "peak_season": "Peak season (Nov-Dec)"}.get(term, term)


def load_and_clean():
    df = pd.read_csv(DATA, parse_dates=["order_date"])
    report = {"rows_loaded": len(df)}

    df = df.drop_duplicates(subset="order_id")
    report["duplicates_removed"] = report["rows_loaded"] - len(df)

    df["carrier"] = df["carrier"].str.title()
    report["missing_distance_filled"] = int(df["distance_miles"].isna().sum())
    df["distance_miles"] = df["distance_miles"].fillna(df["distance_miles"].median())

    for col in FLAGS:
        df[col] = df[col].astype(int)
    report["rows_clean"] = len(df)
    report["late_rate"] = round(df["late"].mean(), 3)
    return df, report


def build_models():
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("flag", "passthrough", FLAGS),
    ])
    return {
        "Baseline (guess the average)": Pipeline([
            ("prep", prep), ("model", DummyClassifier(strategy="prior"))]),
        "Logistic regression": Pipeline([
            ("prep", prep), ("model", LogisticRegression(max_iter=1000))]),
        "Random forest": Pipeline([
            ("prep", prep), ("model", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=20, random_state=42, n_jobs=-1))]),
    }


def main():
    df, report = load_and_clean()
    X, y = df[FEATURES], df["late"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)

    # ---- 3. Compare models ----
    results, fitted = [], {}
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipe in build_models().items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        p = pipe.predict_proba(X_test)[:, 1]
        fitted[name] = pipe
        results.append({
            "model": name,
            "cv_auc_mean": round(cv_auc.mean(), 3),
            "test_auc": round(roc_auc_score(y_test, p), 3),
            "test_avg_precision": round(average_precision_score(y_test, p), 3),
        })
        RocCurveDisplay.from_predictions(y_test, p, name=name, ax=ax)
    ax.set_title("How well each model ranks late shipments (test set)")
    fig.tight_layout(); fig.savefig(OUT / "roc_curves.png", dpi=150); plt.close(fig)
    results = pd.DataFrame(results)

    # ---- 4a. Explain with statsmodels (odds ratios, p-values) ----
    train = X_train.assign(late=y_train)
    formula = ("late ~ I(distance_miles / 100) + promised_days + order_qty + inventory_short"
               " + peak_season + C(carrier) + C(mode) + C(warehouse)"
               " + C(order_weekday)")
    logit = smf.logit(formula, data=train).fit(disp=False)
    odds = pd.DataFrame({
        "odds_ratio": np.exp(logit.params),
        "ci_low": np.exp(logit.conf_int()[0]),
        "ci_high": np.exp(logit.conf_int()[1]),
        "p_value": logit.pvalues,
    }).drop("Intercept").round(3).sort_values("odds_ratio", ascending=False)
    odds.index = [clean_label(i) for i in odds.index]
    odds.to_csv(OUT / "odds_ratios.csv")

    sig = odds[odds["p_value"] < 0.05]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.errorbar(sig["odds_ratio"], sig.index,
                xerr=[sig["odds_ratio"] - sig["ci_low"], sig["ci_high"] - sig["odds_ratio"]],
                fmt="o", color="#1F3A5F", capsize=3)
    ax.axvline(1, color="grey", ls="--")
    ax.set_xlabel("Odds ratio (above 1 = more likely to be late)")
    ax.set_title("What drives late shipments\n(significant at p < 0.05)")
    fig.tight_layout(); fig.savefig(OUT / "late_drivers_odds_ratios.png", dpi=150); plt.close(fig)

    # ---- 4b. Explain the random forest with permutation importance ----
    best = fitted["Random forest"]
    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                 n_repeats=10, random_state=42)
    imp = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    imp.plot.barh(ax=ax, color="#1F3A5F")
    ax.set_xlabel("Drop in AUC when this column is shuffled")
    ax.set_title("Random forest: most useful columns")
    fig.tight_layout(); fig.savefig(OUT / "feature_importance.png", dpi=150); plt.close(fig)

    # ---- 5. Business tradeoff: expedite the riskiest X% of orders ----
    lr = fitted["Logistic regression"]
    risk = lr.predict_proba(X_test)[:, 1]
    order = np.argsort(-risk)
    total_late = y_test.sum()
    rows = []
    for pct in [5, 10, 15, 20, 30, 40, 50]:
        k = int(len(order) * pct / 100)
        caught = y_test.iloc[order[:k]].sum()
        random_caught = total_late * pct / 100
        rows.append({"expedite_top_pct": pct, "orders_expedited": k,
                     "late_caught_model": int(caught),
                     "late_caught_random": round(random_caught),
                     "share_of_late_caught": round(caught / total_late, 2)})
    tradeoff = pd.DataFrame(rows)
    tradeoff.to_csv(OUT / "expedite_tradeoff.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(tradeoff["expedite_top_pct"], tradeoff["late_caught_model"], "o-",
            label="Pick by model risk score", color="#1F3A5F")
    ax.plot(tradeoff["expedite_top_pct"], tradeoff["late_caught_random"], "o--",
            label="Pick at random", color="grey")
    ax.set_xlabel("% of orders expedited"); ax.set_ylabel("Late shipments caught")
    ax.set_title("Expedite plan: model vs. random choice")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "expedite_tradeoff.png", dpi=150); plt.close(fig)

    # ---- Write a short results file ----
    top10 = tradeoff.loc[tradeoff["expedite_top_pct"] == 10].iloc[0]
    lines = [
        "# Results", "",
        "## Data quality checks",
        *[f"- {k.replace('_', ' ')}: {v}" for k, v in report.items()], "",
        "## Model comparison (higher is better)",
        results.to_markdown(index=False), "",
        "## Top drivers of lateness (statsmodels logistic regression)",
        sig.head(8).to_markdown(), "",
        "## Expedite plan",
        f"Expediting the riskiest 10% of orders ({int(top10.orders_expedited)} orders) "
        f"would catch {int(top10.late_caught_model)} late shipments, versus about "
        f"{int(top10.late_caught_random)} if the same number of orders were picked at random.",
        "", tradeoff.to_markdown(index=False),
    ]
    (OUT / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
