"""
Make a practice shipment dataset.

This data is made up (synthetic). It copies the kinds of patterns seen in real
outbound shipping: some carriers are slower, Friday orders wait over the weekend,
peak season is busier, and short inventory delays orders. No real company data
is used.

Run:  python data/make_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 5000
OUT = Path(__file__).resolve().parent / "shipments.csv"


def main():
    carriers = ["Carrier A", "Carrier B", "Carrier C", "Carrier D"]
    modes = ["Parcel", "LTL", "FTL"]
    warehouses = ["Dallas DC", "Memphis DC", "Reno DC"]

    df = pd.DataFrame({
        "order_id": [f"SO{100000 + i}" for i in range(N)],
        "order_date": pd.Timestamp("2025-01-01")
        + pd.to_timedelta(RNG.integers(0, 365, N), unit="D"),
        "carrier": RNG.choice(carriers, N, p=[0.35, 0.30, 0.20, 0.15]),
        "mode": RNG.choice(modes, N, p=[0.55, 0.30, 0.15]),
        "warehouse": RNG.choice(warehouses, N, p=[0.45, 0.35, 0.20]),
        "distance_miles": RNG.gamma(shape=2.0, scale=450, size=N).round(0).clip(20, 3000),
        "order_qty": RNG.poisson(12, N) + 1,
        "promised_days": RNG.choice([2, 3, 5, 7], N, p=[0.25, 0.35, 0.25, 0.15]),
        "inventory_short": RNG.random(N) < 0.08,
    })
    df["order_weekday"] = df["order_date"].dt.day_name()
    df["peak_season"] = df["order_date"].dt.month.isin([11, 12])

    # Hidden "true" rule for how likely each order is to be late
    score = (
        -2.4
        + 0.0007 * df["distance_miles"]
        - 0.25 * df["promised_days"]
        + 1.6 * df["inventory_short"]
        + 0.7 * df["peak_season"]
        + 0.5 * (df["order_weekday"] == "Friday")
        + df["carrier"].map({"Carrier A": 0.0, "Carrier B": 0.3,
                             "Carrier C": 0.8, "Carrier D": -0.2})
        + df["mode"].map({"Parcel": 0.0, "LTL": 0.5, "FTL": -0.3})
        + df["warehouse"].map({"Dallas DC": 0.0, "Memphis DC": 0.2, "Reno DC": 0.4})
        + 0.02 * df["order_qty"]
    )
    prob_late = 1 / (1 + np.exp(-score))
    df["late"] = (RNG.random(N) < prob_late).astype(int)

    # Add a little real-world mess so the cleaning step has something to do
    messy = RNG.choice(N, 40, replace=False)
    df.loc[messy[:20], "distance_miles"] = np.nan
    df.loc[messy[20:], "carrier"] = df.loc[messy[20:], "carrier"].str.upper()
    df = pd.concat([df, df.sample(15, random_state=1)])  # duplicate rows

    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} rows to {OUT}")


if __name__ == "__main__":
    main()
