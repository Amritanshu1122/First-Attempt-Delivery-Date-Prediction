
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

df = pd.read_csv(
    OUTPUT / "clean_shipments.csv",
    dtype={"awb": str, "shipment_id": str}
)

# 1. Check PPD payment records

print("\n========== PAYMENT MODE ==========")

print(pd.crosstab(df["courier"], df["payment_mode"]))

# 2. Check repeated shipment IDs

print("\n========== REPEATED SHIPMENT IDs ==========")

repeated = df[
    df.duplicated(subset=["shipment_id"], keep=False)
].sort_values("shipment_id")

print(repeated.to_string(index=False))

repeated.to_csv(
    OUTPUT / "repeated_shipments.csv",
    index=False
)

# 3. Check missing destination information

print("\n========== MISSING DESTINATION ==========")

missing = df[
    df["destination_city"].isna() |
    df["destination_state"].isna()
]

print(
    missing.groupby(
        ["destination_pincode", "destination_city"],
        dropna=False
    ).size()
)

missing.to_csv(
    OUTPUT / "missing_destination.csv",
    index=False
)

print("\nValidation completed.")
