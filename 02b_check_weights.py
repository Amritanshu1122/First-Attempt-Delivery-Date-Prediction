
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

df = pd.read_csv(OUTPUT / "clean_shipments.csv")

print("\n========== WEIGHT STATISTICS ==========")

print(df["weight_g"].describe())

print("\n========== WEIGHT DISTRIBUTION ==========")

print("Negative or zero weight:", (df["weight_g"] <= 0).sum())
print("Below 1 gram:", (df["weight_g"] < 1).sum())
print("Below 10 grams:", (df["weight_g"] < 10).sum())
print("Above 30000 grams:", (df["weight_g"] > 30000).sum())

print("\n========== SUSPICIOUS WEIGHTS ==========")

suspicious = df[
    (df["weight_g"] < 10) |
    (df["weight_g"] > 30000)
]

print(suspicious[
    ["shipment_id", "courier", "weight_g"]
].to_string(index=False))

suspicious.to_csv(
    OUTPUT / "suspicious_weights.csv",
    index=False
)

print("\n========== SMALLEST 20 WEIGHTS ==========")

print(df["weight_g"].sort_values().head(20))

print("\n========== LARGEST 20 WEIGHTS ==========")

print(df["weight_g"].sort_values(ascending=False).head(20))
