
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(
    DATA / "webhook_events.csv",
    dtype={"awb": str, "event_id": str}
)

print("========== WEBHOOK DATA OVERVIEW ==========")

print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Exact duplicate rows:", df.duplicated().sum())
print("Repeated event IDs:", df["event_id"].duplicated().sum())

print("\n========== COLUMN NAMES ==========")

print(df.columns.tolist())

print("\n========== MISSING VALUES ==========")

print(df.isna().sum())

print("\n========== COURIER DISTRIBUTION ==========")

print(df["courier"].value_counts())

# Inspect courier-wise statuses and descriptions

summary = df.groupby(
    ["courier", "status", "description"],
    dropna=False
).size().reset_index(name="count")

summary = summary.sort_values(
    ["courier", "count"],
    ascending=[True, False]
)

print("\n========== COURIER WISE STATUSES ==========")

for courier, group in summary.groupby("courier"):

    print("\n==========", courier, "==========")

    print(group.to_string(index=False))

# Inspect missing statuses

missing_status = df[
    df["status"].isna()
    | df["status"].fillna("").str.strip().eq("")
].copy()

print("\n========== MISSING STATUS RECORDS ==========")

print("Total missing statuses:", len(missing_status))

print("\nCourier-wise missing statuses:")

print(missing_status["courier"].value_counts())

print("\nDescriptions of missing statuses:")

print(
    missing_status.groupby(
        ["courier", "description"],
        dropna=False
    ).size().reset_index(name="count").to_string(index=False)
)

# Inspect missing locations

missing_location = df[
    df["location"].isna()
    | df["location"].fillna("").str.strip().eq("")
].copy()

print("\n========== MISSING LOCATION RECORDS ==========")

print("Total missing locations:", len(missing_location))

print(missing_location["courier"].value_counts())

print("\nMissing locations by status:")

print(missing_location["status"].value_counts(dropna=False))

# Inspect timestamp formats

print("\n========== TIMESTAMP SAMPLES ==========")

for courier, group in df.groupby("courier"):

    print("\n==========", courier, "==========")

    print(
        group[
            ["scan_time", "received_at"]
        ].drop_duplicates().head(15).to_string(index=False)
    )

# Identify possible logical duplicates

duplicate_columns = [
    "courier",
    "awb",
    "status",
    "description",
    "scan_time",
    "location"
]

logical_duplicates = df[
    df.duplicated(
        subset=duplicate_columns,
        keep=False
    )
].copy()

logical_duplicates = logical_duplicates.sort_values(
    ["courier", "awb", "scan_time"]
)

print("\n========== POTENTIAL LOGICAL DUPLICATES ==========")

print(
    "Records involved in logical duplicates:",
    len(logical_duplicates)
)

print(
    "Potential redundant records:",
    df.duplicated(subset=duplicate_columns).sum()
)

print("\nSample logical duplicates:")

print(logical_duplicates.head(20).to_string(index=False))

# Save inspection results

summary.to_csv(
    OUTPUT / "webhook_status_inspection.csv",
    index=False
)

missing_status.to_csv(
    OUTPUT / "webhook_missing_status.csv",
    index=False
)

missing_location.to_csv(
    OUTPUT / "webhook_missing_location.csv",
    index=False
)

logical_duplicates.to_csv(
    OUTPUT / "webhook_logical_duplicates.csv",
    index=False
)

print("\nWebhook inspection completed.")
