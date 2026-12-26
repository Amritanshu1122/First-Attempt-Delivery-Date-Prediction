
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

df = pd.read_csv(
    OUTPUT / "cleaned_webhook_events.csv",
    dtype={"awb": str, "event_id": str}
)

original_count = len(df)

# Parse standardized timestamps

df["event_timestamp"] = pd.to_datetime(
    df["event_timestamp"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

df["received_at"] = pd.to_datetime(
    df["received_at"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

# Define logical duplicate criteria

duplicate_columns = [
    "courier",
    "awb",
    "event_type",
    "normalized_description",
    "event_timestamp",
    "location"
]

# Sort by earliest reception time

df = df.sort_values(
    [
        "courier",
        "awb",
        "event_timestamp",
        "received_at",
        "event_id"
    ],
    na_position="last"
).reset_index(drop=True)

# Only consider valid events for deduplication

valid_mask = (
    df["event_timestamp"].notna()
    & df["received_at"].notna()
    & df["courier"].ne("UNKNOWN")
    & df["event_type"].ne("UNKNOWN")
    & df["awb"].fillna("").ne("")
    & df["normalized_description"].fillna("").ne("")
)

valid = df.loc[valid_mask].copy()

# Identify duplicate groups

valid["duplicate_group_id"] = valid.groupby(
    duplicate_columns,
    dropna=False,
    sort=False
).ngroup()

valid["duplicate_group_size"] = valid.groupby(
    "duplicate_group_id"
)["event_id"].transform("size")

valid["retained_event_id"] = valid.groupby(
    "duplicate_group_id"
)["event_id"].transform("first")

# Identify redundant records

duplicate_mask = valid.duplicated(
    subset=duplicate_columns,
    keep="first"
)

removed = valid.loc[duplicate_mask].copy()

removed["removal_reason"] = "LOGICAL_DUPLICATE"

retained = valid.loc[~duplicate_mask].copy()

# Preserve records that could not be safely deduplicated

excluded = df.loc[~valid_mask].copy()

excluded["duplicate_group_size"] = 1
excluded["retained_event_id"] = excluded["event_id"]

# Combine retained and excluded records

cleaned = pd.concat(
    [retained, excluded],
    ignore_index=True
)

cleaned = cleaned.sort_values(
    [
        "courier",
        "awb",
        "event_timestamp",
        "received_at"
    ]
).reset_index(drop=True)

cleaned["duplicate_records_removed"] = (
    cleaned["duplicate_group_size"] - 1
)

# Validate remaining logical duplicates

remaining_duplicates = retained.duplicated(
    subset=duplicate_columns
).sum()

original_ids = set(df["event_id"])
retained_ids = set(cleaned["event_id"])
removed_ids = set(removed["event_id"])

# Validate shipment coverage

original_shipments = set(
    zip(df["courier"], df["awb"])
)

cleaned_shipments = set(
    zip(cleaned["courier"], cleaned["awb"])
)

print("========== DUPLICATE REMOVAL RESULTS ==========")

print("Original records:", original_count)

print(
    "Records eligible for deduplication:",
    len(valid)
)

print(
    "Records excluded from deduplication:",
    len(excluded)
)

print(
    "Records involved in duplicate groups:",
    valid["duplicate_group_size"].gt(1).sum()
)

print(
    "Duplicate groups:",
    valid.loc[
        valid["duplicate_group_size"] > 1,
        "duplicate_group_id"
    ].nunique()
)

print("Redundant records removed:", len(removed))
print("Final records:", len(cleaned))

print(
    "Percentage of records removed:",
    round(len(removed) / original_count * 100, 2)
)

print("\n========== VALIDATION ==========")

print(
    "Record count reconciled:",
    original_count == len(cleaned) + len(removed)
)

print(
    "All original event IDs accounted for:",
    original_ids == retained_ids.union(removed_ids)
)

print(
    "Overlap between retained and removed IDs:",
    len(retained_ids.intersection(removed_ids))
)

print(
    "Remaining eligible logical duplicates:",
    remaining_duplicates
)

print(
    "Repeated event IDs:",
    cleaned["event_id"].duplicated().sum()
)

print(
    "Original unique shipment keys:",
    len(original_shipments)
)

print(
    "Final unique shipment keys:",
    len(cleaned_shipments)
)

print(
    "Shipment keys lost:",
    len(original_shipments - cleaned_shipments)
)

print("\n========== COURIER-WISE REMOVAL ==========")

print(removed["courier"].value_counts())

print("\n========== EVENT-WISE REMOVAL ==========")

print(removed["event_type"].value_counts())

print("\n========== BEFORE VS AFTER ==========")

comparison = pd.DataFrame({
    "before": df["event_type"].value_counts(),
    "after": cleaned["event_type"].value_counts()
}).fillna(0).astype(int)

comparison["removed"] = (
    comparison["before"] - comparison["after"]
)

print(comparison.to_string())

print("\n========== SAMPLE REMOVED RECORDS ==========")

print(
    removed[
        [
            "event_id",
            "retained_event_id",
            "courier",
            "awb",
            "event_type",
            "event_timestamp",
            "received_at",
            "removal_reason"
        ]
    ].head(20).to_string(index=False)
)

# Final safety checks

assert original_count == len(cleaned) + len(removed)
assert original_ids == retained_ids.union(removed_ids)
assert not retained_ids.intersection(removed_ids)
assert original_shipments == cleaned_shipments
assert remaining_duplicates == 0
assert cleaned["event_id"].is_unique

# Save output files

cleaned.to_csv(
    OUTPUT / "deduplicated_webhook_events.csv",
    index=False
)

removed.to_csv(
    OUTPUT / "removed_webhook_duplicates.csv",
    index=False
)

comparison.to_csv(
    OUTPUT / "webhook_deduplication_summary.csv"
)

print("\nWebhook duplicate removal completed.")
