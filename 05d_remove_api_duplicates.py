
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

api = pd.read_csv(
    OUTPUT / "normalized_api_events.csv",
    dtype={
        "awb": str,
        "scan_code": str,
        "event_city": str
    },
    low_memory=False
)

original_count = len(api)

# Assign stable event IDs before sorting

api["api_event_id"] = [
    f"API{i:06d}"
    for i in range(1, len(api) + 1)
]

# Standardize timestamps

for column in ["event_timestamp", "fetched_at"]:

    api[column] = pd.to_datetime(
        api[column],
        format="mixed",
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

# Normalize description and location

api["normalized_description"] = (
    api["description"]
    .fillna("")
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

api["normalized_location"] = (
    api["location"]
    .fillna("")
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

# Define duplicate identification columns

duplicate_columns = [
    "courier",
    "awb",
    "event_type",
    "event_timestamp",
    "normalized_description",
    "normalized_location"
]

shipment_keys = ["courier", "awb"]

# Validate records before deduplication

valid_mask = (
    api["event_timestamp"].notna()
    & api["fetched_at"].notna()
    & api["awb"].notna()
    & api["awb"].ne("")
    & api["courier"].notna()
    & api["courier"].ne("UNKNOWN")
    & api["event_type"].notna()
    & api["event_type"].ne("UNKNOWN")
)

valid = api.loc[valid_mask].copy()
invalid = api.loc[~valid_mask].copy()

# Earliest fetched event comes first

valid = valid.sort_values(
    [
        "courier",
        "awb",
        "event_timestamp",
        "fetched_at",
        "response_id",
        "api_event_id"
    ]
)

# Create duplicate group identifiers

groups = valid.groupby(
    duplicate_columns,
    dropna=False,
    sort=False
)

valid["duplicate_group_id"] = groups.ngroup() + 1

valid["duplicate_group_size"] = groups[
    "api_event_id"
].transform("size")

valid["retained_api_event_id"] = groups[
    "api_event_id"
].transform("first")

valid["first_fetched_at"] = groups[
    "fetched_at"
].transform("min")

valid["last_fetched_at"] = groups[
    "fetched_at"
].transform("max")

valid["api_response_count"] = groups[
    "response_id"
].transform("nunique")

valid["duplicate_records_removed"] = (
    valid["duplicate_group_size"] - 1
)

# Preserve source response IDs for provenance

valid["source_response_ids"] = groups[
    "response_id"
].transform(
    lambda x: "|".join(
        str(i) for i in sorted(set(x))
    )
)

# Identify duplicate groups

duplicate_group_records = valid[
    valid["duplicate_group_size"] > 1
].copy()

# Retain earliest fetched record

duplicate_mask = valid.duplicated(
    subset=duplicate_columns,
    keep="first"
)

removed = valid.loc[duplicate_mask].copy()

retained = valid.loc[~duplicate_mask].copy()

removed["removal_reason"] = (
    "REPEATED_API_SNAPSHOT"
)

# Preserve records excluded from deduplication

invalid["duplicate_group_id"] = pd.NA
invalid["duplicate_group_size"] = 1

invalid["retained_api_event_id"] = (
    invalid["api_event_id"]
)

invalid["first_fetched_at"] = (
    invalid["fetched_at"]
)

invalid["last_fetched_at"] = (
    invalid["fetched_at"]
)

invalid["api_response_count"] = 1
invalid["duplicate_records_removed"] = 0

invalid["source_response_ids"] = (
    invalid["response_id"].astype(str)
)

# Combine retained and excluded records

final_api = pd.concat(
    [retained, invalid],
    ignore_index=True
)

final_api = final_api.sort_values(
    [
        "courier",
        "awb",
        "event_timestamp",
        "fetched_at"
    ]
).reset_index(drop=True)

# Create courier-wise summary

summary = api.groupby("courier").size().rename(
    "original_events"
).to_frame()

summary["removed_duplicates"] = (
    removed.groupby("courier").size()
    .reindex(summary.index, fill_value=0)
)

summary["retained_events"] = (
    final_api.groupby("courier").size()
    .reindex(summary.index, fill_value=0)
)

summary["duplicate_percentage"] = (
    summary["removed_duplicates"]
    / summary["original_events"]
    * 100
).round(2)

# Validate shipment coverage

original_keys = set(
    api[shipment_keys]
    .drop_duplicates()
    .itertuples(index=False, name=None)
)

final_keys = set(
    final_api[shipment_keys]
    .drop_duplicates()
    .itertuples(index=False, name=None)
)

lost_keys = original_keys - final_keys
new_keys = final_keys - original_keys

# Validate event ID accounting

original_ids = set(api["api_event_id"])
retained_ids = set(final_api["api_event_id"])
removed_ids = set(removed["api_event_id"])

all_records_accounted = (
    original_ids == retained_ids.union(removed_ids)
)

overlapping_ids = retained_ids.intersection(
    removed_ids
)

remaining_duplicates = retained.duplicated(
    subset=duplicate_columns
).sum()

# Validate earliest fetched record selection

earliest_fetch_retained = (
    retained["fetched_at"]
    == retained["first_fetched_at"]
).all()

# Validate duplicate provenance

retained_reference_valid = (
    removed["retained_api_event_id"]
    .isin(retained_ids)
    .all()
)

# Check whether scan codes or attempt classifications
# disagree within duplicate groups

scan_code_conflicts = (
    duplicate_group_records
    .groupby("duplicate_group_id")["scan_code"]
    .nunique()
    .gt(1)
    .sum()
)

attempt_conflicts = (
    duplicate_group_records
    .groupby("duplicate_group_id")[
        "attempt_classification"
    ]
    .nunique()
    .gt(1)
    .sum()
)

# Print investigation results

print("========== API DEDUPLICATION SUMMARY ==========")

print("Original API events:", original_count)

print(
    "Eligible events:",
    len(valid)
)

print(
    "Events excluded from deduplication:",
    len(invalid)
)

print(
    "Records involved in duplicate groups:",
    len(duplicate_group_records)
)

print(
    "Total duplicate groups:",
    duplicate_group_records[
        "duplicate_group_id"
    ].nunique()
)

print("Removed duplicate records:", len(removed))

print("Final API events:", len(final_api))

print(
    "Duplicate removal percentage:",
    round(len(removed) / original_count * 100, 2)
)

print("\n========== COURIER-WISE SUMMARY ==========")

print(summary.to_string())

print("\n========== SHIPMENT COVERAGE ==========")

print("Original shipment keys:", len(original_keys))
print("Final shipment keys:", len(final_keys))
print("Lost shipment keys:", len(lost_keys))
print("Unexpected new shipment keys:", len(new_keys))

print("\n========== DUPLICATE METADATA VALIDATION ==========")

print("Duplicate groups with scan code conflicts:",
      scan_code_conflicts)

print("Duplicate groups with attempt classification conflicts:",
      attempt_conflicts)

print("\n========== DUPLICATE REMOVAL EXAMPLES ==========")

print(
    removed[
        [
            "courier",
            "awb",
            "event_type",
            "event_timestamp",
            "api_event_id",
            "retained_api_event_id",
            "fetched_at",
            "first_fetched_at",
            "source_response_ids"
        ]
    ].head(20).to_string(index=False)
)

print("\n========== FINAL EVENT DISTRIBUTION ==========")

print(final_api["event_type"].value_counts())

print("\n========== FINAL VALIDATION ==========")

print(
    "All original records accounted for:",
    all_records_accounted
)

print(
    "Retained and removed ID overlap:",
    len(overlapping_ids)
)

print(
    "Remaining eligible duplicate records:",
    remaining_duplicates
)

print(
    "Repeated final API event IDs:",
    final_api["api_event_id"].duplicated().sum()
)

print(
    "Earliest fetched records retained:",
    earliest_fetch_retained
)

print(
    "Removed records linked to retained events:",
    retained_reference_valid
)

print(
    "Shipment coverage preserved:",
    original_keys == final_keys
)

print(
    "Record count reconciliation:",
    original_count == len(final_api) + len(removed)
)

# Stop if validation fails

assert all_records_accounted
assert len(overlapping_ids) == 0
assert remaining_duplicates == 0
assert final_api["api_event_id"].is_unique
assert earliest_fetch_retained
assert retained_reference_valid
assert original_keys == final_keys
assert original_count == len(final_api) + len(removed)

assert scan_code_conflicts == 0, (
    "Scan code conflicts require investigation"
)

assert attempt_conflicts == 0, (
    "Attempt classification conflicts require investigation"
)

# Save output files

final_api.to_csv(
    OUTPUT / "deduplicated_api_events.csv",
    index=False
)

removed.to_csv(
    OUTPUT / "removed_api_duplicates.csv",
    index=False
)

duplicate_group_records.to_csv(
    OUTPUT / "api_duplicate_groups_audit.csv",
    index=False
)

invalid.to_csv(
    OUTPUT / "api_deduplication_excluded_records.csv",
    index=False
)

summary.to_csv(
    OUTPUT / "api_deduplication_summary.csv"
)

print("\nAPI internal deduplication completed.")
