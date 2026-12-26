
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

tracking = pd.read_csv(
    OUTPUT / "timestamp_recovered_tracking_events.csv",
    dtype={
        "awb": str,
        "shipment_id": str,
        "tracking_event_id": str,
        "api_event_id": str,
        "webhook_event_id": str,
        "api_response_ids": str,
        "scan_code": str
    },
    low_memory=False
)

original_count = len(tracking)

# Parse timestamps

def parse_timestamp(series):

    return pd.to_datetime(
        series,
        format="mixed",
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")


timestamp_columns = [
    "event_timestamp",
    "matching_timestamp",
    "original_event_timestamp",
    "api_event_timestamp",
    "webhook_event_timestamp",
    "first_fetched_at",
    "last_fetched_at",
    "received_at",
    "first_available_at"
]

for column in timestamp_columns:

    tracking[column] = parse_timestamp(
        tracking[column]
    )

# Helper functions

def normalize(value):

    if pd.isna(value):

        return ""

    return " ".join(
        str(value).lower().strip().split()
    )


def combine_values(*values):

    result = set()

    for value in values:

        if pd.notna(value):

            for item in str(value).split("|"):

                item = item.strip()

                if item:

                    result.add(item)

    return "|".join(sorted(result)) if result else pd.NA


def earliest(*values):

    valid = [
        value for value in values
        if pd.notna(value)
    ]

    return min(valid) if valid else pd.NaT


def latest(*values):

    valid = [
        value for value in values
        if pd.notna(value)
    ]

    return max(valid) if valid else pd.NaT


def collect_ids(series):

    result = []

    for value in series.dropna():

        result.extend(
            str(value).split("|")
        )

    return result


# Validate input IDs

assert tracking["tracking_event_id"].is_unique

original_tracking_ids = set(
    tracking["tracking_event_id"]
)

original_api_ids = set(
    collect_ids(tracking["api_event_id"])
)

original_webhook_ids = set(
    collect_ids(tracking["webhook_event_id"])
)

original_keys = set(
    tracking[
        ["courier", "awb"]
    ].itertuples(index=False, name=None)
)

# Initialize provenance columns

tracking["all_api_event_ids"] = (
    tracking["api_event_id"].astype("string")
)

tracking["all_webhook_event_ids"] = (
    tracking["webhook_event_id"].astype("string")
)

tracking["all_tracking_event_ids"] = (
    tracking["tracking_event_id"].astype("string")
)

tracking["post_recovery_merged"] = False

tracking["merged_recovered_event_id"] = (
    pd.Series(
        pd.NA,
        index=tracking.index,
        dtype="string"
    )
)

tracking["recovered_api_original_timestamp"] = (
    pd.Series(
        pd.NaT,
        index=tracking.index,
        dtype=tracking["event_timestamp"].dtype
    )
)

tracking["recovered_api_raw_timestamp"] = (
    pd.Series(
        pd.NA,
        index=tracking.index,
        dtype="string"
    )
)

tracking["recovered_api_corrected_timestamp"] = (
    pd.Series(
        pd.NaT,
        index=tracking.index,
        dtype=tracking["event_timestamp"].dtype
    )
)

tracking["merged_recovery_method"] = (
    pd.Series(
        pd.NA,
        index=tracking.index,
        dtype="string"
    )
)

tracking["api_timestamp_recovery_inferred"] = False

# Convert columns used for combined metadata

tracking["api_response_ids"] = (
    tracking["api_response_ids"].astype("string")
)

# Identify recovered events

recovered = tracking.loc[
    tracking["timestamp_recovery_status"].eq(
        "RECOVERED"
    )
].copy()

id_lookup = pd.Series(
    tracking.index,
    index=tracking["tracking_event_id"]
).to_dict()

reference_counts = (
    recovered["recovery_reference_event_id"]
    .value_counts()
)

removed_indices = []
merge_audit = []
rejected_pairs = []

# Validate and consolidate recovered pairs

for index, row in recovered.iterrows():

    reference_id = row[
        "recovery_reference_event_id"
    ]

    reasons = []

    if pd.isna(reference_id):

        reasons.append("MISSING_REFERENCE_ID")

    elif reference_id not in id_lookup:

        reasons.append("REFERENCE_NOT_FOUND")

    elif reference_id == row["tracking_event_id"]:

        reasons.append("SELF_REFERENCE")

    elif reference_counts.get(reference_id, 0) > 1:

        reasons.append("SHARED_REFERENCE")

    if reasons:

        rejected_pairs.append({
            "recovered_tracking_event_id":
                row["tracking_event_id"],
            "reference_tracking_event_id":
                reference_id,
            "reason": "|".join(reasons)
        })

        continue

    reference_index = id_lookup[reference_id]

    reference = tracking.loc[
        reference_index
    ].copy()

    # Validate matching shipment and event

    for column in [
        "courier",
        "awb",
        "event_type",
        "attempt_classification"
    ]:

        if normalize(row[column]) != normalize(
            reference[column]
        ):

            reasons.append(
                column.upper() + "_CONFLICT"
            )

    if (
        normalize(row["description"]) == ""
        or normalize(row["description"])
        != normalize(reference["description"])
    ):

        reasons.append("DESCRIPTION_CONFLICT")

    # Validate matching timestamp

    if (
        pd.isna(row["matching_timestamp"])
        or pd.isna(reference["matching_timestamp"])
        or row["matching_timestamp"]
        != reference["matching_timestamp"]
    ):

        reasons.append("TIMESTAMP_CONFLICT")

    # Validate location

    row_location = normalize(row["location"])

    reference_location = normalize(
        reference["location"]
    )

    if (
        row_location
        and reference_location
        and row_location != reference_location
    ):

        reasons.append("LOCATION_CONFLICT")

    # Validate source provenance

    if row["source"] != "PULL_API":

        reasons.append("UNEXPECTED_RECOVERED_SOURCE")

    if pd.isna(row["api_event_id"]):

        reasons.append("MISSING_API_ID")

    if reference["source"] not in [
        "BOTH",
        "WEBHOOK"
    ]:

        reasons.append("INVALID_REFERENCE_SOURCE")

    if pd.isna(reference["webhook_event_id"]):

        reasons.append("MISSING_WEBHOOK_ID")

    if reference["timestamp_recovery_status"] != "NOT_REQUIRED":

        reasons.append("REFERENCE_NOT_INDEPENDENT")

    if pd.isna(reference["event_timestamp"]):

        reasons.append("INVALID_REFERENCE_TIMESTAMP")

    if (
        pd.notna(row["scan_code"])
        and pd.notna(reference["scan_code"])
        and normalize(row["scan_code"])
        != normalize(reference["scan_code"])
    ):

        reasons.append("SCAN_CODE_CONFLICT")

    if reasons:

        rejected_pairs.append({
            "recovered_tracking_event_id":
                row["tracking_event_id"],
            "reference_tracking_event_id":
                reference_id,
            "reason": "|".join(reasons)
        })

        continue

    # Keep independently observed reference
    # timestamp as canonical event timestamp

    canonical_timestamp = reference[
        "event_timestamp"
    ]

    combined_first_available = earliest(
        row["first_available_at"],
        reference["first_available_at"]
    )

    if (
        pd.isna(combined_first_available)
        or combined_first_available
        < canonical_timestamp
    ):

        rejected_pairs.append({
            "recovered_tracking_event_id":
                row["tracking_event_id"],
            "reference_tracking_event_id":
                reference_id,
            "reason":
                "INVALID_COMBINED_AVAILABILITY"
        })

        continue

    # Preserve all original source IDs

    combined_api_ids = combine_values(
        row["all_api_event_ids"],
        reference["all_api_event_ids"]
    )

    combined_webhook_ids = combine_values(
        row["all_webhook_event_ids"],
        reference["all_webhook_event_ids"]
    )

    combined_tracking_ids = combine_values(
        row["all_tracking_event_ids"],
        reference["all_tracking_event_ids"]
    )

    combined_response_ids = combine_values(
        row["api_response_ids"],
        reference["api_response_ids"]
    )

    tracking.at[
        reference_index,
        "all_api_event_ids"
    ] = combined_api_ids

    tracking.at[
        reference_index,
        "all_webhook_event_ids"
    ] = combined_webhook_ids

    tracking.at[
        reference_index,
        "all_tracking_event_ids"
    ] = combined_tracking_ids

    tracking.at[
        reference_index,
        "api_response_ids"
    ] = combined_response_ids

    if pd.notna(combined_response_ids):

        tracking.at[
            reference_index,
            "api_response_count"
        ] = len(
            combined_response_ids.split("|")
        )

    # Populate missing primary API metadata

    if pd.isna(reference["api_event_id"]):

        api_metadata_columns = [
            "api_event_id",
            "api_raw_status",
            "api_raw_timestamp",
            "api_location",
            "scan_code",
            "event_city"
        ]

        for column in api_metadata_columns:

            if column in tracking.columns:

                tracking.at[
                    reference_index,
                    column
                ] = row[column]

        tracking.at[
            reference_index,
            "api_event_timestamp"
        ] = row["event_timestamp"]

        tracking.at[
            reference_index,
            "api_timestamp_recovery_inferred"
        ] = True

    # Preserve recovery history

    tracking.at[
        reference_index,
        "post_recovery_merged"
    ] = True

    tracking.at[
        reference_index,
        "merged_recovered_event_id"
    ] = row["tracking_event_id"]

    tracking.at[
        reference_index,
        "recovered_api_original_timestamp"
    ] = row["original_event_timestamp"]

    if pd.notna(row["api_raw_timestamp"]):

        tracking.at[
            reference_index,
            "recovered_api_raw_timestamp"
        ] = str(row["api_raw_timestamp"])

    tracking.at[
        reference_index,
        "recovered_api_corrected_timestamp"
    ] = row["event_timestamp"]

    tracking.at[
        reference_index,
        "merged_recovery_method"
    ] = row["timestamp_recovery_method"]

    # Combine API fetch history

    tracking.at[
        reference_index,
        "first_fetched_at"
    ] = earliest(
        row["first_fetched_at"],
        reference["first_fetched_at"]
    )

    tracking.at[
        reference_index,
        "last_fetched_at"
    ] = latest(
        row["last_fetched_at"],
        reference["last_fetched_at"]
    )

    tracking.at[
        reference_index,
        "first_available_at"
    ] = combined_first_available

    # Combine prior API duplicate counts

    duplicate_counts = pd.to_numeric(
        pd.Series([
            row.get("api_duplicates_removed", 0),
            reference.get("api_duplicates_removed", 0)
        ]),
        errors="coerce"
    ).fillna(0)

    tracking.at[
        reference_index,
        "api_duplicates_removed"
    ] = int(duplicate_counts.sum())

    # Preserve location information

    if not reference_location and row_location:

        tracking.at[
            reference_index,
            "location"
        ] = row["location"]

        tracking.at[
            reference_index,
            "location_recovered"
        ] = True

    # Update source

    tracking.at[
        reference_index,
        "source"
    ] = "BOTH"

    tracking.at[
        reference_index,
        "timestamp_usable"
    ] = True

    # Record merge audit

    merge_audit.append({
        "removed_tracking_event_id":
            row["tracking_event_id"],

        "retained_tracking_event_id":
            reference_id,

        "courier": row["courier"],

        "awb": row["awb"],

        "event_type": row["event_type"],

        "reference_original_source":
            reference["source"],

        "final_source": "BOTH",

        "recovered_api_event_id":
            row["api_event_id"],

        "all_api_event_ids":
            combined_api_ids,

        "all_webhook_event_ids":
            combined_webhook_ids,

        "original_invalid_timestamp":
            row["original_event_timestamp"],

        "recovered_timestamp":
            row["event_timestamp"],

        "retained_event_timestamp":
            canonical_timestamp,

        "recovery_method":
            row["timestamp_recovery_method"],

        "first_available_at":
            combined_first_available
    })

    removed_indices.append(index)

# Preserve rejected recovery records
# but exclude them from time-based analysis

rejected_ids = {
    record["recovered_tracking_event_id"]
    for record in rejected_pairs
}

rejected_mask = tracking[
    "tracking_event_id"
].isin(rejected_ids)

tracking.loc[
    rejected_mask,
    "timestamp_usable"
] = False

tracking.loc[
    rejected_mask,
    "timestamp_recovery_status"
] = "MERGE_REJECTED"

tracking.loc[
    rejected_mask,
    "event_timestamp"
] = pd.NaT

tracking.loc[
    rejected_mask,
    "matching_timestamp"
] = pd.NaT

# Preserve removed records in audit file

removed_records = tracking.loc[
    removed_indices
].copy()

# Remove redundant copies

final_tracking = tracking.drop(
    index=removed_indices
).copy()

# Recalculate normalized fields

final_tracking["normalized_description"] = (
    final_tracking["description"].map(normalize)
)

final_tracking["normalized_location"] = (
    final_tracking["location"].map(normalize)
)

final_tracking["missing_location"] = (
    final_tracking["normalized_location"].eq("")
)

# Update location source

api_location_present = (
    final_tracking["api_location"]
    .map(normalize)
    .ne("")
)

webhook_location_present = (
    final_tracking["webhook_location"]
    .map(normalize)
    .ne("")
)

final_tracking["location_source"] = "MISSING"

final_tracking.loc[
    api_location_present,
    "location_source"
] = "PULL_API"

final_tracking.loc[
    webhook_location_present,
    "location_source"
] = "WEBHOOK"

final_tracking.loc[
    api_location_present
    & webhook_location_present,
    "location_source"
] = "BOTH"

# Recalculate timestamp difference

final_tracking["timestamp_difference_seconds"] = (
    final_tracking["api_event_timestamp"]
    - final_tracking["webhook_event_timestamp"]
).dt.total_seconds().abs()

# Recalculate availability delays

final_tracking["availability_delay_seconds"] = (
    final_tracking["first_available_at"]
    - final_tracking["event_timestamp"]
).dt.total_seconds()

final_tracking["availability_delay_days"] = (
    final_tracking["availability_delay_seconds"]
    / 86400
)

final_tracking["availability_before_event"] = (
    final_tracking["availability_delay_seconds"].lt(0)
)

# Sort final tracking events

final_tracking = final_tracking.sort_values(
    [
        "courier",
        "awb",
        "event_timestamp",
        "first_available_at",
        "tracking_event_id"
    ],
    na_position="last"
).reset_index(drop=True)

# Separate usable and unresolved records

usable = final_tracking.loc[
    final_tracking["timestamp_usable"].eq(True)
].copy()

unresolved = final_tracking.loc[
    ~final_tracking["timestamp_usable"].eq(True)
].copy()

# Check remaining duplicate signatures

duplicate_columns = [
    "courier",
    "awb",
    "event_type",
    "matching_timestamp",
    "normalized_description"
]

remaining_duplicates = usable.loc[
    usable.duplicated(
        subset=duplicate_columns,
        keep=False
    )
].copy()

# Validate all original IDs

final_api_ids = collect_ids(
    final_tracking["all_api_event_ids"]
)

final_webhook_ids = collect_ids(
    final_tracking["all_webhook_event_ids"]
)

final_tracking_ids = collect_ids(
    final_tracking["all_tracking_event_ids"]
)

final_keys = set(
    final_tracking[
        ["courier", "awb"]
    ].itertuples(index=False, name=None)
)

api_ids_preserved = (
    original_api_ids == set(final_api_ids)
)

webhook_ids_preserved = (
    original_webhook_ids == set(final_webhook_ids)
)

tracking_ids_preserved = (
    original_tracking_ids == set(final_tracking_ids)
)

repeated_api_ids = (
    len(final_api_ids)
    - len(set(final_api_ids))
)

repeated_webhook_ids = (
    len(final_webhook_ids)
    - len(set(final_webhook_ids))
)

repeated_tracking_ids = (
    len(final_tracking_ids)
    - len(set(final_tracking_ids))
)

record_count_valid = (
    len(final_tracking)
    == original_count - len(removed_records)
)

# Prepare audit tables

merge_audit = pd.DataFrame(merge_audit)

rejected_pairs = pd.DataFrame(
    rejected_pairs,
    columns=[
        "recovered_tracking_event_id",
        "reference_tracking_event_id",
        "reason"
    ]
)

source_summary = pd.crosstab(
    final_tracking["courier"],
    final_tracking["source"]
)

# Print report

print("========== INPUT SUMMARY ==========")

print("Original tracking records:", original_count)
print("Recovered merge candidates:", len(recovered))

print("\n========== MERGE RESULTS ==========")

print("Successfully merged pairs:", len(merge_audit))
print("Rejected pairs:", len(rejected_pairs))
print("Redundant copies removed:", len(removed_records))
print("Final tracking records:", len(final_tracking))

print("\n========== REFERENCE SOURCE DISTRIBUTION ==========")

if not merge_audit.empty:

    print(
        merge_audit[
            "reference_original_source"
        ].value_counts()
    )

print("\n========== FINAL SOURCE DISTRIBUTION ==========")

print(final_tracking["source"].value_counts())

print("\nCourier-wise distribution:")

print(source_summary.to_string())

print("\n========== MERGE EXAMPLES ==========")

print(
    merge_audit.head(15).to_string(index=False)
)

print("\n========== REJECTED MERGES ==========")

print(
    rejected_pairs.head(20).to_string(index=False)
)

print("\n========== TIMESTAMP QUALITY ==========")

print("Usable timestamps:", len(usable))
print("Unresolved timestamps:", len(unresolved))

print(
    "Remaining historical working timestamps:",
    final_tracking["event_timestamp"]
    .dt.year.isin([1970, 2025]).sum()
)

print(
    "Remaining duplicate signature records:",
    len(remaining_duplicates)
)

print(
    "Negative availability delays:",
    final_tracking["availability_before_event"].sum()
)

print("\n========== FINAL AVAILABILITY STATISTICS ==========")

print(
    usable["availability_delay_days"]
    .describe(
        percentiles=[
            0.5,
            0.9,
            0.95,
            0.99
        ]
    )
)

print("\n========== FINAL VALIDATION ==========")

print("All original API IDs preserved:", api_ids_preserved)

print(
    "All original webhook IDs preserved:",
    webhook_ids_preserved
)

print(
    "All original tracking IDs preserved:",
    tracking_ids_preserved
)

print("Repeated API IDs:", repeated_api_ids)

print("Repeated webhook IDs:", repeated_webhook_ids)

print("Repeated tracking IDs:", repeated_tracking_ids)

print(
    "All shipment keys preserved:",
    original_keys == final_keys
)

print(
    "Unique final tracking event IDs:",
    final_tracking["tracking_event_id"].is_unique
)

print(
    "Record count reconciliation:",
    record_count_valid
)

print(
    "All recovery candidates accounted for:",
    len(recovered)
    == len(merge_audit) + len(rejected_pairs)
)

# Mandatory validation checks

assert api_ids_preserved
assert webhook_ids_preserved
assert tracking_ids_preserved

assert repeated_api_ids == 0
assert repeated_webhook_ids == 0
assert repeated_tracking_ids == 0

assert original_keys == final_keys
assert record_count_valid

assert final_tracking[
    "tracking_event_id"
].is_unique

assert len(recovered) == (
    len(merge_audit) + len(rejected_pairs)
)

assert usable["event_timestamp"].notna().all()

assert not final_tracking[
    "availability_before_event"
].any()

# Save output files

final_tracking.to_csv(
    OUTPUT / "post_recovery_tracking_events.csv",
    index=False
)

usable.to_csv(
    OUTPUT / "usable_tracking_events.csv",
    index=False
)

unresolved.to_csv(
    OUTPUT / "quarantined_tracking_events.csv",
    index=False
)

removed_records.to_csv(
    OUTPUT / "removed_recovered_duplicates.csv",
    index=False
)

merge_audit.to_csv(
    OUTPUT / "recovered_event_merge_audit.csv",
    index=False
)

rejected_pairs.to_csv(
    OUTPUT / "rejected_recovery_merges.csv",
    index=False
)

remaining_duplicates.to_csv(
    OUTPUT / "remaining_post_recovery_duplicates.csv",
    index=False
)

source_summary.to_csv(
    OUTPUT / "post_recovery_source_summary.csv"
)

print("\nPost-recovery consolidation completed.")
