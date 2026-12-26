
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

api = pd.read_csv(
    OUTPUT / "deduplicated_api_events.csv",
    dtype={
        "awb": str,
        "api_event_id": str,
        "scan_code": str,
        "event_city": str
    },
    low_memory=False
)

webhook = pd.read_csv(
    OUTPUT / "normalized_webhook_events.csv",
    dtype={
        "awb": str,
        "event_id": str
    },
    low_memory=False
)

master = pd.read_csv(
    OUTPUT / "normalized_master_shipments.csv",
    dtype={
        "awb": str,
        "shipment_id": str
    },
    low_memory=False
)

keys = ["courier", "awb"]

# Standardize timestamps

def parse_timestamp(series):

    return pd.to_datetime(
        series,
        format="mixed",
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")


for column in [
    "event_timestamp",
    "fetched_at",
    "first_fetched_at",
    "last_fetched_at"
]:

    api[column] = parse_timestamp(api[column])


for column in [
    "event_timestamp",
    "received_at"
]:

    webhook[column] = parse_timestamp(
        webhook[column]
    )

# Normalize descriptions and locations

def prepare_matching_columns(df):

    df = df.copy()

    df["normalized_description"] = (
        df["description"]
        .fillna("")
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    df["normalized_location"] = (
        df["location"]
        .fillna("")
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    df["matching_timestamp"] = (
        df["event_timestamp"]
    )

    precision_mask = df["courier"].isin(
        [
            "BlueKite Express",
            "Ranger Logistics"
        ]
    )

    df.loc[
        precision_mask,
        "matching_timestamp"
    ] = df.loc[
        precision_mask,
        "event_timestamp"
    ].dt.floor("s")

    return df


api = prepare_matching_columns(api)
webhook = prepare_matching_columns(webhook)

# Validate source identifiers

assert api["api_event_id"].notna().all()
assert webhook["event_id"].notna().all()

assert api["api_event_id"].is_unique
assert webhook["event_id"].is_unique

assert not master.duplicated(
    subset=keys
).any()

# Define matching keys

matching_keys = [
    "courier",
    "awb",
    "event_type",
    "matching_timestamp",
    "normalized_description"
]

# Exclude invalid records from automatic matching

def valid_matching_records(df):

    return (
        df["matching_timestamp"].notna()
        & df["courier"].notna()
        & df["courier"].ne("UNKNOWN")
        & df["awb"].notna()
        & df["awb"].ne("")
        & df["event_type"].notna()
        & df["event_type"].ne("UNKNOWN")
        & df["normalized_description"].ne("")
    )


api_valid = api.loc[
    valid_matching_records(api)
].copy()

webhook_valid = webhook.loc[
    valid_matching_records(webhook)
].copy()

# Prepare API matching candidates

api_candidates = api_valid[
    matching_keys + [
        "api_event_id",
        "event_timestamp",
        "normalized_location",
        "attempt_classification"
    ]
].rename(columns={
    "event_timestamp": "api_timestamp",
    "normalized_location": "api_location",
    "attempt_classification": "api_attempt"
})

# Prepare webhook matching candidates

webhook_candidates = webhook_valid[
    matching_keys + [
        "event_id",
        "event_timestamp",
        "normalized_location",
        "attempt_classification"
    ]
].rename(columns={
    "event_id": "webhook_event_id",
    "event_timestamp": "webhook_timestamp",
    "normalized_location": "webhook_location",
    "attempt_classification": "webhook_attempt"
})

# Recalculate matching candidates using final API IDs

candidates = api_candidates.merge(
    webhook_candidates,
    on=matching_keys,
    how="inner"
)

candidates["timestamp_difference_seconds"] = (
    candidates["api_timestamp"]
    - candidates["webhook_timestamp"]
).dt.total_seconds().abs()

# Identify location conflicts

candidates["location_conflict"] = (
    candidates["api_location"].ne("")
    & candidates["webhook_location"].ne("")
    & candidates["api_location"].ne(
        candidates["webhook_location"]
    )
)

# Identify attempt classification conflicts

candidates["attempt_conflict"] = (
    candidates["api_attempt"]
    .fillna("")
    .ne(
        candidates["webhook_attempt"].fillna("")
    )
)

# Check matching ambiguity

candidates["api_candidate_count"] = (
    candidates.groupby("api_event_id")[
        "webhook_event_id"
    ].transform("nunique")
)

candidates["webhook_candidate_count"] = (
    candidates.groupby("webhook_event_id")[
        "api_event_id"
    ].transform("nunique")
)

candidates["ambiguous_match"] = (
    candidates["api_candidate_count"].gt(1)
    | candidates["webhook_candidate_count"].gt(1)
)

# Confirm only safe one-to-one matches

safe_mask = (
    ~candidates["location_conflict"]
    & ~candidates["attempt_conflict"]
    & ~candidates["ambiguous_match"]
    & candidates["timestamp_difference_seconds"].lt(1)
)

matched = candidates.loc[safe_mask].copy()

rejected = candidates.loc[~safe_mask].copy()

assert matched["api_event_id"].is_unique
assert matched["webhook_event_id"].is_unique

# Separate matched and unmatched records

matched_api_ids = set(
    matched["api_event_id"]
)

matched_webhook_ids = set(
    matched["webhook_event_id"]
)

api_only = api.loc[
    ~api["api_event_id"].isin(matched_api_ids)
].copy()

webhook_only = webhook.loc[
    ~webhook["event_id"].isin(
        matched_webhook_ids
    )
].copy()

# Create indexed source records

api_index = api.set_index(
    "api_event_id",
    drop=False
)

webhook_index = webhook.set_index(
    "event_id",
    drop=False
)

# Helper functions

def get_value(row, column):

    if row is None:
        return pd.NA

    return row.get(column, pd.NA)


def available(value):

    return (
        pd.notna(value)
        and str(value).strip() != ""
    )


def earliest_timestamp(*values):

    valid = [
        value
        for value in values
        if pd.notna(value)
    ]

    return min(valid) if valid else pd.NaT


# Create unified tracking event

def build_event(api_row=None, webhook_row=None):

    if api_row is not None:

        primary = api_row

    else:

        primary = webhook_row

    if api_row is not None and webhook_row is not None:

        source = "BOTH"

    elif api_row is not None:

        source = "PULL_API"

    else:

        source = "WEBHOOK"

    api_timestamp = get_value(
        api_row,
        "event_timestamp"
    )

    webhook_timestamp = get_value(
        webhook_row,
        "event_timestamp"
    )

    # Prefer API timestamp to retain milliseconds

    event_timestamp = (
        api_timestamp
        if pd.notna(api_timestamp)
        else webhook_timestamp
    )

    api_location = get_value(
        api_row,
        "location"
    )

    webhook_location = get_value(
        webhook_row,
        "location"
    )

    location_recovered = False

    if available(api_location):

        location = api_location

        location_source = (
            "BOTH"
            if available(webhook_location)
            else "PULL_API"
        )

    elif available(webhook_location):

        location = webhook_location
        location_source = "WEBHOOK"

    else:

        location = pd.NA
        location_source = "MISSING"

    if source == "BOTH":

        location_recovered = (
            available(api_location)
            != available(webhook_location)
        )

    first_fetched_at = get_value(
        api_row,
        "first_fetched_at"
    )

    last_fetched_at = get_value(
        api_row,
        "last_fetched_at"
    )

    received_at = get_value(
        webhook_row,
        "received_at"
    )

    first_available_at = earliest_timestamp(
        first_fetched_at,
        received_at
    )

    difference = None

    if source == "BOTH":

        difference = abs(
            (
                api_timestamp
                - webhook_timestamp
            ).total_seconds()
        )

    return {

        "courier": primary["courier"],

        "awb": primary["awb"],

        "event_type": primary["event_type"],

        "attempt_classification": (
            primary["attempt_classification"]
        ),

        "description": primary["description"],

        "normalized_description": (
            primary["normalized_description"]
        ),

        "event_timestamp": event_timestamp,

        "matching_timestamp": (
            primary["matching_timestamp"]
        ),

        "api_event_timestamp": api_timestamp,

        "webhook_event_timestamp": webhook_timestamp,

        "timestamp_difference_seconds": difference,

        "location": location,

        "location_source": location_source,

        "location_recovered": location_recovered,

        "api_location": api_location,

        "webhook_location": webhook_location,

        "event_city": get_value(
            api_row,
            "event_city"
        ),

        "source": source,

        "api_event_id": get_value(
            api_row,
            "api_event_id"
        ),

        "webhook_event_id": get_value(
            webhook_row,
            "event_id"
        ),

        "api_raw_status": get_value(
            api_row,
            "raw_status"
        ),

        "webhook_original_status": get_value(
            webhook_row,
            "original_status"
        ),

        "webhook_recovered_status": get_value(
            webhook_row,
            "status"
        ),

        "webhook_status_recovered": get_value(
            webhook_row,
            "status_recovered"
        ),

        "scan_code": get_value(
            api_row,
            "scan_code"
        ),

        "api_raw_timestamp": get_value(
            api_row,
            "raw_timestamp"
        ),

        "webhook_raw_timestamp": get_value(
            webhook_row,
            "raw_timestamp"
        ),

        "first_fetched_at": first_fetched_at,

        "last_fetched_at": last_fetched_at,

        "received_at": received_at,

        "first_available_at": first_available_at,

        "api_response_ids": get_value(
            api_row,
            "source_response_ids"
        ),

        "api_response_count": get_value(
            api_row,
            "api_response_count"
        ),

        "api_duplicates_removed": get_value(
            api_row,
            "duplicate_records_removed"
        ),

        "webhook_duplicates_removed": get_value(
            webhook_row,
            "duplicate_records_removed"
        ),

        "webhook_delay_category": get_value(
            webhook_row,
            "delay_category"
        )
    }


# Consolidate matched events

events = []

for row in matched.itertuples(index=False):

    api_row = api_index.loc[
        row.api_event_id
    ]

    webhook_row = webhook_index.loc[
        row.webhook_event_id
    ]

    events.append(
        build_event(api_row, webhook_row)
    )

# Preserve API-only events

for _, row in api_only.iterrows():

    events.append(
        build_event(api_row=row)
    )

# Preserve webhook-only events

for _, row in webhook_only.iterrows():

    events.append(
        build_event(webhook_row=row)
    )

consolidated = pd.DataFrame(events)

# Attach master shipment identifiers

master_lookup = master[
    [
        "courier",
        "awb",
        "shipment_id"
    ]
].copy()

consolidated = consolidated.merge(
    master_lookup,
    on=keys,
    how="left",
    validate="many_to_one",
    indicator="master_match"
)

consolidated["master_available"] = (
    consolidated["master_match"].eq("both")
)

consolidated["orphan_tracking"] = (
    ~consolidated["master_available"]
)

consolidated = consolidated.drop(
    columns=["master_match"]
)

# Standardize final timestamp columns

timestamp_columns = [
    "event_timestamp",
    "matching_timestamp",
    "api_event_timestamp",
    "webhook_event_timestamp",
    "first_fetched_at",
    "last_fetched_at",
    "received_at",
    "first_available_at"
]

for column in timestamp_columns:

    consolidated[column] = parse_timestamp(
        consolidated[column]
    )

# Check information availability timing

consolidated["availability_delay_seconds"] = (
    consolidated["first_available_at"]
    - consolidated["event_timestamp"]
).dt.total_seconds()

consolidated["availability_before_event"] = (
    consolidated["availability_delay_seconds"].lt(0)
)

consolidated["missing_location"] = (
    consolidated["location"].isna()
    | consolidated["location"]
        .fillna("")
        .str.strip()
        .eq("")
)

# Sort chronological tracking history

consolidated = consolidated.sort_values(
    [
        "courier",
        "awb",
        "event_timestamp",
        "first_available_at",
        "source",
        "api_event_id",
        "webhook_event_id"
    ]
).reset_index(drop=True)

consolidated.insert(
    0,
    "tracking_event_id",
    [
        f"TRK{i:06d}"
        for i in range(
            1,
            len(consolidated) + 1
        )
    ]
)

# Create quality audit datasets

orphan_events = consolidated[
    consolidated["orphan_tracking"]
].copy()

missing_locations = consolidated[
    consolidated["missing_location"]
].copy()

recovered_locations = consolidated[
    consolidated["location_recovered"]
].copy()

availability_issues = consolidated[
    consolidated["availability_before_event"]
].copy()

# Source coverage summary

source_summary = pd.crosstab(
    consolidated["courier"],
    consolidated["source"]
)

# Validate original event ID accounting

original_api_ids = set(
    api["api_event_id"]
)

original_webhook_ids = set(
    webhook["event_id"]
)

final_api_ids = consolidated[
    "api_event_id"
].dropna()

final_webhook_ids = consolidated[
    "webhook_event_id"
].dropna()

api_ids_preserved = (
    original_api_ids
    == set(final_api_ids)
)

webhook_ids_preserved = (
    original_webhook_ids
    == set(final_webhook_ids)
)

# Validate shipment coverage

original_keys = set(
    pd.concat(
        [
            api[keys],
            webhook[keys]
        ],
        ignore_index=True
    )
    .drop_duplicates()
    .itertuples(index=False, name=None)
)

final_keys = set(
    consolidated[keys]
    .drop_duplicates()
    .itertuples(index=False, name=None)
)

master_keys = set(
    master[keys]
    .drop_duplicates()
    .itertuples(index=False, name=None)
)

covered_master_keys = (
    master_keys.intersection(final_keys)
)

expected_count = (
    len(api)
    + len(webhook)
    - len(matched)
)

# Check remaining potential duplicate signatures

remaining_signature_duplicates = (
    consolidated.duplicated(
        subset=[
            "courier",
            "awb",
            "event_type",
            "matching_timestamp",
            "normalized_description"
        ],
        keep=False
    )
)

remaining_duplicate_candidates = consolidated[
    remaining_signature_duplicates
].copy()

# Print report

print("========== INPUT SUMMARY ==========")

print("API events:", len(api))
print("Webhook events:", len(webhook))

print(
    "Combined input records:",
    len(api) + len(webhook)
)

print("Master shipments:", len(master))

print("\n========== MATCHING RESULTS ==========")

print("Candidate pairs:", len(candidates))
print("Confirmed one-to-one matches:", len(matched))
print("Rejected candidate pairs:", len(rejected))

print(
    "Location conflicts:",
    candidates["location_conflict"].sum()
)

print(
    "Attempt classification conflicts:",
    candidates["attempt_conflict"].sum()
)

print(
    "Ambiguous candidate pairs:",
    candidates["ambiguous_match"].sum()
)

print(
    "Exact timestamp matches:",
    matched["timestamp_difference_seconds"].eq(0).sum()
)

print(
    "Sub-second matches:",
    matched["timestamp_difference_seconds"].gt(0).sum()
)

print("\n========== CONSOLIDATED SOURCE DISTRIBUTION ==========")

print(consolidated["source"].value_counts())

print(
    "\nFinal consolidated events:",
    len(consolidated)
)

print(
    "Cross-source duplicate copies eliminated:",
    len(matched)
)

print(
    "Cross-source record reduction percentage:",
    round(
        len(matched)
        / (len(api) + len(webhook))
        * 100,
        2
    )
)

print("\n========== COURIER-WISE SOURCE DISTRIBUTION ==========")

print(source_summary.to_string())

print("\n========== MASTER SHIPMENT COVERAGE ==========")

print("Total unique tracking keys:", len(final_keys))

print(
    "Master shipment keys covered:",
    len(covered_master_keys)
)

print(
    "Master shipment keys without tracking:",
    len(master_keys - final_keys)
)

print(
    "Master coverage percentage:",
    round(
        len(covered_master_keys)
        / len(master_keys)
        * 100,
        2
    )
)

print(
    "Orphan tracking shipment keys:",
    len(final_keys - master_keys)
)

print("Orphan tracking events:", len(orphan_events))

print("\n========== LOCATION QUALITY ==========")

print(
    "Locations recovered:",
    len(recovered_locations)
)

print(
    "Remaining missing locations:",
    len(missing_locations)
)

print("\nMissing locations by event type:")

print(
    missing_locations["event_type"]
    .value_counts()
)

print("\n========== EVENT AVAILABILITY ==========")

print(
    "Missing first available timestamps:",
    consolidated["first_available_at"]
    .isna().sum()
)

print(
    "Availability before event timestamp:",
    len(availability_issues)
)

print("\nAvailability delay in seconds:")

print(
    consolidated["availability_delay_seconds"]
    .describe()
)

print("\n========== FINAL EVENT DISTRIBUTION ==========")

print(
    consolidated["event_type"]
    .value_counts()
)

print("\n========== REMAINING DUPLICATE CANDIDATES ==========")

print(
    "Records sharing a matching signature:",
    len(remaining_duplicate_candidates)
)

print("\n========== FINAL VALIDATION ==========")

print("All API event IDs preserved:", api_ids_preserved)

print(
    "All webhook event IDs preserved:",
    webhook_ids_preserved
)

print(
    "Repeated API event IDs:",
    final_api_ids.duplicated().sum()
)

print(
    "Repeated webhook event IDs:",
    final_webhook_ids.duplicated().sum()
)

print(
    "Unique consolidated event IDs:",
    consolidated["tracking_event_id"].is_unique
)

print(
    "All shipment keys preserved:",
    original_keys == final_keys
)

print(
    "Record count reconciliation:",
    len(consolidated) == expected_count
)

print(
    "Invalid consolidated timestamps:",
    consolidated["event_timestamp"].isna().sum()
)

# Mandatory validation

assert api_ids_preserved
assert webhook_ids_preserved
assert final_api_ids.is_unique
assert final_webhook_ids.is_unique
assert original_keys == final_keys

assert consolidated[
    "tracking_event_id"
].is_unique

assert len(consolidated) == expected_count

# Save final consolidated tracking dataset

consolidated.to_csv(
    OUTPUT / "consolidated_tracking_events.csv",
    index=False
)

matched.to_csv(
    OUTPUT / "confirmed_cross_source_matches.csv",
    index=False
)

rejected.to_csv(
    OUTPUT / "rejected_cross_source_matches.csv",
    index=False
)

orphan_events.to_csv(
    OUTPUT / "consolidated_orphan_events.csv",
    index=False
)

missing_locations.to_csv(
    OUTPUT / "consolidated_missing_locations.csv",
    index=False
)

recovered_locations.to_csv(
    OUTPUT / "consolidated_recovered_locations.csv",
    index=False
)

availability_issues.to_csv(
    OUTPUT / "tracking_availability_issues.csv",
    index=False
)

remaining_duplicate_candidates.to_csv(
    OUTPUT / "remaining_tracking_duplicate_candidates.csv",
    index=False
)

source_summary.to_csv(
    OUTPUT / "consolidated_source_summary.csv"
)

print("\nCross-source consolidation completed.")
