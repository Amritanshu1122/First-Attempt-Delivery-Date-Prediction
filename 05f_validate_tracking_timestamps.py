
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

tracking = pd.read_csv(
    OUTPUT / "consolidated_tracking_events.csv",
    dtype={
        "awb": str,
        "shipment_id": str,
        "scan_code": str,
        "api_event_id": str,
        "webhook_event_id": str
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

# Calculate availability delay

tracking["availability_delay_seconds"] = (
    tracking["first_available_at"]
    - tracking["event_timestamp"]
).dt.total_seconds()

tracking["availability_delay_days"] = (
    tracking["availability_delay_seconds"]
    / 86400
)

tracking["event_year"] = (
    tracking["event_timestamp"].dt.year
)

tracking["availability_year"] = (
    tracking["first_available_at"].dt.year
)

# Investigate master date ranges

master_date_columns = [
    "pickup_date",
    "first_attempt_date",
    "delivery_date"
]

for column in master_date_columns:

    master[column] = pd.to_datetime(
        master[column],
        format="%Y-%m-%d",
        errors="coerce"
    )

print("========== MASTER DATE RANGES ==========")

for column in master_date_columns:

    print("\nColumn:", column)
    print("Minimum:", master[column].min())
    print("Maximum:", master[column].max())
    print("Missing:", master[column].isna().sum())

# Derive observed master date range

all_master_dates = pd.concat(
    [
        master[column]
        for column in master_date_columns
    ],
    ignore_index=True
).dropna()

assert not all_master_dates.empty

master_min = all_master_dates.min()
master_max = all_master_dates.max()

# Broad screening window
# Not an official business SLA

lower_bound = (
    master_min - pd.Timedelta(days=30)
).tz_localize("Asia/Kolkata")

upper_bound = (
    master_max + pd.Timedelta(days=30)
).tz_localize("Asia/Kolkata")

print("\n========== SCREENING DATE RANGE ==========")

print("Observed master minimum:", master_min)
print("Observed master maximum:", master_max)
print("Screening lower bound:", lower_bound)
print("Screening upper bound:", upper_bound)

# Overall timestamp ranges

print("\n========== TRACKING TIMESTAMP RANGES ==========")

for column in timestamp_columns:

    print("\nColumn:", column)
    print("Minimum:", tracking[column].min())
    print("Maximum:", tracking[column].max())
    print("Missing:", tracking[column].isna().sum())

# Courier-wise timestamp ranges

courier_ranges = tracking.groupby(
    "courier"
).agg(
    total_events=("tracking_event_id", "count"),
    earliest_event=("event_timestamp", "min"),
    latest_event=("event_timestamp", "max"),
    earliest_available=("first_available_at", "min"),
    latest_available=("first_available_at", "max"),
    median_delay_days=("availability_delay_days", "median"),
    maximum_delay_days=("availability_delay_days", "max")
)

print("\n========== COURIER-WISE TIMESTAMP RANGES ==========")

print(courier_ranges.to_string())

# Year distribution

print("\n========== EVENT YEAR DISTRIBUTION ==========")

print(
    pd.crosstab(
        tracking["courier"],
        tracking["event_year"]
    ).to_string()
)

print("\n========== AVAILABILITY YEAR DISTRIBUTION ==========")

print(
    pd.crosstab(
        tracking["courier"],
        tracking["availability_year"]
    ).to_string()
)

# Identify abnormal timestamp ranges

tracking["event_outside_date_range"] = (
    tracking["event_timestamp"].lt(lower_bound)
    | tracking["event_timestamp"].gt(upper_bound)
)

tracking["availability_outside_date_range"] = (
    tracking["first_available_at"].lt(lower_bound)
    | tracking["first_available_at"].gt(upper_bound)
)

tracking["invalid_timestamp"] = (
    tracking["event_timestamp"].isna()
    | tracking["first_available_at"].isna()
)

tracking["negative_availability_delay"] = (
    tracking["availability_delay_seconds"].lt(0)
)

tracking["delay_above_7_days"] = (
    tracking["availability_delay_days"].gt(7)
)

tracking["delay_above_30_days"] = (
    tracking["availability_delay_days"].gt(30)
)

tracking["delay_above_365_days"] = (
    tracking["availability_delay_days"].gt(365)
)

# Delay distribution

print("\n========== AVAILABILITY DELAY DISTRIBUTION ==========")

for days in [1, 3, 7, 14, 30, 90, 365]:

    count = (
        tracking["availability_delay_days"]
        .gt(days)
        .sum()
    )

    print(
        f"Events with delay above {days} days:",
        count
    )

print("\nDelay statistics in days:")

print(
    tracking["availability_delay_days"]
    .describe(
        percentiles=[
            0.5,
            0.9,
            0.95,
            0.99,
            0.999
        ]
    )
)

# Identify source-specific abnormal timestamps

source_time_columns = [
    "api_event_timestamp",
    "webhook_event_timestamp",
    "first_fetched_at",
    "last_fetched_at",
    "received_at"
]

source_flags = []

for column in source_time_columns:

    flag = column + "_outside_range"

    tracking[flag] = (
        tracking[column].notna()
        & (
            tracking[column].lt(lower_bound)
            | tracking[column].gt(upper_bound)
        )
    )

    source_flags.append(flag)

tracking["source_timestamp_outside_range"] = (
    tracking[source_flags].any(axis=1)
)

print("\n========== SOURCE TIMESTAMP QUALITY ==========")

for flag in source_flags:

    print(flag + ":", tracking[flag].sum())

# Attach master dates for chronology checks

master_lookup = master[
    [
        "courier",
        "awb",
        "pickup_date",
        "first_attempt_date",
        "delivery_date"
    ]
].copy()

tracking = tracking.merge(
    master_lookup,
    on=["courier", "awb"],
    how="left",
    validate="many_to_one"
)

tracking["event_date"] = (
    tracking["event_timestamp"]
    .dt.tz_localize(None)
    .dt.normalize()
)

tracking["days_from_master_pickup"] = (
    tracking["event_date"]
    - tracking["pickup_date"]
).dt.days

# Check events expected after pickup

post_pickup_events = [
    "HUB_ARRIVAL",
    "HUB_DEPARTURE",
    "BAG_DISPATCHED",
    "BAG_RECEIVED",
    "BAGGED",
    "OUT_FOR_DELIVERY",
    "DELIVERY_EXCEPTION",
    "DELIVERED"
]

tracking["post_pickup_event_before_pickup"] = (
    tracking["event_type"].isin(post_pickup_events)
    & tracking["pickup_date"].notna()
    & tracking["days_from_master_pickup"].lt(0)
)

tracking["pickup_date_conflict"] = (
    tracking["event_type"].eq("PICKED_UP")
    & tracking["pickup_date"].notna()
    & tracking["days_from_master_pickup"].ne(0)
)

tracking["delivery_date_conflict"] = (
    tracking["event_type"].eq("DELIVERED")
    & tracking["delivery_date"].notna()
    & tracking["event_date"].ne(
        tracking["delivery_date"]
    )
)

print("\n========== MASTER CHRONOLOGY CHECK ==========")

print(
    "Post-pickup events before master pickup:",
    tracking[
        "post_pickup_event_before_pickup"
    ].sum()
)

print(
    "Pickup date conflicts:",
    tracking["pickup_date_conflict"].sum()
)

print(
    "Delivery date conflicts:",
    tracking["delivery_date_conflict"].sum()
)

# Create investigation flags

tracking["temporal_outlier"] = (
    tracking["invalid_timestamp"]
    | tracking["event_outside_date_range"]
    | tracking["availability_outside_date_range"]
    | tracking["source_timestamp_outside_range"]
    | tracking["negative_availability_delay"]
    | tracking["delay_above_30_days"]
)

outliers = tracking[
    tracking["temporal_outlier"]
].copy()

long_delays = tracking[
    tracking["delay_above_7_days"]
].copy()

chronology_conflicts = tracking[
    tracking["post_pickup_event_before_pickup"]
    | tracking["pickup_date_conflict"]
    | tracking["delivery_date_conflict"]
].copy()

print("\n========== TEMPORAL OUTLIER SUMMARY ==========")

print("Total temporal outliers:", len(outliers))

print(
    "Event timestamps outside range:",
    tracking["event_outside_date_range"].sum()
)

print(
    "Availability timestamps outside range:",
    tracking["availability_outside_date_range"].sum()
)

print(
    "Source timestamps outside range:",
    tracking["source_timestamp_outside_range"].sum()
)

print(
    "Invalid timestamps:",
    tracking["invalid_timestamp"].sum()
)

print(
    "Negative availability delays:",
    tracking["negative_availability_delay"].sum()
)

print(
    "Unique affected shipment keys:",
    len(
        outliers[
            ["courier", "awb"]
        ].drop_duplicates()
    )
)

print("\nOutliers by courier:")

print(outliers["courier"].value_counts())

print("\nOutliers by source:")

print(outliers["source"].value_counts())

print("\nOutliers by event type:")

print(outliers["event_type"].value_counts())

# Inspect original raw timestamp values

inspection_columns = [
    "tracking_event_id",
    "courier",
    "awb",
    "event_type",
    "source",
    "api_event_id",
    "webhook_event_id",
    "api_raw_timestamp",
    "webhook_raw_timestamp",
    "event_timestamp",
    "first_fetched_at",
    "received_at",
    "first_available_at",
    "availability_delay_days",
    "pickup_date",
    "delivery_date"
]

print("\n========== TOP 20 LARGEST DELAYS ==========")

largest_delays = tracking.sort_values(
    "availability_delay_days",
    ascending=False
).head(20)

print(
    largest_delays[
        inspection_columns
    ].to_string(index=False)
)

print("\n========== TEMPORAL OUTLIER EXAMPLES ==========")

print(
    outliers.sort_values(
        "availability_delay_days",
        ascending=False
    )[inspection_columns]
    .head(20)
    .to_string(index=False)
)

# Trace suspicious records to parsed API source

api = pd.read_csv(
    OUTPUT / "deduplicated_api_events.csv",
    dtype={
        "awb": str,
        "api_event_id": str,
        "scan_code": str
    },
    low_memory=False
)

api_trace = api[
    api["api_event_id"].isin(
        outliers["api_event_id"].dropna()
    )
].copy()

print("\n========== ORIGINAL API TIMESTAMP TRACE ==========")

print("Affected API event records:", len(api_trace))

api_trace_columns = [
    "api_event_id",
    "response_id",
    "courier",
    "awb",
    "event_type",
    "raw_timestamp",
    "event_timestamp",
    "raw_fetched_at",
    "fetched_at"
]

print(
    api_trace[api_trace_columns]
    .head(20)
    .to_string(index=False)
)

# Trace suspicious records to webhook source

webhook = pd.read_csv(
    OUTPUT / "normalized_webhook_events.csv",
    dtype={
        "awb": str,
        "event_id": str
    },
    low_memory=False
)

webhook_trace = webhook[
    webhook["event_id"].isin(
        outliers["webhook_event_id"].dropna()
    )
].copy()

print("\n========== ORIGINAL WEBHOOK TIMESTAMP TRACE ==========")

print(
    "Affected webhook event records:",
    len(webhook_trace)
)

webhook_trace_columns = [
    "event_id",
    "courier",
    "awb",
    "event_type",
    "raw_timestamp",
    "event_timestamp",
    "raw_received_at",
    "received_at"
]

print(
    webhook_trace[webhook_trace_columns]
    .head(20)
    .to_string(index=False)
)

# Save investigation outputs

outliers.to_csv(
    OUTPUT / "tracking_temporal_outliers.csv",
    index=False
)

long_delays.to_csv(
    OUTPUT / "tracking_long_availability_delays.csv",
    index=False
)

chronology_conflicts.to_csv(
    OUTPUT / "tracking_master_date_conflicts.csv",
    index=False
)

courier_ranges.to_csv(
    OUTPUT / "courier_timestamp_ranges.csv"
)

api_trace.to_csv(
    OUTPUT / "temporal_outlier_api_trace.csv",
    index=False
)

webhook_trace.to_csv(
    OUTPUT / "temporal_outlier_webhook_trace.csv",
    index=False
)

largest_delays.to_csv(
    OUTPUT / "largest_tracking_delays.csv",
    index=False
)

print("\n========== FINAL VALIDATION ==========")

print("Original tracking records:", original_count)
print("Records after investigation:", len(tracking))

print(
    "All tracking records preserved:",
    original_count == len(tracking)
)

print(
    "Unique tracking event IDs:",
    tracking["tracking_event_id"].is_unique
)

print("Permanent timestamp corrections: 0")
print("Permanent records removed: 0")

assert original_count == len(tracking)
assert tracking["tracking_event_id"].is_unique

print("\nTemporal outlier investigation completed.")
