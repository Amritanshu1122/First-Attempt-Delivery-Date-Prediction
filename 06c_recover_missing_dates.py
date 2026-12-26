
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

master = pd.read_csv(
    OUTPUT / "date_corrected_master_shipments.csv",
    dtype={"shipment_id": str, "awb": str},
    low_memory=False
)

validation = pd.read_csv(
    OUTPUT / "shipment_chronology_validation.csv",
    dtype={"shipment_id": str, "awb": str},
    low_memory=False
)

original_count = len(master)

keys = ["shipment_id", "courier", "awb"]

assert master["shipment_id"].is_unique
assert validation["shipment_id"].is_unique

assert set(master["shipment_id"]) == set(
    validation["shipment_id"]
)

# Parse master dates

date_columns = [
    "pickup_date",
    "first_attempt_date",
    "delivery_date"
]

for column in date_columns:

    master[column] = pd.to_datetime(
        master[column],
        format="%Y-%m-%d",
        errors="coerce"
    )

# Select required validation columns

validation_columns = keys + [
    "tracking_pickup_date",
    "tracking_delivery_date",
    "pickup_timestamp",
    "pickup_source",
    "pickup_tracking_event_id",
    "pickup_comparison",
    "pickup_difference_days",
    "pickup_assessment",
    "scheduled_on_master_date",
    "failed_between_pickup_dates",
    "possible_explanation",
    "pickup_first_available_at",
    "pickup_availability_delay_minutes",
    "status_validation",
    "has_pickup_event",
    "has_ofd_event",
    "has_delivered_event",
    "usable_tracking_event_count",
    "quarantined_event_count",
    "post_events_before_tracking_pickup",
    "master_attempt_before_tracking_pickup",
    "master_delivery_before_tracking_pickup",
    "pickup_before_order",
    "delivery_before_tracking_pickup"
]

master = master.merge(
    validation[validation_columns],
    on=keys,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert master["_merge"].eq("both").all()

master = master.drop(columns="_merge")

# Parse tracking dates

for column in [
    "tracking_pickup_date",
    "tracking_delivery_date"
]:

    master[column] = pd.to_datetime(
        master[column],
        format="%Y-%m-%d",
        errors="coerce"
    )

# Parse tracking timestamps

for column in [
    "pickup_timestamp",
    "pickup_first_available_at"
]:

    master[column] = pd.to_datetime(
        master[column],
        format="mixed",
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

# Preserve master pickup information

master["recorded_master_pickup_date"] = (
    master["pickup_date"].copy()
)

master["recorded_master_pickup_time"] = (
    master["pickup_time"].copy()
)

original_missing_pickups = int(
    master["pickup_date"].isna().sum()
)

original_missing_deliveries = int(
    master["delivery_date"].isna().sum()
)

original_missing_attempts = int(
    master["first_attempt_date"].isna().sum()
)

# Parse master pickup time

def parse_time(value):

    if pd.isna(value):

        return None

    value = str(value).strip()

    formats = [
        "%H:%M:%S",
        "%H:%M",
        "%H:%M:%S.%f",
        "%I:%M %p",
        "%I:%M:%S %p"
    ]

    for fmt in formats:

        try:

            return pd.to_datetime(
                value,
                format=fmt
            ).time()

        except (ValueError, TypeError):

            continue

    return None


# Build master pickup datetime

master_datetime_values = []
master_time_parse_failures = []

for _, row in master.iterrows():

    pickup_date = row["pickup_date"]
    raw_time = row["pickup_time"]

    parsed_time = parse_time(raw_time)

    parse_failed = (
        pd.notna(raw_time)
        and parsed_time is None
    )

    master_time_parse_failures.append(
        parse_failed
    )

    if (
        pd.isna(pickup_date)
        or parsed_time is None
    ):

        master_datetime_values.append(
            pd.NaT
        )

        continue

    combined = pd.Timestamp.combine(
        pickup_date.date(),
        parsed_time
    ).tz_localize("Asia/Kolkata")

    master_datetime_values.append(
        combined
    )

master["recorded_master_pickup_datetime"] = (
    pd.to_datetime(
        master_datetime_values,
        utc=True
    ).tz_convert("Asia/Kolkata")
)

master["master_pickup_time_parse_failed"] = (
    master_time_parse_failures
)

# Initialize final pickup columns

master["actual_pickup_date"] = (
    pd.Series(
        pd.NaT,
        index=master.index,
        dtype="datetime64[ns]"
    )
)

master["actual_pickup_datetime"] = (
    pd.Series(
        pd.NaT,
        index=master.index,
        dtype="datetime64[ns, Asia/Kolkata]"
    )
)

master["actual_pickup_date_source"] = (
    "UNRESOLVED"
)

master["actual_pickup_datetime_source"] = (
    "UNRESOLVED"
)

master["pickup_confidence"] = "UNRESOLVED"

master["pickup_resolution_status"] = (
    "UNRESOLVED"
)

master["pickup_date_recovered"] = False

master["pickup_date_conflict_treated"] = False

master["pickup_uncertainty_flag"] = False

master["pickup_time_missing"] = False

master["pickup_evidence_conflict"] = False

# Recover and reconcile pickup information

for index, row in master.iterrows():

    master_date = row["pickup_date"]

    tracking_date = row[
        "tracking_pickup_date"
    ]

    tracking_datetime = row[
        "pickup_timestamp"
    ]

    master_datetime = row[
        "recorded_master_pickup_datetime"
    ]

    first_attempt = row[
        "first_attempt_date"
    ]

    delivery_date = row[
        "delivery_date"
    ]

    comparison = row[
        "pickup_comparison"
    ]

    # Check tracking evidence validity

    tracking_valid = (
        pd.notna(tracking_date)
        and pd.notna(tracking_datetime)
    )

    if tracking_valid:

        if (
            pd.notna(first_attempt)
            and tracking_date > first_attempt
        ):

            tracking_valid = False

        if (
            pd.notna(delivery_date)
            and tracking_date > delivery_date
        ):

            tracking_valid = False

        if row[
            "post_events_before_tracking_pickup"
        ] > 0:

            tracking_valid = False

        if row["pickup_before_order"]:

            tracking_valid = False

        if row[
            "delivery_before_tracking_pickup"
        ]:

            tracking_valid = False

    # Flag contradictory tracking evidence

    if (
        pd.notna(tracking_date)
        and not tracking_valid
    ):

        master.at[
            index,
            "pickup_evidence_conflict"
        ] = True

        master.at[
            index,
            "pickup_uncertainty_flag"
        ] = True

        master.at[
            index,
            "pickup_resolution_status"
        ] = "TRACKING_EVIDENCE_REJECTED"

        continue

    # Prefer valid observed tracking pickup

    if tracking_valid:

        master.at[
            index,
            "actual_pickup_date"
        ] = tracking_date

        master.at[
            index,
            "actual_pickup_datetime"
        ] = tracking_datetime

        master.at[
            index,
            "actual_pickup_date_source"
        ] = "TRACKING"

        master.at[
            index,
            "actual_pickup_datetime_source"
        ] = "TRACKING"

        # Matching master and tracking dates

        if comparison == "MATCH":

            master.at[
                index,
                "pickup_confidence"
            ] = "HIGH"

            master.at[
                index,
                "pickup_resolution_status"
            ] = "CONSISTENT"

        # Missing master pickup date

        elif pd.isna(master_date):

            master.at[
                index,
                "pickup_date_recovered"
            ] = True

            master.at[
                index,
                "pickup_confidence"
            ] = "MEDIUM"

            master.at[
                index,
                "pickup_resolution_status"
            ] = "RECOVERED_FROM_TRACKING"

        # Conflicting master and tracking dates

        else:

            master.at[
                index,
                "pickup_date_conflict_treated"
            ] = True

            if row[
                "failed_between_pickup_dates"
            ]:

                master.at[
                    index,
                    "pickup_confidence"
                ] = "HIGH"

                master.at[
                    index,
                    "pickup_resolution_status"
                ] = "PICKUP_FAILURE_SUPPORTED"

            else:

                master.at[
                    index,
                    "pickup_confidence"
                ] = "MEDIUM"

                master.at[
                    index,
                    "pickup_uncertainty_flag"
                ] = True

                master.at[
                    index,
                    "pickup_resolution_status"
                ] = "CONFLICT_TRACKING_PREFERRED"

    # Use master-only fallback

    elif (
        pd.notna(master_date)
        and comparison
        == "NO_PICKUP_TRACKING_EVIDENCE"
    ):

        master.at[
            index,
            "actual_pickup_date"
        ] = master_date

        master.at[
            index,
            "actual_pickup_date_source"
        ] = "MASTER_FALLBACK"

        master.at[
            index,
            "pickup_confidence"
        ] = "LOW"

        master.at[
            index,
            "pickup_uncertainty_flag"
        ] = True

        master.at[
            index,
            "pickup_resolution_status"
        ] = "MASTER_ONLY_UNVERIFIED"

        if pd.notna(master_datetime):

            master.at[
                index,
                "actual_pickup_datetime"
            ] = master_datetime

            master.at[
                index,
                "actual_pickup_datetime_source"
            ] = "MASTER_FALLBACK"

    # Both dates missing or ambiguous

    else:

        master.at[
            index,
            "pickup_uncertainty_flag"
        ] = True

# Identify missing pickup timestamps

master["pickup_time_missing"] = (
    master["actual_pickup_datetime"].isna()
)

# Calculate pickup date difference

master["recorded_to_actual_pickup_days"] = (
    master["actual_pickup_date"]
    - master["recorded_master_pickup_date"]
).dt.days

# Prepare preliminary target durations
# These are not final validated labels

master["preliminary_attempt_days"] = (
    master["first_attempt_date"]
    - master["actual_pickup_date"]
).dt.days

master["master_based_attempt_days"] = (
    master["first_attempt_date"]
    - master["recorded_master_pickup_date"]
).dt.days

master["preliminary_delivery_days"] = (
    master["delivery_date"]
    - master["actual_pickup_date"]
).dt.days

# Extract pickup-time information

master["actual_pickup_hour"] = (
    master["actual_pickup_datetime"].dt.hour
)

master["actual_pickup_weekday"] = (
    master["actual_pickup_date"].dt.day_of_week
)

master["actual_pickup_month"] = (
    master["actual_pickup_date"].dt.month
)

master["actual_pickup_is_weekend"] = (
    master["actual_pickup_weekday"]
    .isin([5, 6])
    .astype("Int64")
)

master.loc[
    master["actual_pickup_date"].isna(),
    "actual_pickup_is_weekend"
] = pd.NA

# Verify previously conflicting statuses

master["duplicate_status_verified"] = (
    master["status_needs_verification"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
    & master["status_validation"]
    .eq("DELIVERED_SUPPORTED")
)

# Preserve incomplete tracking information

master["delivery_tracking_missing"] = (
    master["delivery_date"].notna()
    & ~master["has_delivered_event"].eq(True)
)

master["pickup_tracking_missing"] = (
    ~master["has_pickup_event"].eq(True)
)

master["ofd_tracking_missing"] = (
    ~master["has_ofd_event"].eq(True)
)

master["has_quarantined_tracking"] = (
    master["quarantined_event_count"].gt(0)
)

# Final chronology checks

master["actual_pickup_after_first_attempt"] = (
    master["actual_pickup_date"]
    .gt(master["first_attempt_date"])
)

master["actual_pickup_after_delivery"] = (
    master["actual_pickup_date"]
    .gt(master["delivery_date"])
)

master["negative_preliminary_attempt_days"] = (
    master["preliminary_attempt_days"].lt(0)
)

master["negative_preliminary_delivery_days"] = (
    master["preliminary_delivery_days"].lt(0)
)

chronology_flags = [
    "actual_pickup_after_first_attempt",
    "actual_pickup_after_delivery",
    "negative_preliminary_attempt_days",
    "negative_preliminary_delivery_days"
]

master["final_pickup_chronology_conflict"] = (
    master[chronology_flags].any(axis=1)
)

# Validate datetime and date consistency

datetime_dates = (
    master["actual_pickup_datetime"]
    .dt.tz_localize(None)
    .dt.normalize()
)

datetime_date_conflicts = (
    master["actual_pickup_datetime"].notna()
    & (
        datetime_dates
        != master["actual_pickup_date"]
    )
)

# Prepare audit datasets

recovered_pickups = master.loc[
    master["pickup_date_recovered"]
].copy()

treated_conflicts = master.loc[
    master["pickup_date_conflict_treated"]
].copy()

unresolved_pickups = master.loc[
    master["actual_pickup_date"].isna()
].copy()

master_fallback = master.loc[
    master["actual_pickup_date_source"]
    .eq("MASTER_FALLBACK")
].copy()

uncertain_pickups = master.loc[
    master["pickup_uncertainty_flag"]
].copy()

time_parse_failures = master.loc[
    master["master_pickup_time_parse_failed"]
].copy()

chronology_conflicts = master.loc[
    master["final_pickup_chronology_conflict"]
].copy()

audit_columns = [
    "shipment_id",
    "courier",
    "awb",
    "recorded_master_pickup_date",
    "recorded_master_pickup_time",
    "recorded_master_pickup_datetime",
    "tracking_pickup_date",
    "actual_pickup_date",
    "actual_pickup_datetime",
    "actual_pickup_date_source",
    "actual_pickup_datetime_source",
    "pickup_tracking_event_id",
    "pickup_source",
    "pickup_comparison",
    "pickup_resolution_status",
    "pickup_confidence",
    "pickup_uncertainty_flag",
    "pickup_date_recovered",
    "pickup_date_conflict_treated",
    "recorded_to_actual_pickup_days",
    "first_attempt_date",
    "delivery_date"
]

pickup_audit = master[
    audit_columns
].copy()

# Quality summary

quality_summary = pd.DataFrame([
    {
        "field": "pickup_date",
        "original_missing":
            original_missing_pickups,
        "final_missing":
            master["actual_pickup_date"]
            .isna().sum()
    },
    {
        "field": "pickup_datetime",
        "original_missing":
            master[
                "recorded_master_pickup_datetime"
            ].isna().sum(),
        "final_missing":
            master["actual_pickup_datetime"]
            .isna().sum()
    },
    {
        "field": "delivery_date",
        "original_missing":
            original_missing_deliveries,
        "final_missing":
            master["delivery_date"]
            .isna().sum()
    },
    {
        "field": "first_attempt_date",
        "original_missing":
            original_missing_attempts,
        "final_missing":
            master["first_attempt_date"]
            .isna().sum()
    }
])

quality_summary["final_completeness_pct"] = (
    (
        original_count
        - quality_summary["final_missing"]
    ) / original_count * 100
).round(2)

courier_summary = pd.crosstab(
    master["courier"],
    master["pickup_resolution_status"]
)

# Print report

print("========== INPUT SUMMARY ==========")

print("Original shipments:", original_count)
print("Original missing pickups:", original_missing_pickups)
print("Original missing deliveries:", original_missing_deliveries)
print("Original missing first attempts:", original_missing_attempts)

print("\n========== PICKUP RECOVERY RESULTS ==========")

print("Recovered missing pickup dates:", len(recovered_pickups))
print("Treated pickup conflicts:", len(treated_conflicts))
print("Master-only fallback pickups:", len(master_fallback))
print("Unresolved pickup dates:", len(unresolved_pickups))

print("\nPickup resolution status:")

print(
    master["pickup_resolution_status"]
    .value_counts()
    .to_string()
)

print("\n========== PICKUP CONFIDENCE ==========")

print(
    master["pickup_confidence"]
    .value_counts()
    .to_string()
)

print("\nPickup date sources:")

print(
    master["actual_pickup_date_source"]
    .value_counts()
    .to_string()
)

print("\nPickup datetime sources:")

print(
    master["actual_pickup_datetime_source"]
    .value_counts()
    .to_string()
)

print("\n========== PICKUP TIME QUALITY ==========")

print(
    "Master pickup time parsing failures:",
    len(time_parse_failures)
)

print(
    "Missing actual pickup datetimes:",
    master["actual_pickup_datetime"].isna().sum()
)

print(
    "Date and datetime inconsistencies:",
    datetime_date_conflicts.sum()
)

print("\nTime parsing failure examples:")

print(
    time_parse_failures[
        [
            "shipment_id",
            "recorded_master_pickup_date",
            "recorded_master_pickup_time"
        ]
    ].head(20).to_string(index=False)
)

print("\n========== RECOVERED PICKUP EXAMPLES ==========")

print(
    recovered_pickups[
        [
            "shipment_id",
            "courier",
            "actual_pickup_date",
            "actual_pickup_datetime",
            "pickup_tracking_event_id"
        ]
    ].head(15).to_string(index=False)
)

print("\n========== TREATED PICKUP CONFLICTS ==========")

print(
    treated_conflicts[
        [
            "shipment_id",
            "recorded_master_pickup_date",
            "actual_pickup_date",
            "recorded_to_actual_pickup_days",
            "pickup_resolution_status"
        ]
    ].head(15).to_string(index=False)
)

print("\n========== UNRESOLVED PICKUPS ==========")

print(
    unresolved_pickups[
        [
            "shipment_id",
            "courier",
            "awb",
            "pickup_comparison",
            "pickup_resolution_status"
        ]
    ].to_string(index=False)
)

print("\n========== COURIER-WISE RECOVERY ==========")

print(courier_summary.to_string())

print("\n========== STATUS VERIFICATION ==========")

print(
    "Previously conflicting statuses verified:",
    master["duplicate_status_verified"].sum()
)

print(
    "Master delivery present but tracking missing:",
    master["delivery_tracking_missing"].sum()
)

print("\n========== FINAL DATE QUALITY ==========")

print(
    quality_summary.to_string(index=False)
)

print("\n========== PRELIMINARY TARGET STATISTICS ==========")

print(
    master[
        [
            "master_based_attempt_days",
            "preliminary_attempt_days",
            "preliminary_delivery_days"
        ]
    ].describe().to_string()
)

print(
    "Shipments with pickup date and existing attempt date:",
    (
        master["actual_pickup_date"].notna()
        & master["first_attempt_date"].notna()
    ).sum()
)

print("\n========== FINAL CHRONOLOGY ==========")

for column in chronology_flags:

    print(column + ":", master[column].sum())

print(
    "Shipments with chronology conflicts:",
    len(chronology_conflicts)
)

print("\n========== FINAL VALIDATION ==========")

print("Original shipments:", original_count)
print("Final shipments:", len(master))

print(
    "Unique shipment IDs:",
    master["shipment_id"].is_unique
)

print(
    "Original master pickup dates preserved:",
    master["pickup_date"].equals(
        master["recorded_master_pickup_date"]
    )
)

print(
    "Original missing delivery count preserved:",
    master["delivery_date"].isna().sum()
    == original_missing_deliveries
)

print(
    "Original missing first attempt count preserved:",
    master["first_attempt_date"].isna().sum()
    == original_missing_attempts
)

print("Permanent shipment records removed: 0")

# Mandatory validations

assert len(master) == original_count
assert master["shipment_id"].is_unique

assert master["pickup_date"].equals(
    master["recorded_master_pickup_date"]
)

assert not datetime_date_conflicts.any()

assert master["delivery_date"].isna().sum() == (
    original_missing_deliveries
)

assert master["first_attempt_date"].isna().sum() == (
    original_missing_attempts
)

# Save output files

master.to_csv(
    OUTPUT / "final_shipment_master.csv",
    index=False
)

pickup_audit.to_csv(
    OUTPUT / "pickup_recovery_audit.csv",
    index=False
)

recovered_pickups.to_csv(
    OUTPUT / "recovered_missing_pickups.csv",
    index=False
)

treated_conflicts.to_csv(
    OUTPUT / "treated_pickup_conflicts.csv",
    index=False
)

unresolved_pickups.to_csv(
    OUTPUT / "unresolved_pickup_dates.csv",
    index=False
)

master_fallback.to_csv(
    OUTPUT / "master_fallback_pickups.csv",
    index=False
)

uncertain_pickups.to_csv(
    OUTPUT / "uncertain_pickup_records.csv",
    index=False
)

time_parse_failures.to_csv(
    OUTPUT / "pickup_time_parsing_failures.csv",
    index=False
)

chronology_conflicts.to_csv(
    OUTPUT / "final_pickup_chronology_conflicts.csv",
    index=False
)

quality_summary.to_csv(
    OUTPUT / "final_master_date_quality.csv",
    index=False
)

courier_summary.to_csv(
    OUTPUT / "courier_pickup_recovery_summary.csv"
)

print("\nMissing date recovery completed.")
