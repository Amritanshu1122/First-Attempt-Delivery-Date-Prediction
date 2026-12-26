
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

master = pd.read_csv(
    OUTPUT / "normalized_master_shipments.csv",
    dtype={
        "shipment_id": str,
        "awb": str
    },
    low_memory=False
)

tracking = pd.read_csv(
    OUTPUT / "usable_tracking_events.csv",
    dtype={
        "shipment_id": str,
        "awb": str,
        "tracking_event_id": str
    },
    low_memory=False
)

original_count = len(master)

keys = ["courier", "awb"]

assert master["shipment_id"].is_unique
assert not master.duplicated(keys).any()

# Preserve original master dates

date_columns = [
    "pickup_date",
    "first_attempt_date",
    "delivery_date"
]

for column in date_columns:

    master["original_" + column] = master[column]

    master[column] = pd.to_datetime(
        master[column],
        format="%Y-%m-%d",
        errors="coerce"
    )

# Establish screening date range

valid_pickups = master.loc[
    master["pickup_date"].dt.year.eq(2026),
    "pickup_date"
].dropna()

assert not valid_pickups.empty

lower_bound = (
    valid_pickups.min()
    - pd.Timedelta(days=30)
)

upper_bound = (
    valid_pickups.max()
    + pd.Timedelta(days=30)
)

# Parse valid tracking timestamps

tracking["event_timestamp"] = pd.to_datetime(
    tracking["event_timestamp"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

tracking["event_date"] = (
    tracking["event_timestamp"]
    .dt.tz_localize(None)
    .dt.normalize()
)

# Keep only usable tracking events

tracking = tracking.loc[
    tracking["timestamp_usable"].eq(True)
    & tracking["event_date"].notna()
    & tracking["event_date"].between(
        lower_bound,
        upper_bound
    )
].copy()

# Match tracking events to master shipments

tracking = tracking.merge(
    master[keys],
    on=keys,
    how="inner",
    validate="many_to_one"
)

# Identify invalid existing master dates

invalid_counts = {}

for column in date_columns:

    original_present = (
        master["original_" + column]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
    )

    invalid_mask = (
        original_present
        & (
            master[column].isna()
            | master[column].lt(lower_bound)
            | master[column].gt(upper_bound)
        )
    )

    master[column + "_invalid"] = invalid_mask

    invalid_counts[column] = int(
        invalid_mask.sum()
    )

    master[column + "_correction_status"] = (
        "NOT_REQUIRED"
    )

    master.loc[
        invalid_mask,
        column + "_correction_status"
    ] = "UNRESOLVED"

    master.loc[
        invalid_mask,
        column
    ] = pd.NaT

    master[column + "_corrected"] = False

    master[column + "_correction_method"] = (
        pd.Series(
            pd.NA,
            index=master.index,
            dtype="string"
        )
    )

    master[column + "_evidence_ids"] = (
        pd.Series(
            pd.NA,
            index=master.index,
            dtype="string"
        )
    )

# Build tracking event lookup

event_lookup = {
    key: group.copy()
    for key, group in tracking.groupby(
        ["courier", "awb", "event_type"]
    )
}

# Helper function for reliable date recovery

def get_candidates(row, event_type):

    key = (
        row["courier"],
        row["awb"],
        event_type
    )

    candidates = event_lookup.get(key)

    if candidates is None:

        return tracking.iloc[0:0].copy()

    return candidates.copy()


correction_audit = []

# Correct invalid pickup and delivery dates
# First attempt dates require separate definition

recovery_rules = {
    "pickup_date": "PICKED_UP",
    "delivery_date": "DELIVERED"
}

for column, event_type in recovery_rules.items():

    affected = master.loc[
        master[column + "_invalid"]
    ].copy()

    for index, row in affected.iterrows():

        candidates = get_candidates(
            row,
            event_type
        )

        pickup_date = master.at[
            index,
            "pickup_date"
        ]

        delivery_date = master.at[
            index,
            "delivery_date"
        ]

        first_attempt_date = master.at[
            index,
            "first_attempt_date"
        ]

        # Pickup cannot be after known delivery
        # or known first attempt

        if column == "pickup_date":

            if pd.notna(delivery_date):

                candidates = candidates.loc[
                    candidates["event_date"].le(
                        delivery_date
                    )
                ]

            if pd.notna(first_attempt_date):

                candidates = candidates.loc[
                    candidates["event_date"].le(
                        first_attempt_date
                    )
                ]

        # Delivery cannot be before known pickup
        # or known first attempt

        elif column == "delivery_date":

            if pd.notna(pickup_date):

                candidates = candidates.loc[
                    candidates["event_date"].ge(
                        pickup_date
                    )
                ]

            if pd.notna(first_attempt_date):

                candidates = candidates.loc[
                    candidates["event_date"].ge(
                        first_attempt_date
                    )
                ]

        unique_dates = sorted(
            candidates["event_date"]
            .dropna()
            .unique()
        )

        evidence_ids = "|".join(
            candidates["tracking_event_id"]
            .dropna()
            .astype(str)
            .unique()
        )

        corrected_date = pd.NaT

        status = "UNRESOLVED"

        # Recover only if all eligible evidence
        # supports one calendar date

        if len(unique_dates) == 1:

            corrected_date = pd.Timestamp(
                unique_dates[0]
            )

            status = "CORRECTED"

            master.at[
                index,
                column
            ] = corrected_date

            master.at[
                index,
                column + "_corrected"
            ] = True

            master.at[
                index,
                column + "_correction_method"
            ] = "UNIQUE_TRACKING_EVENT_DATE"

            master.at[
                index,
                column + "_evidence_ids"
            ] = evidence_ids

        elif len(unique_dates) > 1:

            status = "AMBIGUOUS"

        master.at[
            index,
            column + "_correction_status"
        ] = status

        correction_audit.append({
            "shipment_id":
                row["shipment_id"],

            "courier":
                row["courier"],

            "awb":
                row["awb"],

            "affected_column":
                column,

            "original_date":
                row["original_" + column],

            "corrected_date":
                corrected_date,

            "event_type":
                event_type,

            "candidate_event_count":
                len(candidates),

            "unique_candidate_dates":
                len(unique_dates),

            "candidate_dates":
                "|".join(
                    pd.Timestamp(date).strftime(
                        "%Y-%m-%d"
                    )
                    for date in unique_dates
                ),

            "evidence_tracking_ids":
                evidence_ids,

            "correction_status":
                status
        })

# Defer invalid first attempt date recovery

invalid_first_attempt = master.loc[
    master["first_attempt_date_invalid"]
].copy()

master.loc[
    master["first_attempt_date_invalid"],
    "first_attempt_date_correction_status"
] = "DEFERRED_TARGET_DEFINITION"

for _, row in invalid_first_attempt.iterrows():

    correction_audit.append({
        "shipment_id": row["shipment_id"],
        "courier": row["courier"],
        "awb": row["awb"],
        "affected_column": "first_attempt_date",
        "original_date":
            row["original_first_attempt_date"],
        "corrected_date": pd.NaT,
        "event_type": pd.NA,
        "candidate_event_count": 0,
        "unique_candidate_dates": 0,
        "candidate_dates": "",
        "evidence_tracking_ids": "",
        "correction_status":
            "DEFERRED_TARGET_DEFINITION"
    })

# Validate master date chronology

master["delivery_before_pickup"] = (
    master["delivery_date"]
    .lt(master["pickup_date"])
)

master["first_attempt_before_pickup"] = (
    master["first_attempt_date"]
    .lt(master["pickup_date"])
)

master["delivery_before_first_attempt"] = (
    master["delivery_date"]
    .lt(master["first_attempt_date"])
)

chronology_columns = [
    "delivery_before_pickup",
    "first_attempt_before_pickup",
    "delivery_before_first_attempt"
]

master["master_chronology_conflict"] = (
    master[chronology_columns]
    .any(axis=1)
)

chronology_conflicts = master.loc[
    master["master_chronology_conflict"]
].copy()

# Compare master dates with valid tracking dates

comparison_records = []

for _, row in master.iterrows():

    for column, event_type in recovery_rules.items():

        candidates = get_candidates(
            row,
            event_type
        )

        candidate_dates = sorted(
            candidates["event_date"]
            .dropna()
            .unique()
        )

        master_date = row[column]

        if pd.isna(master_date):

            comparison_status = "MASTER_DATE_MISSING"

        elif len(candidate_dates) == 0:

            comparison_status = "NO_TRACKING_EVIDENCE"

        elif len(candidate_dates) > 1:

            comparison_status = (
                "MULTIPLE_TRACKING_DATES"
            )

        elif pd.Timestamp(
            candidate_dates[0]
        ) == master_date:

            comparison_status = "MATCH"

        else:

            comparison_status = "DATE_CONFLICT"

        comparison_records.append({
            "shipment_id": row["shipment_id"],
            "courier": row["courier"],
            "awb": row["awb"],
            "date_column": column,
            "master_date": master_date,
            "tracking_dates": "|".join(
                pd.Timestamp(date).strftime(
                    "%Y-%m-%d"
                )
                for date in candidate_dates
            ),
            "tracking_event_count":
                len(candidates),
            "unique_tracking_dates":
                len(candidate_dates),
            "comparison_status":
                comparison_status
        })

comparison = pd.DataFrame(
    comparison_records
)

date_conflicts = comparison.loc[
    comparison["comparison_status"].isin([
        "DATE_CONFLICT",
        "MULTIPLE_TRACKING_DATES"
    ])
].copy()

# Prepare correction audit

audit_columns = [
    "shipment_id",
    "courier",
    "awb",
    "affected_column",
    "original_date",
    "corrected_date",
    "event_type",
    "candidate_event_count",
    "unique_candidate_dates",
    "candidate_dates",
    "evidence_tracking_ids",
    "correction_status"
]

correction_audit = pd.DataFrame(
    correction_audit,
    columns=audit_columns
)

corrected_records = correction_audit.loc[
    correction_audit[
        "correction_status"
    ].eq("CORRECTED")
].copy()

unresolved_records = correction_audit.loc[
    correction_audit[
        "correction_status"
    ].ne("CORRECTED")
].copy()

# Check missing values before and after

quality_summary = []

for column in date_columns:

    original_missing = (
        master["original_" + column]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    quality_summary.append({
        "column": column,
        "original_missing": int(original_missing),
        "invalid_existing_dates":
            invalid_counts[column],
        "corrected_dates": int(
            master[column + "_corrected"].sum()
        ),
        "final_missing": int(
            master[column].isna().sum()
        ),
        "remaining_outside_range": int(
            (
                master[column].lt(lower_bound)
                | master[column].gt(upper_bound)
            ).sum()
        )
    })

quality_summary = pd.DataFrame(
    quality_summary
)

comparison_summary = pd.crosstab(
    comparison["date_column"],
    comparison["comparison_status"]
)

# Validate that existing in-range dates
# were not overwritten

unchanged_valid_dates = True

for column in date_columns:

    original_dates = pd.to_datetime(
        master["original_" + column],
        format="%Y-%m-%d",
        errors="coerce"
    )

    valid_original = (
        original_dates.notna()
        & original_dates.between(
            lower_bound,
            upper_bound
        )
    )

    unchanged = (
        master.loc[valid_original, column]
        .eq(original_dates.loc[valid_original])
        .all()
    )

    unchanged_valid_dates = (
        unchanged_valid_dates and unchanged
    )

# Print report

print("========== INPUT SUMMARY ==========")

print("Master shipments:", original_count)
print("Usable matched tracking events:", len(tracking))
print("Screening lower bound:", lower_bound)
print("Screening upper bound:", upper_bound)

print("\n========== INVALID MASTER DATES ==========")

for column, count in invalid_counts.items():

    print(column + ":", count)

print("\n========== CORRECTION RESULTS ==========")

print("Affected date values:", len(correction_audit))
print("Successfully corrected:", len(corrected_records))
print("Unresolved or deferred:", len(unresolved_records))

print("\nCorrection audit:")

print(
    correction_audit.to_string(index=False)
)

print("\n========== MASTER DATE QUALITY ==========")

print(
    quality_summary.to_string(index=False)
)

print("\n========== MASTER CHRONOLOGY ==========")

for column in chronology_columns:

    print(column + ":", master[column].sum())

print(
    "Unique shipments with chronology conflicts:",
    len(chronology_conflicts)
)

print("\nChronology conflict examples:")

print(
    chronology_conflicts[
        [
            "shipment_id",
            "courier",
            "awb",
            "pickup_date",
            "first_attempt_date",
            "delivery_date"
        ] + chronology_columns
    ].head(20).to_string(index=False)
)

print("\n========== MASTER VS TRACKING DATES ==========")

print(comparison_summary.to_string())

print("\nDate conflict examples:")

print(
    date_conflicts.head(20).to_string(index=False)
)

print("\n========== FINAL DATE RANGES ==========")

for column in date_columns:

    print("\nColumn:", column)
    print("Minimum:", master[column].min())
    print("Maximum:", master[column].max())
    print("Missing:", master[column].isna().sum())

print("\n========== FINAL VALIDATION ==========")

print("Original shipments:", original_count)
print("Final shipments:", len(master))

print(
    "Unique shipment IDs:",
    master["shipment_id"].is_unique
)

print(
    "Existing in-range dates unchanged:",
    unchanged_valid_dates
)

print(
    "Remaining dates outside screening range:",
    quality_summary[
        "remaining_outside_range"
    ].sum()
)

print(
    "All affected dates accounted for:",
    len(correction_audit)
    == sum(invalid_counts.values())
)

print("Permanent shipment records removed: 0")

# Mandatory checks

assert len(master) == original_count

assert master["shipment_id"].is_unique

assert unchanged_valid_dates

assert quality_summary[
    "remaining_outside_range"
].sum() == 0

assert len(correction_audit) == sum(
    invalid_counts.values()
)

# Save outputs

master.to_csv(
    OUTPUT / "date_corrected_master_shipments.csv",
    index=False,
    date_format="%Y-%m-%d"
)

correction_audit.to_csv(
    OUTPUT / "master_date_correction_audit.csv",
    index=False
)

corrected_records.to_csv(
    OUTPUT / "corrected_master_dates.csv",
    index=False
)

unresolved_records.to_csv(
    OUTPUT / "unresolved_master_dates.csv",
    index=False
)

chronology_conflicts.to_csv(
    OUTPUT / "master_chronology_conflicts.csv",
    index=False
)

comparison.to_csv(
    OUTPUT / "master_tracking_date_comparison.csv",
    index=False
)

date_conflicts.to_csv(
    OUTPUT / "master_tracking_date_conflicts.csv",
    index=False
)

quality_summary.to_csv(
    OUTPUT / "master_date_quality_summary.csv",
    index=False
)

comparison_summary.to_csv(
    OUTPUT / "master_tracking_comparison_summary.csv"
)

print("\nMaster date correction completed.")
