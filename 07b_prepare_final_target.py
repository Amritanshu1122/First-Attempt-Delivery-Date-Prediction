
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

CUTOFF = pd.Timestamp(
    "2026-11-25 23:59:59",
    tz="Asia/Kolkata"
)

CUTOFF_DATE = pd.Timestamp("2026-11-25")

master = pd.read_csv(
    OUTPUT / "final_shipment_master.csv",
    dtype={
        "shipment_id": str,
        "awb": str,
        "origin_pincode": str,
        "destination_pincode": str
    },
    low_memory=False
)

rules = pd.read_csv(
    OUTPUT / "first_attempt_rule_comparison.csv",
    dtype={"shipment_id": str, "awb": str},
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

ofd_audit = pd.read_csv(
    OUTPUT / "ofd_attempt_validation.csv",
    dtype={
        "shipment_id": str,
        "awb": str,
        "tracking_event_id": str
    },
    low_memory=False
)

keys = ["shipment_id", "courier", "awb"]

original_count = len(master)

assert master["shipment_id"].is_unique
assert rules["shipment_id"].is_unique
assert tracking["tracking_event_id"].is_unique

assert set(master["shipment_id"]) == set(
    rules["shipment_id"]
)

# Parse master dates

for column in [
    "actual_pickup_date",
    "first_attempt_date",
    "delivery_date",
    "recorded_master_pickup_date"
]:

    master[column] = pd.to_datetime(
        master[column],
        format="%Y-%m-%d",
        errors="coerce"
    )

master["actual_pickup_datetime"] = pd.to_datetime(
    master["actual_pickup_datetime"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

# Parse tracking timestamps

for column in [
    "event_timestamp",
    "first_available_at"
]:

    tracking[column] = pd.to_datetime(
        tracking[column],
        format="mixed",
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

tracking["event_date"] = (
    tracking["event_timestamp"]
    .dt.tz_localize(None)
    .dt.normalize()
)

# Check information availability at extraction

tracking["available_by_cutoff"] = (
    tracking["event_timestamp"].notna()
    & tracking["first_available_at"].notna()
    & tracking["event_timestamp"].le(CUTOFF)
    & tracking["first_available_at"].le(CUTOFF)
    & tracking["first_available_at"].ge(
        tracking["event_timestamp"]
    )
)

late_tracking = tracking.loc[
    ~tracking["available_by_cutoff"]
].copy()

eligible_tracking = tracking.loc[
    tracking["available_by_cutoff"]
].copy()

eligible_tracking = eligible_tracking.sort_values(
    [
        "courier",
        "awb",
        "event_timestamp",
        "tracking_event_id"
    ]
)

# Preserve previously derived rules

rule_columns = keys + [
    "strict_attempt_date",
    "balanced_attempt_date",
    "inclusive_attempt_date",
    "strict_event_id",
    "balanced_event_id",
    "inclusive_event_id",
    "strict_classification",
    "balanced_classification",
    "inclusive_classification",
    "strict_description",
    "balanced_description",
    "inclusive_description",
    "non_attempt_event_count",
    "ofd_event_count",
    "rejected_ofd_count",
    "supported_ofd_count",
    "uncertain_ofd_count"
]

master = master.merge(
    rules[rule_columns],
    on=keys,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert master["_merge"].eq("both").all()

master = master.drop(columns="_merge")

for column in [
    "strict_attempt_date",
    "balanced_attempt_date",
    "inclusive_attempt_date"
]:

    master[column] = pd.to_datetime(
        master[column],
        format="%Y-%m-%d",
        errors="coerce"
    )

# Preserve original target

master["original_master_first_attempt_date"] = (
    master["first_attempt_date"].copy()
)

# Prepare event lookup

event_lookup = {
    key: group.copy()
    for key, group in eligible_tracking.groupby(
        ["courier", "awb"]
    )
}

strict_classes = [
    "CONFIRMED_ATTEMPT",
    "LIKELY_ATTEMPT"
]

balanced_classes = strict_classes + [
    "ATTEMPT_UNCERTAIN"
]

# Initialize final target columns

master["final_first_attempt_date"] = pd.Series(
    pd.NaT,
    index=master.index,
    dtype="datetime64[ns]"
)

master["target_evidence_available_at"] = pd.Series(
    pd.NaT,
    index=master.index,
    dtype="datetime64[ns, Asia/Kolkata]"
)

master["target_source"] = "UNRESOLVED"
master["target_confidence"] = "UNRESOLVED"
master["target_resolution_status"] = "UNRESOLVED"

master["target_event_id"] = pd.NA
master["target_evidence_class"] = pd.NA
master["target_evidence_description"] = pd.NA

master["target_weight"] = 0.0
master["target_recovered"] = False
master["target_master_conflict"] = False
master["target_uncertainty_flag"] = False

master["target_exclusion_reason"] = ""
master["possible_right_censoring"] = False

master["cutoff_adjusted_attempt_date"] = pd.Series(
    pd.NaT,
    index=master.index,
    dtype="datetime64[ns]"
)

master["cutoff_rule_changed"] = False

# Derive final target using cutoff-safe evidence

for index, row in master.iterrows():

    pickup = row["actual_pickup_datetime"]
    pickup_date = row["actual_pickup_date"]

    master_attempt = row[
        "original_master_first_attempt_date"
    ]

    delivery_date = row["delivery_date"]

    # Missing pickup

    if pd.isna(pickup) or pd.isna(pickup_date):

        master.at[
            index,
            "target_exclusion_reason"
        ] = "MISSING_ACTUAL_PICKUP"

        continue

    if pickup > CUTOFF:

        master.at[
            index,
            "target_exclusion_reason"
        ] = "PICKUP_AFTER_EXTRACTION"

        continue

    key = (row["courier"], row["awb"])

    events = event_lookup.get(
        key,
        eligible_tracking.iloc[0:0]
    ).copy()

    attempt_events = events.loc[
        events["event_type"].isin([
            "OUT_FOR_DELIVERY",
            "DELIVERY_EXCEPTION",
            "DELIVERED"
        ])
        & events["event_timestamp"].ge(pickup)
    ].copy()

    # Do not use events after known delivery date

    if pd.notna(delivery_date):

        attempt_events = attempt_events.loc[
            attempt_events["event_date"]
            .le(delivery_date)
        ].copy()

    outcomes = attempt_events.loc[
        attempt_events["attempt_classification"]
        .isin(balanced_classes)
    ].copy()

    ofd_events = attempt_events.loc[
        attempt_events["event_type"]
        .eq("OUT_FOR_DELIVERY")
    ].copy()

    eligible_ofd_ids = []

    # Recheck OFD evidence using cutoff-safe scans

    for _, event in ofd_events.iterrows():

        same_day_outcomes = attempt_events.loc[
            attempt_events["event_date"]
            .eq(event["event_date"])
            & attempt_events["event_timestamp"]
            .ge(event["event_timestamp"])
            & attempt_events["event_type"].isin([
                "DELIVERY_EXCEPTION",
                "DELIVERED"
            ])
        ]

        explicit_non_attempt = (
            same_day_outcomes[
                "attempt_classification"
            ].eq("NOT_ATTEMPTED").any()
        )

        if not explicit_non_attempt:

            eligible_ofd_ids.append(
                event["tracking_event_id"]
            )

    eligible_ofd = ofd_events.loc[
        ofd_events["tracking_event_id"]
        .isin(eligible_ofd_ids)
    ]

    candidates = pd.concat(
        [outcomes, eligible_ofd],
        ignore_index=True
    ).sort_values(
        ["event_timestamp", "tracking_event_id"]
    )

    # Prefer tracking-derived target

    if not candidates.empty:

        selected_date = candidates.iloc[0][
            "event_date"
        ]

        master.at[
            index,
            "cutoff_adjusted_attempt_date"
        ] = selected_date

        same_day = candidates.loc[
            candidates["event_date"]
            .eq(selected_date)
        ].copy()

        strong_evidence = same_day.loc[
            same_day["attempt_classification"]
            .isin(strict_classes)
        ]

        medium_evidence = same_day.loc[
            same_day["attempt_classification"]
            .eq("ATTEMPT_UNCERTAIN")
        ]

        # Select strongest evidence on earliest date

        if not strong_evidence.empty:

            evidence = strong_evidence.iloc[0]
            confidence = "HIGH"
            weight = 1.0

        elif not medium_evidence.empty:

            evidence = medium_evidence.iloc[0]
            confidence = "MEDIUM"
            weight = 0.75

        else:

            evidence = same_day.iloc[0]
            confidence = "LOW"
            weight = 0.5

        master.at[
            index,
            "final_first_attempt_date"
        ] = selected_date

        master.at[
            index,
            "target_source"
        ] = "TRACKING_PROXY"

        master.at[
            index,
            "target_confidence"
        ] = confidence

        master.at[
            index,
            "target_weight"
        ] = weight

        master.at[
            index,
            "target_event_id"
        ] = evidence["tracking_event_id"]

        master.at[
            index,
            "target_evidence_class"
        ] = evidence["attempt_classification"]

        master.at[
            index,
            "target_evidence_description"
        ] = evidence["description"]

        master.at[
            index,
            "target_evidence_available_at"
        ] = evidence["first_available_at"]

        if confidence != "HIGH":

            master.at[
                index,
                "target_uncertainty_flag"
            ] = True

        if pd.isna(master_attempt):

            master.at[
                index,
                "target_recovered"
            ] = True

            resolution = "RECOVERED_FROM_TRACKING"

        elif selected_date == master_attempt:

            resolution = "MASTER_TRACKING_AGREE"

        else:

            resolution = "TRACKING_PROXY_PREFERRED"

            master.at[
                index,
                "target_master_conflict"
            ] = True

        master.at[
            index,
            "target_resolution_status"
        ] = resolution

    # Master fallback when tracking is insufficient

    else:

        master_valid = (
            pd.notna(master_attempt)
            and master_attempt >= pickup_date
            and master_attempt <= CUTOFF_DATE
        )

        if (
            master_valid
            and pd.notna(delivery_date)
            and master_attempt > delivery_date
        ):

            master_valid = False

        # Reject fallback if the master date has
        # explicit non-attempt evidence

        if master_valid:

            explicit_non_attempt = (
                attempt_events.loc[
                    attempt_events["event_date"]
                    .eq(master_attempt),
                    "attempt_classification"
                ].eq("NOT_ATTEMPTED").any()
            )

            if explicit_non_attempt:

                master_valid = False

        if master_valid:

            master.at[
                index,
                "final_first_attempt_date"
            ] = master_attempt

            master.at[
                index,
                "target_source"
            ] = "MASTER_FALLBACK"

            master.at[
                index,
                "target_confidence"
            ] = "LOW"

            master.at[
                index,
                "target_weight"
            ] = 0.5

            master.at[
                index,
                "target_uncertainty_flag"
            ] = True

            master.at[
                index,
                "target_resolution_status"
            ] = "MASTER_ONLY_UNVERIFIED"

        else:

            master.at[
                index,
                "target_exclusion_reason"
            ] = "NO_RELIABLE_ATTEMPT_LABEL"

            # Recent unresolved pickups may be censored.
            # Seven days is a screening assumption.

            days_observed = (
                CUTOFF_DATE - pickup_date
            ).days

            if (
                days_observed <= 7
                and pd.isna(delivery_date)
            ):

                master.at[
                    index,
                    "possible_right_censoring"
                ] = True

# Compare cutoff-safe and previous inclusive dates

previous = master["inclusive_attempt_date"]
adjusted = master["cutoff_adjusted_attempt_date"]

master["cutoff_rule_changed"] = (
    previous.ne(adjusted)
    & ~(previous.isna() & adjusted.isna())
)

# Calculate final target duration

master["target_days"] = (
    master["final_first_attempt_date"]
    - master["actual_pickup_date"]
).dt.days.astype("Int64")

master["target_difference_from_master"] = (
    master["final_first_attempt_date"]
    - master["original_master_first_attempt_date"]
).dt.days

master["days_observed_at_extraction"] = (
    CUTOFF_DATE
    - master["actual_pickup_date"]
).dt.days

# Final chronology validation

master["target_before_pickup"] = (
    master["final_first_attempt_date"]
    .lt(master["actual_pickup_date"])
)

master["target_after_delivery"] = (
    master["final_first_attempt_date"]
    .gt(master["delivery_date"])
)

master["target_after_extraction"] = (
    master["final_first_attempt_date"]
    .gt(CUTOFF_DATE)
)

master["target_chronology_conflict"] = (
    master[
        [
            "target_before_pickup",
            "target_after_delivery",
            "target_after_extraction"
        ]
    ].any(axis=1)
)

# Validate model input availability

required_inputs = [
    "courier",
    "origin_pincode",
    "destination_pincode",
    "payment_mode",
    "weight_g",
    "actual_pickup_datetime"
]

master["weight_g"] = pd.to_numeric(
    master["weight_g"],
    errors="coerce"
)

master["missing_model_inputs"] = (
    master[required_inputs].isna().any(axis=1)
    | master["weight_g"].le(0)
)

master["training_eligible"] = (
    master["target_days"].notna()
    & master["target_days"].ge(0)
    & ~master["target_chronology_conflict"]
    & ~master["missing_model_inputs"]
)

master.loc[
    master["target_chronology_conflict"],
    "target_exclusion_reason"
] = "TARGET_CHRONOLOGY_CONFLICT"

master.loc[
    master["missing_model_inputs"]
    & master["target_exclusion_reason"].eq(""),
    "target_exclusion_reason"
] = "MISSING_OR_INVALID_MODEL_INPUT"

# High-confidence sensitivity dataset

master["high_confidence_training_eligible"] = (
    master["training_eligible"]
    & master["target_confidence"].eq("HIGH")
    & master["pickup_confidence"].eq("HIGH")
)

train = master.loc[
    master["training_eligible"]
].copy()

high_confidence_train = master.loc[
    master["high_confidence_training_eligible"]
].copy()

excluded = master.loc[
    ~master["training_eligible"]
].copy()

recovered = master.loc[
    master["target_recovered"]
].copy()

conflicts = master.loc[
    master["target_master_conflict"]
].copy()

fallback = master.loc[
    master["target_source"].eq("MASTER_FALLBACK")
].copy()

censored = master.loc[
    master["possible_right_censoring"]
].copy()

cutoff_changes = master.loc[
    master["cutoff_rule_changed"]
].copy()

# Build safe model input table

# Only fields available in test_shipments.csv
# are permitted as initial model features.

feature_columns = [
    "courier",
    "origin_pincode",
    "destination_pincode",
    "payment_mode",
    "weight_g",
    "pickup_datetime"
]

model_train = train[
    [
        "shipment_id",
        "courier",
        "origin_pincode",
        "destination_pincode",
        "payment_mode",
        "weight_g",
        "actual_pickup_datetime",
        "target_days"
    ]
].copy()

model_train = model_train.rename(
    columns={
        "actual_pickup_datetime":
            "pickup_datetime"
    }
)

model_train["target_days"] = (
    model_train["target_days"].astype(int)
)

# Metadata is kept separately from model features

metadata_columns = [
    "shipment_id",
    "target_source",
    "target_confidence",
    "target_weight",
    "pickup_confidence",
    "target_evidence_available_at",
    "final_first_attempt_date",
    "original_master_first_attempt_date",
    "strict_attempt_date",
    "balanced_attempt_date",
    "inclusive_attempt_date",
    "high_confidence_training_eligible"
]

training_metadata = train[
    metadata_columns
].copy()

high_confidence_model_train = model_train.loc[
    model_train["shipment_id"].isin(
        high_confidence_train["shipment_id"]
    )
].copy()

# Quality summary

quality_summary = pd.DataFrame([
    {
        "metric": "original_shipments",
        "count": original_count
    },
    {
        "metric": "tracking_proxy_labels",
        "count": master["target_source"]
        .eq("TRACKING_PROXY").sum()
    },
    {
        "metric": "master_fallback_labels",
        "count": len(fallback)
    },
    {
        "metric": "recovered_missing_labels",
        "count": len(recovered)
    },
    {
        "metric": "master_label_conflicts",
        "count": len(conflicts)
    },
    {
        "metric": "training_eligible",
        "count": len(train)
    },
    {
        "metric": "high_confidence_training",
        "count": len(high_confidence_train)
    },
    {
        "metric": "excluded_from_training",
        "count": len(excluded)
    },
    {
        "metric": "possible_right_censoring",
        "count": len(censored)
    },
    {
        "metric": "tracking_events_unavailable_at_cutoff",
        "count": len(late_tracking)
    },
    {
        "metric": "attempt_dates_changed_after_cutoff_check",
        "count": len(cutoff_changes)
    },
    {
        "metric": "target_chronology_conflicts",
        "count": master[
            "target_chronology_conflict"
        ].sum()
    }
])

courier_summary = (
    master.groupby("courier")
    .agg(
        shipments=("shipment_id", "size"),
        training_eligible=("training_eligible", "sum"),
        recovered_labels=("target_recovered", "sum"),
        target_conflicts=("target_master_conflict", "sum"),
        mean_target_days=("target_days", "mean"),
        median_target_days=("target_days", "median")
    )
    .reset_index()
)

courier_summary["training_coverage_pct"] = (
    courier_summary["training_eligible"]
    / courier_summary["shipments"] * 100
)

# Master agreement

comparable = master.loc[
    master["final_first_attempt_date"].notna()
    & master["original_master_first_attempt_date"].notna()
].copy()

difference = comparable[
    "target_difference_from_master"
]

# Print execution report

print("========== INPUT SUMMARY ==========")

print("Master shipments:", original_count)
print("Usable tracking events:", len(tracking))
print("Extraction cutoff:", CUTOFF)

print("\n========== EXTRACTION CUTOFF VALIDATION ==========")

print(
    "Tracking events unavailable at cutoff:",
    len(late_tracking)
)

print(
    "Eligible tracking events:",
    len(eligible_tracking)
)

print(
    "Attempt dates changed after cutoff check:",
    len(cutoff_changes)
)

print("\n========== FINAL TARGET SOURCES ==========")

print(
    master["target_source"]
    .value_counts().to_string()
)

print("\n========== TARGET RESOLUTION ==========")

print(
    master["target_resolution_status"]
    .value_counts().to_string()
)

print("\n========== TARGET CONFIDENCE ==========")

print(
    master["target_confidence"]
    .value_counts().to_string()
)

print("\nTarget evidence classification:")

print(
    master["target_evidence_class"]
    .value_counts(dropna=False).to_string()
)

print("\n========== MISSING LABEL RECOVERY ==========")

print(
    "Original missing master labels:",
    master["original_master_first_attempt_date"]
    .isna().sum()
)

print("Recovered labels:", len(recovered))

print(
    "Remaining missing final labels:",
    master["final_first_attempt_date"]
    .isna().sum()
)

print("\nRecovered label examples:")

print(
    recovered[
        [
            "shipment_id",
            "courier",
            "actual_pickup_date",
            "final_first_attempt_date",
            "target_confidence",
            "target_evidence_class"
        ]
    ].head(15).to_string(index=False)
)

print("\n========== MASTER AGREEMENT ==========")

print("Comparable shipments:", len(comparable))

print("Exact matches:", difference.eq(0).sum())

print(
    "Within one day:",
    difference.abs().le(1).sum()
)

print(
    "Earlier than master:",
    difference.lt(0).sum()
)

print(
    "Later than master:",
    difference.gt(0).sum()
)

print(
    "Exact agreement percentage:",
    round(difference.eq(0).mean() * 100, 2)
)

print(
    "Within one day agreement percentage:",
    round(difference.abs().le(1).mean() * 100, 2)
)

print(
    "Mean signed difference:",
    round(difference.mean(), 3)
)

print("\n========== TARGET DURATION ==========")

print(
    train["target_days"]
    .describe().to_string()
)

print("\nDuration distribution:")

print(
    train["target_days"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n========== TRAINING DATASET ==========")

print("Training eligible:", len(train))

print(
    "Training coverage percentage:",
    round(len(train) / original_count * 100, 2)
)

print(
    "High-confidence sensitivity records:",
    len(high_confidence_train)
)

print("Excluded shipments:", len(excluded))

print("\nTraining confidence distribution:")

print(
    train["target_confidence"]
    .value_counts().to_string()
)

print("\n========== EXCLUDED SHIPMENTS ==========")

print(
    excluded["target_exclusion_reason"]
    .value_counts().to_string()
)

print(
    excluded[
        [
            "shipment_id",
            "courier",
            "actual_pickup_date",
            "final_first_attempt_date",
            "target_exclusion_reason",
            "possible_right_censoring"
        ]
    ].to_string(index=False)
)

print("\n========== POSSIBLE RIGHT CENSORING ==========")

print("Potentially censored shipments:", len(censored))

print(
    censored[
        [
            "shipment_id",
            "courier",
            "actual_pickup_date",
            "days_observed_at_extraction"
        ]
    ].to_string(index=False)
)

print("\n========== COURIER SUMMARY ==========")

print(
    courier_summary.round(3)
    .to_string(index=False)
)

print("\n========== MODEL FEATURE WHITELIST ==========")

for feature in feature_columns:

    print(feature)

print("\n========== FINAL VALIDATION ==========")

print("Original shipments:", original_count)
print("Final labeled shipments:", len(master))
print("Training records:", len(model_train))
print("Excluded records:", len(excluded))

print(
    "Unique shipment IDs:",
    master["shipment_id"].is_unique
)

print(
    "Negative training durations:",
    train["target_days"].lt(0).sum()
)

print(
    "Target chronology conflicts:",
    master["target_chronology_conflict"].sum()
)

print(
    "Missing training features:",
    model_train[feature_columns]
    .isna().sum().sum()
)

print(
    "Original master labels preserved:",
    master["first_attempt_date"].equals(
        master["original_master_first_attempt_date"]
    )
)

print(
    "All shipments accounted for:",
    len(train) + len(excluded) == original_count
)

print("Permanent shipment records removed: 0")

# Mandatory validation

assert len(master) == original_count
assert master["shipment_id"].is_unique
assert model_train["shipment_id"].is_unique

assert len(train) + len(excluded) == original_count

assert not train["target_days"].lt(0).any()

assert not train[
    "target_chronology_conflict"
].any()

assert not model_train[
    feature_columns
].isna().any().any()

assert master["first_attempt_date"].equals(
    master["original_master_first_attempt_date"]
)

assert set(model_train.columns) == set(
    ["shipment_id"] + feature_columns + ["target_days"]
)

# Save outputs

master.to_csv(
    OUTPUT / "final_labeled_shipments.csv",
    index=False
)

model_train.to_csv(
    OUTPUT / "model_ready_train.csv",
    index=False
)

training_metadata.to_csv(
    OUTPUT / "training_label_metadata.csv",
    index=False
)

high_confidence_model_train.to_csv(
    OUTPUT / "high_confidence_train.csv",
    index=False
)

excluded.to_csv(
    OUTPUT / "excluded_training_shipments.csv",
    index=False
)

recovered.to_csv(
    OUTPUT / "recovered_first_attempt_labels.csv",
    index=False
)

conflicts.to_csv(
    OUTPUT / "final_target_master_conflicts.csv",
    index=False
)

fallback.to_csv(
    OUTPUT / "master_fallback_attempt_labels.csv",
    index=False
)

censored.to_csv(
    OUTPUT / "potentially_censored_shipments.csv",
    index=False
)

late_tracking.to_csv(
    OUTPUT / "tracking_unavailable_at_extraction.csv",
    index=False
)

cutoff_changes.to_csv(
    OUTPUT / "cutoff_adjusted_attempt_labels.csv",
    index=False
)

quality_summary.to_csv(
    OUTPUT / "target_quality_summary.csv",
    index=False
)

courier_summary.to_csv(
    OUTPUT / "courier_target_summary.csv",
    index=False
)

print("\nFinal target preparation completed.")
