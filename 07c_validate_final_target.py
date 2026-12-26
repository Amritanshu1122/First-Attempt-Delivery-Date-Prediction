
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

def load(name):

    return pd.read_csv(
        OUTPUT / name,
        dtype={
            "shipment_id": str,
            "awb": str,
            "origin_pincode": str,
            "destination_pincode": str,
            "tracking_event_id": str
        },
        low_memory=False
    )


master = load("final_labeled_shipments.csv")

rules = load("first_attempt_rule_comparison.csv")

tracking = load("usable_tracking_events.csv")

train = load("model_ready_train.csv")

metadata = load("training_label_metadata.csv")

high_train = load("high_confidence_train.csv")

excluded = load("excluded_training_shipments.csv")

ofd = load("ofd_attempt_validation.csv")

# Parse date columns

date_columns = [
    "actual_pickup_date",
    "original_master_first_attempt_date",
    "final_first_attempt_date",
    "strict_attempt_date",
    "balanced_attempt_date",
    "inclusive_attempt_date",
    "delivery_date"
]

for column in date_columns:

    master[column] = pd.to_datetime(
        master[column],
        errors="coerce"
    ).dt.normalize()

# Parse timestamp columns

timestamp_columns = [
    "actual_pickup_datetime",
    "pickup_first_available_at",
    "target_evidence_available_at"
]

for column in timestamp_columns:

    master[column] = pd.to_datetime(
        master[column],
        format="mixed",
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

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

# Cutoff-safe tracking evidence

safe_tracking = tracking.loc[
    tracking["event_timestamp"].notna()
    & tracking["first_available_at"].notna()
    & tracking["event_timestamp"].le(CUTOFF)
    & tracking["first_available_at"].le(CUTOFF)
    & tracking["first_available_at"].ge(
        tracking["event_timestamp"]
    )
].copy()

safe_tracking = safe_tracking.sort_values(
    [
        "courier",
        "awb",
        "event_timestamp",
        "tracking_event_id"
    ]
)

event_lookup = {
    key: group.copy()
    for key, group in safe_tracking.groupby(
        ["courier", "awb"]
    )
}

strict_classes = [
    "CONFIRMED_ATTEMPT",
    "LIKELY_ATTEMPT"
]

# ==========================================
# AUDIT 1: MASTER LABEL CONFLICTS
# ==========================================

conflicts = master.loc[
    master["target_master_conflict"].eq(True)
].copy()

conflicts["difference_days"] = (
    conflicts["final_first_attempt_date"]
    - conflicts["original_master_first_attempt_date"]
).dt.days

conflicts["difference_direction"] = np.where(
    conflicts["difference_days"].lt(0),
    "EARLIER",
    "LATER"
)

conflicts["absolute_difference_days"] = (
    conflicts["difference_days"].abs()
)

conflicts["large_difference"] = (
    conflicts["absolute_difference_days"].gt(1)
)

conflict_summary = pd.crosstab(
    conflicts["target_confidence"],
    conflicts["difference_direction"],
    margins=True
)

conflict_evidence_summary = pd.crosstab(
    conflicts["target_evidence_class"],
    conflicts["difference_direction"],
    margins=True
)

large_conflicts = conflicts.loc[
    conflicts["large_difference"]
].copy()

uncertain_conflicts = conflicts.loc[
    conflicts["target_confidence"].isin(
        ["MEDIUM", "LOW"]
    )
].copy()

# ==========================================
# AUDIT 2: VERIFY SELECTED TRACKING EVIDENCE
# ==========================================

evidence_records = []

for _, row in master.loc[
    master["target_source"].eq("TRACKING_PROXY")
].iterrows():

    key = (row["courier"], row["awb"])

    events = event_lookup.get(
        key,
        safe_tracking.iloc[0:0]
    )

    pickup = row["actual_pickup_datetime"]

    selected_date = row[
        "final_first_attempt_date"
    ]

    evidence_id = row["target_event_id"]

    evidence = events.loc[
        events["tracking_event_id"]
        .eq(evidence_id)
    ]

    valid_id = len(evidence) == 1

    valid_date = False
    valid_class = False
    valid_chronology = False
    valid_availability = False

    if valid_id:

        event = evidence.iloc[0]

        valid_date = (
            event["event_date"] == selected_date
        )

        valid_class = (
            event["attempt_classification"]
            == row["target_evidence_class"]
        )

        valid_chronology = (
            pd.notna(pickup)
            and event["event_timestamp"] >= pickup
        )

        valid_availability = (
            event["first_available_at"]
            == row["target_evidence_available_at"]
        )

    same_day = events.loc[
        events["event_date"].eq(selected_date)
        & events["event_timestamp"].ge(pickup)
    ]

    same_day_strong = (
        same_day["attempt_classification"]
        .isin(strict_classes).any()
    )

    same_day_uncertain = (
        same_day["attempt_classification"]
        .eq("ATTEMPT_UNCERTAIN").any()
    )

    same_day_non_attempt = (
        same_day["attempt_classification"]
        .eq("NOT_ATTEMPTED").any()
    )

    if same_day_strong:

        expected_confidence = "HIGH"

    elif same_day_uncertain:

        expected_confidence = "MEDIUM"

    else:

        expected_confidence = "LOW"

    confidence_valid = (
        expected_confidence
        == row["target_confidence"]
    )

    evidence_records.append({
        "shipment_id": row["shipment_id"],
        "courier": row["courier"],
        "awb": row["awb"],
        "target_event_id": evidence_id,
        "final_first_attempt_date": selected_date,
        "target_evidence_class":
            row["target_evidence_class"],
        "target_confidence":
            row["target_confidence"],
        "expected_confidence":
            expected_confidence,
        "evidence_id_valid": valid_id,
        "evidence_date_valid": valid_date,
        "evidence_class_valid": valid_class,
        "evidence_chronology_valid":
            valid_chronology,
        "evidence_availability_valid":
            valid_availability,
        "confidence_valid": confidence_valid,
        "same_day_strong_evidence":
            same_day_strong,
        "same_day_uncertain_evidence":
            same_day_uncertain,
        "same_day_explicit_non_attempt":
            same_day_non_attempt
    })

evidence_audit = pd.DataFrame(evidence_records)

evidence_checks = [
    "evidence_id_valid",
    "evidence_date_valid",
    "evidence_class_valid",
    "evidence_chronology_valid",
    "evidence_availability_valid",
    "confidence_valid"
]

evidence_audit["all_checks_passed"] = (
    evidence_audit[evidence_checks]
    .all(axis=1)
)

invalid_evidence = evidence_audit.loc[
    ~evidence_audit["all_checks_passed"]
].copy()

mixed_same_day_evidence = evidence_audit.loc[
    evidence_audit["same_day_explicit_non_attempt"]
].copy()

# ==========================================
# AUDIT 3: UNCONFIRMED OFD LABELS
# ==========================================

low_ofd = master.loc[
    master["target_evidence_class"]
    .eq("ATTEMPT_NOT_CONFIRMED")
].copy()

ofd_records = []

for _, row in low_ofd.iterrows():

    key = (row["courier"], row["awb"])

    events = event_lookup.get(
        key,
        safe_tracking.iloc[0:0]
    )

    selected_date = row[
        "final_first_attempt_date"
    ]

    pickup = row["actual_pickup_datetime"]

    master_date = row[
        "original_master_first_attempt_date"
    ]

    selected_event = events.loc[
        events["tracking_event_id"]
        .eq(row["target_event_id"])
    ]

    if selected_event.empty:

        selected_timestamp = pd.NaT

    else:

        selected_timestamp = selected_event.iloc[0][
            "event_timestamp"
        ]

    same_day = events.loc[
        events["event_date"].eq(selected_date)
        & events["event_timestamp"].ge(pickup)
    ]

    later_strong = events.loc[
        events["event_date"].gt(selected_date)
        & events["attempt_classification"]
        .isin(strict_classes)
    ]

    next_strong_date = (
        later_strong["event_date"].min()
    )

    same_day_non_attempt_after_ofd = (
        same_day.loc[
            same_day["event_timestamp"]
            .ge(selected_timestamp),
            "attempt_classification"
        ].eq("NOT_ATTEMPTED").any()
    )

    if pd.isna(master_date):

        agreement = "MASTER_MISSING"

    elif master_date == selected_date:

        agreement = "MASTER_AGREES"

    elif selected_date < master_date:

        agreement = "OFD_EARLIER_THAN_MASTER"

    else:

        agreement = "OFD_LATER_THAN_MASTER"

    ofd_records.append({
        "shipment_id": row["shipment_id"],
        "courier": row["courier"],
        "awb": row["awb"],
        "target_event_id": row["target_event_id"],
        "selected_ofd_date": selected_date,
        "master_first_attempt_date": master_date,
        "master_agreement": agreement,
        "next_strong_attempt_date":
            next_strong_date,
        "days_until_strong_evidence": (
            next_strong_date - selected_date
        ).days if pd.notna(next_strong_date)
        else np.nan,
        "later_strong_evidence_available":
            pd.notna(next_strong_date),
        "same_day_explicit_non_attempt_after_ofd":
            same_day_non_attempt_after_ofd,
        "same_day_strong_evidence": (
            same_day["attempt_classification"]
            .isin(strict_classes).any()
        ),
        "same_day_uncertain_evidence": (
            same_day["attempt_classification"]
            .eq("ATTEMPT_UNCERTAIN").any()
        )
    })

ofd_label_audit = pd.DataFrame(ofd_records)

# ==========================================
# AUDIT 4: REJECTED MASTER LABELS
# ==========================================

rejected_master = master.loc[
    master["original_master_first_attempt_date"]
    .notna()
    & master["final_first_attempt_date"].isna()
].copy()

rejected_records = []

for _, row in rejected_master.iterrows():

    key = (row["courier"], row["awb"])

    events = event_lookup.get(
        key,
        safe_tracking.iloc[0:0]
    )

    master_date = row[
        "original_master_first_attempt_date"
    ]

    pickup_date = row["actual_pickup_date"]

    pickup = row["actual_pickup_datetime"]

    delivery = row["delivery_date"]

    same_day = events.loc[
        events["event_date"].eq(master_date)
    ]

    if pd.notna(pickup):

        same_day = same_day.loc[
            same_day["event_timestamp"].ge(pickup)
        ]

    explicit_non_attempt = (
        same_day["attempt_classification"]
        .eq("NOT_ATTEMPTED").any()
    )

    if pd.isna(pickup_date) or pd.isna(pickup):

        reason = "MISSING_ACTUAL_PICKUP"

    elif pickup > CUTOFF:

        reason = "PICKUP_AFTER_EXTRACTION"

    elif master_date < pickup_date:

        reason = "MASTER_ATTEMPT_BEFORE_PICKUP"

    elif master_date > CUTOFF_DATE:

        reason = "MASTER_ATTEMPT_AFTER_EXTRACTION"

    elif (
        pd.notna(delivery)
        and master_date > delivery
    ):

        reason = "MASTER_ATTEMPT_AFTER_DELIVERY"

    elif explicit_non_attempt:

        reason = "EXPLICIT_NON_ATTEMPT_EVIDENCE"

    else:

        reason = "REQUIRES_MANUAL_REVIEW"

    rejected_records.append({
        "shipment_id": row["shipment_id"],
        "courier": row["courier"],
        "awb": row["awb"],
        "actual_pickup_date": pickup_date,
        "master_first_attempt_date": master_date,
        "delivery_date": delivery,
        "explicit_non_attempt_on_master_date":
            explicit_non_attempt,
        "same_day_tracking_events": len(same_day),
        "verified_rejection_reason": reason,
        "same_day_descriptions": " | ".join(
            same_day["description"]
            .dropna().astype(str).unique()
        )
    })

rejected_master_audit = pd.DataFrame(
    rejected_records
)

# ==========================================
# AUDIT 5: FAIR COMMON-SUBSET COMPARISON
# ==========================================

comparison_columns = [
    "original_master_first_attempt_date",
    "strict_attempt_date",
    "balanced_attempt_date",
    "inclusive_attempt_date"
]

common = master.dropna(
    subset=comparison_columns
).copy()

common_records = []

for rule in [
    "strict",
    "balanced",
    "inclusive"
]:

    difference = (
        common[f"{rule}_attempt_date"]
        - common["original_master_first_attempt_date"]
    ).dt.days

    common_records.append({
        "rule": rule.upper(),
        "common_shipments": len(common),
        "exact_matches": difference.eq(0).sum(),
        "exact_agreement_pct":
            difference.eq(0).mean() * 100,
        "within_one_day_pct":
            difference.abs().le(1).mean() * 100,
        "mean_absolute_difference":
            difference.abs().mean(),
        "mean_signed_difference":
            difference.mean(),
        "earlier_than_master":
            difference.lt(0).sum(),
        "later_than_master":
            difference.gt(0).sum()
    })

common_summary = pd.DataFrame(common_records)

# ==========================================
# AUDIT 6: TARGET DEFINITION SENSITIVITY
# ==========================================

sensitivity = master.loc[
    master["training_eligible"].eq(True)
].copy()

definitions = {
    "MASTER":
        "original_master_first_attempt_date",
    "STRICT":
        "strict_attempt_date",
    "BALANCED":
        "balanced_attempt_date",
    "INCLUSIVE":
        "inclusive_attempt_date",
    "FINAL":
        "final_first_attempt_date"
}

sensitivity_records = []

for name, column in definitions.items():

    duration = (
        sensitivity[column]
        - sensitivity["actual_pickup_date"]
    ).dt.days

    valid = (
        duration.notna()
        & duration.ge(0)
        & sensitivity[column].le(CUTOFF_DATE)
    )

    valid_duration = duration.loc[valid]

    sensitivity[name.lower() + "_duration"] = (
        duration.where(valid)
    )

    sensitivity_records.append({
        "definition": name,
        "available_records": len(valid_duration),
        "coverage_pct":
            len(valid_duration)
            / len(sensitivity) * 100,
        "mean_days": valid_duration.mean(),
        "median_days": valid_duration.median(),
        "std_days": valid_duration.std(),
        "p90_days": valid_duration.quantile(0.90),
        "p95_days": valid_duration.quantile(0.95),
        "min_days": valid_duration.min(),
        "max_days": valid_duration.max()
    })

sensitivity_summary = pd.DataFrame(
    sensitivity_records
)

# Compare durations on identical shipments

duration_columns = [
    name.lower() + "_duration"
    for name in definitions
]

common_duration = sensitivity.dropna(
    subset=duration_columns
)

common_duration_summary = (
    common_duration[duration_columns]
    .agg(["count", "mean", "median", "std"])
    .T.reset_index()
    .rename(columns={"index": "definition"})
)

# ==========================================
# AUDIT 7: PICKUP INFORMATION AVAILABILITY
# ==========================================

pickup_audit = master.loc[
    master["actual_pickup_date_source"]
    .eq("TRACKING")
].copy()

pickup_audit["pickup_delay_minutes"] = (
    pickup_audit["pickup_first_available_at"]
    - pickup_audit["actual_pickup_datetime"]
).dt.total_seconds() / 60

pickup_audit["pickup_delay_category"] = np.select(
    [
        pickup_audit["pickup_delay_minutes"].isna(),
        pickup_audit["pickup_delay_minutes"].lt(0),
        pickup_audit["pickup_delay_minutes"].le(5),
        pickup_audit["pickup_delay_minutes"].le(60),
        pickup_audit["pickup_delay_minutes"].le(360),
        pickup_audit["pickup_delay_minutes"].le(1440)
    ],
    [
        "UNKNOWN",
        "NEGATIVE_DELAY",
        "WITHIN_5_MIN",
        "5_TO_60_MIN",
        "1_TO_6_HOURS",
        "6_TO_24_HOURS"
    ],
    default="OVER_24_HOURS"
)

pickup_delay_summary = (
    pickup_audit["pickup_delay_category"]
    .value_counts()
    .rename_axis("delay_category")
    .reset_index(name="shipments")
)

pickup_delay_summary["percentage"] = (
    pickup_delay_summary["shipments"]
    / len(pickup_audit) * 100
)

delayed_pickups = pickup_audit.loc[
    pickup_audit["pickup_delay_minutes"].gt(60)
].copy()

# ==========================================
# AUDIT 8: MASTER FALLBACK VERIFICATION
# ==========================================

fallback = master.loc[
    master["target_source"]
    .eq("MASTER_FALLBACK")
].copy()

fallback["fallback_date_valid"] = (
    fallback["final_first_attempt_date"]
    .eq(
        fallback[
            "original_master_first_attempt_date"
        ]
    )
    & fallback["final_first_attempt_date"]
    .ge(fallback["actual_pickup_date"])
    & fallback["final_first_attempt_date"]
    .le(CUTOFF_DATE)
    & (
        fallback["delivery_date"].isna()
        | fallback["final_first_attempt_date"]
        .le(fallback["delivery_date"])
    )
)

# ==========================================
# AUDIT 9: TRAINING DATA INTEGRITY
# ==========================================

expected_columns = {
    "shipment_id",
    "courier",
    "origin_pincode",
    "destination_pincode",
    "payment_mode",
    "weight_g",
    "pickup_datetime",
    "target_days"
}

expected_train_ids = set(
    master.loc[
        master["training_eligible"].eq(True),
        "shipment_id"
    ]
)

expected_high_ids = set(
    master.loc[
        master["high_confidence_training_eligible"]
        .eq(True),
        "shipment_id"
    ]
)

expected_excluded_ids = set(
    master.loc[
        ~master["training_eligible"].eq(True),
        "shipment_id"
    ]
)

train_ids = set(train["shipment_id"])

excluded_ids = set(excluded["shipment_id"])

high_ids = set(high_train["shipment_id"])

metadata_ids = set(metadata["shipment_id"])

# Verify actual target values

target_check = train[
    ["shipment_id", "target_days"]
].merge(
    master[
        ["shipment_id", "target_days"]
    ],
    on="shipment_id",
    how="left",
    suffixes=("_train", "_master"),
    validate="one_to_one"
)

target_values_match = (
    target_check["target_days_train"]
    .eq(target_check["target_days_master"])
    .all()
)

# Verify feature values against final master

master_features = master[
    [
        "shipment_id",
        "courier",
        "origin_pincode",
        "destination_pincode",
        "payment_mode",
        "weight_g",
        "actual_pickup_datetime"
    ]
].rename(
    columns={
        "actual_pickup_datetime":
            "pickup_datetime"
    }
)

feature_check = train.merge(
    master_features,
    on="shipment_id",
    how="left",
    suffixes=("_train", "_master"),
    validate="one_to_one"
)

feature_mismatch_records = []

for column in [
    "courier",
    "origin_pincode",
    "destination_pincode",
    "payment_mode",
    "weight_g",
    "pickup_datetime"
]:

    left = feature_check[column + "_train"]
    right = feature_check[column + "_master"]

    if column == "pickup_datetime":

        left = pd.to_datetime(
            left,
            format="mixed",
            utc=True,
            errors="coerce"
        )

        right = pd.to_datetime(
            right,
            format="mixed",
            utc=True,
            errors="coerce"
        )

        mismatch = (
            left.isna()
            | right.isna()
            | left.ne(right)
        )

    elif column == "weight_g":

        mismatch = ~np.isclose(
            pd.to_numeric(left, errors="coerce"),
            pd.to_numeric(right, errors="coerce"),
            rtol=1e-9,
            atol=1e-9
        )

    else:

        mismatch = left.ne(right)

    feature_mismatch_records.append({
        "feature": column,
        "mismatched_records": int(
            np.sum(mismatch)
        )
    })

feature_mismatch_summary = pd.DataFrame(
    feature_mismatch_records
)

# Validate confidence weights

expected_weights = master[
    "target_confidence"
].map({
    "HIGH": 1.0,
    "MEDIUM": 0.75,
    "LOW": 0.5,
    "UNRESOLVED": 0.0
})

weight_mismatches = (
    master["target_weight"]
    .ne(expected_weights)
    .sum()
)

# Validate selected target dates

recalculated_days = (
    master["final_first_attempt_date"]
    - master["actual_pickup_date"]
).dt.days

target_calculation_mismatches = (
    master["target_days"].notna()
    & master["target_days"].ne(
        recalculated_days
    )
).sum()

# Mandatory audit checks

checks = {
    "All master shipment IDs unique":
        master["shipment_id"].is_unique,

    "All training shipment IDs unique":
        train["shipment_id"].is_unique,

    "All excluded shipment IDs unique":
        excluded["shipment_id"].is_unique,

    "All high-confidence shipment IDs unique":
        high_train["shipment_id"].is_unique,

    "All metadata shipment IDs unique":
        metadata["shipment_id"].is_unique,

    "Training IDs match master eligibility":
        train_ids == expected_train_ids,

    "Excluded IDs match master eligibility":
        excluded_ids == expected_excluded_ids,

    "High-confidence IDs match master eligibility":
        high_ids == expected_high_ids,

    "Training metadata IDs match training":
        metadata_ids == train_ids,

    "No training and excluded overlap":
        len(train_ids & excluded_ids) == 0,

    "All master shipments accounted for":
        train_ids | excluded_ids
        == set(master["shipment_id"]),

    "High-confidence dataset is training subset":
        high_ids.issubset(train_ids),

    "Training feature whitelist correct":
        set(train.columns) == expected_columns,

    "Training targets match final master":
        bool(target_values_match),

    "Training features match final master":
        feature_mismatch_summary[
            "mismatched_records"
        ].sum() == 0,

    "No missing training values":
        not train.isna().any().any(),

    "No negative target durations":
        not train["target_days"].lt(0).any(),

    "Target duration calculation correct":
        target_calculation_mismatches == 0,

    "All selected tracking evidence valid":
        len(invalid_evidence) == 0,

    "No rejected OFD used as low-confidence label":
        not ofd_label_audit[
            "same_day_explicit_non_attempt_after_ofd"
        ].any(),

    "All master fallback dates valid":
        fallback["fallback_date_valid"].all(),

    "All confidence weights valid":
        weight_mismatches == 0,

    "No negative pickup availability delays":
        not pickup_audit[
            "pickup_delay_minutes"
        ].lt(0).any(),

    "No target chronology conflicts":
        not master[
            "target_chronology_conflict"
        ].any()
}

validation_summary = pd.DataFrame([
    {
        "check": name,
        "status": "PASS" if passed else "FAIL"
    }
    for name, passed in checks.items()
])

failed_checks = validation_summary.loc[
    validation_summary["status"].eq("FAIL")
]

# ==========================================
# PRINT REPORT
# ==========================================

print("========== FINAL TARGET QUALITY AUDIT ==========")

print("Master shipments:", len(master))
print("Training records:", len(train))
print("High-confidence records:", len(high_train))
print("Excluded records:", len(excluded))

print("\n========== AUDIT 1: MASTER LABEL CONFLICTS ==========")

print("Total conflicts:", len(conflicts))

print("\nConfidence versus difference direction:")

print(conflict_summary.to_string())

print("\nEvidence versus difference direction:")

print(conflict_evidence_summary.to_string())

print(
    "\nConflicts greater than one day:",
    len(large_conflicts)
)

print(
    "Medium or low confidence conflicts:",
    len(uncertain_conflicts)
)

print("\nLargest conflicts:")

print(
    conflicts.sort_values(
        "absolute_difference_days",
        ascending=False
    )[
        [
            "shipment_id",
            "courier",
            "original_master_first_attempt_date",
            "final_first_attempt_date",
            "difference_days",
            "target_confidence",
            "target_evidence_class"
        ]
    ].head(20).to_string(index=False)
)

print("\n========== AUDIT 2: SELECTED EVIDENCE ==========")

print(
    "Tracking-derived labels audited:",
    len(evidence_audit)
)

print("Invalid evidence records:", len(invalid_evidence))

print(
    "Selected dates with mixed non-attempt evidence:",
    len(mixed_same_day_evidence)
)

for column in evidence_checks:

    print(
        column + ":",
        evidence_audit[column].sum()
    )

print("\n========== AUDIT 3: UNCONFIRMED OFD LABELS ==========")

print("Unconfirmed OFD labels:", len(ofd_label_audit))

print("\nMaster agreement:")

print(
    ofd_label_audit["master_agreement"]
    .value_counts().to_string()
)

print(
    "Later strong evidence available:",
    ofd_label_audit[
        "later_strong_evidence_available"
    ].sum()
)

print(
    "No later strong evidence:",
    (~ofd_label_audit[
        "later_strong_evidence_available"
    ]).sum()
)

print(
    "Explicit non-attempt after selected OFD:",
    ofd_label_audit[
        "same_day_explicit_non_attempt_after_ofd"
    ].sum()
)

print("\nDays until later strong evidence:")

print(
    ofd_label_audit[
        "days_until_strong_evidence"
    ].describe().to_string()
)

print("\n========== AUDIT 4: REJECTED MASTER LABELS ==========")

print("Rejected existing master labels:", len(rejected_master))

print(
    rejected_master_audit[
        [
            "shipment_id",
            "courier",
            "actual_pickup_date",
            "master_first_attempt_date",
            "verified_rejection_reason"
        ]
    ].to_string(index=False)
)

print("\nRejection reasons:")

print(
    rejected_master_audit[
        "verified_rejection_reason"
    ].value_counts().to_string()
)

print("\n========== AUDIT 5: COMMON-SUBSET COMPARISON ==========")

print("Identical comparison shipments:", len(common))

print(
    common_summary.round(3)
    .to_string(index=False)
)

print("\n========== AUDIT 6: TARGET SENSITIVITY ==========")

print(
    sensitivity_summary.round(3)
    .to_string(index=False)
)

print("\nCommon-subset duration comparison:")

print(
    common_duration_summary.round(3)
    .to_string(index=False)
)

print("\n========== AUDIT 7: PICKUP AVAILABILITY ==========")

print("Tracking-derived pickups:", len(pickup_audit))

print(
    "Master fallback pickups:",
    master["actual_pickup_date_source"]
    .eq("MASTER_FALLBACK").sum()
)

print("\nPickup delay distribution in minutes:")

print(
    pickup_audit["pickup_delay_minutes"]
    .describe(
        percentiles=[0.5, 0.9, 0.95, 0.99]
    ).to_string()
)

print("\nPickup delay categories:")

print(
    pickup_delay_summary.round(3)
    .to_string(index=False)
)

print("\n========== AUDIT 8: MASTER FALLBACK ==========")

print("Master fallback labels:", len(fallback))

print(
    fallback[
        [
            "shipment_id",
            "courier",
            "actual_pickup_date",
            "final_first_attempt_date",
            "fallback_date_valid"
        ]
    ].to_string(index=False)
)

print("\n========== AUDIT 9: TRAINING INTEGRITY ==========")

print(feature_mismatch_summary.to_string(index=False))

print("\nConfidence weight mismatches:", weight_mismatches)

print(
    "Target calculation mismatches:",
    target_calculation_mismatches
)

print("\n========== FINAL VALIDATION CHECKLIST ==========")

print(validation_summary.to_string(index=False))

print("\nPassed checks:", len(checks) - len(failed_checks))

print("Failed checks:", len(failed_checks))

print(
    "Rejected labels requiring manual review:",
    rejected_master_audit[
        "verified_rejection_reason"
    ].eq("REQUIRES_MANUAL_REVIEW").sum()
)

print("\nOriginal datasets modified: 0")

# ==========================================
# SAVE AUDIT OUTPUTS
# ==========================================

outputs = {
    "target_conflict_quality_audit.csv":
        conflicts,

    "large_target_conflicts.csv":
        large_conflicts,

    "uncertain_target_conflicts.csv":
        uncertain_conflicts,

    "selected_target_evidence_audit.csv":
        evidence_audit,

    "invalid_target_evidence.csv":
        invalid_evidence,

    "mixed_same_day_attempt_evidence.csv":
        mixed_same_day_evidence,

    "unconfirmed_ofd_label_audit.csv":
        ofd_label_audit,

    "rejected_master_label_audit.csv":
        rejected_master_audit,

    "common_subset_rule_comparison.csv":
        common_summary,

    "target_definition_sensitivity.csv":
        sensitivity_summary,

    "common_subset_duration_comparison.csv":
        common_duration_summary,

    "pickup_information_availability_audit.csv":
        pickup_audit,

    "pickup_availability_delay_summary.csv":
        pickup_delay_summary,

    "delayed_pickup_information.csv":
        delayed_pickups,

    "master_fallback_label_audit.csv":
        fallback,

    "training_feature_integrity_audit.csv":
        feature_mismatch_summary,

    "final_target_validation_checklist.csv":
        validation_summary
}

for filename, dataframe in outputs.items():

    dataframe.to_csv(
        OUTPUT / filename,
        index=False
    )

print("\nAudit output files saved:", len(outputs))

if len(failed_checks) == 0:

    print(
        "\nSTRUCTURAL AUDIT PASSED."
    )

    print(
        "Review semantic findings before closing Step 4."
    )

else:

    print(
        "\nAUDIT FAILED. Review failed checks."
    )

    print(
        failed_checks.to_string(index=False)
    )
