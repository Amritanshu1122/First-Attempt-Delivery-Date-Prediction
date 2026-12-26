
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

master = pd.read_csv(
    OUTPUT / "final_shipment_master.csv",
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

keys = ["courier", "awb"]

assert master["shipment_id"].is_unique
assert not master.duplicated(keys).any()

# Parse dates and timestamps

for column in [
    "actual_pickup_date",
    "first_attempt_date",
    "delivery_date"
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

cutoff = pd.Timestamp(
    "2026-11-25 23:59:59",
    tz="Asia/Kolkata"
)

tracking = tracking.loc[
    tracking["event_timestamp"].notna()
    & tracking["event_timestamp"].le(cutoff)
].copy()

tracking = tracking.sort_values(
    keys + ["event_timestamp", "tracking_event_id"]
)

event_lookup = {
    key: group.copy()
    for key, group in tracking.groupby(keys)
}

strict_classes = [
    "CONFIRMED_ATTEMPT",
    "LIKELY_ATTEMPT"
]

balanced_classes = strict_classes + [
    "ATTEMPT_UNCERTAIN"
]

records = []
attempt_audit = []
excluded_events = []

# Helper function

def first_event(events):

    if events.empty:

        return pd.NaT, pd.NA, pd.NA, pd.NA

    row = events.iloc[0]

    return (
        row["event_date"],
        row["tracking_event_id"],
        row["attempt_classification"],
        row["description"]
    )


# Analyze each shipment

for _, row in master.iterrows():

    key = (row["courier"], row["awb"])

    events = event_lookup.get(
        key,
        tracking.iloc[0:0]
    ).copy()

    pickup = row["actual_pickup_datetime"]
    pickup_date = row["actual_pickup_date"]
    master_attempt = row["first_attempt_date"]

    attempt_events = events.loc[
        events["event_type"].isin([
            "OUT_FOR_DELIVERY",
            "DELIVERY_EXCEPTION",
            "DELIVERED"
        ])
    ].copy()

    # Exclude events before actual pickup

    if pd.notna(pickup):

        invalid = attempt_events.loc[
            attempt_events["event_timestamp"].lt(pickup)
        ]

        for _, event in invalid.iterrows():

            excluded_events.append({
                "shipment_id": row["shipment_id"],
                "tracking_event_id":
                    event["tracking_event_id"],
                "event_timestamp":
                    event["event_timestamp"],
                "reason": "BEFORE_ACTUAL_PICKUP"
            })

        attempt_events = attempt_events.loc[
            attempt_events["event_timestamp"].ge(pickup)
        ].copy()

    elif pd.notna(pickup_date):

        attempt_events = attempt_events.loc[
            attempt_events["event_date"].ge(pickup_date)
        ].copy()

    else:

        attempt_events = attempt_events.iloc[0:0]

    # Identify evidence categories

    strict = attempt_events.loc[
        attempt_events["attempt_classification"]
        .isin(strict_classes)
    ].copy()

    balanced = attempt_events.loc[
        attempt_events["attempt_classification"]
        .isin(balanced_classes)
    ].copy()

    non_attempt = attempt_events.loc[
        attempt_events["attempt_classification"]
        .eq("NOT_ATTEMPTED")
    ].copy()

    ofd = attempt_events.loc[
        attempt_events["event_type"]
        .eq("OUT_FOR_DELIVERY")
    ].copy()

    # Evaluate OFD events individually

    eligible_ofd_ids = []
    rejected_ofd_count = 0
    supported_ofd_count = 0
    uncertain_ofd_count = 0

    for _, event in ofd.iterrows():

        same_day_outcomes = attempt_events.loc[
            attempt_events["event_date"]
            .eq(event["event_date"])
            & attempt_events["event_timestamp"]
            .ge(event["event_timestamp"])
            & attempt_events["event_type"]
            .isin([
                "DELIVERY_EXCEPTION",
                "DELIVERED"
            ])
        ]

        supported = (
            same_day_outcomes["attempt_classification"]
            .isin(strict_classes)
            .any()
        )

        explicitly_not_attempted = (
            same_day_outcomes["attempt_classification"]
            .eq("NOT_ATTEMPTED")
            .any()
        )

        if explicitly_not_attempted:

            decision = "EXCLUDED_EXPLICIT_NON_ATTEMPT"

            rejected_ofd_count += 1

        elif supported:

            decision = "SUPPORTED_BY_SAME_DAY_OUTCOME"

            supported_ofd_count += 1

            eligible_ofd_ids.append(
                event["tracking_event_id"]
            )

        else:

            decision = "POSSIBLE_ATTEMPT_UNCONFIRMED"

            uncertain_ofd_count += 1

            eligible_ofd_ids.append(
                event["tracking_event_id"]
            )

        attempt_audit.append({
            "shipment_id": row["shipment_id"],
            "courier": row["courier"],
            "awb": row["awb"],
            "tracking_event_id":
                event["tracking_event_id"],
            "event_timestamp":
                event["event_timestamp"],
            "event_date": event["event_date"],
            "same_day_outcome_count":
                len(same_day_outcomes),
            "supported_outcome": supported,
            "explicit_non_attempt":
                explicitly_not_attempted,
            "decision": decision
        })

    # Inclusive rule

    eligible_ofd = ofd.loc[
        ofd["tracking_event_id"]
        .isin(eligible_ofd_ids)
    ]

    inclusive = pd.concat(
        [balanced, eligible_ofd],
        ignore_index=True
    ).sort_values(
        ["event_timestamp", "tracking_event_id"]
    )

    # Earliest attempt under each rule

    strict_date, strict_id, strict_class, strict_desc = (
        first_event(strict)
    )

    balanced_date, balanced_id, balanced_class, balanced_desc = (
        first_event(balanced)
    )

    inclusive_date, inclusive_id, inclusive_class, inclusive_desc = (
        first_event(inclusive)
    )

    first_ofd_date = (
        ofd["event_date"].min()
    )

    first_delivered_date = (
        attempt_events.loc[
            attempt_events["event_type"]
            .eq("DELIVERED"),
            "event_date"
        ].min()
    )

    record = {
        "shipment_id": row["shipment_id"],
        "courier": row["courier"],
        "awb": row["awb"],
        "actual_pickup_date": pickup_date,
        "actual_pickup_datetime": pickup,
        "master_first_attempt_date": master_attempt,
        "master_delivery_date": row["delivery_date"],
        "strict_attempt_date": strict_date,
        "strict_event_id": strict_id,
        "strict_classification": strict_class,
        "strict_description": strict_desc,
        "balanced_attempt_date": balanced_date,
        "balanced_event_id": balanced_id,
        "balanced_classification": balanced_class,
        "balanced_description": balanced_desc,
        "inclusive_attempt_date": inclusive_date,
        "inclusive_event_id": inclusive_id,
        "inclusive_classification": inclusive_class,
        "inclusive_description": inclusive_desc,
        "first_ofd_date": first_ofd_date,
        "first_delivered_date": first_delivered_date,
        "strict_event_count": len(strict),
        "balanced_event_count": len(balanced),
        "inclusive_event_count": len(inclusive),
        "non_attempt_event_count": len(non_attempt),
        "ofd_event_count": len(ofd),
        "rejected_ofd_count": rejected_ofd_count,
        "supported_ofd_count": supported_ofd_count,
        "uncertain_ofd_count": uncertain_ofd_count,
        "pickup_confidence": row["pickup_confidence"],
        "master_attempt_missing": pd.isna(master_attempt)
    }

    records.append(record)

results = pd.DataFrame(records)

# Compare each rule against master

summary_records = []

for rule in ["strict", "balanced", "inclusive"]:

    date_column = f"{rule}_attempt_date"

    results[date_column] = pd.to_datetime(
        results[date_column]
    )

    results[f"{rule}_difference_days"] = (
        results[date_column]
        - results["master_first_attempt_date"]
    ).dt.days

    results[f"{rule}_attempt_days"] = (
        results[date_column]
        - results["actual_pickup_date"]
    ).dt.days

    comparable = results.loc[
        results[date_column].notna()
        & results["master_first_attempt_date"].notna()
    ]

    difference = comparable[
        f"{rule}_difference_days"
    ]

    comparable_count = len(comparable)

    recovered = (
        results["master_attempt_missing"]
        & results[date_column].notna()
    ).sum()

    summary_records.append({
        "rule": rule.upper(),
        "derived_dates":
            results[date_column].notna().sum(),
        "coverage_pct":
            results[date_column].notna().mean() * 100,
        "comparable_shipments": comparable_count,
        "exact_matches": difference.eq(0).sum(),
        "within_one_day": difference.abs().le(1).sum(),
        "earlier_than_master": difference.lt(0).sum(),
        "later_than_master": difference.gt(0).sum(),
        "mean_absolute_difference":
            difference.abs().mean(),
        "mean_signed_difference":
            difference.mean(),
        "exact_agreement_pct":
            difference.eq(0).mean() * 100,
        "within_one_day_agreement_pct":
            difference.abs().le(1).mean() * 100,
        "missing_master_recovery_candidates":
            recovered,
        "negative_durations":
            results[f"{rule}_attempt_days"].lt(0).sum()
    })

summary = pd.DataFrame(summary_records)

# Identify disagreement between rules

rule_disagreement = results.loc[
    results[
        [
            "strict_attempt_date",
            "balanced_attempt_date",
            "inclusive_attempt_date"
        ]
    ].nunique(axis=1, dropna=False).gt(1)
].copy()

# Missing master labels

missing_master = results.loc[
    results["master_attempt_missing"]
].copy()

# Master and strict tracking disagreements

strict_conflicts = results.loc[
    results["strict_difference_days"].notna()
    & results["strict_difference_days"].ne(0)
].copy()

# No tracking-derived attempt

no_attempt_evidence = results.loc[
    results["inclusive_attempt_date"].isna()
].copy()

# Earlier uncertain candidates

earlier_uncertain = results.loc[
    results["inclusive_attempt_date"].notna()
    & results["strict_attempt_date"].notna()
    & results["inclusive_attempt_date"].lt(
        results["strict_attempt_date"]
    )
].copy()

# Courier-wise coverage

courier_records = []

for courier, group in results.groupby("courier"):

    for rule in ["strict", "balanced", "inclusive"]:

        difference = group[
            f"{rule}_difference_days"
        ].dropna()

        courier_records.append({
            "courier": courier,
            "rule": rule.upper(),
            "shipments": len(group),
            "derived_dates":
                group[f"{rule}_attempt_date"]
                .notna().sum(),
            "coverage_pct":
                group[f"{rule}_attempt_date"]
                .notna().mean() * 100,
            "comparable_shipments": len(difference),
            "exact_agreement_pct":
                difference.eq(0).mean() * 100,
            "within_one_day_agreement_pct":
                difference.abs().le(1).mean() * 100
        })

courier_summary = pd.DataFrame(courier_records)

ofd_audit = pd.DataFrame(
    attempt_audit,
    columns=[
        "shipment_id",
        "courier",
        "awb",
        "tracking_event_id",
        "event_timestamp",
        "event_date",
        "same_day_outcome_count",
        "supported_outcome",
        "explicit_non_attempt",
        "decision"
    ]
)

excluded_audit = pd.DataFrame(
    excluded_events,
    columns=[
        "shipment_id",
        "tracking_event_id",
        "event_timestamp",
        "reason"
    ]
)

# Print report

print("========== INPUT SUMMARY ==========")

print("Master shipments:", len(master))
print("Usable tracking events within cutoff:", len(tracking))
print("Missing master attempt dates:", len(missing_master))
print("Data extraction cutoff:", cutoff)

print("\n========== RULE COMPARISON ==========")

print(summary.round(3).to_string(index=False))

print("\n========== OFD EVENT VALIDATION ==========")

print(
    ofd_audit["decision"]
    .value_counts()
    .to_string()
)

print(
    "Explicit non-attempt events:",
    results["non_attempt_event_count"].sum()
)

print(
    "Attempt-related events before pickup:",
    len(excluded_audit)
)

print("\n========== RULE DISAGREEMENTS ==========")

print(
    "Shipments where rules disagree:",
    len(rule_disagreement)
)

print(
    "Earlier uncertain candidates than strict attempt:",
    len(earlier_uncertain)
)

print(
    rule_disagreement[
        [
            "shipment_id",
            "courier",
            "master_first_attempt_date",
            "strict_attempt_date",
            "balanced_attempt_date",
            "inclusive_attempt_date",
            "inclusive_description"
        ]
    ].head(25).to_string(index=False)
)

print("\n========== STRICT RULE CONFLICTS ==========")

print("Conflicting shipments:", len(strict_conflicts))

print(
    strict_conflicts["strict_difference_days"]
    .value_counts()
    .sort_index()
    .to_string()
)

print(
    strict_conflicts[
        [
            "shipment_id",
            "courier",
            "master_first_attempt_date",
            "strict_attempt_date",
            "strict_difference_days",
            "strict_description"
        ]
    ].head(25).to_string(index=False)
)

print("\n========== MISSING MASTER LABEL RECOVERY ==========")

for rule in ["strict", "balanced", "inclusive"]:

    print(
        rule.upper() + ":",
        missing_master[
            f"{rule}_attempt_date"
        ].notna().sum()
    )

print(
    missing_master[
        [
            "shipment_id",
            "courier",
            "actual_pickup_date",
            "strict_attempt_date",
            "balanced_attempt_date",
            "inclusive_attempt_date"
        ]
    ].head(20).to_string(index=False)
)

print("\n========== NO ATTEMPT EVIDENCE ==========")

print("Shipments:", len(no_attempt_evidence))

print(
    no_attempt_evidence[
        "master_attempt_missing"
    ].value_counts().to_string()
)

print("\n========== COURIER-WISE COMPARISON ==========")

print(
    courier_summary.round(3)
    .to_string(index=False)
)

print("\n========== DURATION STATISTICS ==========")

print(
    results[
        [
            "strict_attempt_days",
            "balanced_attempt_days",
            "inclusive_attempt_days"
        ]
    ].describe().to_string()
)

print("\n========== FINAL VALIDATION ==========")

print("Original shipments:", len(master))
print("Analyzed shipments:", len(results))

print(
    "Unique shipment IDs:",
    results["shipment_id"].is_unique
)

print(
    "All shipments accounted for:",
    set(master["shipment_id"])
    == set(results["shipment_id"])
)

print("Master attempt dates overwritten: 0")

assert len(results) == len(master)
assert results["shipment_id"].is_unique

assert set(master["shipment_id"]) == set(
    results["shipment_id"]
)

for rule in ["strict", "balanced", "inclusive"]:

    assert not results[
        f"{rule}_attempt_days"
    ].lt(0).any()

# Save outputs

results.to_csv(
    OUTPUT / "first_attempt_rule_comparison.csv",
    index=False
)

summary.to_csv(
    OUTPUT / "first_attempt_rule_summary.csv",
    index=False
)

courier_summary.to_csv(
    OUTPUT / "courier_attempt_rule_summary.csv",
    index=False
)

ofd_audit.to_csv(
    OUTPUT / "ofd_attempt_validation.csv",
    index=False
)

rule_disagreement.to_csv(
    OUTPUT / "first_attempt_rule_disagreements.csv",
    index=False
)

strict_conflicts.to_csv(
    OUTPUT / "master_attempt_date_conflicts.csv",
    index=False
)

missing_master.to_csv(
    OUTPUT / "missing_attempt_recovery_candidates.csv",
    index=False
)

no_attempt_evidence.to_csv(
    OUTPUT / "shipments_without_attempt_evidence.csv",
    index=False
)

earlier_uncertain.to_csv(
    OUTPUT / "earlier_uncertain_attempts.csv",
    index=False
)

excluded_audit.to_csv(
    OUTPUT / "excluded_pre_pickup_attempt_events.csv",
    index=False
)

print("\nFirst attempt rule analysis completed.")
