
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

tracking = pd.read_csv(
    OUTPUT / "usable_tracking_events.csv",
    dtype={
        "shipment_id": str,
        "awb": str,
        "tracking_event_id": str
    },
    low_memory=False
)

quarantine = pd.read_csv(
    OUTPUT / "quarantined_tracking_events.csv",
    dtype={"shipment_id": str, "awb": str},
    low_memory=False
)

original_master_count = len(master)
original_tracking_count = len(tracking)

keys = ["courier", "awb"]

assert master["shipment_id"].is_unique
assert not master.duplicated(keys).any()
assert tracking["tracking_event_id"].is_unique

# Parse master dates

for column in [
    "pickup_date",
    "first_attempt_date",
    "delivery_date"
]:

    master[column] = pd.to_datetime(
        master[column],
        format="%Y-%m-%d",
        errors="coerce"
    )

# Parse tracking timestamps

for column in [
    "event_timestamp",
    "first_available_at",
    "received_at",
    "first_fetched_at"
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

# Keep master-matched tracking records

matched = tracking.merge(
    master[keys],
    on=keys,
    how="inner",
    validate="many_to_one"
)

matched = matched.loc[
    matched["event_timestamp"].notna()
    & matched["timestamp_usable"].eq(True)
].copy()

matched = matched.sort_values(
    keys + ["event_timestamp"]
)

# Build event lookup

event_lookup = {
    key: group.copy()
    for key, group in matched.groupby(keys)
}

quarantine_counts = (
    quarantine.groupby(keys)
    .size()
    .to_dict()
)

# Event types expected after physical pickup

post_pickup_types = [
    "HUB_ARRIVAL",
    "HUB_DEPARTURE",
    "BAG_DISPATCHED",
    "BAG_RECEIVED",
    "BAGGED",
    "OUT_FOR_DELIVERY",
    "DELIVERY_EXCEPTION",
    "DELIVERED"
]

shipment_records = []
chronology_records = []

# Investigate every shipment

for _, row in master.iterrows():

    key = (
        row["courier"],
        row["awb"]
    )

    events = event_lookup.get(
        key,
        matched.iloc[0:0]
    )

    pickup_events = events.loc[
        events["event_type"].eq("PICKED_UP")
    ]

    scheduled_events = events.loc[
        events["event_type"].eq(
            "PICKUP_SCHEDULED"
        )
    ]

    pickup_failed_events = events.loc[
        events["event_type"].eq(
            "PICKUP_FAILED"
        )
    ]

    delivered_events = events.loc[
        events["event_type"].eq("DELIVERED")
    ]

    ofd_events = events.loc[
        events["event_type"].eq(
            "OUT_FOR_DELIVERY"
        )
    ]

    post_pickup_events = events.loc[
        events["event_type"].isin(
            post_pickup_types
        )
    ]

    order_events = events.loc[
        events["event_type"].eq(
            "ORDER_CREATED"
        )
    ]

    master_pickup = row["pickup_date"]

    master_attempt = row[
        "first_attempt_date"
    ]

    master_delivery = row["delivery_date"]

    tracking_pickup = pd.NaT
    tracking_delivery = pd.NaT
    pickup_timestamp = pd.NaT
    pickup_available_at = pd.NaT

    pickup_source = pd.NA
    pickup_event_id = pd.NA
    pickup_description = pd.NA

    pickup_delay_minutes = np.nan
    webhook_delay_minutes = np.nan
    api_fetch_delay_minutes = np.nan

    pickup_dates = (
        pickup_events["event_date"]
        .dropna()
        .unique()
    )

    delivery_dates = (
        delivered_events["event_date"]
        .dropna()
        .unique()
    )

    # Unique pickup date evidence

    if len(pickup_dates) == 1:

        pickup_record = (
            pickup_events.iloc[0]
        )

        tracking_pickup = pd.Timestamp(
            pickup_dates[0]
        )

        pickup_timestamp = pickup_record[
            "event_timestamp"
        ]

        pickup_available_at = pickup_record[
            "first_available_at"
        ]

        pickup_source = pickup_record[
            "source"
        ]

        pickup_event_id = pickup_record[
            "tracking_event_id"
        ]

        pickup_description = pickup_record[
            "description"
        ]

        if pd.notna(pickup_available_at):

            pickup_delay_minutes = (
                pickup_available_at
                - pickup_timestamp
            ).total_seconds() / 60

        if pd.notna(
            pickup_record["received_at"]
        ):

            webhook_delay_minutes = (
                pickup_record["received_at"]
                - pickup_timestamp
            ).total_seconds() / 60

        if pd.notna(
            pickup_record["first_fetched_at"]
        ):

            api_fetch_delay_minutes = (
                pickup_record["first_fetched_at"]
                - pickup_timestamp
            ).total_seconds() / 60

    if len(delivery_dates) == 1:

        tracking_delivery = pd.Timestamp(
            delivery_dates[0]
        )

    # Compare pickup dates

    difference_days = np.nan

    if len(pickup_dates) > 1:

        pickup_comparison = (
            "MULTIPLE_TRACKING_DATES"
        )

    elif pd.isna(master_pickup):

        if pd.notna(tracking_pickup):

            pickup_comparison = (
                "MASTER_MISSING_TRACKING_AVAILABLE"
            )

        else:

            pickup_comparison = (
                "BOTH_PICKUP_DATES_MISSING"
            )

    elif pd.isna(tracking_pickup):

        pickup_comparison = (
            "NO_PICKUP_TRACKING_EVIDENCE"
        )

    else:

        difference_days = (
            tracking_pickup - master_pickup
        ).days

        if difference_days == 0:

            pickup_comparison = "MATCH"

        elif difference_days > 0:

            pickup_comparison = (
                "TRACKING_PICKUP_LATER"
            )

        else:

            pickup_comparison = (
                "TRACKING_PICKUP_EARLIER"
            )

    # Check scheduling evidence

    scheduled_on_master_date = False
    failed_between_pickup_dates = False

    if pd.notna(master_pickup):

        scheduled_on_master_date = (
            scheduled_events["event_date"]
            .eq(master_pickup)
            .any()
        )

    if (
        pd.notna(master_pickup)
        and pd.notna(tracking_pickup)
        and tracking_pickup > master_pickup
    ):

        failed_between_pickup_dates = (
            pickup_failed_events["event_date"]
            .ge(master_pickup)
            & pickup_failed_events["event_date"]
            .lt(tracking_pickup)
        ).any()

    # Identify possible explanations

    possible_explanation = (
        "NOT_APPLICABLE"
    )

    if pickup_comparison == (
        "TRACKING_PICKUP_LATER"
    ):

        if failed_between_pickup_dates:

            possible_explanation = (
                "PICKUP_FAILURE_EVIDENCE"
            )

        elif scheduled_on_master_date:

            possible_explanation = (
                "SCHEDULED_VS_ACTUAL_POSSIBLE"
            )

        else:

            possible_explanation = (
                "UNEXPLAINED_LATER_PICKUP"
            )

    elif pickup_comparison == (
        "TRACKING_PICKUP_EARLIER"
    ):

        possible_explanation = (
            "UNEXPLAINED_EARLIER_PICKUP"
        )

    # Validate event chronology

    first_order_timestamp = (
        order_events["event_timestamp"].min()
    )

    first_ofd_timestamp = (
        ofd_events["event_timestamp"].min()
    )

    first_delivery_timestamp = (
        delivered_events[
            "event_timestamp"
        ].min()
    )

    first_post_pickup_timestamp = (
        post_pickup_events[
            "event_timestamp"
        ].min()
    )

    pickup_before_order = False
    post_events_before_pickup = 0
    post_events_before_master_pickup = 0
    delivery_before_tracking_pickup = False
    delivery_before_first_ofd = False
    master_attempt_before_tracking_pickup = False
    master_delivery_before_tracking_pickup = False

    if pd.notna(pickup_timestamp):

        if pd.notna(first_order_timestamp):

            pickup_before_order = (
                pickup_timestamp
                < first_order_timestamp
            )

        early_events = post_pickup_events.loc[
            post_pickup_events[
                "event_timestamp"
            ].lt(pickup_timestamp)
        ]

        post_events_before_pickup = len(
            early_events
        )

        for _, event in early_events.iterrows():

            chronology_records.append({
                "shipment_id":
                    row["shipment_id"],
                "courier": row["courier"],
                "awb": row["awb"],
                "tracking_event_id":
                    event["tracking_event_id"],
                "event_type":
                    event["event_type"],
                "event_timestamp":
                    event["event_timestamp"],
                "reference_timestamp":
                    pickup_timestamp,
                "issue":
                    "POST_EVENT_BEFORE_TRACKING_PICKUP"
            })

        if pd.notna(first_delivery_timestamp):

            delivery_before_tracking_pickup = (
                first_delivery_timestamp
                < pickup_timestamp
            )

        if pd.notna(master_attempt):

            master_attempt_before_tracking_pickup = (
                master_attempt < tracking_pickup
            )

        if pd.notna(master_delivery):

            master_delivery_before_tracking_pickup = (
                master_delivery < tracking_pickup
            )

    if pd.notna(master_pickup):

        early_master_events = (
            post_pickup_events.loc[
                post_pickup_events[
                    "event_date"
                ].lt(master_pickup)
            ]
        )

        post_events_before_master_pickup = len(
            early_master_events
        )

        for _, event in (
            early_master_events.iterrows()
        ):

            chronology_records.append({
                "shipment_id":
                    row["shipment_id"],
                "courier": row["courier"],
                "awb": row["awb"],
                "tracking_event_id":
                    event["tracking_event_id"],
                "event_type":
                    event["event_type"],
                "event_timestamp":
                    event["event_timestamp"],
                "reference_timestamp":
                    master_pickup,
                "issue":
                    "POST_EVENT_BEFORE_MASTER_PICKUP"
            })

    if (
        pd.notna(first_delivery_timestamp)
        and pd.notna(first_ofd_timestamp)
    ):

        delivery_before_first_ofd = (
            first_delivery_timestamp
            < first_ofd_timestamp
        )

    # Compare target durations

    master_duration = np.nan
    tracking_duration = np.nan

    if (
        pd.notna(master_pickup)
        and pd.notna(master_attempt)
    ):

        master_duration = (
            master_attempt - master_pickup
        ).days

    if (
        pd.notna(tracking_pickup)
        and pd.notna(master_attempt)
    ):

        tracking_duration = (
            master_attempt - tracking_pickup
        ).days

    # Validate current shipment status

    current_status = str(
        row["current_status"]
    ).strip().upper()

    has_delivered_event = (
        len(delivered_events) > 0
    )

    if (
        current_status == "DELIVERED"
        and has_delivered_event
    ):

        status_validation = (
            "DELIVERED_SUPPORTED"
        )

    elif current_status == "DELIVERED":

        status_validation = (
            "DELIVERED_NO_TRACKING_EVIDENCE"
        )

    elif has_delivered_event:

        status_validation = (
            "NON_DELIVERED_WITH_DELIVERY_EVENT"
        )

    else:

        status_validation = (
            "NO_DELIVERY_EVENT"
        )

    # Preserve earlier duplicate status flag

    status_needs_verification = (
        str(
            row.get(
                "status_needs_verification",
                False
            )
        ).strip().lower()
        in ["true", "1", "1.0"]
    )

    # Identify missing tracking evidence

    quarantine_count = quarantine_counts.get(
        key,
        0
    )

    # Preliminary pickup assessment
    # No master dates are overwritten

    if pickup_comparison == "MATCH":

        pickup_assessment = (
            "CONSISTENT"
        )

    elif pickup_comparison == (
        "MASTER_MISSING_TRACKING_AVAILABLE"
    ):

        pickup_assessment = (
            "RECOVERY_CANDIDATE"
        )

    elif pickup_comparison == (
        "NO_PICKUP_TRACKING_EVIDENCE"
    ):

        pickup_assessment = (
            "MASTER_ONLY_UNVERIFIED"
        )

    elif pickup_comparison == (
        "BOTH_PICKUP_DATES_MISSING"
    ):

        pickup_assessment = (
            "PICKUP_DATE_UNRESOLVED"
        )

    else:

        pickup_assessment = (
            "CONFLICT_REQUIRES_DECISION"
        )

    shipment_records.append({

        "shipment_id": row["shipment_id"],
        "courier": row["courier"],
        "awb": row["awb"],

        "master_pickup_date":
            master_pickup,

        "tracking_pickup_date":
            tracking_pickup,

        "pickup_difference_days":
            difference_days,

        "pickup_comparison":
            pickup_comparison,

        "pickup_assessment":
            pickup_assessment,

        "pickup_event_count":
            len(pickup_events),

        "unique_pickup_dates":
            len(pickup_dates),

        "pickup_tracking_event_id":
            pickup_event_id,

        "pickup_timestamp":
            pickup_timestamp,

        "pickup_source":
            pickup_source,

        "pickup_description":
            pickup_description,

        "pickup_first_available_at":
            pickup_available_at,

        "pickup_availability_delay_minutes":
            pickup_delay_minutes,

        "pickup_webhook_delay_minutes":
            webhook_delay_minutes,

        "pickup_api_fetch_delay_minutes":
            api_fetch_delay_minutes,

        "pickup_scheduled_event_count":
            len(scheduled_events),

        "pickup_failed_event_count":
            len(pickup_failed_events),

        "scheduled_on_master_date":
            scheduled_on_master_date,

        "failed_between_pickup_dates":
            failed_between_pickup_dates,

        "possible_explanation":
            possible_explanation,

        "master_first_attempt_date":
            master_attempt,

        "master_delivery_date":
            master_delivery,

        "tracking_delivery_date":
            tracking_delivery,

        "unique_delivery_dates":
            len(delivery_dates),

        "first_order_timestamp":
            first_order_timestamp,

        "first_ofd_timestamp":
            first_ofd_timestamp,

        "first_delivery_timestamp":
            first_delivery_timestamp,

        "first_post_pickup_timestamp":
            first_post_pickup_timestamp,

        "pickup_before_order":
            pickup_before_order,

        "post_events_before_tracking_pickup":
            post_events_before_pickup,

        "post_events_before_master_pickup":
            post_events_before_master_pickup,

        "delivery_before_tracking_pickup":
            delivery_before_tracking_pickup,

        "delivery_before_first_ofd":
            delivery_before_first_ofd,

        "master_attempt_before_tracking_pickup":
            master_attempt_before_tracking_pickup,

        "master_delivery_before_tracking_pickup":
            master_delivery_before_tracking_pickup,

        "master_based_attempt_days":
            master_duration,

        "tracking_based_attempt_days":
            tracking_duration,

        "current_status":
            current_status,

        "has_delivered_event":
            has_delivered_event,

        "status_needs_verification":
            status_needs_verification,

        "status_validation":
            status_validation,

        "usable_tracking_event_count":
            len(events),

        "quarantined_event_count":
            quarantine_count,

        "has_pickup_event":
            len(pickup_events) > 0,

        "has_ofd_event":
            len(ofd_events) > 0
    })

# Create shipment-level validation dataset

validation = pd.DataFrame(
    shipment_records
)

chronology_audit = pd.DataFrame(
    chronology_records,
    columns=[
        "shipment_id",
        "courier",
        "awb",
        "tracking_event_id",
        "event_type",
        "event_timestamp",
        "reference_timestamp",
        "issue"
    ]
)

# Separate pickup conflicts

pickup_conflicts = validation.loc[
    validation["pickup_comparison"].isin([
        "TRACKING_PICKUP_LATER",
        "TRACKING_PICKUP_EARLIER",
        "MULTIPLE_TRACKING_DATES"
    ])
].copy()

# Identify chronology conflicts

chronology_flags = [
    "pickup_before_order",
    "delivery_before_tracking_pickup",
    "delivery_before_first_ofd",
    "master_attempt_before_tracking_pickup",
    "master_delivery_before_tracking_pickup"
]

chronology_mask = (
    validation[chronology_flags].any(axis=1)
    | validation[
        "post_events_before_tracking_pickup"
    ].gt(0)
    | validation[
        "post_events_before_master_pickup"
    ].gt(0)
)

chronology_conflicts = validation.loc[
    chronology_mask
].copy()

# Previously conflicting shipment statuses

previous_status_conflicts = validation.loc[
    validation["status_needs_verification"]
].copy()

# All current status evidence conflicts

status_conflicts = validation.loc[
    validation["status_validation"].isin([
        "DELIVERED_NO_TRACKING_EVIDENCE",
        "NON_DELIVERED_WITH_DELIVERY_EVENT"
    ])
].copy()

# Missing pickup recovery candidates

pickup_recovery_candidates = validation.loc[
    validation["pickup_comparison"].eq(
        "MASTER_MISSING_TRACKING_AVAILABLE"
    )
].copy()

# Missing delivery recovery candidates

delivery_recovery_candidates = validation.loc[
    validation["master_delivery_date"].isna()
    & validation["tracking_delivery_date"].notna()
].copy()

# Missing tracking evidence

missing_tracking_evidence = validation.loc[
    ~validation["has_pickup_event"]
    | ~validation["has_delivered_event"]
    | ~validation["has_ofd_event"]
].copy()

# Summary tables

courier_summary = pd.crosstab(
    validation["courier"],
    validation["pickup_comparison"]
)

difference_summary = (
    pickup_conflicts[
        "pickup_difference_days"
    ]
    .value_counts()
    .sort_index()
    .rename_axis("difference_days")
    .reset_index(name="shipment_count")
)

explanation_summary = (
    pickup_conflicts[
        "possible_explanation"
    ]
    .value_counts()
    .rename_axis("possible_explanation")
    .reset_index(name="shipment_count")
)

# Print report

print("========== INPUT SUMMARY ==========")

print("Master shipments:", len(master))
print("Usable tracking events:", len(tracking))
print("Master-matched events:", len(matched))
print("Quarantined events:", len(quarantine))

print("\n========== PICKUP DATE COMPARISON ==========")

print(
    validation["pickup_comparison"]
    .value_counts()
    .to_string()
)

print("\nCourier-wise pickup comparison:")

print(courier_summary.to_string())

print("\n========== PICKUP DATE CONFLICTS ==========")

print(
    "Conflicting shipments:",
    len(pickup_conflicts)
)

print("\nDifference distribution in days:")

print(
    difference_summary.to_string(index=False)
)

print("\nConflict tracking sources:")

print(
    pickup_conflicts["pickup_source"]
    .value_counts(dropna=False)
    .to_string()
)

print("\n========== POSSIBLE EXPLANATIONS ==========")

print(
    explanation_summary.to_string(index=False)
)

print(
    "Pickup scheduled on master date:",
    pickup_conflicts[
        "scheduled_on_master_date"
    ].sum()
)

print(
    "Pickup failure between conflicting dates:",
    pickup_conflicts[
        "failed_between_pickup_dates"
    ].sum()
)

print("\n========== PICKUP AVAILABILITY DELAYS ==========")

delay_columns = [
    "pickup_availability_delay_minutes",
    "pickup_webhook_delay_minutes",
    "pickup_api_fetch_delay_minutes"
]

print(
    pickup_conflicts[delay_columns]
    .describe(
        percentiles=[0.5, 0.9, 0.95, 0.99]
    )
    .to_string()
)

print(
    "\nConflicting pickups with webhook delay above 24h:",
    pickup_conflicts[
        "pickup_webhook_delay_minutes"
    ].gt(1440).sum()
)

print("\n========== PICKUP CONFLICT EXAMPLES ==========")

print(
    pickup_conflicts[
        [
            "shipment_id",
            "courier",
            "awb",
            "master_pickup_date",
            "tracking_pickup_date",
            "pickup_difference_days",
            "pickup_source",
            "scheduled_on_master_date",
            "failed_between_pickup_dates",
            "possible_explanation"
        ]
    ].head(25).to_string(index=False)
)

print("\n========== CHRONOLOGICAL VALIDATION ==========")

for column in chronology_flags:

    print(
        column + ":",
        validation[column].sum()
    )

print(
    "Post-pickup events before tracking pickup:",
    validation[
        "post_events_before_tracking_pickup"
    ].sum()
)

print(
    "Shipments with post-events before tracking pickup:",
    validation[
        "post_events_before_tracking_pickup"
    ].gt(0).sum()
)

print(
    "Post-pickup events before master pickup:",
    validation[
        "post_events_before_master_pickup"
    ].sum()
)

print(
    "Shipments with post-events before master pickup:",
    validation[
        "post_events_before_master_pickup"
    ].gt(0).sum()
)

print(
    "Unique shipments with chronology flags:",
    len(chronology_conflicts)
)

print("\nChronology conflict examples:")

print(
    chronology_audit.head(20)
    .to_string(index=False)
)

print("\n========== IMPACT ON TARGET DURATION ==========")

duration_columns = [
    "master_based_attempt_days",
    "tracking_based_attempt_days"
]

print(
    pickup_conflicts[duration_columns]
    .describe()
    .to_string()
)

print(
    "Negative tracking-based attempt durations:",
    validation[
        "tracking_based_attempt_days"
    ].lt(0).sum()
)

print("\n========== PREVIOUS STATUS CONFLICTS ==========")

print(
    "Previously flagged shipments:",
    len(previous_status_conflicts)
)

print(
    previous_status_conflicts[
        [
            "shipment_id",
            "courier",
            "awb",
            "current_status",
            "master_delivery_date",
            "tracking_delivery_date",
            "status_validation"
        ]
    ].to_string(index=False)
)

print("\n========== ALL STATUS VALIDATION ==========")

print(
    validation["status_validation"]
    .value_counts()
    .to_string()
)

print("\n========== TRACKING COMPLETENESS ==========")

print(
    "Shipments without usable tracking events:",
    validation[
        "usable_tracking_event_count"
    ].eq(0).sum()
)

print(
    "Shipments without pickup events:",
    (~validation["has_pickup_event"]).sum()
)

print(
    "Shipments without OFD events:",
    (~validation["has_ofd_event"]).sum()
)

print(
    "Shipments without delivered events:",
    (~validation["has_delivered_event"]).sum()
)

print(
    "Master delivery dates present but no delivered event:",
    (
        validation["master_delivery_date"].notna()
        & ~validation["has_delivered_event"]
    ).sum()
)

print(
    "Shipments with quarantined events:",
    validation[
        "quarantined_event_count"
    ].gt(0).sum()
)

print("\n========== MISSING DATE RECOVERY POTENTIAL ==========")

print(
    "Missing master pickup dates:",
    master["pickup_date"].isna().sum()
)

print(
    "Missing pickup dates with unique tracking evidence:",
    len(pickup_recovery_candidates)
)

print(
    "Missing master delivery dates:",
    master["delivery_date"].isna().sum()
)

print(
    "Missing delivery dates with unique tracking evidence:",
    len(delivery_recovery_candidates)
)

print(
    "Missing first attempt dates:",
    master["first_attempt_date"].isna().sum()
)

print("\n========== FINAL VALIDATION ==========")

print("Original master shipments:", original_master_count)
print("Validated shipments:", len(validation))

print(
    "Unique shipment IDs:",
    validation["shipment_id"].is_unique
)

print(
    "All master shipments accounted for:",
    set(master["shipment_id"])
    == set(validation["shipment_id"])
)

print(
    "Original usable tracking records:",
    original_tracking_count
)

print("Master dates overwritten: 0")
print("Permanent records removed: 0")

assert len(validation) == original_master_count
assert validation["shipment_id"].is_unique

assert set(master["shipment_id"]) == set(
    validation["shipment_id"]
)

# Save outputs

validation.to_csv(
    OUTPUT / "shipment_chronology_validation.csv",
    index=False
)

pickup_conflicts.to_csv(
    OUTPUT / "pickup_date_conflicts.csv",
    index=False
)

chronology_conflicts.to_csv(
    OUTPUT / "shipment_chronology_conflicts.csv",
    index=False
)

chronology_audit.to_csv(
    OUTPUT / "tracking_chronology_event_audit.csv",
    index=False
)

previous_status_conflicts.to_csv(
    OUTPUT / "previous_status_conflict_validation.csv",
    index=False
)

status_conflicts.to_csv(
    OUTPUT / "shipment_status_evidence_conflicts.csv",
    index=False
)

pickup_recovery_candidates.to_csv(
    OUTPUT / "pickup_date_recovery_candidates.csv",
    index=False
)

delivery_recovery_candidates.to_csv(
    OUTPUT / "delivery_date_recovery_candidates.csv",
    index=False
)

missing_tracking_evidence.to_csv(
    OUTPUT / "shipment_tracking_completeness_issues.csv",
    index=False
)

courier_summary.to_csv(
    OUTPUT / "courier_pickup_comparison_summary.csv"
)

difference_summary.to_csv(
    OUTPUT / "pickup_difference_distribution.csv",
    index=False
)

explanation_summary.to_csv(
    OUTPUT / "pickup_conflict_explanation_summary.csv",
    index=False
)

print("\nShipment chronology validation completed.")
