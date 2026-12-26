
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

tracking = pd.read_csv(
    OUTPUT / "consolidated_tracking_events.csv",
    dtype={
        "awb": str,
        "shipment_id": str,
        "api_event_id": str,
        "webhook_event_id": str,
        "scan_code": str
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
    "matching_timestamp",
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

# Preserve original event timestamp

tracking["original_event_timestamp"] = (
    tracking["event_timestamp"]
)

tracking["original_matching_timestamp"] = (
    tracking["matching_timestamp"]
)

# Establish screening range using pickup dates

master["pickup_date"] = pd.to_datetime(
    master["pickup_date"],
    format="%Y-%m-%d",
    errors="coerce"
)

valid_pickup_dates = master.loc[
    master["pickup_date"].dt.year.eq(2026),
    "pickup_date"
].dropna()

assert not valid_pickup_dates.empty

lower_bound = (
    valid_pickup_dates.min()
    - pd.Timedelta(days=30)
).tz_localize("Asia/Kolkata")

upper_bound = (
    valid_pickup_dates.max()
    + pd.Timedelta(days=30)
).tz_localize("Asia/Kolkata")

# Normalize description and location

tracking["normalized_description"] = (
    tracking["description"]
    .fillna("")
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

tracking["normalized_location"] = (
    tracking["location"]
    .fillna("")
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

# Identify suspicious timestamps

tracking["timestamp_issue"] = "NONE"

zero_epoch_mask = (
    tracking["event_timestamp"].dt.year.eq(1970)
    & tracking["courier"].eq("BlueKite Express")
    & tracking["source"].eq("PULL_API")
    & pd.to_numeric(
        tracking["api_raw_timestamp"],
        errors="coerce"
    ).eq(0)
)

incorrect_year_mask = (
    tracking["event_timestamp"].dt.year.eq(2025)
    & tracking["source"].eq("PULL_API")
)

tracking.loc[
    zero_epoch_mask,
    "timestamp_issue"
] = "ZERO_EPOCH"

tracking.loc[
    incorrect_year_mask,
    "timestamp_issue"
] = "SUSPECTED_INCORRECT_YEAR"

outside_range_mask = (
    tracking["event_timestamp"].lt(lower_bound)
    | tracking["event_timestamp"].gt(upper_bound)
    | tracking["event_timestamp"].isna()
)

tracking.loc[
    outside_range_mask
    & tracking["timestamp_issue"].eq("NONE"),
    "timestamp_issue"
] = "OTHER_TIMESTAMP_ISSUE"

suspicious_mask = (
    tracking["timestamp_issue"].ne("NONE")
)

suspicious = tracking.loc[
    suspicious_mask
].copy()

# Identify valid independent reference events

reference = tracking.loc[
    ~suspicious_mask
    & tracking["event_timestamp"].notna()
    & tracking["event_timestamp"].ge(lower_bound)
    & tracking["event_timestamp"].le(upper_bound)
    & tracking["webhook_event_id"].notna()
    & tracking["webhook_event_timestamp"].notna()
    & tracking["normalized_description"].ne("")
    & tracking["first_available_at"].ge(
        tracking["event_timestamp"]
    )
].copy()

# Attach master pickup dates for validation

pickup_lookup = master.set_index(
    ["courier", "awb"]
)["pickup_date"]

assert pickup_lookup.index.is_unique

# Initialize recovery columns

tracking["timestamp_recovery_status"] = (
    "NOT_REQUIRED"
)

tracking["timestamp_recovery_method"] = pd.NA

tracking["timestamp_recovered"] = False

tracking["recovery_candidate_count"] = 0

tracking["recovery_reference_event_id"] = pd.NA

tracking["recovery_reference_webhook_id"] = pd.NA

tracking["proposed_year_timestamp"] = pd.Series(
    pd.NaT,
    index=tracking.index,
    dtype=tracking["event_timestamp"].dtype
)

tracking["timestamp_usable"] = (
    ~suspicious_mask
)

# Group reference events for efficient lookup

reference_groups = {
    key: group.copy()
    for key, group in reference.groupby(
        [
            "courier",
            "awb",
            "event_type",
            "normalized_description"
        ]
    )
}

candidate_audit = []

# Events expected after pickup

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

# Investigate suspicious records

for index, row in suspicious.iterrows():

    issue = row["timestamp_issue"]

    key = (
        row["courier"],
        row["awb"],
        row["event_type"],
        row["normalized_description"]
    )

    # Remove invalid working timestamps
    # Original values remain preserved

    tracking.at[
        index,
        "event_timestamp"
    ] = pd.NaT

    tracking.at[
        index,
        "matching_timestamp"
    ] = pd.NaT

    tracking.at[
        index,
        "timestamp_recovery_status"
    ] = "UNRESOLVED"

    if issue == "SUSPECTED_INCORRECT_YEAR":

        proposed = (
            row["event_timestamp"]
            + pd.DateOffset(years=1)
        )

        tracking.at[
            index,
            "proposed_year_timestamp"
        ] = proposed

    else:

        proposed = pd.NaT

    candidates = reference_groups.get(key)

    if candidates is None:

        continue

    candidates = candidates.copy()

    # Reject empty descriptions

    if row["normalized_description"] == "":

        continue

    # Reject conflicting locations

    if row["normalized_location"] != "":

        candidates = candidates.loc[
            candidates["normalized_location"].eq("")
            | candidates["normalized_location"].eq(
                row["normalized_location"]
            )
        ]

    # Require matching attempt classification

    candidates = candidates.loc[
        candidates["attempt_classification"].eq(
            row["attempt_classification"]
        )
    ]

    # Candidate must exist before API fetch

    candidates = candidates.loc[
        candidates["webhook_event_timestamp"].le(
            row["first_fetched_at"]
        )
    ]

    # Verify candidate against known pickup date

    pickup_date = pickup_lookup.get(
        (row["courier"], row["awb"]),
        pd.NaT
    )

    if pd.notna(pickup_date):

        candidate_dates = (
            candidates["webhook_event_timestamp"]
            .dt.tz_localize(None)
            .dt.normalize()
        )

        if row["event_type"] == "PICKED_UP":

            candidates = candidates.loc[
                candidate_dates.eq(pickup_date)
            ]

        elif row["event_type"] in post_pickup_events:

            candidates = candidates.loc[
                candidate_dates.ge(pickup_date)
            ]

    # Year correction requires independent evidence

    if issue == "SUSPECTED_INCORRECT_YEAR":

        if (
            proposed < lower_bound
            or proposed > upper_bound
        ):

            continue

        if row["courier"] in [
            "BlueKite Express",
            "Ranger Logistics"
        ]:

            candidates = candidates.loc[
                candidates[
                    "webhook_event_timestamp"
                ].dt.floor("s").eq(
                    proposed.floor("s")
                )
            ]

        else:

            candidates = candidates.loc[
                candidates[
                    "webhook_event_timestamp"
                ].eq(proposed)
            ]

        method = "YEAR_CORRECTION_WEBHOOK_MATCH"

    elif issue == "ZERO_EPOCH":

        # For zero timestamps, require matching
        # non-empty location as extra evidence

        if row["normalized_location"] == "":

            continue

        candidates = candidates.loc[
            candidates["normalized_location"].eq(
                row["normalized_location"]
            )
        ]

        method = "ZERO_EPOCH_WEBHOOK_MATCH"

    else:

        continue

    # Record all eligible candidates

    candidate_count = len(candidates)

    tracking.at[
        index,
        "recovery_candidate_count"
    ] = candidate_count

    for _, candidate in candidates.iterrows():

        candidate_audit.append({
            "affected_tracking_event_id":
                row["tracking_event_id"],

            "reference_tracking_event_id":
                candidate["tracking_event_id"],

            "reference_webhook_event_id":
                candidate["webhook_event_id"],

            "courier": row["courier"],

            "awb": row["awb"],

            "event_type": row["event_type"],

            "timestamp_issue": issue,

            "original_timestamp":
                row["original_event_timestamp"],

            "proposed_year_timestamp": proposed,

            "reference_timestamp":
                candidate["webhook_event_timestamp"],

            "candidate_count": candidate_count,

            "recovery_method": method
        })

    # Recover only unique matches

    if candidate_count == 1:

        candidate = candidates.iloc[0]

        # Use corrected API precision for year
        # errors, webhook timestamp for zero epoch

        if issue == "SUSPECTED_INCORRECT_YEAR":

            recovered_timestamp = proposed

        else:

            recovered_timestamp = (
                candidate["webhook_event_timestamp"]
            )

        # Final availability validation

        if recovered_timestamp > row["first_fetched_at"]:

            continue

        tracking.at[
            index,
            "event_timestamp"
        ] = recovered_timestamp

        tracking.at[
            index,
            "timestamp_recovery_status"
        ] = "RECOVERED"

        tracking.at[
            index,
            "timestamp_recovery_method"
        ] = method

        tracking.at[
            index,
            "timestamp_recovered"
        ] = True

        tracking.at[
            index,
            "timestamp_usable"
        ] = True

        tracking.at[
            index,
            "recovery_reference_event_id"
        ] = candidate["tracking_event_id"]

        tracking.at[
            index,
            "recovery_reference_webhook_id"
        ] = candidate["webhook_event_id"]

    elif candidate_count > 1:

        tracking.at[
            index,
            "timestamp_recovery_status"
        ] = "AMBIGUOUS"

# Prevent multiple suspicious records from
# claiming the same reference event

recovered_mask = tracking[
    "timestamp_recovered"
]

recovered_rows = tracking.loc[
    recovered_mask
]

shared_reference_ids = recovered_rows.loc[
    recovered_rows[
        "recovery_reference_event_id"
    ].duplicated(keep=False),
    "recovery_reference_event_id"
]

shared_reference_mask = (
    tracking["timestamp_recovered"]
    & tracking["recovery_reference_event_id"].isin(
        shared_reference_ids
    )
)

tracking.loc[
    shared_reference_mask,
    "timestamp_recovery_status"
] = "AMBIGUOUS_SHARED_REFERENCE"

tracking.loc[
    shared_reference_mask,
    "timestamp_recovered"
] = False

tracking.loc[
    shared_reference_mask,
    "timestamp_usable"
] = False

tracking.loc[
    shared_reference_mask,
    "event_timestamp"
] = pd.NaT

# Recalculate matching timestamps

tracking["matching_timestamp"] = (
    tracking["event_timestamp"]
)

precision_mask = tracking["courier"].isin(
    [
        "BlueKite Express",
        "Ranger Logistics"
    ]
)

tracking.loc[
    precision_mask,
    "matching_timestamp"
] = tracking.loc[
    precision_mask,
    "event_timestamp"
].dt.floor("s")

# Recalculate availability delay

tracking["availability_delay_seconds"] = (
    tracking["first_available_at"]
    - tracking["event_timestamp"]
).dt.total_seconds()

tracking["availability_delay_days"] = (
    tracking["availability_delay_seconds"]
    / 86400
)

tracking["availability_before_event"] = (
    tracking["availability_delay_seconds"].lt(0)
)

# Separate recovery outcomes

affected = tracking.loc[
    suspicious_mask
].copy()

recovered = affected.loc[
    affected["timestamp_recovered"]
].copy()

unresolved = affected.loc[
    ~affected["timestamp_recovered"]
].copy()

ambiguous = affected.loc[
    affected["timestamp_recovery_status"]
    .str.startswith("AMBIGUOUS")
].copy()

# Identify duplicate signatures after recovery

usable = tracking.loc[
    tracking["timestamp_usable"]
].copy()

duplicate_columns = [
    "courier",
    "awb",
    "event_type",
    "matching_timestamp",
    "normalized_description"
]

duplicate_mask = usable.duplicated(
    subset=duplicate_columns,
    keep=False
)

new_duplicates = usable.loc[
    duplicate_mask
].copy()

# Create explicit merge candidate references

merge_candidates = recovered[
    [
        "tracking_event_id",
        "recovery_reference_event_id",
        "recovery_reference_webhook_id",
        "courier",
        "awb",
        "event_type",
        "original_event_timestamp",
        "event_timestamp",
        "timestamp_recovery_method"
    ]
].copy()

# Audit recovery decisions

audit_columns = [
    "affected_tracking_event_id",
    "reference_tracking_event_id",
    "reference_webhook_event_id",
    "courier",
    "awb",
    "event_type",
    "timestamp_issue",
    "original_timestamp",
    "proposed_year_timestamp",
    "reference_timestamp",
    "candidate_count",
    "recovery_method"
]

candidate_audit = pd.DataFrame(
    candidate_audit,
    columns=audit_columns
)

# Summarize recovery outcomes

recovery_summary = pd.crosstab(
    affected["timestamp_issue"],
    affected["timestamp_recovery_status"]
)

courier_summary = pd.crosstab(
    affected["courier"],
    affected["timestamp_recovery_status"]
)

# Final validation

remaining_invalid_years = (
    tracking["event_timestamp"]
    .dt.year.isin([1970, 2025])
    .sum()
)

usable_outside_range = (
    usable["event_timestamp"].lt(lower_bound)
    | usable["event_timestamp"].gt(upper_bound)
).sum()

print("========== INPUT VALIDATION ==========")

print("Original tracking events:", original_count)
print("Screening lower bound:", lower_bound)
print("Screening upper bound:", upper_bound)
print("Suspicious events:", len(suspicious))

print(
    "Zero epoch events:",
    zero_epoch_mask.sum()
)

print(
    "Suspected incorrect year events:",
    incorrect_year_mask.sum()
)

print(
    "Valid webhook reference events:",
    len(reference)
)

print("\n========== RECOVERY RESULTS ==========")

print("Recovered timestamps:", len(recovered))
print("Unresolved timestamps:", len(unresolved))
print("Ambiguous timestamps:", len(ambiguous))

print(
    "Recovery percentage:",
    round(
        len(recovered) / len(suspicious) * 100,
        2
    ) if len(suspicious) else 0
)

print("\nRecovery by issue:")

print(recovery_summary.to_string())

print("\nRecovery by courier:")

print(courier_summary.to_string())

print("\n========== RECOVERY EXAMPLES ==========")

display_columns = [
    "tracking_event_id",
    "courier",
    "awb",
    "event_type",
    "original_event_timestamp",
    "event_timestamp",
    "timestamp_recovery_method",
    "recovery_reference_event_id"
]

print(
    recovered[display_columns]
    .head(20)
    .to_string(index=False)
)

print("\n========== UNRESOLVED EVENTS ==========")

print(
    unresolved[
        [
            "tracking_event_id",
            "courier",
            "awb",
            "event_type",
            "original_event_timestamp",
            "proposed_year_timestamp",
            "timestamp_recovery_status",
            "recovery_candidate_count"
        ]
    ].head(20).to_string(index=False)
)

print("\n========== POST-RECOVERY DUPLICATES ==========")

print(
    "Records sharing matching signatures:",
    len(new_duplicates)
)

print(
    "Recovery merge candidates:",
    len(merge_candidates)
)

print(
    "Shared reference conflicts:",
    shared_reference_mask.sum()
)

print("\n========== UPDATED AVAILABILITY STATISTICS ==========")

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

print("Original records:", original_count)
print("Final records:", len(tracking))

print(
    "Usable event timestamps:",
    tracking["timestamp_usable"].sum()
)

print(
    "Missing working timestamps:",
    tracking["event_timestamp"].isna().sum()
)

print(
    "Remaining 1970 or 2025 working timestamps:",
    remaining_invalid_years
)

print(
    "Usable timestamps outside screening range:",
    usable_outside_range
)

print(
    "Negative availability delays:",
    tracking["availability_before_event"].sum()
)

print(
    "Unique tracking event IDs:",
    tracking["tracking_event_id"].is_unique
)

print(
    "All suspicious records accounted for:",
    len(suspicious) == len(recovered) + len(unresolved)
)

print("Permanent records removed: 0")

assert original_count == len(tracking)
assert tracking["tracking_event_id"].is_unique
assert remaining_invalid_years == 0
assert usable_outside_range == 0

assert len(suspicious) == (
    len(recovered) + len(unresolved)
)

assert tracking.loc[
    tracking["timestamp_usable"],
    "event_timestamp"
].notna().all()

# Save recovery outputs

tracking.to_csv(
    OUTPUT / "timestamp_recovered_tracking_events.csv",
    index=False
)

recovered.to_csv(
    OUTPUT / "recovered_tracking_timestamps.csv",
    index=False
)

unresolved.to_csv(
    OUTPUT / "unresolved_tracking_timestamps.csv",
    index=False
)

ambiguous.to_csv(
    OUTPUT / "ambiguous_timestamp_recovery.csv",
    index=False
)

candidate_audit.to_csv(
    OUTPUT / "timestamp_recovery_candidates.csv",
    index=False
)

new_duplicates.to_csv(
    OUTPUT / "post_recovery_duplicate_records.csv",
    index=False
)

merge_candidates.to_csv(
    OUTPUT / "timestamp_recovery_merge_candidates.csv",
    index=False
)

recovery_summary.to_csv(
    OUTPUT / "timestamp_recovery_summary.csv"
)

courier_summary.to_csv(
    OUTPUT / "courier_timestamp_recovery_summary.csv"
)

print("\nTimestamp recovery investigation completed.")
