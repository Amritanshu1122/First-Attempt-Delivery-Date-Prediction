
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

api = pd.read_csv(
    OUTPUT / "normalized_api_events.csv",
    dtype={
        "awb": str,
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

# Normalize timestamps and descriptions

def prepare_data(df):

    df = df.copy()

    df["event_timestamp"] = pd.to_datetime(
        df["event_timestamp"],
        format="mixed",
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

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

    return df


api = prepare_data(api)
webhook = prepare_data(webhook)

api["api_event_id"] = [
    f"API{i:06d}"
    for i in range(1, len(api) + 1)
]

# Validate event keys

def valid_events(df):

    return (
        df["event_timestamp"].notna()
        & df["awb"].notna()
        & df["courier"].notna()
        & df["courier"].ne("UNKNOWN")
        & df["event_type"].notna()
        & df["event_type"].ne("UNKNOWN")
    )


api_valid = api.loc[valid_events(api)].copy()

webhook_valid = webhook.loc[
    valid_events(webhook)
].copy()

print("========== INPUT DATA VALIDATION ==========")

print("Total API events:", len(api))
print("Total webhook events:", len(webhook))
print("Valid API events:", len(api_valid))
print("Valid webhook events:", len(webhook_valid))

print(
    "Invalid API events:",
    len(api) - len(api_valid)
)

print(
    "Invalid webhook events:",
    len(webhook) - len(webhook_valid)
)

# Investigate API internal duplicates

duplicate_columns = [
    "courier",
    "awb",
    "event_type",
    "event_timestamp",
    "normalized_description",
    "normalized_location"
]

api_duplicate_groups = api_valid[
    api_valid.duplicated(
        subset=duplicate_columns,
        keep=False
    )
].copy()

api_redundant = api_valid[
    api_valid.duplicated(
        subset=duplicate_columns,
        keep="first"
    )
].copy()

api_group_summary = (
    api_duplicate_groups
    .groupby(duplicate_columns, dropna=False)
    .agg(
        event_count=("api_event_id", "count"),
        response_count=("response_id", "nunique")
    )
    .reset_index()
)

print("\n========== API INTERNAL DUPLICATES ==========")

print(
    "Records involved in duplicate groups:",
    len(api_duplicate_groups)
)

print(
    "Potential redundant API records:",
    len(api_redundant)
)

print(
    "Total duplicate groups:",
    len(api_group_summary)
)

print(
    "Duplicate groups across multiple API responses:",
    api_group_summary["response_count"].gt(1).sum()
)

print(
    "Duplicate groups within one API response:",
    api_group_summary["response_count"].eq(1).sum()
)

print("\nCourier-wise potential redundant API records:")

print(api_redundant["courier"].value_counts())

# Temporary deduplication for matching analysis
# Original API dataset is not modified

api_analysis = api_valid.drop_duplicates(
    subset=duplicate_columns,
    keep="first"
).copy()

print(
    "\nAPI events after temporary deduplication:",
    len(api_analysis)
)

# Analyze timestamp precision

def timestamp_precision(df, source):

    result = df.copy()

    result["fractional_second"] = (
        result["event_timestamp"].dt.microsecond.ne(0)
        | result["event_timestamp"].dt.nanosecond.ne(0)
    )

    result["minute_aligned"] = (
        result["event_timestamp"].dt.second.eq(0)
        & ~result["fractional_second"]
    )

    summary = result.groupby("courier").agg(
        total_events=("awb", "count"),
        fractional_second_events=(
            "fractional_second", "sum"
        ),
        minute_aligned_events=(
            "minute_aligned", "sum"
        )
    ).reset_index()

    summary["whole_second_events"] = (
        summary["total_events"]
        - summary["fractional_second_events"]
    )

    summary["source"] = source

    return summary


precision_summary = pd.concat(
    [
        timestamp_precision(api_analysis, "API"),
        timestamp_precision(webhook_valid, "WEBHOOK")
    ],
    ignore_index=True
)

print("\n========== TIMESTAMP PRECISION ==========")

print(precision_summary.to_string(index=False))

# Prepare cross-source candidate pairs

keys = ["courier", "awb", "event_type"]

api_candidates = api_analysis[
    keys + [
        "api_event_id",
        "event_timestamp",
        "normalized_description",
        "normalized_location"
    ]
].rename(columns={
    "event_timestamp": "api_timestamp",
    "normalized_description": "api_description",
    "normalized_location": "api_location"
})

webhook_candidates = webhook_valid[
    keys + [
        "event_id",
        "event_timestamp",
        "normalized_description",
        "normalized_location"
    ]
].rename(columns={
    "event_id": "webhook_event_id",
    "event_timestamp": "webhook_timestamp",
    "normalized_description": "webhook_description",
    "normalized_location": "webhook_location"
})

# This many-to-many join generates candidates only.
# It is not the final consolidated dataset.

candidates = api_candidates.merge(
    webhook_candidates,
    on=keys,
    how="inner"
)

print("\n========== CROSS-SOURCE CANDIDATES ==========")

print(
    "Candidate pairs before timestamp filtering:",
    len(candidates)
)

# Calculate timestamp differences

candidates["signed_difference_seconds"] = (
    candidates["api_timestamp"]
    - candidates["webhook_timestamp"]
).dt.total_seconds()

candidates["absolute_difference_seconds"] = (
    candidates["signed_difference_seconds"].abs()
)

# Keep candidates within a 5-minute analysis window

nearby = candidates[
    candidates["absolute_difference_seconds"] <= 300
].copy()

# Compare descriptions

nearby["description_match"] = (
    nearby["api_description"].ne("")
    & nearby["webhook_description"].ne("")
    & nearby["api_description"].eq(
        nearby["webhook_description"]
    )
)

# Compare locations

nearby["location_missing"] = (
    nearby["api_location"].eq("")
    | nearby["webhook_location"].eq("")
)

nearby["location_match"] = (
    ~nearby["location_missing"]
    & nearby["api_location"].eq(
        nearby["webhook_location"]
    )
)

nearby["location_conflict"] = (
    ~nearby["location_missing"]
    & ~nearby["location_match"]
)

# Test second and minute alignment

nearby["same_second"] = (
    nearby["api_timestamp"].dt.floor("s")
    == nearby["webhook_timestamp"].dt.floor("s")
)

nearby["same_minute"] = (
    nearby["api_timestamp"].dt.floor("min")
    == nearby["webhook_timestamp"].dt.floor("min")
)

# Categorize timestamp differences

def classify_difference(seconds):

    if seconds == 0:
        return "EXACT_MATCH"

    if seconds <= 1:
        return "WITHIN_1_SECOND"

    if seconds <= 5:
        return "WITHIN_5_SECONDS"

    if seconds <= 30:
        return "WITHIN_30_SECONDS"

    if seconds <= 60:
        return "WITHIN_60_SECONDS"

    return "WITHIN_5_MINUTES"


nearby["difference_category"] = (
    nearby["absolute_difference_seconds"]
    .apply(classify_difference)
)

# Analyze matching windows

window_results = []

for courier, group in nearby.groupby("courier"):

    for threshold in [0, 1, 5, 30, 60, 300]:

        selected = group[
            group["absolute_difference_seconds"]
            <= threshold
        ]

        window_results.append({
            "courier": courier,
            "threshold_seconds": threshold,
            "candidate_pairs": len(selected),
            "unique_api_events": (
                selected["api_event_id"].nunique()
            ),
            "unique_webhook_events": (
                selected["webhook_event_id"].nunique()
            ),
            "description_matches": (
                selected["description_match"].sum()
            ),
            "location_matches": (
                selected["location_match"].sum()
            ),
            "location_conflicts": (
                selected["location_conflict"].sum()
            ),
            "missing_location_pairs": (
                selected["location_missing"].sum()
            )
        })

window_summary = pd.DataFrame(window_results)

print("\n========== MATCHING WINDOW ANALYSIS ==========")

print(window_summary.to_string(index=False))

print("\n========== TIMESTAMP DIFFERENCE DISTRIBUTION ==========")

print(
    pd.crosstab(
        nearby["courier"],
        nearby["difference_category"]
    ).to_string()
)

# Identify potentially ambiguous matches

nearby["api_candidate_count"] = (
    nearby.groupby("api_event_id")[
        "webhook_event_id"
    ].transform("nunique")
)

nearby["webhook_candidate_count"] = (
    nearby.groupby("webhook_event_id")[
        "api_event_id"
    ].transform("nunique")
)

ambiguous = nearby[
    nearby["api_candidate_count"].gt(1)
    | nearby["webhook_candidate_count"].gt(1)
].copy()

print("\n========== AMBIGUOUS MATCHES ==========")

print("Ambiguous candidate pairs:", len(ambiguous))

print(
    "API events with multiple webhook candidates:",
    nearby.loc[
        nearby["api_candidate_count"] > 1,
        "api_event_id"
    ].nunique()
)

print(
    "Webhook events with multiple API candidates:",
    nearby.loc[
        nearby["webhook_candidate_count"] > 1,
        "webhook_event_id"
    ].nunique()
)

# Identify nearest candidates for inspection

nearest = nearby.sort_values(
    [
        "absolute_difference_seconds",
        "description_match",
        "location_match",
        "webhook_event_id"
    ],
    ascending=[True, False, False, True]
).drop_duplicates(
    subset=["api_event_id"],
    keep="first"
).copy()

# Nearest candidates are not confirmed matches

nearest_summary = nearest.groupby("courier").agg(
    nearest_candidate_count=("api_event_id", "count"),
    median_difference_seconds=(
        "absolute_difference_seconds", "median"
    ),
    p95_difference_seconds=(
        "absolute_difference_seconds",
        lambda x: x.quantile(0.95)
    ),
    maximum_difference_seconds=(
        "absolute_difference_seconds", "max"
    ),
    same_second_matches=("same_second", "sum"),
    same_minute_matches=("same_minute", "sum"),
    description_matches=("description_match", "sum"),
    location_conflicts=("location_conflict", "sum"),
    missing_location_pairs=("location_missing", "sum")
).round(3)

print("\n========== NEAREST CANDIDATE ANALYSIS ==========")

print(nearest_summary.to_string())

print("\n========== NON-EXACT TIMESTAMP EXAMPLES ==========")

sample = nearest[
    nearest["absolute_difference_seconds"] > 0
]

print(
    sample[
        [
            "courier",
            "awb",
            "event_type",
            "api_timestamp",
            "webhook_timestamp",
            "absolute_difference_seconds",
            "description_match",
            "location_match"
        ]
    ].head(30).to_string(index=False)
)

# Identify possible location recovery candidates

location_recovery_candidates = nearby[
    nearby["location_missing"]
    & (
        nearby["api_location"].ne("")
        | nearby["webhook_location"].ne("")
    )
].copy()

print("\n========== LOCATION RECOVERY OPPORTUNITIES ==========")

print(
    "Potential location recovery pairs:",
    len(location_recovery_candidates)
)

print("\n========== FINAL VALIDATION ==========")

print("Original API records preserved:", len(api))
print("Original webhook records preserved:", len(webhook))

print(
    "API candidate IDs unique:",
    api_analysis["api_event_id"].is_unique
)

print(
    "Webhook event IDs unique:",
    webhook_valid["event_id"].is_unique
)

print("Permanent records removed: 0")
print("Cross-source events merged: 0")

assert api_analysis["api_event_id"].is_unique
assert webhook_valid["event_id"].is_unique

# Save investigation outputs

api_duplicate_groups.to_csv(
    OUTPUT / "api_internal_duplicate_records.csv",
    index=False
)

api_group_summary.to_csv(
    OUTPUT / "api_duplicate_group_summary.csv",
    index=False
)

precision_summary.to_csv(
    OUTPUT / "tracking_timestamp_precision.csv",
    index=False
)

nearby.to_csv(
    OUTPUT / "cross_source_event_candidates.csv",
    index=False
)

window_summary.to_csv(
    OUTPUT / "timestamp_matching_window_summary.csv",
    index=False
)

ambiguous.to_csv(
    OUTPUT / "ambiguous_event_matches.csv",
    index=False
)

nearest.to_csv(
    OUTPUT / "nearest_event_candidates.csv",
    index=False
)

nearest_summary.to_csv(
    OUTPUT / "nearest_event_matching_summary.csv"
)

location_recovery_candidates.to_csv(
    OUTPUT / "potential_location_recovery.csv",
    index=False
)

print("\nTimestamp matching investigation completed.")
