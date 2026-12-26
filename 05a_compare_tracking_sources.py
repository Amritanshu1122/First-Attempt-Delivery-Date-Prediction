
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

master = pd.read_csv(
    OUTPUT / "final_clean_shipments.csv",
    dtype={"awb": str, "shipment_id": str}
)

api = pd.read_csv(
    OUTPUT / "parsed_api_events.csv",
    dtype={
        "awb": str,
        "scan_code": str,
        "event_city": str
    },
    low_memory=False
)

webhook = pd.read_csv(
    OUTPUT / "final_clean_webhook_events.csv",
    dtype={"awb": str, "event_id": str}
)

# AWB normalization

def normalize_awb(df):

    df = df.copy()

    df["awb_before_normalization"] = df["awb"]

    df["awb"] = (
        df["awb"]
        .str.strip()
        .str.lstrip("'")
        .str.strip()
    )

    df["awb"] = df["awb"].replace("", pd.NA)

    df["awb_normalization_changed"] = (
        df["awb"].fillna("")
        != df["awb_before_normalization"].fillna("")
    )

    return df


master = normalize_awb(master)
api = normalize_awb(api)
webhook = normalize_awb(webhook)

keys = ["courier", "awb"]

# Dataset overview

print("========== DATASET OVERVIEW ==========")

for name, df in [
    ("MASTER", master),
    ("API", api),
    ("WEBHOOK", webhook)
]:

    print("\nDataset:", name)
    print("Total records:", len(df))

    print(
        "AWB corrections:",
        df["awb_normalization_changed"].sum()
    )

    print("Missing AWBs:", df["awb"].isna().sum())

    print(
        "AWBs containing whitespace:",
        df["awb"].str.contains(r"\s", na=False).sum()
    )

    print(
        "Unique courier-AWB keys:",
        df[keys].dropna().drop_duplicates().shape[0]
    )

    print(
        "Unknown couriers:",
        df["courier"].eq("UNKNOWN").sum()
    )

# Identify AWB normalization collisions

def find_normalization_collisions(df, source):

    result = df.dropna(
        subset=keys
    ).groupby(keys).agg(
        original_awb_variants=(
            "awb_before_normalization",
            "nunique"
        ),
        original_awbs=(
            "awb_before_normalization",
            lambda x: " | ".join(sorted(set(x.dropna())))
        )
    ).reset_index()

    result = result[
        result["original_awb_variants"] > 1
    ].copy()

    result["source"] = source

    return result


collisions = pd.concat(
    [
        find_normalization_collisions(master, "MASTER"),
        find_normalization_collisions(api, "API"),
        find_normalization_collisions(webhook, "WEBHOOK")
    ],
    ignore_index=True
)

print("\n========== AWB NORMALIZATION COLLISIONS ==========")

print("Total affected keys:", len(collisions))

print(
    collisions["source"].value_counts()
)

# Check master key uniqueness

master_duplicate_keys = master[
    master.duplicated(
        subset=keys,
        keep=False
    )
].copy()

print("\n========== MASTER KEY VALIDATION ==========")

print(
    "Repeated shipment IDs:",
    master["shipment_id"].duplicated().sum()
)

print(
    "Records with repeated courier-AWB keys:",
    len(master_duplicate_keys)
)

# Create unique shipment key tables

def get_valid_keys(df):

    valid = df[
        df["courier"].notna()
        & df["courier"].ne("UNKNOWN")
        & df["awb"].notna()
        & ~df["awb"].str.contains(r"\s", na=False)
    ]

    return valid[keys].drop_duplicates().copy()


master_keys = get_valid_keys(master)
api_keys = get_valid_keys(api)
webhook_keys = get_valid_keys(webhook)

master_keys["in_master"] = True
api_keys["in_api"] = True
webhook_keys["in_webhook"] = True

# Compare all three sources

comparison = master_keys.merge(
    api_keys,
    on=keys,
    how="outer",
    validate="one_to_one"
)

comparison = comparison.merge(
    webhook_keys,
    on=keys,
    how="outer",
    validate="one_to_one"
)

for column in ["in_master", "in_api", "in_webhook"]:

    comparison[column] = comparison[column].eq(True)

# Classify source availability

def classify_sources(row):

    m = row["in_master"]
    a = row["in_api"]
    w = row["in_webhook"]

    if m and a and w:
        return "ALL_THREE"

    if m and a:
        return "MASTER_API_ONLY"

    if m and w:
        return "MASTER_WEBHOOK_ONLY"

    if a and w:
        return "API_WEBHOOK_ONLY"

    if m:
        return "MASTER_ONLY"

    if a:
        return "API_ONLY"

    return "WEBHOOK_ONLY"


comparison["source_availability"] = comparison.apply(
    classify_sources,
    axis=1
)

print("\n========== CROSS-SOURCE COMPARISON ==========")

print("Unique master keys:", len(master_keys))
print("Unique API keys:", len(api_keys))
print("Unique webhook keys:", len(webhook_keys))
print("Combined unique shipment keys:", len(comparison))

print("\nSource availability distribution:")

print(
    comparison["source_availability"].value_counts()
)

# Master coverage analysis

master_comparison = comparison[
    comparison["in_master"]
].copy()

master_with_api = master_comparison[
    master_comparison["in_api"]
]

master_with_webhook = master_comparison[
    master_comparison["in_webhook"]
]

master_with_tracking = master_comparison[
    master_comparison["in_api"]
    | master_comparison["in_webhook"]
]

master_without_tracking = master_comparison[
    ~master_comparison["in_api"]
    & ~master_comparison["in_webhook"]
].copy()

print("\n========== MASTER TRACKING COVERAGE ==========")

print("Total valid master keys:", len(master_comparison))
print("Master keys with API:", len(master_with_api))
print("Master keys with webhook:", len(master_with_webhook))

print(
    "Master keys with either tracking source:",
    len(master_with_tracking)
)

print(
    "Master keys without any tracking:",
    len(master_without_tracking)
)

if len(master_comparison) > 0:

    print(
        "Combined tracking coverage percentage:",
        round(
            len(master_with_tracking)
            / len(master_comparison) * 100,
            2
        )
    )

# Identify unmatched tracking shipments

orphan_tracking = comparison[
    ~comparison["in_master"]
    & (
        comparison["in_api"]
        | comparison["in_webhook"]
    )
].copy()

webhook_without_master = comparison[
    comparison["in_webhook"]
    & ~comparison["in_master"]
].copy()

api_without_master = comparison[
    comparison["in_api"]
    & ~comparison["in_master"]
].copy()

print("\n========== UNMATCHED SHIPMENTS ==========")

print(
    "Tracking keys without master:",
    len(orphan_tracking)
)

print(
    "Webhook keys without master:",
    len(webhook_without_master)
)

print(
    "Unmatched webhook keys also in API:",
    webhook_without_master["in_api"].sum()
)

print(
    "API keys without master:",
    len(api_without_master)
)

# Check master shipments without webhook

missing_webhook = master_comparison[
    ~master_comparison["in_webhook"]
].copy()

print("\n========== MASTER WITHOUT WEBHOOK ==========")

print(
    missing_webhook.to_string(index=False)
)

# Investigate same AWB under different couriers

awb_courier_counts = comparison.groupby(
    "awb"
)["courier"].nunique()

shared_awbs = awb_courier_counts[
    awb_courier_counts > 1
].index

cross_courier_awbs = comparison[
    comparison["awb"].isin(shared_awbs)
].sort_values(["awb", "courier"])

print("\n========== CROSS-COURIER AWB CHECK ==========")

print(
    "AWBs appearing under multiple couriers:",
    len(shared_awbs)
)

print(
    cross_courier_awbs.head(30).to_string(index=False)
)

# Courier-wise source comparison

courier_summary = pd.crosstab(
    comparison["courier"],
    comparison["source_availability"]
)

print("\n========== COURIER-WISE SOURCE COMPARISON ==========")

print(courier_summary.to_string())

# Validation

print("\n========== FINAL VALIDATION ==========")

print(
    "Comparison keys unique:",
    not comparison.duplicated(subset=keys).any()
)

print(
    "Master records preserved:",
    len(master)
)

print(
    "API records preserved:",
    len(api)
)

print(
    "Webhook records preserved:",
    len(webhook)
)

assert not comparison.duplicated(subset=keys).any()

assert comparison["in_master"].sum() == len(master_keys)
assert comparison["in_api"].sum() == len(api_keys)
assert comparison["in_webhook"].sum() == len(webhook_keys)

# Save normalized source datasets

master.to_csv(
    OUTPUT / "normalized_master_shipments.csv",
    index=False
)

api.to_csv(
    OUTPUT / "normalized_api_events.csv",
    index=False
)

webhook.to_csv(
    OUTPUT / "normalized_webhook_events.csv",
    index=False
)

# Save comparison and audit files

comparison.to_csv(
    OUTPUT / "tracking_source_comparison.csv",
    index=False
)

orphan_tracking.to_csv(
    OUTPUT / "orphan_tracking_shipments.csv",
    index=False
)

master_without_tracking.to_csv(
    OUTPUT / "master_without_any_tracking.csv",
    index=False
)

missing_webhook.to_csv(
    OUTPUT / "master_without_webhook_comparison.csv",
    index=False
)

collisions.to_csv(
    OUTPUT / "awb_normalization_collisions.csv",
    index=False
)

master_duplicate_keys.to_csv(
    OUTPUT / "master_duplicate_tracking_keys.csv",
    index=False
)

cross_courier_awbs.to_csv(
    OUTPUT / "cross_courier_awbs.csv",
    index=False
)

courier_summary.to_csv(
    OUTPUT / "courier_source_comparison.csv"
)

print("\nCross-source comparison completed.")
