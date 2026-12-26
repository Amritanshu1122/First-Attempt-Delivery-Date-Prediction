
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"

df = pd.read_csv(
    OUTPUT / "cleaned_webhook_events.csv",
    dtype={"awb": str, "event_id": str, "raw_awb": str}
)

raw = pd.read_csv(
    DATA / "webhook_events.csv",
    dtype={"awb": str, "event_id": str}
)

master = pd.read_csv(
    OUTPUT / "final_clean_shipments.csv",
    dtype={"awb": str, "shipment_id": str}
)

# Record count validation

print("========== RECORD COUNT VALIDATION ==========")

print("Original records:", len(raw))
print("Cleaned records:", len(df))
print("Record count preserved:", len(raw) == len(df))

print(
    "Repeated event IDs:",
    df["event_id"].duplicated().sum()
)

print(
    "Missing original event IDs:",
    len(set(raw["event_id"]) - set(df["event_id"]))
)

print(
    "Unexpected event IDs:",
    len(set(df["event_id"]) - set(raw["event_id"]))
)

# Missing location validation

hidden_missing = df[
    df["raw_location"].notna()
    & df["location"].isna()
].copy()

print("\n========== LOCATION VALIDATION ==========")

print("Original missing locations:", raw["location"].isna().sum())
print("Cleaned missing locations:", df["location"].isna().sum())
print("Hidden missing locations:", len(hidden_missing))

print("\nInvalid location placeholders:")

print(
    hidden_missing["raw_location"]
    .apply(repr)
    .value_counts()
)

print("\nMissing locations by event type:")

print(
    df.loc[df["location"].isna(), "event_type"]
    .value_counts()
)

# AWB validation

print("\n========== AWB VALIDATION ==========")

print("Missing AWBs:", df["awb"].isna().sum())

print(
    "Remaining leading apostrophes:",
    df["awb"].str.startswith("'").sum()
)

print(
    "AWBs containing whitespace:",
    df["awb"].str.contains(r"\s", na=False).sum()
)

print(
    "Unique raw courier-AWB combinations:",
    df[["courier", "raw_awb"]].drop_duplicates().shape[0]
)

print(
    "Unique cleaned courier-AWB combinations:",
    df[["courier", "awb"]].drop_duplicates().shape[0]
)

# Compare webhook AWBs with shipment master

master["awb"] = (
    master["awb"]
    .str.strip()
    .str.lstrip("'")
    .str.strip()
)

webhook_keys = df[
    ["courier", "awb"]
].drop_duplicates()

master_keys = master[
    ["courier", "awb"]
].drop_duplicates()

comparison = webhook_keys.merge(
    master_keys,
    on=["courier", "awb"],
    how="outer",
    indicator=True
)

matched = comparison[
    comparison["_merge"] == "both"
].copy()

webhook_only = comparison[
    comparison["_merge"] == "left_only"
].copy()

master_only = comparison[
    comparison["_merge"] == "right_only"
].copy()

print("\n========== MASTER MATCHING ==========")

print("Unique webhook shipments:", len(webhook_keys))
print("Unique master shipment keys:", len(master_keys))
print("Matched shipments:", len(matched))
print("Webhook-only shipments:", len(webhook_only))
print("Master-only shipments:", len(master_only))

print("\nMatching results by courier:")

print(
    pd.crosstab(
        comparison["courier"],
        comparison["_merge"]
    )
)

# Reception delay validation

df["event_timestamp"] = pd.to_datetime(
    df["event_timestamp"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

df["received_at"] = pd.to_datetime(
    df["received_at"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

df["delay_minutes"] = (
    df["received_at"] - df["event_timestamp"]
).dt.total_seconds() / 60

print("\n========== RECEPTION DELAY VALIDATION ==========")

print("Invalid event timestamps:", df["event_timestamp"].isna().sum())
print("Invalid received timestamps:", df["received_at"].isna().sum())
print("Negative delays:", df["delay_minutes"].lt(0).sum())

print("Delays above 1 hour:", df["delay_minutes"].gt(60).sum())
print("Delays above 6 hours:", df["delay_minutes"].gt(360).sum())
print("Delays above 24 hours:", df["delay_minutes"].gt(1440).sum())

print("\nCourier-wise delay statistics in minutes:")

print(
    df.groupby("courier")["delay_minutes"]
    .agg(["count", "min", "median", "mean", "max"])
    .round(2)
)

high_delays = df[
    df["delay_minutes"] > 60
].copy()

high_delays = high_delays.sort_values(
    "delay_minutes",
    ascending=False
)

print("\nTop 15 highest reception delays:")

print(
    high_delays[
        [
            "event_id",
            "courier",
            "awb",
            "event_type",
            "event_timestamp",
            "received_at",
            "delay_minutes"
        ]
    ].head(15).to_string(index=False)
)

# Event mapping consistency

mapping = df.groupby(
    ["courier", "normalized_description"]
)["event_type"].nunique().reset_index(
    name="event_type_count"
)

conflicting_mappings = mapping[
    mapping["event_type_count"] > 1
].copy()

print("\n========== EVENT MAPPING VALIDATION ==========")

print("Unique event categories:", df["event_type"].nunique())
print("Unknown events:", df["event_type"].eq("UNKNOWN").sum())
print("Conflicting description mappings:", len(conflicting_mappings))

print("\nCourier-wise event distribution:")

print(
    pd.crosstab(
        df["courier"],
        df["event_type"]
    ).to_string()
)

# Shipment timeline validation

pickup = df[
    df["event_type"] == "PICKED_UP"
].groupby(
    ["courier", "awb"]
)["event_timestamp"].min().rename("first_pickup")

delivered = df[
    df["event_type"] == "DELIVERED"
].groupby(
    ["courier", "awb"]
)["event_timestamp"].min().rename("first_delivery")

timeline = pd.concat(
    [pickup, delivered],
    axis=1
).reset_index()

invalid_timeline = timeline[
    timeline["first_delivery"] < timeline["first_pickup"]
].copy()

print("\n========== TIMELINE VALIDATION ==========")

print(
    "Shipments with pickup events:",
    timeline["first_pickup"].notna().sum()
)

print(
    "Shipments with delivery events:",
    timeline["first_delivery"].notna().sum()
)

print(
    "Delivery before pickup:",
    len(invalid_timeline)
)

print(
    "Delivery present but pickup event missing:",
    (
        timeline["first_delivery"].notna()
        & timeline["first_pickup"].isna()
    ).sum()
)

# Save validation files

hidden_missing.to_csv(
    OUTPUT / "webhook_hidden_missing_locations.csv",
    index=False
)

webhook_only.to_csv(
    OUTPUT / "webhook_unmatched_shipments.csv",
    index=False
)

master_only.to_csv(
    OUTPUT / "master_without_webhooks.csv",
    index=False
)

high_delays.to_csv(
    OUTPUT / "webhook_high_delays.csv",
    index=False
)

conflicting_mappings.to_csv(
    OUTPUT / "webhook_conflicting_mappings.csv",
    index=False
)

invalid_timeline.to_csv(
    OUTPUT / "webhook_invalid_timelines.csv",
    index=False
)

print("\nWebhook final validation completed.")
