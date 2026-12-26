
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

df = pd.read_csv(
    OUTPUT / "deduplicated_webhook_events.csv",
    dtype={"awb": str, "event_id": str}
)

original_count = len(df)

# Normalize timestamps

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

# Recalculate reception delay

df["reception_delay_seconds"] = (
    df["received_at"] - df["event_timestamp"]
).dt.total_seconds()

df["reception_delay_minutes"] = (
    df["reception_delay_seconds"] / 60
)

df["reception_delay_hours"] = (
    df["reception_delay_seconds"] / 3600
)

# Categorize reception delays

def classify_delay(minutes):

    if pd.isna(minutes):
        return "INVALID"

    if minutes < 0:
        return "NEGATIVE_DELAY"

    if minutes <= 60:
        return "NORMAL"

    if minutes <= 360:
        return "DELAYED"

    if minutes <= 1440:
        return "HIGH_DELAY"

    return "CRITICAL_DELAY"


df["reception_delay_category"] = (
    df["reception_delay_minutes"]
    .apply(classify_delay)
)

# Create delay flags

df["late_webhook_flag"] = (
    df["reception_delay_minutes"] > 60
)

df["critical_delay_flag"] = (
    df["reception_delay_minutes"] > 1440
)

df["invalid_delay_flag"] = (
    df["reception_delay_category"]
    .isin(["INVALID", "NEGATIVE_DELAY"])
)

# Separate delayed records for analysis

late_events = df[
    df["late_webhook_flag"]
].copy()

critical_events = df[
    df["critical_delay_flag"]
].copy()

invalid_events = df[
    df["invalid_delay_flag"]
].copy()

# Courier-wise delay analysis

courier_summary = df.groupby("courier").agg(
    total_events=("event_id", "count"),
    median_delay_minutes=("reception_delay_minutes", "median"),
    mean_delay_minutes=("reception_delay_minutes", "mean"),
    maximum_delay_minutes=("reception_delay_minutes", "max"),
    p95_delay_minutes=(
        "reception_delay_minutes",
        lambda x: x.quantile(0.95)
    ),
    late_events=("late_webhook_flag", "sum"),
    critical_events=("critical_delay_flag", "sum")
)

courier_summary["late_event_percentage"] = (
    courier_summary["late_events"]
    / courier_summary["total_events"]
    * 100
)

courier_summary["critical_event_percentage"] = (
    courier_summary["critical_events"]
    / courier_summary["total_events"]
    * 100
)

courier_summary = courier_summary.round(2)

# Event-wise delay analysis

event_summary = df.groupby("event_type").agg(
    total_events=("event_id", "count"),
    median_delay_minutes=("reception_delay_minutes", "median"),
    mean_delay_minutes=("reception_delay_minutes", "mean"),
    late_events=("late_webhook_flag", "sum"),
    critical_events=("critical_delay_flag", "sum")
)

event_summary["late_event_percentage"] = (
    event_summary["late_events"]
    / event_summary["total_events"]
    * 100
)

event_summary = event_summary.round(2)

# Shipment-level impact

affected_shipments = late_events[
    ["courier", "awb"]
].drop_duplicates()

critical_shipments = critical_events[
    ["courier", "awb"]
].drop_duplicates()

# Print results

print("========== RECEPTION DELAY TREATMENT ==========")

print("Original records:", original_count)
print("Final records:", len(df))
print("Records removed:", original_count - len(df))

print(
    "Unique shipment keys:",
    df[["courier", "awb"]].drop_duplicates().shape[0]
)

print("\n========== DELAY STATISTICS ==========")

print(
    df["reception_delay_minutes"]
    .describe(
        percentiles=[0.25, 0.5, 0.75, 0.90, 0.95, 0.99]
    )
    .round(2)
)

print("\n========== DELAY CATEGORIES ==========")

category_summary = (
    df["reception_delay_category"]
    .value_counts()
    .to_frame("event_count")
)

category_summary["percentage"] = (
    category_summary["event_count"]
    / len(df)
    * 100
).round(2)

print(category_summary.to_string())

print("\n========== DELAY FLAGS ==========")

print("Late webhook events:", len(late_events))
print("Critical delay events:", len(critical_events))
print("Invalid delay events:", len(invalid_events))

print(
    "Unique shipments with late updates:",
    len(affected_shipments)
)

print(
    "Unique shipments with critical updates:",
    len(critical_shipments)
)

print("\n========== COURIER-WISE DELAY ANALYSIS ==========")

print(courier_summary.to_string())

print("\n========== EVENT-WISE DELAY ANALYSIS ==========")

print(event_summary.to_string())

print("\n========== CRITICAL DELAY EXAMPLES ==========")

print(
    critical_events.sort_values(
        "reception_delay_minutes",
        ascending=False
    )[
        [
            "event_id",
            "courier",
            "awb",
            "event_type",
            "event_timestamp",
            "received_at",
            "reception_delay_hours",
            "reception_delay_category"
        ]
    ].head(15).to_string(index=False)
)

print("\n========== FINAL VALIDATION ==========")

print("Record count preserved:", len(df) == original_count)

print(
    "Repeated event IDs:",
    df["event_id"].duplicated().sum()
)

print(
    "Invalid event timestamps:",
    df["event_timestamp"].isna().sum()
)

print(
    "Invalid received timestamps:",
    df["received_at"].isna().sum()
)

print(
    "All records categorized:",
    category_summary["event_count"].sum() == len(df)
)

# Safety checks

assert len(df) == original_count
assert df["event_id"].is_unique
assert category_summary["event_count"].sum() == len(df)

# Save final output files

df.to_csv(
    OUTPUT / "final_clean_webhook_events.csv",
    index=False
)

late_events.to_csv(
    OUTPUT / "webhook_late_events.csv",
    index=False
)

critical_events.to_csv(
    OUTPUT / "webhook_critical_delay_events.csv",
    index=False
)

invalid_events.to_csv(
    OUTPUT / "webhook_invalid_delay_events.csv",
    index=False
)

courier_summary.to_csv(
    OUTPUT / "webhook_courier_delay_summary.csv"
)

event_summary.to_csv(
    OUTPUT / "webhook_event_delay_summary.csv"
)

category_summary.to_csv(
    OUTPUT / "webhook_delay_category_summary.csv"
)

print("\nWebhook reception delay treatment completed.")
