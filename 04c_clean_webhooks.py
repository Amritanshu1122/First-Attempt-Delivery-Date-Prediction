
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

df = pd.read_csv(
    OUTPUT / "webhook_status_recovered.csv",
    dtype={"awb": str, "event_id": str}
)

# Preserve original values

df["raw_courier"] = df["courier"]
df["raw_awb"] = df["awb"]
df["raw_status"] = df["status"]
df["raw_timestamp"] = df["scan_time"]
df["raw_received_at"] = df["received_at"]
df["raw_location"] = df["location"]

# Courier standardization

courier_map = {
    "ranger": "Ranger Logistics",
    "xenon_parcel": "Xenon Parcel",
    "BLUEKITE": "BlueKite Express",
    "shadowline": "Shadowline",
    "dakshin": "Dakshin Couriers"
}

df["courier"] = (
    df["raw_courier"]
    .map(courier_map)
    .fillna("UNKNOWN")
)

# AWB standardization

df["awb"] = (
    df["awb"]
    .str.strip()
    .str.lstrip("'")
    .str.strip()
)

df["awb_corrected"] = df["awb"].ne(df["raw_awb"])

# Description normalization

df["normalized_description"] = (
    df["description"]
    .fillna("")
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
)

# Common event categories

description_groups = {

    "ORDER_CREATED": [
        "soft data uploaded",
        "order details received from seller",
        "shipment manifested"
    ],

    "PICKUP_SCHEDULED": [
        "out for pickup",
        "pickup executive assigned"
    ],

    "PICKUP_FAILED": [
        "seller not ready",
        "pickup executive could not reach location",
        "pickup rescheduled by seller",
        "shipment not packed",
        "pickup location closed"
    ],

    "PICKED_UP": [
        "shipment picked up from seller",
        "shipment picked up from client location"
    ],

    "HUB_ARRIVAL": [
        "inscan at hub",
        "shipment in-scanned at hub",
        "shipment received at facility",
        "shipment reached hub"
    ],

    "HUB_DEPARTURE": [
        "outscan from hub",
        "shipment out-scanned from hub",
        "shipment dispatched from facility",
        "departed from hub"
    ],

    "BAG_DISPATCHED": [
        "added to bag / bag dispatched",
        "bag dispatched to next hub"
    ],

    "BAG_RECEIVED": [
        "bag received at facility",
        "bag received at hub"
    ],

    "BAGGED": [
        "shipment bagged for onward connection"
    ],

    "DELAYED": [
        "linehaul delayed",
        "delay due to high festive volumes",
        "vehicle breakdown en route",
        "festive surge - processing delayed",
        "heavy rain - network disruption",
        "misroute - shipment redirected to correct hub"
    ],

    "OUT_FOR_DELIVERY": [
        "shipment out for delivery",
        "dispatched for delivery",
        "out for delivery"
    ],

    "DELIVERED": [
        "delivered",
        "delivered to consignee",
        "delivered - otp verified"
    ],

    "DELIVERY_EXCEPTION": [
        "door locked",
        "consignee phone unreachable",
        "shipment not attempted - out of delivery area",
        "consignee not available",
        "customer requested future delivery",
        "delivery rescheduled due to festive volume",
        "customer refused - cod amount not ready",
        "address incomplete / incorrect"
    ]
}

description_map = {}

for event_type, descriptions in description_groups.items():

    for description in descriptions:

        description_map[description] = event_type

df["event_type"] = (
    df["normalized_description"]
    .map(description_map)
    .fillna("UNKNOWN")
)

# Timestamp normalization

def normalize_timestamp(value, courier=None):

    if pd.isna(value):
        return pd.NaT

    try:

        if courier == "Dakshin Couriers":

            timestamp = pd.to_datetime(
                value,
                format="%d/%m/%Y %I:%M %p"
            )

        else:

            timestamp = pd.Timestamp(value)

        if timestamp.tzinfo is None:

            timestamp = timestamp.tz_localize(
                "Asia/Kolkata"
            )

        else:

            timestamp = timestamp.tz_convert(
                "Asia/Kolkata"
            )

        return timestamp

    except (ValueError, TypeError, OverflowError):

        return pd.NaT


df["event_timestamp"] = [
    normalize_timestamp(value, courier)
    for value, courier in zip(
        df["scan_time"],
        df["courier"]
    )
]

df["received_at"] = df["raw_received_at"].apply(
    normalize_timestamp
)

df["event_timestamp"] = pd.to_datetime(
    df["event_timestamp"],
    utc=True
).dt.tz_convert("Asia/Kolkata")

df["received_at"] = pd.to_datetime(
    df["received_at"],
    utc=True
).dt.tz_convert("Asia/Kolkata")

df["timestamp_parse_failed"] = (
    df["event_timestamp"].isna()
)

# Delivery attempt classification

def classify_attempt(event_type, description):

    if event_type == "DELIVERED":

        return "CONFIRMED_ATTEMPT"

    if event_type == "OUT_FOR_DELIVERY":

        return "ATTEMPT_NOT_CONFIRMED"

    if event_type != "DELIVERY_EXCEPTION":

        return "NOT_APPLICABLE"

    if "not attempted" in description:

        return "NOT_ATTEMPTED"

    likely_reasons = [
        "door locked",
        "customer refused",
        "consignee not available"
    ]

    if any(
        reason in description
        for reason in likely_reasons
    ):

        return "LIKELY_ATTEMPT"

    return "ATTEMPT_UNCERTAIN"


df["attempt_classification"] = [
    classify_attempt(event, description)
    for event, description in zip(
        df["event_type"],
        df["normalized_description"]
    )
]

# Location cleaning

df["location"] = df["location"].str.strip()

invalid_locations = [
    "", "-", "na", "n/a", "null", "none"
]

df.loc[
    df["location"].str.lower().isin(invalid_locations),
    "location"
] = pd.NA

# Common API-compatible columns

df["scan_code"] = pd.NA
df["event_city"] = pd.NA
df["source"] = "WEBHOOK"

# Calculate webhook reception delay

df["reception_delay_seconds"] = (
    df["received_at"] - df["event_timestamp"]
).dt.total_seconds()

# Chronological sorting

df = df.sort_values(
    [
        "courier",
        "awb",
        "event_timestamp",
        "received_at"
    ]
).reset_index(drop=True)

# Validation

unknown_events = df[
    df["event_type"] == "UNKNOWN"
].copy()

invalid_timestamps = df[
    df["timestamp_parse_failed"]
].copy()

negative_delays = df[
    df["reception_delay_seconds"] < 0
].copy()

awb_corrections = df[
    df["awb_corrected"]
].copy()

# Identify duplicates after standardization

duplicate_columns = [
    "courier",
    "awb",
    "event_type",
    "normalized_description",
    "event_timestamp",
    "location"
]

valid_events = df[
    df["event_timestamp"].notna()
    & df["event_type"].ne("UNKNOWN")
    & df["courier"].ne("UNKNOWN")
    & df["awb"].fillna("").ne("")
]

logical_duplicates = valid_events[
    valid_events.duplicated(
        subset=duplicate_columns,
        keep=False
    )
].copy()

print("========== WEBHOOK STANDARDIZATION ==========")

print("Total records:", len(df))

print(
    "Unique courier-AWB combinations:",
    df[["courier", "awb"]].drop_duplicates().shape[0]
)

print("AWB corrections:", len(awb_corrections))

print(
    "Unknown couriers:",
    df["courier"].eq("UNKNOWN").sum()
)

print("Unknown events:", len(unknown_events))

print(
    "Invalid event timestamps:",
    len(invalid_timestamps)
)

print(
    "Invalid received timestamps:",
    df["received_at"].isna().sum()
)

print(
    "Missing locations:",
    df["location"].isna().sum()
)

print(
    "Negative reception delays:",
    len(negative_delays)
)

print("\n========== COURIER DISTRIBUTION ==========")

print(df["courier"].value_counts())

print("\n========== STANDARDIZED EVENT TYPES ==========")

print(df["event_type"].value_counts())

print("\n========== ATTEMPT CLASSIFICATION ==========")

print(df["attempt_classification"].value_counts())

print("\n========== RECEPTION DELAY STATISTICS ==========")

print(df["reception_delay_seconds"].describe())

print("\n========== LOGICAL DUPLICATES ==========")

print(
    "Records involved in logical duplicates:",
    len(logical_duplicates)
)

print(
    "Potential redundant records:",
    valid_events.duplicated(
        subset=duplicate_columns
    ).sum()
)

print("\n========== UNKNOWN EVENT DETAILS ==========")

print(
    unknown_events[
        ["courier", "raw_status", "description"]
    ].drop_duplicates().to_string(index=False)
)

print("\n========== SAMPLE STANDARDIZED EVENTS ==========")

print(
    df[
        [
            "awb",
            "courier",
            "event_type",
            "event_timestamp",
            "location",
            "attempt_classification"
        ]
    ].head(20).to_string(index=False)
)

# Save output files

df.to_csv(
    OUTPUT / "cleaned_webhook_events.csv",
    index=False
)

unknown_events.to_csv(
    OUTPUT / "webhook_unknown_events.csv",
    index=False
)

invalid_timestamps.to_csv(
    OUTPUT / "webhook_invalid_timestamps.csv",
    index=False
)

negative_delays.to_csv(
    OUTPUT / "webhook_negative_delays.csv",
    index=False
)

awb_corrections.to_csv(
    OUTPUT / "webhook_awb_corrections.csv",
    index=False
)

logical_duplicates.to_csv(
    OUTPUT / "webhook_standardized_duplicates.csv",
    index=False
)

print("\nWebhook standardization completed.")
