
import json
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)

courier_map = {
    "ranger": "Ranger Logistics",
    "xenon_parcel": "Xenon Parcel",
    "BLUEKITE": "BlueKite Express",
    "shadowline": "Shadowline",
    "dakshin": "Dakshin Couriers"
}

# Standardized Event Mapping

event_maps = {

    "ranger": {
        "X-UCI": "ORDER_CREATED",
        "X-ASP": "PICKUP_SCHEDULED",
        "X-PNP": "PICKUP_FAILED",
        "X-PPOM": "PICKED_UP",
        "X-IBD3F": "HUB_ARRIVAL",
        "X-DBL1F": "HUB_DEPARTURE",
        "X-DLL2F": "BAG_DISPATCHED",
        "X-BAGIN": "BAG_RECEIVED",
        "X-DLY": "DELAYED",
        "X-DDD3FD": "OUT_FOR_DELIVERY",
        "EOD-38": "DELIVERED",
        "EOD-6": "DELIVERY_EXCEPTION"
    },

    "BLUEKITE": {
        "MAN": "ORDER_CREATED",
        "OFP": "PICKUP_SCHEDULED",
        "PNP": "PICKUP_FAILED",
        "PKD": "PICKED_UP",
        "IS": "HUB_ARRIVAL",
        "OS": "HUB_DEPARTURE",
        "DLY": "DELAYED",
        "OFD": "OUT_FOR_DELIVERY",
        "DLV": "DELIVERED",
        "UND": "DELIVERY_EXCEPTION"
    },

    "xenon_parcel": {
        "Order Placed": "ORDER_CREATED",
        "Out for Pickup": "PICKUP_SCHEDULED",
        "Pickup Not Done": "PICKUP_FAILED",
        "Shipment Picked": "PICKED_UP",
        "Hub Inscan": "HUB_ARRIVAL",
        "Hub Outscan": "HUB_DEPARTURE",
        "Bag Outscan": "BAG_DISPATCHED",
        "Bag Inscan": "BAG_RECEIVED",
        "Delayed": "DELAYED",
        "Out for Delivery": "OUT_FOR_DELIVERY",
        "Delivered": "DELIVERED",
        "Delivery Failed": "DELIVERY_EXCEPTION"
    },

    "shadowline": {
        "CREATED": "ORDER_CREATED",
        "PICKUP_ASSIGNED": "PICKUP_SCHEDULED",
        "PICKUP_FAILED": "PICKUP_FAILED",
        "PICKED": "PICKED_UP",
        "REACHED_HUB": "HUB_ARRIVAL",
        "DEPARTED_HUB": "HUB_DEPARTURE",
        "BAGGED": "BAGGED",
        "DELAYED": "DELAYED",
        "OUT_FOR_DELIVERY": "OUT_FOR_DELIVERY",
        "DELIVERED": "DELIVERED",
        "NDR": "DELIVERY_EXCEPTION"
    },

    "dakshin": {
        "Booked": "ORDER_CREATED",
        "Pickup Out": "PICKUP_SCHEDULED",
        "Pickup Not Done": "PICKUP_FAILED",
        "Picked": "PICKED_UP",
        "Received at Hub": "HUB_ARRIVAL",
        "Dispatched": "HUB_DEPARTURE",
        "Bag Dispatched": "BAG_DISPATCHED",
        "Bag Received": "BAG_RECEIVED",
        "Delay": "DELAYED",
        "Out for Delivery": "OUT_FOR_DELIVERY",
        "Delivered": "DELIVERED",
        "Not Delivered": "DELIVERY_EXCEPTION"
    }
}

# Timestamp Normalization

def normalize_timestamp(value, courier=None):

    if value is None or str(value).strip() == "":
        return pd.NaT

    try:

        if courier == "BLUEKITE":

            timestamp = pd.to_datetime(
                int(value),
                unit="ms",
                utc=True
            )

        elif courier == "dakshin":

            timestamp = pd.to_datetime(
                value,
                format="%d/%m/%Y %I:%M %p"
            )

        elif courier == "xenon_parcel":

            timestamp = pd.to_datetime(
                value,
                format="%d-%m-%Y %H:%M:%S"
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


# Delivery Attempt Classification

def classify_attempt(event_type, description):

    description = str(description or "").lower()

    if event_type == "DELIVERED":

        return "CONFIRMED_ATTEMPT"

    if event_type == "OUT_FOR_DELIVERY":

        return "ATTEMPT_NOT_CONFIRMED"

    if event_type != "DELIVERY_EXCEPTION":

        return "NOT_APPLICABLE"

    if "not attempted" in description:

        return "NOT_ATTEMPTED"

    if (
        "door locked" in description
        or "customer refused" in description
        or "consignee not available" in description
    ):

        return "LIKELY_ATTEMPT"

    return "ATTEMPT_UNCERTAIN"


# Clean Missing Locations

def clean_location(value):

    if value is None:
        return None

    value = str(value).strip()

    if value.lower() in ["", "-", "na", "n/a", "null", "none"]:
        return None

    return value


events = []
errors = []
failed_responses = []

decoded_count = 0


# Create Common Event Structure

def add_event(
    record,
    response_id,
    status,
    code,
    description,
    timestamp,
    location,
    city=None
):

    courier = record["courier"]

    mapping_key = (
        code
        if courier in ["ranger", "BLUEKITE"]
        else status
    )

    event_type = event_maps[courier].get(
        mapping_key,
        "UNKNOWN"
    )

    event_timestamp = normalize_timestamp(
        timestamp,
        courier
    )

    events.append({

        "response_id": response_id,

        "awb": str(record["awb"]),

        "courier": courier_map[courier],

        "raw_courier": courier,

        "raw_status": status,

        "scan_code": code,

        "description": description,

        "event_type": event_type,

        "attempt_classification": classify_attempt(
            event_type,
            description
        ),

        "raw_timestamp": timestamp,

        "event_timestamp": event_timestamp,

        "timestamp_parse_failed": pd.isna(
            event_timestamp
        ),

        "location": clean_location(location),

        "event_city": clean_location(city),

        "source": "PULL_API",

        "raw_fetched_at": record.get("fetched_at"),

        "fetched_at": normalize_timestamp(
            record.get("fetched_at")
        )
    })


# Read API Responses

with open(
    DATA / "pull_api_responses.jsonl",
    encoding="utf-8"
) as f:

    records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]


# Courier Specific Parsers

for response_id, record in enumerate(records, start=1):

    courier = record["courier"]

    if record["http_status"] != 200:

        failed_responses.append({

            "response_id": response_id,

            "awb": str(record["awb"]),

            "courier": courier_map.get(
                courier,
                courier
            ),

            "http_status": record["http_status"],

            "fetched_at": record.get("fetched_at")
        })

        continue

    response = record["response"]

    start_index = len(events)

    try:

        if isinstance(response, str):

            response = json.loads(response)

            decoded_count += 1

        # Ranger Logistics

        if courier == "ranger":

            for item in response["ShipmentData"]:

                shipment = item["Shipment"]

                if (
                    shipment.get("AWB") is not None
                    and str(shipment["AWB"]) != str(record["awb"])
                ):
                    raise ValueError("Ranger AWB mismatch")

                for scan in shipment["Scans"]:

                    detail = scan["ScanDetail"]

                    add_event(
                        record,
                        response_id,
                        detail.get("Scan"),
                        detail.get("ScanType"),
                        detail.get("Instructions"),
                        detail.get("ScanDateTime"),
                        detail.get("ScannedLocation")
                    )

        # Xenon Parcel

        elif courier == "xenon_parcel":

            for event in response["data"]["tracking"]:

                timestamp = (
                    f"{event.get('date', '')} "
                    f"{event.get('time', '')}"
                )

                add_event(
                    record,
                    response_id,
                    event.get("status"),
                    None,
                    event.get("desc"),
                    timestamp,
                    event.get("location")
                )

        # BlueKite Express

        elif courier == "BLUEKITE":

            for event in response["events"]:

                add_event(
                    record,
                    response_id,
                    event.get("status"),
                    event.get("code"),
                    event.get("remark"),
                    event.get("ts"),
                    event.get("loc")
                )

        # Shadowline

        elif courier == "shadowline":

            for event in response["result"]["scans"]:

                add_event(
                    record,
                    response_id,
                    event.get("scan_status"),
                    None,
                    event.get("remarks"),
                    event.get("timestamp"),
                    event.get("hub"),
                    event.get("city")
                )

        # Dakshin Couriers

        elif courier == "dakshin":

            for event in response["TrackDetails"]:

                add_event(
                    record,
                    response_id,
                    event.get("Activity"),
                    None,
                    event.get("Details"),
                    event.get("DateTime"),
                    event.get("Location")
                )

        else:

            raise ValueError("Unknown courier")

    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError
    ) as e:

        del events[start_index:]

        errors.append({

            "response_id": response_id,

            "awb": str(record["awb"]),

            "courier": courier,

            "error": str(e)
        })


# Create Final DataFrame

df = pd.DataFrame(events)

df["event_timestamp"] = pd.to_datetime(
    df["event_timestamp"],
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

df["fetched_at"] = pd.to_datetime(
    df["fetched_at"],
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")


# Chronological Sorting

df = df.sort_values(
    [
        "courier",
        "awb",
        "event_timestamp",
        "response_id"
    ]
).reset_index(drop=True)


# Validate Unknown Events

unknown_events = df[
    df["event_type"] == "UNKNOWN"
]

invalid_timestamps = df[
    df["event_timestamp"].isna()
]


# Save Output Files

df.to_csv(
    OUTPUT / "parsed_api_events.csv",
    index=False
)

unknown_events.to_csv(
    OUTPUT / "api_unknown_events.csv",
    index=False
)

invalid_timestamps.to_csv(
    OUTPUT / "api_invalid_timestamps.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=[
        "response_id",
        "awb",
        "courier",
        "error"
    ]
).to_csv(
    OUTPUT / "api_parsing_errors.csv",
    index=False
)

pd.DataFrame(
    failed_responses,
    columns=[
        "response_id",
        "awb",
        "courier",
        "http_status",
        "fetched_at"
    ]
).to_csv(
    OUTPUT / "api_failed_responses.csv",
    index=False
)


# Final Validation

print("========== API PARSING RESULTS ==========")

print("Total API responses:", len(records))

print("JSON strings decoded:", decoded_count)

print("Failed HTTP responses:", len(failed_responses))

print("Parsing errors:", len(errors))

print("Total parsed events:", len(df))

print("Unique courier-AWB combinations:",
      df[["courier", "awb"]].drop_duplicates().shape[0])

print("Unknown events:", len(unknown_events))

print("Invalid timestamps:", len(invalid_timestamps))

print("Missing locations:", df["location"].isna().sum())

print("Invalid fetched timestamps:", df["fetched_at"].isna().sum())

print("\n========== COURIER DISTRIBUTION ==========")

print(df["courier"].value_counts())

print("\n========== STANDARDIZED EVENTS ==========")

print(df["event_type"].value_counts())

print("\n========== ATTEMPT CLASSIFICATION ==========")

print(df["attempt_classification"].value_counts())

print("\n========== MISSING VALUES ==========")

print(df.isna().sum())

print("\n========== SAMPLE PARSED EVENTS ==========")

print(df[[
    "awb",
    "courier",
    "raw_status",
    "event_type",
    "event_timestamp",
    "location"
]].head(15).to_string(index=False))

print("\nAPI parsing completed.")
