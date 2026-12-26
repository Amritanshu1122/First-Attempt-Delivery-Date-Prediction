
import json
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)

with open(
    DATA / "pull_api_responses.jsonl",
    encoding="utf-8"
) as f:
    records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

events = []
errors = []
decoded_count = 0

def add_event(courier, status, code, description):
    events.append({
        "courier": courier,
        "status": status,
        "scan_code": code,
        "description": description
    })

for record in records:

    if record["http_status"] != 200:
        continue

    courier = record["courier"]
    response = record["response"]

    try:

        # Problem 18 Fix: JSON Deserialization

        if isinstance(response, str):
            response = json.loads(response)
            decoded_count += 1

        # Ranger Logistics

        if courier == "ranger":

            for item in response["ShipmentData"]:

                scans = item["Shipment"]["Scans"]

                for scan in scans:

                    detail = scan["ScanDetail"]

                    add_event(
                        courier,
                        detail.get("Scan"),
                        detail.get("ScanType"),
                        detail.get("Instructions")
                    )

        # Xenon Parcel

        elif courier == "xenon_parcel":

            for event in response["data"]["tracking"]:

                add_event(
                    courier,
                    event.get("status"),
                    None,
                    event.get("desc")
                )

        # BlueKite Express

        elif courier == "BLUEKITE":

            for event in response["events"]:

                add_event(
                    courier,
                    event.get("status"),
                    event.get("code"),
                    event.get("remark")
                )

        # Shadowline

        elif courier == "shadowline":

            for event in response["result"]["scans"]:

                add_event(
                    courier,
                    event.get("scan_status"),
                    None,
                    event.get("remarks")
                )

        # Dakshin Couriers

        elif courier == "dakshin":

            for event in response["TrackDetails"]:

                add_event(
                    courier,
                    event.get("Activity"),
                    None,
                    event.get("Details")
                )

        else:

            errors.append({
                "awb": record.get("awb"),
                "courier": courier,
                "error": "Unknown courier"
            })

    # Updated error handling

    except (
        KeyError,
        TypeError,
        AttributeError,
        json.JSONDecodeError
    ) as e:

        errors.append({
            "awb": record.get("awb"),
            "courier": courier,
            "error": str(e)
        })

df = pd.DataFrame(
    events,
    columns=[
        "courier",
        "status",
        "scan_code",
        "description"
    ]
)

summary = df.groupby(
    [
        "courier",
        "status",
        "scan_code",
        "description"
    ],
    dropna=False
).size().reset_index(name="count")

summary = summary.sort_values(
    ["courier", "count"],
    ascending=[True, False]
)

print("========== API INSPECTION RESULTS ==========")

print("Total API responses:", len(records))

print(
    "Successful responses:",
    sum(r["http_status"] == 200 for r in records)
)

print(
    "Failed responses:",
    sum(r["http_status"] != 200 for r in records)
)

print("JSON strings decoded:", decoded_count)

print("Extracted events:", len(df))

print("Parsing errors:", len(errors))

print("\n========== COURIER WISE EVENTS ==========")

print(df["courier"].value_counts())

for courier, group in summary.groupby("courier"):

    print("\n==========", courier, "==========")

    print(group.to_string(index=False))

summary.to_csv(
    OUTPUT / "api_status_inspection.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["awb", "courier", "error"]
).to_csv(
    OUTPUT / "api_inspection_errors.csv",
    index=False
)

print("\nAPI inspection completed.")
