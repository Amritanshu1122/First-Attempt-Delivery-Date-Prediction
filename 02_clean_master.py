
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(
    DATA / "shipments.csv",
    dtype={"awb": str, "shipment_id": str}
)

pins = pd.read_csv(DATA / "pincode_directory.csv")

quality_log = []

def record(issue, count, action):
    quality_log.append({
        "issue": issue,
        "affected_records": count,
        "action": action
    })

print("Original records:", len(df))

# 1. Remove exact duplicate rows

duplicates = df.duplicated().sum()

df = df.drop_duplicates().copy()

record("Exact duplicate rows", duplicates, "Removed")

print("Duplicates removed:", duplicates)

# 2. Standardize courier names

courier_map = {
    "rangerlogistics": "Ranger Logistics",
    "ranger": "Ranger Logistics",
    "xenonparcel": "Xenon Parcel",
    "xenon": "Xenon Parcel",
    "bluekiteexpress": "BlueKite Express",
    "bluekite": "BlueKite Express",
    "shadowline": "Shadowline",
    "dakshincouriers": "Dakshin Couriers",
    "dakshincourier": "Dakshin Couriers",
    "dakshin": "Dakshin Couriers"
}

old_courier = df["courier"].copy()

keys = (
    df["courier"]
    .str.lower()
    .str.replace(r"[^a-z]", "", regex=True)
)

df["courier"] = keys.map(courier_map).fillna("UNKNOWN")

record(
    "Inconsistent courier names",
    (old_courier != df["courier"]).sum(),
    "Standardized"
)

record(
    "Unknown courier names",
    (df["courier"] == "UNKNOWN").sum(),
    "Flagged for review"
)

# 3. Standardize payment mode

old_payment = df["payment_mode"].copy()

df["payment_mode"] = (
    df["payment_mode"]
    .str.strip()
    .str.upper()
    .replace({"PREPAID": "Prepaid"})
)

record(
    "Inconsistent payment mode",
    (old_payment != df["payment_mode"]).sum(),
    "Standardized"
)

# 4. Standardize destination cities using pincodes

city_map = pins.set_index("pincode")["city"].to_dict()
state_map = pins.set_index("pincode")["state"].to_dict()

old_city = df["destination_city"].copy()

mapped_city = df["destination_pincode"].map(city_map)

df["destination_city"] = mapped_city.combine_first(old_city)

city_changes = (
    old_city.fillna("") != df["destination_city"].fillna("")
).sum()

record(
    "Missing or inconsistent destination city",
    city_changes,
    "Corrected using pincode directory"
)

df["origin_city"] = df["origin_pincode"].map(city_map)
df["origin_state"] = df["origin_pincode"].map(state_map)
df["destination_state"] = df["destination_pincode"].map(state_map)

# 5. Identify missing dates

date_columns = [
    "pickup_date",
    "pickup_time",
    "first_attempt_date",
    "delivery_date"
]

for col in date_columns:
    missing = df[col].isna().sum()

    record(
        f"Missing {col}",
        missing,
        "Pending tracking data recovery"
    )

# 6. Identify repeated shipment IDs and AWBs

repeated_ids = df.duplicated(
    subset=["shipment_id"],
    keep=False
).sum()

repeated_awbs = df.duplicated(
    subset=["courier", "awb"],
    keep=False
).sum()

record(
    "Repeated shipment IDs",
    repeated_ids,
    "Flagged for review"
)

record(
    "Repeated courier and AWB combinations",
    repeated_awbs,
    "Flagged for review"
)

# 7. Save cleaned dataset and quality log

df.to_csv(
    OUTPUT / "clean_shipments.csv",
    index=False
)

log = pd.DataFrame(quality_log)

log.to_csv(
    OUTPUT / "master_quality_log.csv",
    index=False
)

print("\nCleaned records:", len(df))

print("\nCourier Distribution:")
print(df["courier"].value_counts())

print("\nPayment Mode Distribution:")
print(df["payment_mode"].value_counts())

print("\nMissing Values:")
print(df.isna().sum())

print("\nRepeated shipment ID records:", repeated_ids)
print("Repeated courier and AWB records:", repeated_awbs)

print("\nData Quality Log:")
print(log.to_string(index=False))

print("\nShipment master cleaning completed.")
