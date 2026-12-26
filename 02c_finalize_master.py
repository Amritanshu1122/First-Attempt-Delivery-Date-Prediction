
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"

df = pd.read_csv(
    OUTPUT / "clean_shipments.csv",
    dtype={"awb": str, "shipment_id": str}
)

quality = pd.read_csv(OUTPUT / "master_quality_log.csv")
logs = []

def record(issue, count, action):
    logs.append({
        "issue": issue,
        "affected_records": count,
        "action": action
    })

print("Records before final cleaning:", len(df))


# A. Payment mode correction

ppd = df["payment_mode"].eq("PPD")

record(
    "PPD payment mode",
    ppd.sum(),
    "Mapped to Prepaid under documented assumption"
)

df.loc[ppd, "payment_mode"] = "Prepaid"


# B. Resolve conflicting shipment records

df["status_needs_verification"] = False

remove = []

for shipment_id, group in df.groupby("shipment_id"):

    if len(group) <= 1:
        continue

    same_details = (
        group.drop(
            columns=["current_status"]
        ).nunique(dropna=False) <= 1
    ).all()

    delivered = group[
        group["current_status"].eq("DELIVERED") &
        group["delivery_date"].notna()
    ]

    if same_details and len(delivered) == 1:

        keep = delivered.index[0]

        df.loc[keep, "status_needs_verification"] = True

        remove.extend(
            group.index.difference([keep]).tolist()
        )

df = df.drop(index=remove).copy()

record(
    "Conflicting duplicate records",
    len(remove),
    "Retained delivered record provisionally"
)


# C. Extend pincode mapping

extra_pins = {
    641012: ("Coimbatore", "Tamil Nadu"),
    795001: ("Imphal", "Manipur")
}

df["destination_mapping_inferred"] = False

for pin, (city, state) in extra_pins.items():

    mask = df["destination_pincode"].eq(pin)

    df.loc[mask, "destination_city"] = city
    df.loc[mask, "destination_state"] = state
    df.loc[mask, "destination_mapping_inferred"] = True

record(
    "Missing destination mapping",
    df["destination_mapping_inferred"].sum(),
    "Extended mapping using inferred city and state"
)


# D. Date format standardization

def parse_date(value):

    if pd.isna(value):
        return pd.NaT

    value = str(value).strip()

    for fmt in [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%b-%Y",
        "%d-%m-%Y"
    ]:
        parsed = pd.to_datetime(
            value,
            format=fmt,
            errors="coerce"
        )

        if pd.notna(parsed):
            return parsed

    return pd.NaT


date_columns = [
    "pickup_date",
    "first_attempt_date",
    "delivery_date"
]

for col in date_columns:

    original = df[col].copy()

    parsed = original.apply(parse_date)

    formatted = parsed.dt.strftime("%Y-%m-%d")

    failed = original.notna() & parsed.isna()

    changed = (
        original.notna() &
        parsed.notna() &
        original.ne(formatted)
    )

    df[col + "_parse_failed"] = failed

    df[col] = formatted.where(
        ~failed,
        original
    )

    record(
        f"Inconsistent {col} format",
        changed.sum(),
        "Converted to YYYY-MM-DD"
    )

    record(
        f"Unrecognized {col} format",
        failed.sum(),
        "Preserved original value for review"
    )


# E. Weight unit standardization

df["original_weight_g"] = df["weight_g"]

mask = (
    (df["weight_g"] > 0) &
    (df["weight_g"] < 10)
)

df["weight_unit_inferred"] = mask

df.loc[mask, "weight_g"] *= 1000

record(
    "Suspected kilogram entries",
    mask.sum(),
    "Multiplied by 1000 under documented assumption"
)


# F. Save final cleaned data

df.to_csv(
    OUTPUT / "final_clean_shipments.csv",
    index=False
)

quality = pd.concat(
    [quality, pd.DataFrame(logs)],
    ignore_index=True
)

quality.to_csv(
    OUTPUT / "final_master_quality_log.csv",
    index=False
)


# G. Final validation

print("\n========== FINAL VALIDATION ==========")

print("Final records:", len(df))

print(
    "Unique shipment IDs:",
    df["shipment_id"].nunique()
)

print(
    "Repeated shipment IDs:",
    df.duplicated(
        subset=["shipment_id"],
        keep=False
    ).sum()
)

print("\nPayment Modes:")
print(df["payment_mode"].value_counts())

print("\nMissing Values:")
print(df.isna().sum())

print("\nDate Parsing Failures:")
print(
    df[
        [c + "_parse_failed" for c in date_columns]
    ].sum()
)

print("\nWeight Statistics:")
print(df["weight_g"].describe())

print("\nFinal Cleaning Log:")
print(pd.DataFrame(logs).to_string(index=False))

print("\nFinal master cleaning completed.")
