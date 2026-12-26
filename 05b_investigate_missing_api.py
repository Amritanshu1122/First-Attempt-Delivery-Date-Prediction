
import json
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"

comparison = pd.read_csv(
    OUTPUT / "tracking_source_comparison.csv",
    dtype={"awb": str},
    low_memory=False
)

courier_map = {
    "ranger": "Ranger Logistics",
    "xenon_parcel": "Xenon Parcel",
    "BLUEKITE": "BlueKite Express",
    "shadowline": "Shadowline",
    "dakshin": "Dakshin Couriers"
}

keys = ["courier", "awb"]

# Read raw API response history

records = []

with open(
    DATA / "pull_api_responses.jsonl",
    "r",
    encoding="utf-8-sig"
) as file:

    for response_id, line in enumerate(file, start=1):

        if not line.strip():
            continue

        record = json.loads(line)

        raw_awb = record.get("awb")
        raw_courier = record.get("courier")

        awb = (
            str(raw_awb).strip().lstrip("'").strip()
            if raw_awb is not None
            else None
        )

        records.append({
            "response_id": response_id,
            "awb": awb,
            "courier": courier_map.get(
                raw_courier, "UNKNOWN"
            ),
            "raw_courier": raw_courier,
            "http_status": record.get("http_status"),
            "fetched_at": record.get("fetched_at")
        })

api = pd.DataFrame(records)

api["http_status"] = pd.to_numeric(
    api["http_status"],
    errors="coerce"
)

api["fetched_at"] = pd.to_datetime(
    api["fetched_at"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

api["success_flag"] = api["http_status"].eq(200)
api["failure_flag"] = ~api["success_flag"]

# Validate response keys

valid_mask = (
    api["courier"].ne("UNKNOWN")
    & api["awb"].notna()
    & api["awb"].ne("")
    & ~api["awb"].str.contains(r"\s", na=False)
)

invalid_keys = api.loc[~valid_mask].copy()
valid_api = api.loc[valid_mask].copy()

# Group responses by shipment

history = valid_api.groupby(keys).agg(
    total_responses=("response_id", "count"),
    successful_responses=("success_flag", "sum"),
    failed_responses=("failure_flag", "sum"),
    first_fetch=("fetched_at", "min"),
    last_fetch=("fetched_at", "max")
).reset_index()

# Classify response history

def classify_history(row):

    success = row["successful_responses"]
    failed = row["failed_responses"]

    if success > 0 and failed > 0:
        return "SUCCESS_AND_FAILURE"

    if success > 0:
        return "SUCCESS_ONLY"

    return "FAILURE_ONLY"


history["api_response_history"] = history.apply(
    classify_history,
    axis=1
)

# Identify failures followed by success

first_failure = valid_api[
    valid_api["failure_flag"]
].groupby(keys)["fetched_at"].min().rename(
    "first_failed_fetch"
)

last_success = valid_api[
    valid_api["success_flag"]
].groupby(keys)["fetched_at"].max().rename(
    "last_successful_fetch"
)

history = history.merge(
    first_failure.reset_index(),
    on=keys,
    how="left",
    validate="one_to_one"
)

history = history.merge(
    last_success.reset_index(),
    on=keys,
    how="left",
    validate="one_to_one"
)

history["success_after_failure"] = (
    history["last_successful_fetch"]
    > history["first_failed_fetch"]
)

# Compare response history with master coverage

result = comparison.merge(
    history,
    on=keys,
    how="outer",
    validate="one_to_one",
    indicator="response_history_match"
)

for column in [
    "in_master",
    "in_api",
    "in_webhook",
    "success_after_failure"
]:
    result[column] = result[column].eq(True)

count_columns = [
    "total_responses",
    "successful_responses",
    "failed_responses"
]

for column in count_columns:
    result[column] = (
        result[column].fillna(0).astype(int)
    )

result["api_response_history"] = (
    result["api_response_history"]
    .fillna("NO_RESPONSE_RECORD")
)

# Investigate missing API coverage

missing_api = result[
    result["in_master"]
    & ~result["in_api"]
].copy()

def classify_missing_reason(row):

    if row["total_responses"] == 0:
        return "NO_API_RESPONSE_RECORD"

    if row["successful_responses"] == 0:
        return "ALL_RECORDED_RESPONSES_FAILED"

    return "HTTP_SUCCESS_BUT_NO_PARSED_EVENTS"


missing_api["missing_api_reason"] = (
    missing_api.apply(
        classify_missing_reason,
        axis=1
    )
)

# Identify mixed response histories

mixed_history = history[
    history["api_response_history"]
    == "SUCCESS_AND_FAILURE"
].copy()

recovered_api = mixed_history[
    mixed_history["success_after_failure"]
].copy()

failed_only = history[
    history["api_response_history"]
    == "FAILURE_ONLY"
].copy()

# Identify raw response keys absent from comparison

unmatched_response_keys = result[
    result["response_history_match"] == "right_only"
].copy()

# Check webhook-only shipments

webhook_only = result[
    result["in_webhook"]
    & ~result["in_master"]
    & ~result["in_api"]
].copy()

# Courier-wise HTTP response statistics

courier_summary = api.groupby("courier").agg(
    total_responses=("response_id", "count"),
    successful_responses=("success_flag", "sum"),
    failed_responses=("failure_flag", "sum")
)

courier_summary["failure_percentage"] = (
    courier_summary["failed_responses"]
    / courier_summary["total_responses"]
    * 100
).round(2)

# Print results

print("========== RAW API RESPONSE SUMMARY ==========")

print("Total responses:", len(api))

print(
    "Successful responses:",
    api["success_flag"].sum()
)

print(
    "Failed responses:",
    api["failure_flag"].sum()
)

print(
    "Unique valid response shipment keys:",
    len(history)
)

print("Invalid response keys:", len(invalid_keys))

print(
    "Invalid fetched timestamps:",
    api["fetched_at"].isna().sum()
)

print("\nHTTP status distribution:")

print(
    api["http_status"].value_counts(dropna=False)
)

print("\n========== SHIPMENT RESPONSE HISTORY ==========")

print(
    history["api_response_history"].value_counts()
)

print(
    "Shipments with both success and failure:",
    len(mixed_history)
)

print(
    "Shipments with success after failure:",
    len(recovered_api)
)

print(
    "Shipments with failed responses only:",
    len(failed_only)
)

print("\n========== MISSING API COVERAGE ==========")

print("Master shipments without API events:", len(missing_api))

print("\nMissing API reasons:")

print(
    missing_api["missing_api_reason"].value_counts()
)

print(
    "\nMissing API shipments with webhook:",
    missing_api["in_webhook"].sum()
)

print("\nCourier-wise missing API shipments:")

print(
    pd.crosstab(
        missing_api["courier"],
        missing_api["missing_api_reason"]
    ).to_string()
)

print("\n========== FAILED RESPONSE RECONCILIATION ==========")

print(
    "Failed responses for master shipments without API events:",
    missing_api["failed_responses"].sum()
)

print(
    "Failed responses for mixed-history shipments:",
    mixed_history["failed_responses"].sum()
)

print(
    "Failed responses with invalid keys:",
    invalid_keys["failure_flag"].sum()
)

print(
    "Failed responses outside master:",
    result.loc[
        ~result["in_master"],
        "failed_responses"
    ].sum()
)

print("\n========== WEBHOOK-ONLY SHIPMENTS ==========")

print("Webhook-only shipments:", len(webhook_only))

print(
    webhook_only["api_response_history"].value_counts()
)

print("\n========== UNMATCHED RAW API RESPONSE KEYS ==========")

print(
    "Raw API response keys absent from comparison:",
    len(unmatched_response_keys)
)

print("\n========== COURIER-WISE API PERFORMANCE ==========")

print(courier_summary.to_string())

print("\n========== MIXED RESPONSE HISTORY EXAMPLES ==========")

print(
    mixed_history[
        [
            "courier",
            "awb",
            "successful_responses",
            "failed_responses",
            "first_failed_fetch",
            "last_successful_fetch",
            "success_after_failure"
        ]
    ].head(20).to_string(index=False)
)

print("\n========== MISSING API EXAMPLES ==========")

print(
    missing_api[
        [
            "courier",
            "awb",
            "total_responses",
            "successful_responses",
            "failed_responses",
            "missing_api_reason",
            "in_webhook"
        ]
    ].head(20).to_string(index=False)
)

# Validation

print("\n========== FINAL VALIDATION ==========")

response_count_valid = (
    history["total_responses"].sum()
    + len(invalid_keys)
    == len(api)
)

failure_count_valid = (
    history["failed_responses"].sum()
    + invalid_keys["failure_flag"].sum()
    == api["failure_flag"].sum()
)

print("All response records accounted for:", response_count_valid)
print("All failed responses accounted for:", failure_count_valid)

print(
    "Missing API reasons assigned:",
    missing_api["missing_api_reason"].notna().all()
)

print(
    "Duplicate shipment keys in result:",
    result.duplicated(subset=keys).sum()
)

assert response_count_valid
assert failure_count_valid
assert not result.duplicated(subset=keys).any()

# Save output files

api.to_csv(
    OUTPUT / "api_response_level_history.csv",
    index=False
)

history.to_csv(
    OUTPUT / "api_shipment_response_history.csv",
    index=False
)

result.to_csv(
    OUTPUT / "tracking_coverage_with_api_history.csv",
    index=False
)

missing_api.to_csv(
    OUTPUT / "missing_api_investigation.csv",
    index=False
)

mixed_history.to_csv(
    OUTPUT / "api_mixed_response_history.csv",
    index=False
)

recovered_api.to_csv(
    OUTPUT / "api_success_after_failure.csv",
    index=False
)

failed_only.to_csv(
    OUTPUT / "api_failed_only_shipments.csv",
    index=False
)

invalid_keys.to_csv(
    OUTPUT / "api_invalid_response_keys.csv",
    index=False
)

unmatched_response_keys.to_csv(
    OUTPUT / "api_unmatched_response_keys.csv",
    index=False
)

courier_summary.to_csv(
    OUTPUT / "api_courier_response_summary.csv"
)

print("\nMissing API investigation completed.")
