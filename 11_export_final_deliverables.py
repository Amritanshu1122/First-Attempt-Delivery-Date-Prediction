
from pathlib import Path
import pandas as pd
import numpy as np

OUT = Path("outputs")
DATA = Path("data")
FINAL = Path("submission")

FINAL.mkdir(exist_ok=True)

tracking = pd.read_csv(
    OUT / "usable_tracking_events.csv",
    dtype={
        "shipment_id": str,
        "awb": str
    },
    low_memory=False
)

quarantine = pd.read_csv(
    OUT / "quarantined_tracking_events.csv",
    low_memory=False
)

master = pd.read_csv(
    OUT / "final_shipment_master.csv",
    dtype={
        "shipment_id": str,
        "awb": str
    },
    low_memory=False
)

labels = pd.read_csv(
    OUT / "final_labeled_shipments.csv",
    dtype={"shipment_id": str},
    low_memory=False
)

predictions = pd.read_csv(
    OUT / "predictions.csv",
    dtype=str
)

raw_test = pd.read_csv(
    DATA / "test_shipments.csv",
    dtype={"shipment_id": str}
)

CUTOFF = pd.Timestamp(
    "2026-11-25 23:59:59",
    tz="Asia/Kolkata"
)

print("========== INPUT DATA ==========")

print("Usable tracking events:", len(tracking))
print("Quarantined tracking events:", len(quarantine))
print("Master shipments:", len(master))
print("Labeled master records:", len(labels))
print("Test predictions:", len(predictions))

assert master["shipment_id"].is_unique
assert labels["shipment_id"].is_unique

tracking["event_timestamp"] = pd.to_datetime(
    tracking["event_timestamp"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

tracking["first_available_at"] = pd.to_datetime(
    tracking["first_available_at"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

assert tracking["event_timestamp"].notna().all()

master_ids = set(master["shipment_id"])

matched = tracking[
    tracking["shipment_id"].isin(master_ids)
].copy()

orphans = tracking[
    ~tracking["shipment_id"].isin(master_ids)
].copy()

print("\n========== SHIPMENT LINKAGE ==========")

print("Master-linked tracking events:", len(matched))
print("Orphan tracking events:", len(orphans))

print(
    "Orphan shipment keys:",
    orphans[["courier", "awb"]]
    .drop_duplicates()
    .shape[0]
)

STAGE_MAP = {
    "ORDER_CREATED": "MANIFESTED",
    "PICKUP_SCHEDULED": "OUT_FOR_PICKUP",
    "PICKUP_FAILED": "NOT_PICKED",
    "PICKED_UP": "PICKED_UP",
    "HUB_ARRIVAL": "IN_TRANSIT",
    "HUB_DEPARTURE": "IN_TRANSIT",
    "BAG_DISPATCHED": "IN_TRANSIT",
    "BAG_RECEIVED": "IN_TRANSIT",
    "BAGGED": "IN_TRANSIT",
    "DELAYED": "DELAYED",
    "OUT_FOR_DELIVERY": "OUT_FOR_DELIVERY",
    "DELIVERY_EXCEPTION": "UNDELIVERED",
    "DELIVERED": "DELIVERED"
}

matched["stage"] = matched["event_type"].map(
    STAGE_MAP
)

unknown_stages = matched[
    matched["stage"].isna()
].copy()

if len(unknown_stages) > 0:

    unknown_stages.to_csv(
        OUT / "export_unknown_stages.csv",
        index=False
    )

    raise ValueError(
        "Unknown event types found."
    )

matched["location"] = (
    matched["location"]
    .astype("string")
    .str.strip()
    .replace(
        ["", "-", "NA", "N/A", "None", "null"],
        pd.NA
    )
)

matched["after_extraction_cutoff"] = (
    matched["event_timestamp"].gt(CUTOFF)
    | matched["first_available_at"].gt(CUTOFF)
)

matched = matched.sort_values(
    [
        "shipment_id",
        "event_timestamp",
        "tracking_event_id"
    ]
).reset_index(drop=True)

matched["scan_time"] = matched[
    "event_timestamp"
].map(
    lambda x: x.isoformat()
)

clean_scans = matched[
    [
        "shipment_id",
        "stage",
        "scan_time",
        "location",
        "source"
    ]
].copy()

projected_duplicates = clean_scans[
    clean_scans.duplicated(
        keep=False
    )
].copy()

print("\n========== FINAL STAGE DISTRIBUTION ==========")

stage_summary = (
    clean_scans["stage"]
    .value_counts()
    .rename_axis("stage")
    .reset_index(name="events")
)

print(stage_summary.to_string(index=False))

print("\n========== SOURCE DISTRIBUTION ==========")

source_summary = (
    clean_scans["source"]
    .value_counts()
    .rename_axis("source")
    .reset_index(name="events")
)

print(source_summary.to_string(index=False))

print("\n========== SCAN QUALITY ==========")

print("Final scan records:", len(clean_scans))

print(
    "Unique shipments:",
    clean_scans["shipment_id"].nunique()
)

print(
    "Missing locations:",
    clean_scans["location"].isna().sum()
)

print(
    "Identical projected rows:",
    len(projected_duplicates)
)

print(
    "Events outside modeling availability cutoff:",
    matched["after_extraction_cutoff"].sum()
)

coverage = (
    clean_scans.groupby("shipment_id")
    .size()
    .rename("scan_count")
    .reset_index()
)

coverage = master[
    ["shipment_id", "courier"]
].merge(
    coverage,
    on="shipment_id",
    how="left",
    validate="one_to_one"
)

coverage["scan_count"] = (
    coverage["scan_count"]
    .fillna(0)
    .astype(int)
)

coverage["has_tracking"] = (
    coverage["scan_count"].gt(0)
)

quality_records = []


def add_quality(
    issue,
    count,
    unit,
    action,
    status,
    evidence
):

    quality_records.append({
        "issue": issue,
        "affected_count": count,
        "count_unit": unit,
        "action_taken": action,
        "status": status,
        "evidence_file": evidence
    })


add_quality(
    "Exact duplicate master rows",
    15,
    "rows",
    "Removed exact duplicates.",
    "RESOLVED",
    "master_quality_log.csv"
)

add_quality(
    "Inconsistent courier names",
    398,
    "master rows standardized",
    "Mapped aliases to canonical courier names.",
    "RESOLVED",
    "master_quality_log.csv"
)

add_quality(
    "Conflicting duplicate shipment records",
    8,
    "shipments",
    "Retained delivered records and verified status using tracking.",
    "RESOLVED",
    "repeated_shipments.csv"
)

add_quality(
    "Missing or inconsistent destination cities",
    736,
    "master rows corrected or filled",
    "Used pincode directory for geographical mapping.",
    "TREATED",
    "master_quality_log.csv"
)

add_quality(
    "Destination pincodes missing from directory",
    53,
    "shipments",
    "Added inferred city and state mappings; retained inference flag.",
    "ASSUMPTION",
    "final_master_quality_log.csv"
)

add_quality(
    "Inconsistent PPD payment code",
    53,
    "master rows before conflicting duplicate removal",
    "Interpreted PPD as prepaid.",
    "ASSUMPTION",
    "final_master_quality_log.csv"
)

add_quality(
    "Mixed pickup date formats",
    768,
    "master date values reformatted",
    "Standardized dates using explicit parsing formats.",
    "RESOLVED",
    "final_master_quality_log.csv"
)

add_quality(
    "Suspiciously small weight values",
    27,
    "shipments",
    "Interpreted positive weights below 10 as kilograms and converted to grams.",
    "ASSUMPTION",
    "final_master_quality_log.csv"
)

add_quality(
    "API responses encoded as JSON strings",
    68,
    "responses",
    "Decoded nested JSON strings and recovered 916 events.",
    "RESOLVED",
    "api_error_analysis.csv"
)

add_quality(
    "Failed API requests",
    103,
    "responses",
    "Excluded failed responses and investigated webhook coverage.",
    "TREATED",
    "api_response_level_history.csv"
)

add_quality(
    "Shipments without successful API responses",
    99,
    "shipments",
    "Used available webhook tracking.",
    "TREATED",
    "missing_api_investigation.csv"
)

add_quality(
    "Missing or generic webhook status",
    152,
    "events",
    "Recovered statuses using unambiguous courier-description mappings.",
    "RESOLVED",
    "webhook_recovered_records.csv"
)

add_quality(
    "Inconsistent webhook AWB formatting",
    509,
    "events",
    "Removed leading apostrophes and whitespace.",
    "RESOLVED",
    "webhook_awb_corrections.csv"
)

add_quality(
    "Hidden missing webhook locations",
    29,
    "events",
    "Converted placeholder location values to missing values.",
    "TREATED",
    "webhook_hidden_missing_locations.csv"
)

add_quality(
    "Repeated webhook events",
    2507,
    "redundant events removed",
    "Retained earliest received copy of each logical event.",
    "RESOLVED",
    "removed_webhook_duplicates.csv"
)

add_quality(
    "Repeated API events",
    267,
    "redundant events removed",
    "Deduplicated repeated scans across API responses.",
    "RESOLVED",
    "removed_api_duplicates.csv"
)

add_quality(
    "Late webhook reception",
    1090,
    "deduplicated events delayed over one hour",
    "Preserved scan timestamps and flagged reception delays.",
    "TREATED",
    "webhook_late_events.csv"
)

add_quality(
    "Critical webhook reception delay",
    615,
    "deduplicated events delayed over 24 hours",
    "Flagged critical delays for operational investigation.",
    "TREATED",
    "webhook_critical_delay_events.csv"
)

add_quality(
    "Cross-source duplicate tracking events",
    26939,
    "matched API-webhook event pairs",
    "Consolidated matched events while preserving source provenance.",
    "RESOLVED",
    "confirmed_cross_source_matches.csv"
)

add_quality(
    "Cross-source timestamp precision differences",
    12342,
    "matched event pairs",
    "Used same-second matching for relevant couriers.",
    "RESOLVED",
    "confirmed_cross_source_matches.csv"
)

add_quality(
    "Zero epoch API timestamps",
    18,
    "events",
    "Recovered 13 from corroborating tracking; quarantined five.",
    "TREATED",
    "timestamp_recovery_summary.csv"
)

add_quality(
    "Suspected incorrect timestamp year",
    101,
    "events",
    "Recovered 77 using corroborating tracking; quarantined 24.",
    "TREATED",
    "timestamp_recovery_summary.csv"
)

add_quality(
    "Duplicates created after timestamp recovery",
    90,
    "redundant events removed",
    "Merged recovered events into verified reference events.",
    "RESOLVED",
    "removed_recovered_duplicates.csv"
)

add_quality(
    "Unresolved tracking timestamps",
    len(quarantine),
    "events",
    "Quarantined records instead of inventing timestamps.",
    "QUARANTINED",
    "quarantined_tracking_events.csv"
)

add_quality(
    "Tracking without master shipment linkage",
    len(orphans),
    "usable events",
    "Preserved separately; excluded from shipment-level export.",
    "QUARANTINED",
    "consolidated_orphan_events.csv"
)

add_quality(
    "Missing scan locations",
    int(clean_scans["location"].isna().sum()),
    "exported scan records",
    "Preserved missing values without inventing locations.",
    "UNRESOLVED",
    "final_clean_scan_audit.csv"
)

add_quality(
    "Invalid master delivery dates",
    13,
    "shipments",
    "Recovered dates using unique delivered tracking events.",
    "RESOLVED",
    "corrected_master_dates.csv"
)

add_quality(
    "Master and tracking pickup date conflicts",
    97,
    "shipments",
    "Preferred physical pickup tracking; 95 supported by failed pickup evidence.",
    "TREATED",
    "shipment_chronology_validation.csv"
)

add_quality(
    "Missing master pickup dates",
    65,
    "shipments",
    "Recovered 63 from tracking; two remained unresolved.",
    "TREATED",
    "final_shipment_master.csv"
)

add_quality(
    "Pickup without tracking evidence",
    24,
    "shipments using master fallback",
    "Retained master pickup with low confidence.",
    "TREATED",
    "final_shipment_master.csv"
)

add_quality(
    "Missing master first attempt dates",
    101,
    "shipments",
    "Recovered 85 using tracking-derived attempt evidence.",
    "TREATED",
    "final_labeled_shipments.csv"
)

add_quality(
    "Conflicting first attempt dates",
    366,
    "shipments",
    "Preferred tracking-derived proxy and retained confidence metadata.",
    "TREATED",
    "final_labeled_shipments.csv"
)

add_quality(
    "Unresolved first attempt targets",
    21,
    "shipments",
    "Excluded from supervised training.",
    "EXCLUDED",
    "final_labeled_shipments.csv"
)

add_quality(
    "Possible right censoring",
    18,
    "shipments",
    "Flagged recent unresolved shipments and excluded from training.",
    "TREATED",
    "final_labeled_shipments.csv"
)

add_quality(
    "OFD-only first attempt evidence",
    157,
    "labeled shipments",
    "Retained as low-confidence proxy where no explicit non-attempt was recorded.",
    "ASSUMPTION",
    "final_labeled_shipments.csv"
)

add_quality(
    "Master-only first attempt targets",
    5,
    "shipments",
    "Excluded from final model training.",
    "EXCLUDED",
    "final_training_excluded_shipments.csv"
)

add_quality(
    "Tracking evidence unavailable at extraction",
    int(matched["after_extraction_cutoff"].sum()),
    "master-linked events",
    "Flagged in audit; excluded from cutoff-safe modeling evidence.",
    "TREATED",
    "final_clean_scan_audit.csv"
)

add_quality(
    "Identical rows after broad stage projection",
    len(projected_duplicates),
    "projected rows in duplicate groups",
    "Preserved distinct detailed tracking events in the audit.",
    "REVIEW",
    "export_projected_duplicates.csv"
)

quality_log = pd.DataFrame(quality_records)

checks = []


def check(name, condition):

    checks.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })


check(
    "All usable tracking events accounted for",
    len(matched) + len(orphans) == len(tracking)
)

check(
    "Correct final scan columns",
    clean_scans.columns.tolist() == [
        "shipment_id",
        "stage",
        "scan_time",
        "location",
        "source"
    ]
)

check(
    "No missing shipment IDs",
    clean_scans["shipment_id"].notna().all()
)

check(
    "All shipment IDs linked to master",
    set(clean_scans["shipment_id"]).issubset(
        master_ids
    )
)

check(
    "All master shipments have tracking",
    coverage["has_tracking"].all()
)

check(
    "All scan stages mapped",
    clean_scans["stage"].notna().all()
)

check(
    "All scan timestamps valid",
    matched["event_timestamp"].notna().all()
)

check(
    "All timestamps explicitly in IST",
    clean_scans["scan_time"]
    .str.endswith("+05:30")
    .all()
)

check(
    "No missing source values",
    clean_scans["source"].notna().all()
)

check(
    "Only approved source values",
    clean_scans["source"].isin(
        ["PULL_API", "WEBHOOK", "BOTH"]
    ).all()
)

check(
    "Detailed tracking event IDs unique",
    matched["tracking_event_id"].is_unique
)

check(
    "No events from quarantined timestamps",
    not set(matched["tracking_event_id"]).intersection(
        set(quarantine["tracking_event_id"])
    )
)

check(
    "No records lost during stage projection",
    len(clean_scans) == len(matched)
)

check(
    "Exactly 450 prediction rows",
    len(predictions) == 450
)

check(
    "Prediction columns correct",
    predictions.columns.tolist() == [
        "shipment_id",
        "predicted_first_attempt_date"
    ]
)

check(
    "All test IDs preserved in order",
    predictions["shipment_id"].tolist()
    == raw_test["shipment_id"].tolist()
)

check(
    "No duplicate prediction IDs",
    predictions["shipment_id"].is_unique
)

check(
    "No missing prediction dates",
    predictions["predicted_first_attempt_date"]
    .notna().all()
)

check(
    "All prediction dates valid",
    pd.to_datetime(
        predictions["predicted_first_attempt_date"],
        format="%Y-%m-%d",
        errors="coerce"
    ).notna().all()
)

check(
    "All quality log issues documented",
    quality_log[
        [
            "issue",
            "affected_count",
            "count_unit",
            "action_taken",
            "status"
        ]
    ].notna().all().all()
)

validation = pd.DataFrame(checks)

validation.to_csv(
    OUT / "deliverable_validation_checks.csv",
    index=False
)

print("\n========== VALIDATION CHECKS ==========")

print(validation.to_string(index=False))

failed = validation[
    validation["status"].eq("FAIL")
]

if len(failed) > 0:

    raise ValueError(
        "Deliverable validation failed."
    )

clean_scans.to_csv(
    FINAL / "clean_scan_table.csv",
    index=False
)

predictions.to_csv(
    FINAL / "predictions.csv",
    index=False
)

quality_log.to_csv(
    FINAL / "data_quality_log.csv",
    index=False
)

matched.to_csv(
    OUT / "final_clean_scan_audit.csv",
    index=False
)

orphans.to_csv(
    OUT / "export_orphan_tracking_events.csv",
    index=False
)

projected_duplicates.to_csv(
    OUT / "export_projected_duplicates.csv",
    index=False
)

coverage.to_csv(
    OUT / "final_scan_shipment_coverage.csv",
    index=False
)

stage_summary.to_csv(
    OUT / "final_scan_stage_summary.csv",
    index=False
)

source_summary.to_csv(
    OUT / "final_scan_source_summary.csv",
    index=False
)

pd.DataFrame(
    list(STAGE_MAP.items()),
    columns=["event_type", "stage"]
).to_csv(
    OUT / "final_stage_mapping.csv",
    index=False
)

exported_scans = pd.read_csv(
    FINAL / "clean_scan_table.csv",
    dtype=str,
    keep_default_na=False
)

exported_predictions = pd.read_csv(
    FINAL / "predictions.csv",
    dtype=str
)

assert exported_scans.equals(
    clean_scans.fillna("").astype(str)
)

assert exported_predictions.equals(
    predictions.astype(str)
)

print("\n========== CLEAN SCAN PREVIEW ==========")

print(
    clean_scans.head(15)
    .to_string(index=False)
)

print("\n========== DATA QUALITY LOG ==========")

print(
    quality_log[
        [
            "issue",
            "affected_count",
            "count_unit",
            "status"
        ]
    ].to_string(index=False)
)

print("\n========== DATA QUALITY STATUS SUMMARY ==========")

print(
    quality_log["status"]
    .value_counts()
    .to_string()
)

print("\n========== FINAL SUMMARY ==========")

print("Final scan records:", len(clean_scans))

print(
    "Master shipments covered:",
    clean_scans["shipment_id"].nunique()
)

print(
    "Master shipment coverage:",
    round(
        clean_scans["shipment_id"].nunique()
        / len(master)
        * 100,
        4
    )
)

print("Orphan events excluded:", len(orphans))
print("Invalid timestamp events quarantined:", len(quarantine))
print("Final predictions:", len(predictions))
print("Data quality issues documented:", len(quality_log))

print(
    "Passed checks:",
    validation["status"].eq("PASS").sum()
)

print("Failed checks:", len(failed))

print("Clean scan CSV read-back validation: PASS")
print("Prediction CSV read-back validation: PASS")

print("\n========== SUBMISSION FILES ==========")

for path in sorted(FINAL.glob("*.csv")):

    print(
        path,
        "| Size:",
        round(path.stat().st_size / 1024, 2),
        "KB"
    )

print("\n========== LIMITATIONS ==========")

print("Quality log counts are drawn from previous stage reports.")
print("Counts use different units and may overlap.")
print("Quality log counts must not be summed.")
print("Historical issue counts require reconciliation with their evidence files.")
print("Missing locations are preserved rather than invented.")
print("Orphan events are excluded from the shipment-level export.")
print("Detailed hub and bag events remain available in the audit.")
print("Broad stage projection can produce identical-looking rows.")
print("Distinct underlying events are not silently discarded.")
print("Undelivered status does not always indicate a genuine attempt.")
print("The scan archive preserves valid events received after extraction.")
print("Modeling evidence remains subject to the extraction cutoff.")
print("Weight and geographical corrections include documented assumptions.")
print("Prediction accuracy on the test dataset remains unknown.")
print("No original source files modified.")

print("\nFINAL DELIVERABLES EXPORTED SUCCESSFULLY.")
