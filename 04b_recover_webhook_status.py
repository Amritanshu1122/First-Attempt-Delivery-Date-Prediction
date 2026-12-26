
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(
    DATA / "webhook_events.csv",
    dtype={"awb": str, "event_id": str}
)

# Preserve original status

df["original_status"] = df["status"]

# Normalize descriptions

df["normalized_description"] = (
    df["description"]
    .fillna("")
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
)

normalized_status = (
    df["status"]
    .fillna("")
    .str.strip()
    .str.lower()
)

# Identify problematic statuses

missing_mask = normalized_status.eq("")
unknown_mask = normalized_status.eq("unknown")
generic_mask = normalized_status.eq("status update")

invalid_mask = (
    missing_mask
    | unknown_mask
    | generic_mask
)

print("========== BEFORE STATUS RECOVERY ==========")

print("Total records:", len(df))
print("Missing statuses:", missing_mask.sum())
print("UNKNOWN statuses:", unknown_mask.sum())
print("Generic statuses:", generic_mask.sum())
print("Total problematic statuses:", invalid_mask.sum())

# Create mapping using valid records

valid = df.loc[~invalid_mask].copy()

valid["status"] = valid["status"].str.strip()

mapping_summary = valid.groupby(
    ["courier", "normalized_description"]
)["status"].agg(
    lambda x: sorted(set(x))
).reset_index(name="possible_statuses")

mapping_summary["status_count"] = (
    mapping_summary["possible_statuses"].str.len()
)

# Only use unambiguous mappings

safe_mapping = {}

for _, row in mapping_summary.iterrows():

    if row["status_count"] == 1:

        key = (
            row["courier"],
            row["normalized_description"]
        )

        safe_mapping[key] = row["possible_statuses"][0]

ambiguous_mapping = mapping_summary[
    mapping_summary["status_count"] > 1
].copy()

# Recover problematic statuses

df["status_recovered"] = False
df["recovery_method"] = "ORIGINAL"

df.loc[missing_mask, "original_status_issue"] = "MISSING"
df.loc[unknown_mask, "original_status_issue"] = "UNKNOWN"
df.loc[generic_mask, "original_status_issue"] = "GENERIC"

df["original_status_issue"] = (
    df["original_status_issue"].fillna("NONE")
)

for index, row in df.loc[invalid_mask].iterrows():

    key = (
        row["courier"],
        row["normalized_description"]
    )

    recovered_status = safe_mapping.get(key)

    if recovered_status is not None:

        df.at[index, "status"] = recovered_status

        df.at[index, "status_recovered"] = True

        df.at[index, "recovery_method"] = (
            "COURIER_DESCRIPTION_MAPPING"
        )

    else:

        df.at[index, "recovery_method"] = "UNRESOLVED"

# Validation

recovered = df[df["status_recovered"]].copy()

unresolved = df[
    df["recovery_method"] == "UNRESOLVED"
].copy()

print("\n========== AFTER STATUS RECOVERY ==========")

print("Total records:", len(df))
print("Unique safe mappings:", len(safe_mapping))
print("Ambiguous mappings:", len(ambiguous_mapping))
print("Successfully recovered statuses:", len(recovered))
print("Unresolved statuses:", len(unresolved))

print("\n========== RECOVERY BY ISSUE ==========")

print(
    recovered["original_status_issue"].value_counts()
)

print("\n========== RECOVERY BY COURIER ==========")

print(
    recovered["courier"].value_counts()
)

print("\n========== RECOVERED STATUS EXAMPLES ==========")

print(
    recovered[
        [
            "event_id",
            "courier",
            "original_status",
            "description",
            "status",
            "recovery_method"
        ]
    ].head(30).to_string(index=False)
)

print("\n========== UNRESOLVED RECORDS ==========")

print(
    unresolved[
        [
            "event_id",
            "courier",
            "original_status",
            "description"
        ]
    ].to_string(index=False)
)

# Save output files

df.to_csv(
    OUTPUT / "webhook_status_recovered.csv",
    index=False
)

recovered.to_csv(
    OUTPUT / "webhook_recovered_records.csv",
    index=False
)

unresolved.to_csv(
    OUTPUT / "webhook_unresolved_status.csv",
    index=False
)

mapping_summary.to_csv(
    OUTPUT / "webhook_description_mapping.csv",
    index=False
)

ambiguous_mapping.to_csv(
    OUTPUT / "webhook_ambiguous_mapping.csv",
    index=False
)

print("\nWebhook status recovery completed.")
