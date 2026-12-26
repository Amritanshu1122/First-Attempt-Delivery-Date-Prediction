import pandas as pd
import json
from pathlib import Path

base = Path(__file__).resolve().parent
data = base / "data"

files = [
    "shipments.csv",
    "test_shipments.csv",
    "webhook_events.csv",
    "pincode_directory.csv"
]

for file in files:
    df = pd.read_csv(data / file)

    print("\n" + "=" * 70)
    print("FILE:", file)
    print("=" * 70)

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    print("\nSample Records:")
    print(df.head(3).to_string(index=False))

    if "courier" in df.columns:
        print("\nCourier Distribution:")
        print(df["courier"].value_counts())

print("\n" + "=" * 70)
print("PULL API RESPONSES")
print("=" * 70)

with open(data / "pull_api_responses.jsonl", encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

api = pd.DataFrame(records)

print("\nTotal API Records:", len(api))

print("\nAPI Columns:")
print(api.columns.tolist())

print("\nCourier Distribution:")
print(api["courier"].value_counts())

print("\nHTTP Status Distribution:")
print(api["http_status"].value_counts())

for courier in api["courier"].dropna().unique():
    print("\nCourier:", courier)

    sample = api[
        (api["courier"] == courier) &
        (api["http_status"] == 200)
    ]

    if not sample.empty:
        print(json.dumps(
            sample.iloc[0]["response"],
            indent=2,
            ensure_ascii=False
        ))