
import json
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"

errors = pd.read_csv(
    OUTPUT / "api_inspection_errors.csv",
    dtype={"awb": str}
)

error_keys = set(
    zip(errors["courier"], errors["awb"])
)

results = []

with open(
    DATA / "pull_api_responses.jsonl",
    encoding="utf-8"
) as f:

    for line in f:

        if not line.strip():
            continue

        record = json.loads(line)

        key = (
            record["courier"],
            str(record["awb"])
        )

        if key not in error_keys:
            continue

        if record["http_status"] != 200:
            continue

        response = record["response"]

        response_type = type(response).__name__

        decoded_type = None
        recoverable = False

        if isinstance(response, str):

            try:

                decoded = json.loads(response)

                decoded_type = type(decoded).__name__

                recoverable = isinstance(decoded, dict)

            except json.JSONDecodeError:

                decoded_type = "Invalid JSON"

        results.append({
            "awb": record["awb"],
            "courier": record["courier"],
            "response_type": response_type,
            "decoded_type": decoded_type,
            "recoverable": recoverable,
            "response_preview": str(response)[:500]
        })

df = pd.DataFrame(results)

print("\n========== RESPONSE TYPES ==========")

print(df["response_type"].value_counts())

print("\n========== DECODED TYPES ==========")

print(df["decoded_type"].value_counts(dropna=False))

print("\n========== POTENTIALLY RECOVERABLE ==========")

print(df["recoverable"].value_counts())

print("\n========== SAMPLE RESPONSES ==========")

for courier, group in df.groupby("courier"):

    print("\nCourier:", courier)

    print(
        group.head(2).to_string(index=False)
    )

df.to_csv(
    OUTPUT / "api_error_analysis.csv",
    index=False
)

print("\nAPI error investigation completed.")
