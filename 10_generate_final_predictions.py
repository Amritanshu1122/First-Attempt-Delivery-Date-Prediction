
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge

OUT = Path("outputs")
DATA = Path("data")

CUTOFF = pd.Timestamp(
    "2026-11-25 23:59:59",
    tz="Asia/Kolkata"
)

train = pd.read_csv(
    OUT / "modeling_train.csv",
    dtype={
        "shipment_id": str,
        "origin_pincode": str,
        "destination_pincode": str
    },
    low_memory=False
)

test = pd.read_csv(
    OUT / "modeling_test.csv",
    dtype={
        "shipment_id": str,
        "origin_pincode": str,
        "destination_pincode": str
    },
    low_memory=False
)

raw_test = pd.read_csv(
    DATA / "test_shipments.csv",
    dtype={"shipment_id": str}
)

selection = pd.read_csv(
    OUT / "final_model_selection.csv"
).iloc[0]

oof = pd.read_csv(
    OUT / "ml_oof_predictions.csv",
    dtype={"shipment_id": str}
)

assert selection["base_model"] == "RIDGE_A10"

assert selection["calibration_strategy"] == (
    "CONSERVATIVE_CALIBRATION"
)

assert float(selection["ridge_alpha"]) == 10

CAT = [
    "courier",
    "origin_pincode",
    "destination_pincode",
    "payment_mode",
    "origin_city",
    "destination_city",
    "origin_state",
    "destination_state",
    "shipping_zone",
    "city_lane",
    "state_lane",
    "pincode_lane",
    "pickup_weekday",
    "pickup_time_slot",
    "weight_category"
]

NUM = [
    "weight_g",
    "log_weight",
    "pickup_hour",
    "pickup_minute",
    "pickup_day_of_week",
    "is_weekend",
    "is_evening_pickup"
]

FEATURES = CAT + NUM

for data in [train, test]:

    missing = [
        c for c in FEATURES
        if c not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    for col in CAT:

        data[col] = (
            data[col]
            .fillna("UNKNOWN")
            .astype(str)
        )

    for col in NUM:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data["pickup_datetime"] = pd.to_datetime(
        data["pickup_datetime"],
        format="mixed",
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

    assert data["pickup_datetime"].notna().all()
    assert data[FEATURES].notna().all().all()
    assert np.isfinite(data[NUM]).all().all()

train["target_days"] = pd.to_numeric(
    train["target_days"],
    errors="coerce"
)

train["target_evidence_available_at"] = pd.to_datetime(
    train["target_evidence_available_at"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

train["final_first_attempt_date"] = pd.to_datetime(
    train["final_first_attempt_date"],
    format="mixed",
    errors="coerce"
)

assert train["shipment_id"].is_unique
assert test["shipment_id"].is_unique
assert raw_test["shipment_id"].is_unique

assert len(test) == 450
assert len(raw_test) == 450

assert set(test["shipment_id"]) == set(
    raw_test["shipment_id"]
)

assert not set(train["shipment_id"]).intersection(
    set(test["shipment_id"])
)

assert train["target_days"].notna().all()
assert train["target_days"].gt(0).all()

print("========== INPUT DATA ==========")

print("Available training shipments:", len(train))
print("Test shipments:", len(test))
print("Selected model:", selection["base_model"])
print("Selected calibration:", selection["calibration_strategy"])
print("Categorical features:", len(CAT))
print("Numerical features:", len(NUM))
print("Extraction cutoff:", CUTOFF)

history = train[
    train["target_source"].eq("TRACKING_PROXY")
    & train["target_evidence_available_at"].notna()
    & train["target_evidence_available_at"].le(CUTOFF)
    & train["pickup_datetime"].le(CUTOFF)
    & train["final_first_attempt_date"].le(
        CUTOFF.tz_localize(None).normalize()
    )
].copy()

excluded = train[
    ~train["shipment_id"].isin(
        history["shipment_id"]
    )
].copy()

assert len(history) > 0

print("\n========== FINAL TRAINING DATA ==========")

print("Eligible training shipments:", len(history))
print("Excluded training shipments:", len(excluded))

print("\nExcluded target sources:")

print(
    excluded["target_source"]
    .value_counts()
    .to_string()
)

print("\nTraining target distribution:")

print(
    history["target_days"]
    .describe()
    .round(4)
    .to_string()
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=3,
                sparse_output=False
            ),
            CAT
        ),
        (
            "numeric",
            StandardScaler(),
            NUM
        )
    ],
    remainder="drop"
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge(alpha=10))
])

model.fit(
    history[FEATURES],
    history["target_days"]
)

print("\n========== FINAL MODEL TRAINING ==========")

print("Model training completed.")
print("Ridge alpha: 10")
print("Weighted training: False")
print("Additional calendar features: False")

calibration = oof[
    oof["experiment"].eq("PRIMARY")
    & oof["model"].eq("RIDGE_A10")
].copy()

metadata = history[
    [
        "shipment_id",
        "target_evidence_available_at",
        "final_first_attempt_date"
    ]
].copy()

calibration = calibration.merge(
    metadata,
    on="shipment_id",
    how="inner",
    validate="one_to_one"
)

calibration = calibration[
    calibration["target_evidence_available_at"].le(
        CUTOFF
    )
].copy()

calibration["raw_residual"] = (
    calibration["target_days"]
    - calibration["raw_prediction_days"]
)

assert calibration["shipment_id"].is_unique
assert np.isfinite(
    calibration["raw_residual"]
).all()

if calibration.empty:

    global_offset = 0.0
    final_offset = 0.0

else:

    global_offset = float(
        np.clip(
            calibration["raw_residual"].mean(),
            -0.5,
            0.5
        )
    )

    final_offset = float(
        np.clip(
            global_offset + 0.25,
            0,
            0.75
        )
    )

print("\n========== FINAL CALIBRATION ==========")

print("Eligible calibration records:", len(calibration))

print(
    "Global residual adjustment:",
    round(global_offset, 6)
)

print(
    "Final conservative adjustment:",
    round(final_offset, 6)
)

raw_prediction = model.predict(
    test[FEATURES]
)

assert np.isfinite(raw_prediction).all()


def round_days(values):

    return np.maximum(
        1,
        np.floor(
            np.asarray(values, dtype=float) + 0.5
        )
    ).astype(int)


result = test[
    [
        "shipment_id",
        "courier",
        "origin_pincode",
        "destination_pincode",
        "origin_city",
        "destination_city",
        "shipping_zone",
        "city_lane",
        "pincode_lane",
        "payment_mode",
        "weight_g",
        "pickup_datetime"
    ]
].copy()

result["raw_prediction_days"] = raw_prediction

result["calibration_offset_days"] = final_offset

result["calibrated_prediction_days"] = (
    result["raw_prediction_days"]
    + final_offset
)

result["uncalibrated_predicted_days"] = round_days(
    result["raw_prediction_days"]
)

result["predicted_days"] = round_days(
    result["calibrated_prediction_days"]
)

result["prediction_changed_by_calibration"] = (
    result["predicted_days"]
    .ne(result["uncalibrated_predicted_days"])
)

result["minimum_duration_applied"] = (
    np.floor(
        result["calibrated_prediction_days"] + 0.5
    ) < 1
)

result["pickup_date"] = (
    result["pickup_datetime"]
    .dt.tz_localize(None)
    .dt.normalize()
)

result["predicted_first_attempt_date"] = (
    result["pickup_date"]
    + pd.to_timedelta(
        result["predicted_days"],
        unit="D"
    )
).dt.strftime("%Y-%m-%d")

lane_counts = (
    history.groupby(
        ["courier", "pincode_lane"]
    )
    .size()
    .to_dict()
)

city_lane_counts = (
    history.groupby(
        ["courier", "city_lane"]
    )
    .size()
    .to_dict()
)

destination_counts = (
    history.groupby(
        ["courier", "destination_city"]
    )
    .size()
    .to_dict()
)

result["courier_pincode_lane_history"] = [
    lane_counts.get(
        (row.courier, row.pincode_lane),
        0
    )
    for row in result.itertuples(index=False)
]

result["courier_city_lane_history"] = [
    city_lane_counts.get(
        (row.courier, row.city_lane),
        0
    )
    for row in result.itertuples(index=False)
]

result["courier_destination_history"] = [
    destination_counts.get(
        (row.courier, row.destination_city),
        0
    )
    for row in result.itertuples(index=False)
]

result["route_history_support"] = np.select(
    [
        result["courier_pincode_lane_history"].ge(10),
        result["courier_pincode_lane_history"].ge(5),
        result["courier_pincode_lane_history"].ge(1)
    ],
    [
        "HIGH",
        "MODERATE",
        "SPARSE"
    ],
    default="NO_EXACT_LANE_HISTORY"
)

result["unseen_category_count"] = 0

unseen_records = []

for col in CAT:

    known_categories = set(history[col])

    unseen = test[col].isin(
        known_categories
    ).eq(False)

    result["unseen_category_count"] += (
        unseen.astype(int).to_numpy()
    )

    for row in test.loc[
        unseen,
        ["shipment_id", col]
    ].itertuples(index=False, name=None):

        unseen_records.append({
            "shipment_id": row[0],
            "feature": col,
            "unseen_value": row[1]
        })

unseen_records = pd.DataFrame(
    unseen_records,
    columns=[
        "shipment_id",
        "feature",
        "unseen_value"
    ]
)

result["before_earliest_training_pickup"] = (
    result["pickup_datetime"].lt(
        history["pickup_datetime"].min()
    )
)

result["after_latest_training_pickup"] = (
    result["pickup_datetime"].gt(
        history["pickup_datetime"].max()
    )
)

result["training_duration_min"] = int(
    history["target_days"].min()
)

result["training_duration_max"] = int(
    history["target_days"].max()
)

result["outside_observed_duration_range"] = (
    result["predicted_days"].lt(
        history["target_days"].min()
    )
    | result["predicted_days"].gt(
        history["target_days"].max()
    )
)

submission = raw_test[
    ["shipment_id"]
].merge(
    result[
        [
            "shipment_id",
            "predicted_first_attempt_date"
        ]
    ],
    on="shipment_id",
    how="left",
    validate="one_to_one"
)

predicted_dates = pd.to_datetime(
    result["predicted_first_attempt_date"],
    format="%Y-%m-%d",
    errors="coerce"
)

raw_pickup = pd.to_datetime(
    raw_test["pickup_datetime"],
    format="mixed",
    errors="raise"
)

if raw_pickup.dt.tz is None:

    raw_pickup = raw_pickup.dt.tz_localize(
        "Asia/Kolkata"
    )

else:

    raw_pickup = raw_pickup.dt.tz_convert(
        "Asia/Kolkata"
    )

raw_pickup_map = dict(
    zip(
        raw_test["shipment_id"],
        raw_pickup
    )
)

expected_pickup = result["shipment_id"].map(
    raw_pickup_map
)

checks = []


def check(name, condition):

    checks.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })


check(
    "Exactly 450 prediction rows",
    len(submission) == 450
)

check(
    "Exactly two required columns",
    submission.columns.tolist() == [
        "shipment_id",
        "predicted_first_attempt_date"
    ]
)

check(
    "No duplicate shipment IDs",
    submission["shipment_id"].is_unique
)

check(
    "All original test shipment IDs present",
    set(submission["shipment_id"])
    == set(raw_test["shipment_id"])
)

check(
    "Original test shipment order preserved",
    submission["shipment_id"].tolist()
    == raw_test["shipment_id"].tolist()
)

check(
    "No missing predictions",
    submission["predicted_first_attempt_date"]
    .notna().all()
)

check(
    "All dates follow YYYY-MM-DD format",
    submission["predicted_first_attempt_date"]
    .str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    .fillna(False).all()
)

check(
    "All predicted dates are valid",
    predicted_dates.notna().all()
)

check(
    "All predicted durations positive",
    result["predicted_days"].gt(0).all()
)

check(
    "Predicted dates after pickup date",
    predicted_dates.gt(
        result["pickup_date"]
    ).all()
)

check(
    "Prediction date arithmetic correct",
    (
        predicted_dates - result["pickup_date"]
    ).dt.days.eq(
        result["predicted_days"]
    ).all()
)

check(
    "All raw predictions finite",
    np.isfinite(
        result["raw_prediction_days"]
    ).all()
)

check(
    "All calibrated predictions finite",
    np.isfinite(
        result["calibrated_prediction_days"]
    ).all()
)

check(
    "No training test shipment overlap",
    not set(history["shipment_id"]).intersection(
        set(test["shipment_id"])
    )
)

check(
    "All training target evidence available by cutoff",
    history["target_evidence_available_at"]
    .le(CUTOFF).all()
)

check(
    "Only tracking-derived training targets used",
    history["target_source"]
    .eq("TRACKING_PROXY").all()
)

check(
    "Exactly 22 approved model features",
    len(FEATURES) == 22
)

check(
    "Original test pickup timestamps preserved",
    result["pickup_datetime"]
    .eq(expected_pickup).all()
)

check(
    "Calibration offset within selected limits",
    0 <= final_offset <= 0.75
)

validation_checks = pd.DataFrame(checks)

failed = validation_checks[
    validation_checks["status"].eq("FAIL")
]

validation_checks.to_csv(
    OUT / "final_prediction_validation_checks.csv",
    index=False
)

print("\n========== VALIDATION CHECKS ==========")

print(validation_checks.to_string(index=False))

if len(failed) > 0:

    raise ValueError(
        "Final prediction validation failed. "
        "Submission was not exported."
    )

courier_summary = (
    result.groupby("courier")
    .agg(
        shipments=("shipment_id", "size"),
        mean_predicted_days=("predicted_days", "mean"),
        median_predicted_days=("predicted_days", "median"),
        minimum_days=("predicted_days", "min"),
        maximum_days=("predicted_days", "max"),
        calibration_changes=(
            "prediction_changed_by_calibration",
            "sum"
        )
    )
    .reset_index()
)

zone_summary = (
    result.groupby("shipping_zone")
    .agg(
        shipments=("shipment_id", "size"),
        mean_predicted_days=("predicted_days", "mean"),
        median_predicted_days=("predicted_days", "median"),
        minimum_days=("predicted_days", "min"),
        maximum_days=("predicted_days", "max")
    )
    .reset_index()
)

duration_summary = (
    result["predicted_days"]
    .value_counts()
    .sort_index()
    .rename_axis("predicted_days")
    .reset_index(name="shipments")
)

duration_summary["percentage"] = (
    duration_summary["shipments"]
    / len(result)
    * 100
)

config = {
    "model": "Ridge Regression",
    "alpha": 10,
    "weighted_training": False,
    "calendar_features": False,
    "categorical_features": CAT,
    "numerical_features": NUM,
    "onehot_min_frequency": 3,
    "onehot_handle_unknown": "ignore",
    "training_shipments": len(history),
    "calibration_shipments": len(calibration),
    "calibration_strategy": "CONSERVATIVE_CALIBRATION",
    "global_residual_offset": global_offset,
    "final_calibration_offset": final_offset,
    "minimum_prediction_days": 1,
    "extraction_cutoff": str(CUTOFF),
    "validation_exact_accuracy_pct": float(
        selection["exact_accuracy_pct"]
    ),
    "validation_within_1_day_pct": float(
        selection["within_1_day_pct"]
    ),
    "validation_mae_days": float(
        selection["mae_days"]
    ),
    "prediction_mode": "RETROSPECTIVE_FULL_HISTORY"
}

with open(
    OUT / "final_model_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=4
    )

joblib.dump(
    model,
    OUT / "final_ridge_model.joblib"
)

result.to_csv(
    OUT / "final_prediction_details.csv",
    index=False
)

courier_summary.to_csv(
    OUT / "final_prediction_courier_summary.csv",
    index=False
)

zone_summary.to_csv(
    OUT / "final_prediction_zone_summary.csv",
    index=False
)

duration_summary.to_csv(
    OUT / "final_prediction_duration_summary.csv",
    index=False
)

unseen_records.to_csv(
    OUT / "final_prediction_unseen_categories.csv",
    index=False
)

calibration.to_csv(
    OUT / "final_calibration_history.csv",
    index=False
)

excluded.to_csv(
    OUT / "final_training_excluded_shipments.csv",
    index=False
)

result.loc[
    result["outside_observed_duration_range"]
    | result["minimum_duration_applied"]
    | result["unseen_category_count"].gt(0)
].to_csv(
    OUT / "final_prediction_review_records.csv",
    index=False
)

submission.to_csv(
    OUT / "predictions.csv",
    index=False
)

exported = pd.read_csv(
    OUT / "predictions.csv",
    dtype=str
)

assert exported.equals(
    submission.astype(str)
)

print("\n========== PREDICTION DURATION DISTRIBUTION ==========")

print(
    duration_summary.round(4)
    .to_string(index=False)
)

print("\n========== COURIER PREDICTION SUMMARY ==========")

print(
    courier_summary.round(4)
    .to_string(index=False)
)

print("\n========== ZONE PREDICTION SUMMARY ==========")

print(
    zone_summary.round(4)
    .to_string(index=False)
)

print("\n========== ROUTE HISTORY SUPPORT ==========")

print(
    result["route_history_support"]
    .value_counts()
    .to_string()
)

print("\n========== PREDICTION QUALITY REVIEW ==========")

print(
    "Predictions changed by calibration:",
    result["prediction_changed_by_calibration"].sum()
)

print(
    "Minimum duration applied:",
    result["minimum_duration_applied"].sum()
)

print(
    "Shipments with unseen categories:",
    result["unseen_category_count"].gt(0).sum()
)

print(
    "Unseen category records:",
    len(unseen_records)
)

print(
    "Predictions outside observed training duration:",
    result["outside_observed_duration_range"].sum()
)

print(
    "Test pickups before earliest training pickup:",
    result["before_earliest_training_pickup"].sum()
)

print(
    "Test pickups after latest training pickup:",
    result["after_latest_training_pickup"].sum()
)

print("\n========== SUBMISSION PREVIEW ==========")

print(
    submission.head(10)
    .to_string(index=False)
)

print("\n========== FINAL SUMMARY ==========")

print("Final model: Ridge Regression")
print("Alpha: 10")
print("Final training shipments:", len(history))
print("Calibration strategy: Conservative")

print(
    "Final calibration offset:",
    round(final_offset, 6)
)

print("Total predictions:", len(submission))

print(
    "Average predicted duration:",
    round(result["predicted_days"].mean(), 4)
)

print(
    "Minimum predicted duration:",
    result["predicted_days"].min()
)

print(
    "Maximum predicted duration:",
    result["predicted_days"].max()
)

print(
    "Earliest predicted date:",
    submission["predicted_first_attempt_date"].min()
)

print(
    "Latest predicted date:",
    submission["predicted_first_attempt_date"].max()
)

print(
    "Passed checks:",
    validation_checks["status"].eq("PASS").sum()
)

print("Failed checks:", len(failed))

print("Exported CSV read-back validation: PASS")
print("Submission file: outputs/predictions.csv")

print("\n========== LIMITATIONS ==========")

print("Final model uses eligible historical training data available at extraction.")
print("Test pickup dates overlap the historical training period.")
print("Some training outcomes occurred after individual test pickup dates.")
print("Final predictions are retrospective held-out estimates.")
print("They are not a strict point-in-time production replay.")
print("Temporal validation provides a separate historical performance estimate.")
print("Historical pickup availability is not fully reconstructed.")
print("Calibration uses out-of-fold residuals available at extraction.")
print("Route support categories are not calibrated confidence probabilities.")
print("Unknown categories are handled by the trained encoder.")
print("Actual test outcomes are unavailable.")
print("Test accuracy cannot be calculated.")
print("Training labels remain tracking-derived proxies.")
print("No original source files modified.")

print("\nFINAL PREDICTIONS GENERATED SUCCESSFULLY.")
