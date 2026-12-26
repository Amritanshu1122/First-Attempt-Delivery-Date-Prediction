
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor

OUT = Path("outputs")

train = pd.read_csv(
    OUT / "engineered_train.csv",
    dtype={
        "shipment_id": str,
        "origin_pincode": str,
        "destination_pincode": str
    },
    low_memory=False
)

test = pd.read_csv(
    OUT / "engineered_test.csv",
    dtype={
        "shipment_id": str,
        "origin_pincode": str,
        "destination_pincode": str
    },
    low_memory=False
)

membership = pd.read_csv(
    OUT / "model_temporal_fold_membership.csv",
    dtype={"shipment_id": str}
)

plan = pd.read_csv(
    OUT / "model_temporal_validation_plan.csv"
)

baseline = pd.read_csv(
    OUT / "baseline_model_comparison.csv"
)

baseline_oof = pd.read_csv(
    OUT / "baseline_oof_predictions.csv",
    dtype={"shipment_id": str}
)

train["target_days"] = pd.to_numeric(
    train["target_days"]
)

train["target_weight"] = pd.to_numeric(
    train["target_weight"]
)

train["high_confidence"] = (
    train["high_confidence_training_eligible"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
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


def prepare_features(data):

    data = data.copy()

    data["pickup_datetime"] = pd.to_datetime(
        data["pickup_datetime"],
        format="mixed",
        utc=True
    ).dt.tz_convert("Asia/Kolkata")

    data["pickup_hour"] = (
        data["pickup_datetime"].dt.hour
    )

    data["pickup_minute"] = (
        data["pickup_datetime"].dt.minute
    )

    data["pickup_time_slot"] = pd.cut(
        data["pickup_hour"],
        bins=[-1, 5, 11, 15, 19, 23],
        labels=[
            "Night",
            "Morning",
            "Afternoon",
            "Evening",
            "Late evening"
        ]
    ).astype(str)

    data["is_evening_pickup"] = (
        data["pickup_hour"].ge(16).astype(int)
    )

    data["pickup_month"] = (
        data["pickup_datetime"].dt.month
    )

    data["pickup_day_of_month"] = (
        data["pickup_datetime"].dt.day
    )

    data["pickup_day_of_week"] = (
        data["pickup_datetime"].dt.day_of_week
    )

    data["is_weekend"] = (
        data["pickup_day_of_week"].ge(5).astype(int)
    )

    return data


train = prepare_features(train)
test = prepare_features(test)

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

CALENDAR = [
    "pickup_month",
    "pickup_day_of_month"
]

for data in [train, test]:

    missing = [
        c for c in CAT + NUM + CALENDAR
        if c not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing feature columns: {missing}"
        )

    for col in CAT:
        data[col] = (
            data[col]
            .fillna("UNKNOWN")
            .astype(str)
        )

    for col in NUM + CALENDAR:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    assert data[NUM + CALENDAR].notna().all().all()
    assert np.isfinite(data[NUM + CALENDAR]).all().all()

assert train["shipment_id"].is_unique
assert test["shipment_id"].is_unique

assert not set(train["shipment_id"]).intersection(
    set(test["shipment_id"])
)

assert train["target_days"].gt(0).all()
assert train["target_weight"].gt(0).all()

print("========== INPUT DATA ==========")
print("Training rows:", len(train))
print("Test rows:", len(test))
print("High confidence rows:", train["high_confidence"].sum())
print("Categorical features:", len(CAT))
print("Primary numerical features:", len(NUM))
print("Optional calendar features:", len(CALENDAR))

print("\n========== PICKUP TIME ALIGNMENT ==========")

print(
    train.groupby("pickup_time_slot")
    .size()
    .to_string()
)

CONFIGS = [
    {
        "name": "RIDGE_A10",
        "kind": "RIDGE",
        "alpha": 10,
        "weighted": False,
        "calendar": False
    },
    {
        "name": "RIDGE_A30",
        "kind": "RIDGE",
        "alpha": 30,
        "weighted": False,
        "calendar": False
    },
    {
        "name": "RIDGE_A10_WEIGHTED",
        "kind": "RIDGE",
        "alpha": 10,
        "weighted": True,
        "calendar": False
    },
    {
        "name": "RIDGE_A10_CALENDAR",
        "kind": "RIDGE",
        "alpha": 10,
        "weighted": True,
        "calendar": True
    },
    {
        "name": "GBR_DEPTH2",
        "kind": "GBR",
        "depth": 2,
        "estimators": 150,
        "weighted": False,
        "calendar": False
    },
    {
        "name": "GBR_DEPTH3",
        "kind": "GBR",
        "depth": 3,
        "estimators": 150,
        "weighted": False,
        "calendar": False
    },
    {
        "name": "GBR_DEPTH3_WEIGHTED",
        "kind": "GBR",
        "depth": 3,
        "estimators": 150,
        "weighted": True,
        "calendar": False
    },
    {
        "name": "GBR_DEPTH3_CALENDAR",
        "kind": "GBR",
        "depth": 3,
        "estimators": 150,
        "weighted": True,
        "calendar": True
    }
]


def build_model(config):

    numeric = NUM.copy()

    if config["calendar"]:
        numeric += CALENDAR

    features = CAT + numeric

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
                numeric
            )
        ],
        remainder="drop"
    )

    if config["kind"] == "RIDGE":

        estimator = Ridge(
            alpha=config["alpha"]
        )

    else:

        estimator = GradientBoostingRegressor(
            n_estimators=config["estimators"],
            learning_rate=0.05,
            max_depth=config["depth"],
            min_samples_leaf=10,
            loss="squared_error",
            random_state=42
        )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])

    return model, features


def round_days(values):

    return np.maximum(
        1,
        np.floor(
            np.asarray(values, dtype=float) + 0.5
        )
    ).astype(int)


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    error = predicted - actual
    absolute_error = np.abs(error)

    return {
        "shipments": len(actual),
        "exact_accuracy_pct": np.mean(error == 0) * 100,
        "within_1_day_pct": np.mean(absolute_error <= 1) * 100,
        "within_2_days_pct": np.mean(absolute_error <= 2) * 100,
        "mae_days": np.mean(absolute_error),
        "rmse_days": np.sqrt(np.mean(error ** 2)),
        "mean_signed_error": np.mean(error),
        "early_prediction_pct": np.mean(error < 0) * 100,
        "late_prediction_pct": np.mean(error > 0) * 100,
        "more_than_1_day_early_pct": np.mean(error < -1) * 100,
        "more_than_1_day_late_pct": np.mean(error > 1) * 100
    }


def create_records(
    validation,
    prediction,
    fold,
    model_name,
    experiment
):

    result = validation[
        [
            "shipment_id",
            "courier",
            "shipping_zone",
            "destination_city",
            "pickup_datetime",
            "target_days",
            "target_confidence",
            "pickup_confidence",
            "high_confidence"
        ]
    ].copy()

    result["fold"] = fold
    result["model"] = model_name
    result["experiment"] = experiment

    result["raw_prediction_days"] = prediction
    result["predicted_days"] = round_days(prediction)

    result["error_days"] = (
        result["predicted_days"]
        - result["target_days"]
    )

    result["absolute_error_days"] = (
        result["error_days"].abs()
    )

    pickup_date = (
        result["pickup_datetime"]
        .dt.tz_localize(None)
        .dt.normalize()
    )

    result["predicted_first_attempt_date"] = (
        pickup_date
        + pd.to_timedelta(
            result["predicted_days"], unit="D"
        )
    ).dt.strftime("%Y-%m-%d")

    return result


all_predictions = []
importance_records = []
fold_audit = []

for fold in sorted(membership["fold"].unique()):

    members = membership[
        membership["fold"].eq(fold)
    ]

    train_ids = set(
        members.loc[
            members["role"].eq("TRAIN"),
            "shipment_id"
        ]
    )

    validation_ids = set(
        members.loc[
            members["role"].eq("VALIDATION"),
            "shipment_id"
        ]
    )

    history = train[
        train["shipment_id"].isin(train_ids)
    ].copy()

    validation = train[
        train["shipment_id"].isin(validation_ids)
    ].copy()

    fold_plan = plan.loc[
        plan["fold"].eq(fold)
    ].iloc[0]

    start = pd.Timestamp(
        fold_plan["validation_start"]
    )

    end = pd.Timestamp(
        fold_plan["validation_end_exclusive"]
    )

    if start.tzinfo is None:
        start = start.tz_localize("Asia/Kolkata")

    if end.tzinfo is None:
        end = end.tz_localize("Asia/Kolkata")

    assert not train_ids.intersection(validation_ids)

    assert len(history) == len(train_ids)
    assert len(validation) == len(validation_ids)

    assert history["pickup_datetime"].lt(start).all()

    assert history["target_evidence_available_at"].lt(
        start
    ).all()

    assert history["final_first_attempt_date"].lt(
        start.tz_localize(None).normalize()
    ).all()

    assert history["target_source"].eq(
        "TRACKING_PROXY"
    ).all()

    assert validation["pickup_datetime"].ge(start).all()
    assert validation["pickup_datetime"].lt(end).all()

    fold_audit.append({
        "fold": fold,
        "training_rows": len(history),
        "validation_rows": len(validation),
        "temporal_checks": "PASS"
    })

    print(f"\n========== {fold} ==========")
    print("Training rows:", len(history))
    print("Validation rows:", len(validation))

    for config in CONFIGS:

        model, features = build_model(config)

        fit_args = {}

        if config["weighted"]:
            fit_args["model__sample_weight"] = (
                history["target_weight"].to_numpy()
            )

        model.fit(
            history[features],
            history["target_days"],
            **fit_args
        )

        prediction = model.predict(
            validation[features]
        )

        records = create_records(
            validation,
            prediction,
            fold,
            config["name"],
            "PRIMARY"
        )

        all_predictions.append(records)

        metrics = calculate_metrics(
            records["target_days"],
            records["predicted_days"]
        )

        print(
            config["name"],
            "| Exact:", round(metrics["exact_accuracy_pct"], 2),
            "| Within 1 day:", round(metrics["within_1_day_pct"], 2),
            "| MAE:", round(metrics["mae_days"], 4)
        )

        feature_names = (
            model.named_steps["preprocessor"]
            .get_feature_names_out()
        )

        estimator = model.named_steps["model"]

        if config["kind"] == "GBR":
            values = estimator.feature_importances_
            importance_type = "TREE_IMPORTANCE"
        else:
            values = np.abs(estimator.coef_)
            importance_type = "ABSOLUTE_COEFFICIENT"

        for feature, value in zip(feature_names, values):

            importance_records.append({
                "fold": fold,
                "model": config["name"],
                "feature": feature,
                "importance": float(value),
                "importance_type": importance_type
            })

    high_history = history[
        history["high_confidence"]
    ].copy()

    for config in CONFIGS:

        if config["name"] not in [
            "RIDGE_A10",
            "GBR_DEPTH3"
        ]:
            continue

        model, features = build_model(config)

        model.fit(
            high_history[features],
            high_history["target_days"]
        )

        prediction = model.predict(
            validation[features]
        )

        all_predictions.append(
            create_records(
                validation,
                prediction,
                fold,
                config["name"],
                "HIGH_CONFIDENCE_TRAIN"
            )
        )


predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

importance = pd.DataFrame(
    importance_records
)

fold_audit = pd.DataFrame(
    fold_audit
)


def summarize(data, columns):

    results = []

    for keys, group in data.groupby(
        columns,
        dropna=False
    ):

        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(zip(columns, keys))

        row.update(
            calculate_metrics(
                group["target_days"],
                group["predicted_days"]
            )
        )

        results.append(row)

    return pd.DataFrame(results)


overall = summarize(
    predictions,
    ["experiment", "model"]
)

fold_metrics = summarize(
    predictions,
    ["experiment", "model", "fold"]
)

primary = predictions[
    predictions["experiment"].eq("PRIMARY")
].copy()

primary_metrics = overall[
    overall["experiment"].eq("PRIMARY")
].copy()

best_baseline_name = (
    baseline.sort_values("rank").iloc[0]["model"]
)

best_baseline_predictions = baseline_oof[
    baseline_oof["experiment"].eq("PRIMARY")
    & baseline_oof["model"].eq(best_baseline_name)
].copy()

best_baseline_predictions["high_confidence"] = (
    best_baseline_predictions["high_confidence"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
)

expected_ids = set(
    membership.loc[
        membership["role"].eq("VALIDATION"),
        "shipment_id"
    ]
)

assert set(
    best_baseline_predictions["shipment_id"]
) == expected_ids

reference = best_baseline_predictions[
    ["shipment_id", "fold", "target_days"]
].copy()

for name, group in primary.groupby("model"):

    comparison = group.merge(
        reference,
        on=["shipment_id", "fold"],
        suffixes=("_ml", "_baseline"),
        validate="one_to_one"
    )

    assert len(comparison) == len(expected_ids)

    assert comparison["target_days_ml"].eq(
        comparison["target_days_baseline"]
    ).all()

baseline_metrics = calculate_metrics(
    best_baseline_predictions["target_days"],
    best_baseline_predictions["predicted_days"]
)

baseline_row = {
    "experiment": "PRIMARY",
    "model": best_baseline_name,
    **baseline_metrics
}

comparison = pd.concat(
    [
        primary_metrics,
        pd.DataFrame([baseline_row])
    ],
    ignore_index=True
)

comparison = comparison.sort_values(
    [
        "within_1_day_pct",
        "exact_accuracy_pct",
        "mae_days"
    ],
    ascending=[False, False, True]
).reset_index(drop=True)

comparison["rank"] = np.arange(
    1, len(comparison) + 1
)

comparison["within_1_day_gain_vs_baseline_pp"] = (
    comparison["within_1_day_pct"]
    - baseline_metrics["within_1_day_pct"]
)

comparison["mae_improvement_vs_baseline_pct"] = (
    (
        baseline_metrics["mae_days"]
        - comparison["mae_days"]
    )
    / baseline_metrics["mae_days"]
    * 100
)

combined = pd.concat(
    [primary, best_baseline_predictions],
    ignore_index=True
)

courier_metrics = summarize(
    combined,
    ["model", "courier"]
)

zone_metrics = summarize(
    combined,
    ["model", "shipping_zone"]
)

high_confidence_metrics = summarize(
    combined[combined["high_confidence"]],
    ["model"]
)

combined_fold_metrics = summarize(
    combined,
    ["model", "fold"]
)

best_name = comparison.iloc[0]["model"]

best_predictions = combined[
    combined["model"].eq(best_name)
].copy()

checks = []


def check(name, condition):

    checks.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })


check(
    "All three folds evaluated",
    fold_audit["fold"].nunique() == 3
)

check(
    "All temporal checks passed",
    fold_audit["temporal_checks"].eq("PASS").all()
)

check(
    "All eight ML configurations evaluated",
    primary["model"].nunique() == len(CONFIGS)
)

check(
    "All models have identical validation coverage",
    all(
        set(g["shipment_id"]) == expected_ids
        for _, g in primary.groupby("model")
    )
)

check(
    "No duplicate predictions",
    not predictions.duplicated(
        ["experiment", "model", "fold", "shipment_id"]
    ).any()
)

check(
    "All raw predictions finite",
    np.isfinite(
        predictions["raw_prediction_days"]
    ).all()
)

check(
    "All rounded predictions positive",
    predictions["predicted_days"].gt(0).all()
)

check(
    "All predicted dates available",
    predictions["predicted_first_attempt_date"]
    .notna().all()
)

check(
    "Baseline validation coverage identical",
    set(best_baseline_predictions["shipment_id"])
    == expected_ids
)

check(
    "Best model covers all validation shipments",
    len(best_predictions) == len(expected_ids)
)

check(
    "All 450 test shipments preserved",
    len(test) == 450
)

check(
    "No train test shipment overlap",
    not set(train["shipment_id"]).intersection(
        set(test["shipment_id"])
    )
)

validation_checks = pd.DataFrame(checks)

predictions.to_csv(
    OUT / "ml_oof_predictions.csv",
    index=False
)

overall.to_csv(
    OUT / "ml_overall_metrics.csv",
    index=False
)

fold_metrics.to_csv(
    OUT / "ml_fold_metrics.csv",
    index=False
)

comparison.to_csv(
    OUT / "combined_model_comparison.csv",
    index=False
)

combined_fold_metrics.to_csv(
    OUT / "combined_model_fold_metrics.csv",
    index=False
)

courier_metrics.to_csv(
    OUT / "combined_model_courier_metrics.csv",
    index=False
)

zone_metrics.to_csv(
    OUT / "combined_model_zone_metrics.csv",
    index=False
)

high_confidence_metrics.to_csv(
    OUT / "combined_high_confidence_metrics.csv",
    index=False
)

importance.to_csv(
    OUT / "ml_feature_importance.csv",
    index=False
)

best_predictions.to_csv(
    OUT / "best_model_validation_predictions.csv",
    index=False
)

validation_checks.to_csv(
    OUT / "ml_validation_checks.csv",
    index=False
)

fold_audit.to_csv(
    OUT / "ml_fold_audit.csv",
    index=False
)

train.to_csv(
    OUT / "modeling_train.csv",
    index=False
)

test.to_csv(
    OUT / "modeling_test.csv",
    index=False
)

pd.DataFrame(CONFIGS).to_csv(
    OUT / "ml_model_configurations.csv",
    index=False
)

print("\n========== COMBINED MODEL COMPARISON ==========")

display_columns = [
    "rank",
    "model",
    "shipments",
    "exact_accuracy_pct",
    "within_1_day_pct",
    "mae_days",
    "mean_signed_error",
    "within_1_day_gain_vs_baseline_pp"
]

print(
    comparison[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n========== FOLD PERFORMANCE ==========")

print(
    combined_fold_metrics[
        [
            "model",
            "fold",
            "shipments",
            "exact_accuracy_pct",
            "within_1_day_pct",
            "mae_days",
            "mean_signed_error"
        ]
    ].round(4).to_string(index=False)
)

print("\n========== HIGH CONFIDENCE TRAINING ==========")

print(
    overall[
        overall["experiment"].eq(
            "HIGH_CONFIDENCE_TRAIN"
        )
    ].round(4).to_string(index=False)
)

print("\n========== HIGH CONFIDENCE VALIDATION ==========")

print(
    high_confidence_metrics
    .round(4)
    .to_string(index=False)
)

print("\n========== BEST MODEL COURIER PERFORMANCE ==========")

print(
    courier_metrics[
        courier_metrics["model"].eq(best_name)
    ].round(4).to_string(index=False)
)

print("\n========== BEST MODEL ZONE PERFORMANCE ==========")

print(
    zone_metrics[
        zone_metrics["model"].eq(best_name)
    ].round(4).to_string(index=False)
)

print("\n========== BEST MODEL ERROR DISTRIBUTION ==========")

print(
    best_predictions["error_days"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n========== FEATURE IMPORTANCE ==========")

if best_name != best_baseline_name:

    top_features = (
        importance[
            importance["model"].eq(best_name)
        ]
        .groupby("feature")["importance"]
        .mean()
        .sort_values(ascending=False)
        .head(20)
    )

    print(top_features.to_string())

else:

    print(
        "Hierarchical baseline remains the "
        "best observed configuration."
    )

print("\n========== VALIDATION CHECKS ==========")

print(
    validation_checks.to_string(index=False)
)

failed = validation_checks[
    validation_checks["status"].eq("FAIL")
]

print("\n========== FINAL SUMMARY ==========")

print("Validation shipments:", len(expected_ids))
print("ML configurations:", len(CONFIGS))
print("Best observed model:", best_name)

print(
    "Best exact accuracy:",
    round(comparison.iloc[0]["exact_accuracy_pct"], 4)
)

print(
    "Best within 1 day accuracy:",
    round(comparison.iloc[0]["within_1_day_pct"], 4)
)

print(
    "Best MAE:",
    round(comparison.iloc[0]["mae_days"], 4)
)

print(
    "Best signed error:",
    round(comparison.iloc[0]["mean_signed_error"], 4)
)

print(
    "Accuracy gain over baseline:",
    round(
        comparison.iloc[0]["within_1_day_gain_vs_baseline_pp"],
        4
    ),
    "percentage points"
)

print(
    "Passed checks:",
    validation_checks["status"].eq("PASS").sum()
)

print("Failed checks:", len(failed))

print("\n========== LIMITATIONS ==========")

print("Training labels are tracking-derived proxies.")
print("Confidence weights are heuristic.")
print("Calendar features are experimental.")
print("Festive indicator windows are excluded.")
print("Rare-category threshold of three is an assumption.")
print("Feature importance does not establish causation.")
print("Model selection uses the same temporal validation folds.")
print("Best observed performance may contain selection optimism.")
print("Historical pickup availability is not fully reconstructed.")
print("No final test predictions generated.")
print("No original source data modified.")

if len(failed) > 0:
    raise ValueError("ML validation failed.")

print("\nMACHINE LEARNING EVALUATION COMPLETED SUCCESSFULLY.")
