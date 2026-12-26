
from pathlib import Path
import pandas as pd
import numpy as np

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

membership = pd.read_csv(
    OUT / "model_temporal_fold_membership.csv",
    dtype={"shipment_id": str}
)

plan = pd.read_csv(
    OUT / "model_temporal_validation_plan.csv"
)

train["target_days"] = pd.to_numeric(
    train["target_days"], errors="coerce"
)

train["target_weight"] = pd.to_numeric(
    train["target_weight"], errors="coerce"
)

train["pickup_datetime"] = pd.to_datetime(
    train["pickup_datetime"],
    format="mixed",
    utc=True
).dt.tz_convert("Asia/Kolkata")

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

train["high_confidence"] = (
    train["high_confidence_training_eligible"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
)

required = [
    "shipment_id",
    "courier",
    "shipping_zone",
    "destination_city",
    "city_lane",
    "pincode_lane",
    "target_days",
    "target_weight",
    "pickup_datetime"
]

missing = [c for c in required if c not in train.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

assert train["shipment_id"].is_unique
assert train["target_days"].notna().all()
assert train["target_days"].gt(0).all()
assert train["target_weight"].notna().all()
assert train["target_weight"].gt(0).all()

print("========== INPUT DATA ==========")
print("Training shipments:", len(train))
print("High confidence shipments:", train["high_confidence"].sum())
print("Validation folds:", membership["fold"].nunique())


def round_days(values):
    values = np.asarray(values, dtype=float)
    return np.maximum(1, np.floor(values + 0.5)).astype(int)


def global_median_predict(history, validation):
    median = history["target_days"].median()
    return np.full(len(validation), median, dtype=float)


def courier_median_predict(history, validation):
    global_median = history["target_days"].median()

    courier_medians = (
        history.groupby("courier")["target_days"]
        .median()
    )

    predictions = (
        validation["courier"]
        .map(courier_medians)
        .fillna(global_median)
    )

    return predictions.to_numpy(dtype=float)


def courier_zone_predict(history, validation):
    global_median = history["target_days"].median()

    courier_medians = (
        history.groupby("courier")["target_days"]
        .median()
        .to_dict()
    )

    zone_stats = (
        history.groupby(["courier", "shipping_zone"])
        ["target_days"]
        .agg(["median", "count"])
    )

    zone_medians = zone_stats["median"].to_dict()
    zone_counts = zone_stats["count"].to_dict()

    predictions = []

    for row in validation.itertuples(index=False):
        key = (row.courier, row.shipping_zone)

        if zone_counts.get(key, 0) >= 5:
            pred = zone_medians[key]
        else:
            pred = courier_medians.get(
                row.courier, global_median
            )

        predictions.append(pred)

    return np.asarray(predictions, dtype=float)


LEVELS = [
    ["courier"],
    ["courier", "shipping_zone"],
    ["courier", "destination_city"],
    ["courier", "city_lane"],
    ["courier", "pincode_lane"]
]


def hierarchical_predict(
    history,
    validation,
    alpha=10,
    weighted=False
):
    history = history.copy()

    if weighted:
        history["_weight"] = history["target_weight"]
    else:
        history["_weight"] = 1.0

    history["_weighted_target"] = (
        history["target_days"] * history["_weight"]
    )

    global_mean = (
        history["_weighted_target"].sum()
        / history["_weight"].sum()
    )

    tables = []

    for cols in LEVELS:
        grouped = (
            history.groupby(cols, dropna=False)
            .agg(
                total_target=("_weighted_target", "sum"),
                total_weight=("_weight", "sum"),
                count=("target_days", "size")
            )
        )

        lookup = {}

        for key, row in grouped.iterrows():
            if not isinstance(key, tuple):
                key = (key,)

            lookup[key] = (
                row["total_target"],
                row["total_weight"],
                row["count"]
            )

        tables.append((cols, lookup))

    predictions = []
    support = []

    for row in validation.to_dict("records"):
        estimate = global_mean
        deepest_level = "GLOBAL"
        exact_lane_count = 0

        for cols, lookup in tables:
            key = tuple(row[c] for c in cols)

            if key not in lookup:
                continue

            total_target, total_weight, count = lookup[key]

            estimate = (
                total_target + alpha * estimate
            ) / (
                total_weight + alpha
            )

            deepest_level = " + ".join(cols)

            if cols == ["courier", "pincode_lane"]:
                exact_lane_count = int(count)

        predictions.append(estimate)

        support.append({
            "shipment_id": row["shipment_id"],
            "deepest_level": deepest_level,
            "exact_lane_history": exact_lane_count,
            "smoothing_alpha": alpha,
            "weighted": weighted
        })

    return (
        np.asarray(predictions, dtype=float),
        pd.DataFrame(support)
    )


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


def create_prediction_records(
    validation,
    predictions,
    fold,
    model,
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
    result["model"] = model
    result["experiment"] = experiment
    result["raw_prediction_days"] = predictions
    result["predicted_days"] = round_days(predictions)

    result["error_days"] = (
        result["predicted_days"] - result["target_days"]
    )

    result["absolute_error_days"] = (
        result["error_days"].abs()
    )

    result["exact_match"] = result["error_days"].eq(0)

    result["within_1_day"] = (
        result["absolute_error_days"].le(1)
    )

    result["prediction_direction"] = np.select(
        [
            result["error_days"].lt(0),
            result["error_days"].gt(0)
        ],
        [
            "EARLY",
            "LATE"
        ],
        default="EXACT"
    )

    pickup_date = (
        result["pickup_datetime"]
        .dt.tz_localize(None)
        .dt.normalize()
    )

    result["predicted_first_attempt_date"] = (
        pickup_date
        + pd.to_timedelta(result["predicted_days"], unit="D")
    ).dt.strftime("%Y-%m-%d")

    result["actual_first_attempt_date"] = (
        pickup_date
        + pd.to_timedelta(result["target_days"], unit="D")
    ).dt.strftime("%Y-%m-%d")

    return result


all_predictions = []
all_support = []
fold_audit = []

for fold in sorted(membership["fold"].unique()):

    fold_members = membership[
        membership["fold"].eq(fold)
    ]

    history_ids = set(
        fold_members.loc[
            fold_members["role"].eq("TRAIN"),
            "shipment_id"
        ]
    )

    validation_ids = set(
        fold_members.loc[
            fold_members["role"].eq("VALIDATION"),
            "shipment_id"
        ]
    )

    history = train[
        train["shipment_id"].isin(history_ids)
    ].copy()

    validation = train[
        train["shipment_id"].isin(validation_ids)
    ].copy()

    fold_plan = plan.loc[
        plan["fold"].eq(fold)
    ].iloc[0]

    validation_start = pd.Timestamp(
        fold_plan["validation_start"]
    )

    validation_end = pd.Timestamp(
        fold_plan["validation_end_exclusive"]
    )

    if validation_start.tzinfo is None:
        validation_start = validation_start.tz_localize(
            "Asia/Kolkata"
        )

    if validation_end.tzinfo is None:
        validation_end = validation_end.tz_localize(
            "Asia/Kolkata"
        )

    assert not history_ids.intersection(validation_ids)
    assert len(history) == len(history_ids)
    assert len(validation) == len(validation_ids)

    assert history["pickup_datetime"].lt(
        validation_start
    ).all()

    assert history["target_evidence_available_at"].lt(
        validation_start
    ).all()

    assert history["final_first_attempt_date"].lt(
        validation_start.tz_localize(None).normalize()
    ).all()

    assert history["target_source"].eq(
        "TRACKING_PROXY"
    ).all()

    assert validation["pickup_datetime"].ge(
        validation_start
    ).all()

    assert validation["pickup_datetime"].lt(
        validation_end
    ).all()

    print(f"\n========== {fold} ==========")
    print("Training rows:", len(history))
    print("Validation rows:", len(validation))
    print("Global training median:", history["target_days"].median())

    fold_audit.append({
        "fold": fold,
        "training_rows": len(history),
        "validation_rows": len(validation),
        "high_confidence_training": int(
            history["high_confidence"].sum()
        ),
        "high_confidence_validation": int(
            validation["high_confidence"].sum()
        ),
        "train_validation_overlap": 0,
        "temporal_checks": "PASS"
    })

    baseline_models = {
        "M1_GLOBAL_MEDIAN": global_median_predict,
        "M2_COURIER_MEDIAN": courier_median_predict,
        "M3_COURIER_ZONE": courier_zone_predict
    }

    for model_name, predict_function in baseline_models.items():

        predictions = predict_function(
            history, validation
        )

        records = create_prediction_records(
            validation,
            predictions,
            fold,
            model_name,
            "PRIMARY"
        )

        all_predictions.append(records)

    for alpha in [5, 10, 20]:

        for weighted in [False, True]:

            weight_name = (
                "WEIGHTED" if weighted else "UNWEIGHTED"
            )

            model_name = (
                f"M4_HIERARCHICAL_A{alpha}_{weight_name}"
            )

            predictions, support = hierarchical_predict(
                history,
                validation,
                alpha=alpha,
                weighted=weighted
            )

            records = create_prediction_records(
                validation,
                predictions,
                fold,
                model_name,
                "PRIMARY"
            )

            all_predictions.append(records)

            support["fold"] = fold
            support["model"] = model_name
            support["experiment"] = "PRIMARY"

            all_support.append(support)

    high_history = history[
        history["high_confidence"]
    ].copy()

    if len(high_history) > 0:

        for model_name, predict_function in baseline_models.items():

            predictions = predict_function(
                high_history,
                validation
            )

            records = create_prediction_records(
                validation,
                predictions,
                fold,
                model_name,
                "HIGH_CONFIDENCE_TRAIN"
            )

            all_predictions.append(records)

        for alpha in [5, 10, 20]:

            model_name = (
                f"M4_HIERARCHICAL_A{alpha}_UNWEIGHTED"
            )

            predictions, support = hierarchical_predict(
                high_history,
                validation,
                alpha=alpha,
                weighted=False
            )

            records = create_prediction_records(
                validation,
                predictions,
                fold,
                model_name,
                "HIGH_CONFIDENCE_TRAIN"
            )

            all_predictions.append(records)

            support["fold"] = fold
            support["model"] = model_name
            support["experiment"] = "HIGH_CONFIDENCE_TRAIN"

            all_support.append(support)


predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

support = pd.concat(
    all_support,
    ignore_index=True
)

fold_audit = pd.DataFrame(fold_audit)


def summarize_predictions(data, group_columns):

    results = []

    for keys, group in data.groupby(
        group_columns,
        dropna=False
    ):

        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(zip(group_columns, keys))

        row.update(
            calculate_metrics(
                group["target_days"],
                group["predicted_days"]
            )
        )

        results.append(row)

    return pd.DataFrame(results)


fold_metrics = summarize_predictions(
    predictions,
    ["experiment", "model", "fold"]
)

overall_metrics = summarize_predictions(
    predictions,
    ["experiment", "model"]
)

primary = predictions[
    predictions["experiment"].eq("PRIMARY")
].copy()

primary_metrics = overall_metrics[
    overall_metrics["experiment"].eq("PRIMARY")
].copy()

primary_metrics = primary_metrics.sort_values(
    [
        "within_1_day_pct",
        "exact_accuracy_pct",
        "mae_days"
    ],
    ascending=[False, False, True]
).reset_index(drop=True)

primary_metrics["rank"] = (
    np.arange(len(primary_metrics)) + 1
)

best_model = primary_metrics.iloc[0]["model"]

courier_metrics = summarize_predictions(
    primary,
    ["model", "courier"]
)

zone_metrics = summarize_predictions(
    primary,
    ["model", "shipping_zone"]
)

high_confidence_validation = predictions[
    predictions["high_confidence"]
].copy()

high_confidence_metrics = summarize_predictions(
    high_confidence_validation,
    ["experiment", "model"]
)

confidence_metrics = summarize_predictions(
    primary,
    ["model", "target_confidence"]
)

best_predictions = primary[
    primary["model"].eq(best_model)
].copy()

baseline_metrics = primary_metrics.loc[
    primary_metrics["model"].eq("M1_GLOBAL_MEDIAN")
].iloc[0]

primary_metrics["mae_improvement_vs_global_pct"] = (
    (
        baseline_metrics["mae_days"]
        - primary_metrics["mae_days"]
    )
    / baseline_metrics["mae_days"]
    * 100
)

primary_metrics["within_1_day_gain_pp"] = (
    primary_metrics["within_1_day_pct"]
    - baseline_metrics["within_1_day_pct"]
)

checks = []


def check(name, condition):
    checks.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })


expected_validation = membership.loc[
    membership["role"].eq("VALIDATION"),
    "shipment_id"
].nunique()

check(
    "All temporal folds evaluated",
    fold_audit["fold"].nunique()
    == membership["fold"].nunique()
)

check(
    "No train validation overlap",
    fold_audit["train_validation_overlap"].eq(0).all()
)

check(
    "All temporal checks passed",
    fold_audit["temporal_checks"].eq("PASS").all()
)

check(
    "All nine primary models evaluated",
    primary["model"].nunique() == 9
)

check(
    "Equal validation coverage for primary models",
    primary.groupby("model")["shipment_id"]
    .nunique()
    .eq(expected_validation)
    .all()
)

check(
    "No duplicate prediction records",
    not predictions.duplicated(
        [
            "experiment",
            "model",
            "fold",
            "shipment_id"
        ]
    ).any()
)

check(
    "All predictions are finite",
    np.isfinite(
        predictions["raw_prediction_days"]
    ).all()
)

check(
    "All rounded predictions positive",
    predictions["predicted_days"].gt(0).all()
)

check(
    "No missing predicted dates",
    predictions["predicted_first_attempt_date"]
    .notna().all()
)

check(
    "Expected best model prediction coverage",
    len(best_predictions) == expected_validation
)

validation_checks = pd.DataFrame(checks)

predictions.to_csv(
    OUT / "baseline_oof_predictions.csv",
    index=False
)

fold_metrics.to_csv(
    OUT / "baseline_fold_metrics.csv",
    index=False
)

overall_metrics.to_csv(
    OUT / "baseline_overall_metrics.csv",
    index=False
)

primary_metrics.to_csv(
    OUT / "baseline_model_comparison.csv",
    index=False
)

courier_metrics.to_csv(
    OUT / "baseline_courier_metrics.csv",
    index=False
)

zone_metrics.to_csv(
    OUT / "baseline_zone_metrics.csv",
    index=False
)

high_confidence_metrics.to_csv(
    OUT / "baseline_high_confidence_metrics.csv",
    index=False
)

confidence_metrics.to_csv(
    OUT / "baseline_target_confidence_metrics.csv",
    index=False
)

best_predictions.to_csv(
    OUT / "best_baseline_validation_predictions.csv",
    index=False
)

support.to_csv(
    OUT / "baseline_hierarchical_support.csv",
    index=False
)

fold_audit.to_csv(
    OUT / "baseline_fold_audit.csv",
    index=False
)

validation_checks.to_csv(
    OUT / "baseline_validation_checks.csv",
    index=False
)

display_columns = [
    "rank",
    "model",
    "shipments",
    "exact_accuracy_pct",
    "within_1_day_pct",
    "mae_days",
    "mean_signed_error",
    "early_prediction_pct",
    "late_prediction_pct"
]

print("\n========== PRIMARY MODEL COMPARISON ==========")

print(
    primary_metrics[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n========== FOLD LEVEL PERFORMANCE ==========")

print(
    fold_metrics[
        fold_metrics["experiment"].eq("PRIMARY")
    ][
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

print("\n========== HIGH CONFIDENCE TRAINING SENSITIVITY ==========")

print(
    overall_metrics[
        overall_metrics["experiment"].eq(
            "HIGH_CONFIDENCE_TRAIN"
        )
    ].round(4).to_string(index=False)
)

print("\n========== HIGH CONFIDENCE VALIDATION PERFORMANCE ==========")

print(
    high_confidence_metrics.round(4)
    .to_string(index=False)
)

print("\n========== BEST BASELINE COURIER PERFORMANCE ==========")

print(
    courier_metrics[
        courier_metrics["model"].eq(best_model)
    ].round(4).to_string(index=False)
)

print("\n========== BEST BASELINE ZONE PERFORMANCE ==========")

print(
    zone_metrics[
        zone_metrics["model"].eq(best_model)
    ].round(4).to_string(index=False)
)

print("\n========== BEST BASELINE TARGET CONFIDENCE ==========")

print(
    confidence_metrics[
        confidence_metrics["model"].eq(best_model)
    ].round(4).to_string(index=False)
)

print("\n========== BEST BASELINE ERROR DISTRIBUTION ==========")

print(
    best_predictions["error_days"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n========== HIERARCHICAL HISTORY SUPPORT ==========")

print(
    support.groupby(
        ["experiment", "model", "deepest_level"]
    ).size()
    .reset_index(name="shipments")
    .to_string(index=False)
)

print("\n========== VALIDATION CHECKS ==========")
print(validation_checks.to_string(index=False))

failed_checks = validation_checks[
    validation_checks["status"].eq("FAIL")
]

print("\n========== FINAL SUMMARY ==========")

print("Distinct validation shipments:", expected_validation)
print("Primary model configurations:", primary["model"].nunique())
print("Best observed baseline:", best_model)

print(
    "Best exact accuracy:",
    round(primary_metrics.iloc[0]["exact_accuracy_pct"], 4)
)

print(
    "Best within 1 day accuracy:",
    round(primary_metrics.iloc[0]["within_1_day_pct"], 4)
)

print(
    "Best MAE:",
    round(primary_metrics.iloc[0]["mae_days"], 4)
)

print(
    "Best signed error:",
    round(primary_metrics.iloc[0]["mean_signed_error"], 4)
)

print(
    "MAE improvement over global median:",
    round(
        primary_metrics.iloc[0]["mae_improvement_vs_global_pct"],
        4
    )
)

print(
    "Passed checks:",
    validation_checks["status"].eq("PASS").sum()
)

print("Failed checks:", len(failed_checks))

print("\n========== LIMITATIONS ==========")

print("Targets are tracking-derived proxies, not verified ground truth.")
print("Smoothing strengths are experimental choices.")
print("Confidence weights are heuristic.")
print("Minimum courier-zone support of five is an assumption.")
print("Predictions are rounded to a minimum of one calendar day.")
print("Historical label availability is estimated.")
print("Historical pickup information availability is not fully reconstructed.")
print("Best configuration is selected using the same validation folds.")
print("Reported best-model performance may include selection optimism.")
print("No test shipment predictions generated in this step.")
print("No original data files modified.")

if len(failed_checks) > 0:
    raise ValueError("Baseline validation failed.")

print("\nBASELINE MODEL EVALUATION COMPLETED SUCCESSFULLY.")
