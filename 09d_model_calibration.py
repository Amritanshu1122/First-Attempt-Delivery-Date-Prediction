
from pathlib import Path
import pandas as pd
import numpy as np

OUT = Path("outputs")

oof = pd.read_csv(
    OUT / "ml_oof_predictions.csv",
    dtype={"shipment_id": str}
)

train = pd.read_csv(
    OUT / "modeling_train.csv",
    dtype={"shipment_id": str},
    low_memory=False
)

plan = pd.read_csv(
    OUT / "model_temporal_validation_plan.csv"
)

comparison = pd.read_csv(
    OUT / "combined_model_comparison.csv"
)

best_name = comparison.sort_values(
    "rank"
).iloc[0]["model"]

assert best_name == "RIDGE_A10"

data = oof[
    oof["experiment"].eq("PRIMARY")
    & oof["model"].eq(best_name)
].copy()

metadata = train[
    [
        "shipment_id",
        "target_evidence_available_at",
        "target_source",
        "final_first_attempt_date"
    ]
].copy()

metadata["target_evidence_available_at"] = pd.to_datetime(
    metadata["target_evidence_available_at"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

metadata["final_first_attempt_date"] = pd.to_datetime(
    metadata["final_first_attempt_date"],
    format="mixed",
    errors="coerce"
)

data = data.merge(
    metadata,
    on="shipment_id",
    how="left",
    validate="one_to_one"
)

data["pickup_datetime"] = pd.to_datetime(
    data["pickup_datetime"],
    format="mixed",
    utc=True
).dt.tz_convert("Asia/Kolkata")

data["raw_residual"] = (
    data["target_days"]
    - data["raw_prediction_days"]
)

data["high_confidence"] = (
    data["high_confidence"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
)

assert len(data) == 1400
assert data["shipment_id"].is_unique
assert np.isfinite(data["raw_prediction_days"]).all()

print("========== INPUT DATA ==========")
print("Selected base model:", best_name)
print("Validation shipments:", len(data))
print("Validation folds:", data["fold"].nunique())


def round_days(values):

    return np.maximum(
        1,
        np.floor(
            np.asarray(values, dtype=float) + 0.5
        )
    ).astype(int)


def metrics(actual, predicted):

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
        "more_than_1_day_late_pct": np.mean(error > 1) * 100,
        "asymmetric_cost": np.mean(
            np.where(
                error < 0,
                1.5 * absolute_error,
                absolute_error
            )
        )
    }


def learn_offsets(history):

    if history.empty:

        return {
            "global_offset": 0.0,
            "courier_offsets": {},
            "conservative_offset": 0.0
        }

    global_offset = float(
        np.clip(
            history["raw_residual"].mean(),
            -0.5,
            0.5
        )
    )

    courier_offsets = {}

    for courier, group in history.groupby("courier"):

        count = len(group)

        if count < 20:

            offset = global_offset

        else:

            offset = (
                group["raw_residual"].sum()
                + 30 * global_offset
            ) / (count + 30)

        courier_offsets[courier] = float(
            np.clip(offset, -0.5, 0.5)
        )

    conservative_offset = float(
        np.clip(
            global_offset + 0.25,
            0,
            0.75
        )
    )

    return {
        "global_offset": global_offset,
        "courier_offsets": courier_offsets,
        "conservative_offset": conservative_offset
    }


def create_records(
    validation,
    strategy,
    adjustment,
    history_count
):

    result = validation.copy()

    result["strategy"] = strategy

    result["calibration_history_rows"] = (
        history_count
    )

    result["calibration_offset"] = adjustment

    result["calibrated_raw_prediction"] = (
        result["raw_prediction_days"]
        + result["calibration_offset"]
    )

    result["original_predicted_days"] = (
        result["predicted_days"]
    )

    result["predicted_days"] = round_days(
        result["calibrated_raw_prediction"]
    )

    result["error_days"] = (
        result["predicted_days"]
        - result["target_days"]
    )

    result["absolute_error_days"] = (
        result["error_days"].abs()
    )

    result["prediction_changed"] = (
        result["predicted_days"]
        .ne(result["original_predicted_days"])
    )

    pickup_date = (
        result["pickup_datetime"]
        .dt.tz_localize(None)
        .dt.normalize()
    )

    result["predicted_first_attempt_date"] = (
        pickup_date
        + pd.to_timedelta(
            result["predicted_days"],
            unit="D"
        )
    ).dt.strftime("%Y-%m-%d")

    return result


all_predictions = []
offset_records = []
fold_audit = []

plan["validation_start"] = pd.to_datetime(
    plan["validation_start"],
    format="mixed"
)

plan = plan.sort_values("validation_start")

previous_folds = []

for row in plan.itertuples(index=False):

    fold = row.fold

    start = pd.Timestamp(row.validation_start)

    if start.tzinfo is None:

        start = start.tz_localize("Asia/Kolkata")

    else:

        start = start.tz_convert("Asia/Kolkata")

    validation = data[
        data["fold"].eq(fold)
    ].copy()

    earlier = data[
        data["fold"].isin(previous_folds)
    ].copy()

    history = earlier[
        earlier["target_evidence_available_at"].lt(start)
        & earlier["target_source"].eq("TRACKING_PROXY")
        & earlier["final_first_attempt_date"].lt(
            start.tz_localize(None).normalize()
        )
    ].copy()

    assert not set(history["shipment_id"]).intersection(
        set(validation["shipment_id"])
    )

    assert history["target_evidence_available_at"].lt(
        start
    ).all()

    offsets = learn_offsets(history)

    global_offset = offsets["global_offset"]

    courier_adjustments = (
        validation["courier"]
        .map(offsets["courier_offsets"])
        .fillna(global_offset)
        .to_numpy(dtype=float)
    )

    strategies = {
        "NO_CALIBRATION": 0.0,
        "GLOBAL_CALIBRATION": global_offset,
        "COURIER_CALIBRATION": courier_adjustments,
        "CONSERVATIVE_CALIBRATION":
            offsets["conservative_offset"]
    }

    print(f"\n========== {fold} ==========")

    print("Validation shipments:", len(validation))
    print("Earlier validation shipments:", len(earlier))
    print("Eligible calibration history:", len(history))
    print("Global offset:", round(global_offset, 4))

    print(
        "Conservative offset:",
        round(offsets["conservative_offset"], 4)
    )

    fold_audit.append({
        "fold": fold,
        "validation_start": start,
        "validation_shipments": len(validation),
        "earlier_validation_shipments": len(earlier),
        "eligible_calibration_history": len(history),
        "excluded_unavailable_history":
            len(earlier) - len(history),
        "history_validation_overlap": 0,
        "temporal_check": "PASS"
    })

    offset_records.append({
        "fold": fold,
        "courier": "GLOBAL",
        "history_shipments": len(history),
        "offset_days": global_offset
    })

    for courier, offset in offsets[
        "courier_offsets"
    ].items():

        offset_records.append({
            "fold": fold,
            "courier": courier,
            "history_shipments": int(
                history["courier"].eq(courier).sum()
            ),
            "offset_days": offset
        })

    for strategy, adjustment in strategies.items():

        records = create_records(
            validation,
            strategy,
            adjustment,
            len(history)
        )

        all_predictions.append(records)

        result = metrics(
            records["target_days"],
            records["predicted_days"]
        )

        print(
            strategy,
            "| Within 1 day:",
            round(result["within_1_day_pct"], 2),
            "| MAE:",
            round(result["mae_days"], 4),
            "| Bias:",
            round(result["mean_signed_error"], 4)
        )

    previous_folds.append(fold)


predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

offsets_df = pd.DataFrame(offset_records)

fold_audit = pd.DataFrame(fold_audit)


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
            metrics(
                group["target_days"],
                group["predicted_days"]
            )
        )

        row["changed_predictions"] = int(
            group["prediction_changed"].sum()
        )

        results.append(row)

    return pd.DataFrame(results)


overall = summarize(
    predictions,
    ["strategy"]
)

fold_metrics = summarize(
    predictions,
    ["strategy", "fold"]
)

courier_metrics = summarize(
    predictions,
    ["strategy", "courier"]
)

zone_metrics = summarize(
    predictions,
    ["strategy", "shipping_zone"]
)

high_confidence_metrics = summarize(
    predictions[predictions["high_confidence"]],
    ["strategy"]
)

later_folds = predictions[
    predictions["calibration_history_rows"].gt(0)
].copy()

later_fold_metrics = summarize(
    later_folds,
    ["strategy"]
)

original = overall[
    overall["strategy"].eq("NO_CALIBRATION")
].iloc[0]

overall["accuracy_gain_pp"] = (
    overall["within_1_day_pct"]
    - original["within_1_day_pct"]
)

overall["mae_change_days"] = (
    overall["mae_days"]
    - original["mae_days"]
)

overall["early_error_reduction_pp"] = (
    original["more_than_1_day_early_pct"]
    - overall["more_than_1_day_early_pct"]
)

overall["absolute_bias"] = (
    overall["mean_signed_error"].abs()
)

overall["eligible_for_selection"] = (
    overall["within_1_day_pct"].ge(
        original["within_1_day_pct"] - 0.5
    )
    & overall["mae_days"].le(
        original["mae_days"] + 0.02
    )
    & overall["asymmetric_cost"].le(
        original["asymmetric_cost"]
    )
)

eligible = overall[
    overall["eligible_for_selection"]
].copy()

eligible = eligible.sort_values(
    [
        "asymmetric_cost",
        "within_1_day_pct",
        "mae_days",
        "absolute_bias"
    ],
    ascending=[True, False, True, True]
)

selected_strategy = eligible.iloc[0]["strategy"]

selected = overall[
    overall["strategy"].eq(selected_strategy)
].iloc[0]

selected_predictions = predictions[
    predictions["strategy"].eq(selected_strategy)
].copy()

checks = []


def check(name, condition):

    checks.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })


check(
    "All four calibration strategies evaluated",
    predictions["strategy"].nunique() == 4
)

check(
    "All three temporal folds evaluated",
    fold_audit["fold"].nunique() == 3
)

check(
    "No calibration validation overlap",
    fold_audit["history_validation_overlap"].eq(0).all()
)

check(
    "All temporal checks passed",
    fold_audit["temporal_check"].eq("PASS").all()
)

check(
    "Equal validation coverage",
    predictions.groupby("strategy")["shipment_id"]
    .nunique().eq(len(data)).all()
)

check(
    "No duplicate predictions",
    not predictions.duplicated(
        ["strategy", "fold", "shipment_id"]
    ).any()
)

check(
    "All calibrated predictions finite",
    np.isfinite(
        predictions["calibrated_raw_prediction"]
    ).all()
)

check(
    "All predicted durations positive",
    predictions["predicted_days"].gt(0).all()
)

check(
    "All predicted dates available",
    predictions["predicted_first_attempt_date"]
    .notna().all()
)

check(
    "Original Ridge predictions reproduced",
    predictions.loc[
        predictions["strategy"].eq("NO_CALIBRATION"),
        "prediction_changed"
    ].eq(False).all()
)

check(
    "No adjustment without historical evidence",
    predictions.loc[
        predictions["calibration_history_rows"].eq(0),
        "calibration_offset"
    ].eq(0).all()
)

check(
    "Selected strategy covers all validation shipments",
    len(selected_predictions) == len(data)
)

validation_checks = pd.DataFrame(checks)

overall = overall.sort_values(
    "asymmetric_cost"
).reset_index(drop=True)

predictions.to_csv(
    OUT / "calibration_oof_predictions.csv",
    index=False
)

overall.to_csv(
    OUT / "calibration_model_comparison.csv",
    index=False
)

fold_metrics.to_csv(
    OUT / "calibration_fold_metrics.csv",
    index=False
)

later_fold_metrics.to_csv(
    OUT / "calibration_later_fold_metrics.csv",
    index=False
)

courier_metrics.to_csv(
    OUT / "calibration_courier_metrics.csv",
    index=False
)

zone_metrics.to_csv(
    OUT / "calibration_zone_metrics.csv",
    index=False
)

high_confidence_metrics.to_csv(
    OUT / "calibration_high_confidence_metrics.csv",
    index=False
)

offsets_df.to_csv(
    OUT / "calibration_offset_history.csv",
    index=False
)

fold_audit.to_csv(
    OUT / "calibration_fold_audit.csv",
    index=False
)

validation_checks.to_csv(
    OUT / "calibration_validation_checks.csv",
    index=False
)

selected_predictions.to_csv(
    OUT / "final_model_validation_predictions.csv",
    index=False
)

selection = pd.DataFrame([{
    "base_model": best_name,
    "calibration_strategy": selected_strategy,
    "ridge_alpha": 10,
    "weighted_training": False,
    "calendar_features": False,
    "early_error_cost_multiplier": 1.5,
    "exact_accuracy_pct":
        selected["exact_accuracy_pct"],
    "within_1_day_pct":
        selected["within_1_day_pct"],
    "mae_days": selected["mae_days"],
    "mean_signed_error":
        selected["mean_signed_error"],
    "asymmetric_cost":
        selected["asymmetric_cost"]
}])

selection.to_csv(
    OUT / "final_model_selection.csv",
    index=False
)

print("\n========== CALIBRATION COMPARISON ==========")

display_columns = [
    "strategy",
    "shipments",
    "exact_accuracy_pct",
    "within_1_day_pct",
    "mae_days",
    "mean_signed_error",
    "early_prediction_pct",
    "late_prediction_pct",
    "more_than_1_day_early_pct",
    "more_than_1_day_late_pct",
    "asymmetric_cost",
    "eligible_for_selection"
]

print(
    overall[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n========== FOLD PERFORMANCE ==========")

print(
    fold_metrics[
        [
            "strategy",
            "fold",
            "shipments",
            "within_1_day_pct",
            "mae_days",
            "mean_signed_error",
            "changed_predictions"
        ]
    ].round(4).to_string(index=False)
)

print("\n========== FOLDS WITH CALIBRATION HISTORY ==========")

print(
    later_fold_metrics.round(4)
    .to_string(index=False)
)

print("\n========== CALIBRATION OFFSETS ==========")

print(
    offsets_df.round(4)
    .to_string(index=False)
)

print("\n========== CALIBRATION TEMPORAL AUDIT ==========")

print(fold_audit.to_string(index=False))

print("\n========== SELECTED STRATEGY COURIER PERFORMANCE ==========")

print(
    courier_metrics[
        courier_metrics["strategy"].eq(selected_strategy)
    ].round(4).to_string(index=False)
)

print("\n========== HIGH CONFIDENCE PERFORMANCE ==========")

print(
    high_confidence_metrics.round(4)
    .to_string(index=False)
)

print("\n========== VALIDATION CHECKS ==========")

print(validation_checks.to_string(index=False))

failed = validation_checks[
    validation_checks["status"].eq("FAIL")
]

print("\n========== FINAL MODEL SELECTION ==========")

print(selection.round(4).to_string(index=False))

print("\n========== FINAL SUMMARY ==========")

print("Selected base model:", best_name)
print("Selected calibration:", selected_strategy)

print(
    "Original within 1 day accuracy:",
    round(original["within_1_day_pct"], 4)
)

print(
    "Selected within 1 day accuracy:",
    round(selected["within_1_day_pct"], 4)
)

print(
    "Original signed error:",
    round(original["mean_signed_error"], 4)
)

print(
    "Selected signed error:",
    round(selected["mean_signed_error"], 4)
)

print(
    "Original asymmetric cost:",
    round(original["asymmetric_cost"], 4)
)

print(
    "Selected asymmetric cost:",
    round(selected["asymmetric_cost"], 4)
)

print(
    "Changed predictions:",
    selected["changed_predictions"]
)

print(
    "Passed checks:",
    validation_checks["status"].eq("PASS").sum()
)

print("Failed checks:", len(failed))

print("\n========== LIMITATIONS ==========")

print("Calibration uses earlier available validation labels only.")
print("First fold remains uncalibrated due to no prior residual history.")
print("Early errors are assigned 1.5 times the cost of late errors.")
print("The asymmetric cost multiplier is a product assumption.")
print("Offset limits and courier smoothing are heuristic.")
print("Calibration selection tolerates at most 0.5 percentage points accuracy loss.")
print("Calibration selection tolerates at most 0.02 days MAE increase.")
print("Model and strategy selection use the same validation periods.")
print("Results are not independent test accuracy.")
print("Targets remain tracking-derived proxies.")
print("Final test calibration offsets have not been fitted.")
print("No final test predictions generated.")
print("No original source files modified.")

if len(failed) > 0:

    raise ValueError("Calibration validation failed.")

print("\nMODEL CALIBRATION COMPLETED SUCCESSFULLY.")
