
import pandas as pd
import numpy as np
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)

CUTOFF = pd.Timestamp(
    "2026-11-25 23:59:59",
    tz="Asia/Kolkata"
)

COURIER_MAP = {
    "ranger": "Ranger Logistics",
    "rangerlogistics": "Ranger Logistics",
    "xenon": "Xenon Parcel",
    "xenonparcel": "Xenon Parcel",
    "bluekite": "BlueKite Express",
    "bluekiteexpress": "BlueKite Express",
    "shadowline": "Shadowline",
    "dakshin": "Dakshin Couriers",
    "dakshincouriers": "Dakshin Couriers"
}

RAW_FEATURES = [
    "shipment_id",
    "courier",
    "origin_pincode",
    "destination_pincode",
    "payment_mode",
    "weight_g",
    "pickup_datetime"
]

CATEGORICAL_FEATURES = [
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

NUMERIC_FEATURES = [
    "weight_g",
    "log_weight",
    "pickup_hour",
    "pickup_minute",
    "pickup_day_of_week",
    "pickup_month",
    "pickup_day_of_month",
    "is_weekend",
    "is_evening_pickup",
    "october_festive_window",
    "november_festive_window"
]

MODEL_FEATURES = (
    CATEGORICAL_FEATURES
    + NUMERIC_FEATURES
)

def load(path):

    return pd.read_csv(
        path,
        dtype={
            "shipment_id": str,
            "awb": str,
            "origin_pincode": str,
            "destination_pincode": str,
            "pincode": str
        },
        low_memory=False
    )

def normalize_courier(value):

    if pd.isna(value):
        return "UNKNOWN"

    key = re.sub(
        r"[^a-z]",
        "",
        str(value).lower()
    )

    return COURIER_MAP.get(
        key,
        "UNKNOWN"
    )

def normalize_payment(value):

    if pd.isna(value):
        return "UNKNOWN"

    value = str(value).strip().upper()

    if value == "COD":
        return "COD"

    if value in ["PREPAID", "PPD"]:
        return "Prepaid"

    return "UNKNOWN"

def normalize_pincode(value):

    if pd.isna(value):
        return "UNKNOWN"

    value = str(value).strip()

    value = re.sub(
        r"\.0$",
        "",
        value
    )

    if not re.fullmatch(r"\d{6}", value):
        return "UNKNOWN"

    return value

def normalize_text(value):

    if pd.isna(value):
        return "UNKNOWN"

    value = re.sub(
        r"\s+",
        " ",
        str(value).strip()
    )

    return value.upper() if value else "UNKNOWN"

def parse_ist(value):

    if pd.isna(value):
        return pd.NaT

    try:

        timestamp = pd.Timestamp(value)

        if timestamp.tzinfo is None:

            return timestamp.tz_localize(
                "Asia/Kolkata"
            )

        return timestamp.tz_convert(
            "Asia/Kolkata"
        )

    except (ValueError, TypeError, OverflowError):

        return pd.NaT

def report(title, frame, filename):

    print("\n========== " + title + " ==========")

    print(
        frame.to_string(index=False)
    )

    frame.to_csv(
        OUTPUT / filename,
        index=False
    )

# ==========================================
# STEP 6A.1: LOAD DATASETS
# ==========================================

train = load(
    OUTPUT / "model_ready_train.csv"
)

test = load(
    DATA / "test_shipments.csv"
)

metadata = load(
    OUTPUT / "training_label_metadata.csv"
)

master = load(
    OUTPUT / "final_labeled_shipments.csv"
)

directory = load(
    DATA / "pincode_directory.csv"
)

print("========== INPUT DATASETS ==========")

print("Training rows:", len(train))
print("Test rows:", len(test))
print("Metadata rows:", len(metadata))
print("Master rows:", len(master))
print("Pincode directory rows:", len(directory))

assert train["shipment_id"].is_unique
assert test["shipment_id"].is_unique
assert metadata["shipment_id"].is_unique
assert master["shipment_id"].is_unique

assert set(RAW_FEATURES).issubset(train.columns)
assert set(RAW_FEATURES).issubset(test.columns)

assert "target_days" in train.columns
assert "target_days" not in test.columns

overlapping_ids = (
    set(master["shipment_id"])
    & set(test["shipment_id"])
)

print(
    "Overlapping train/master and test IDs:",
    len(overlapping_ids)
)

assert len(overlapping_ids) == 0

original_test_ids = test[
    "shipment_id"
].tolist()

# ==========================================
# STEP 6A.2: PREPARE PINCODE DIRECTORY
# ==========================================

directory["pincode"] = (
    directory["pincode"]
    .map(normalize_pincode)
)

directory["city"] = (
    directory["city"]
    .map(normalize_text)
)

directory["state"] = (
    directory["state"]
    .map(normalize_text)
)

assert directory["pincode"].is_unique

directory["mapping_source"] = "DIRECTORY"

# Same inferred mappings used during master cleaning.
# These are not independently verified directory entries.

inferred_pins = pd.DataFrame([
    {
        "pincode": "641012",
        "city": "COIMBATORE",
        "state": "TAMIL NADU",
        "mapping_source": "INFERRED"
    },
    {
        "pincode": "795001",
        "city": "IMPHAL",
        "state": "MANIPUR",
        "mapping_source": "INFERRED"
    }
])

inferred_pins = inferred_pins.loc[
    ~inferred_pins["pincode"].isin(
        directory["pincode"]
    )
]

directory = pd.concat(
    [directory, inferred_pins],
    ignore_index=True
)

city_map = directory.set_index(
    "pincode"
)["city"].to_dict()

state_map = directory.set_index(
    "pincode"
)["state"].to_dict()

mapping_source = directory.set_index(
    "pincode"
)["mapping_source"].to_dict()

directory.to_csv(
    OUTPUT / "model_pincode_directory.csv",
    index=False
)

print(
    "Extended pincode directory:",
    len(directory)
)

# ==========================================
# STEP 6A.3: SHARED FEATURE ENGINEERING
# ==========================================

def prepare_features(frame, dataset_name):

    df = frame.copy()

    df["dataset"] = dataset_name

    df["original_courier"] = df["courier"]
    df["original_payment_mode"] = df["payment_mode"]
    df["input_weight_g"] = df["weight_g"]
    df["original_pickup_datetime"] = (
        df["pickup_datetime"]
    )

    df["courier"] = (
        df["courier"]
        .map(normalize_courier)
    )

    df["payment_mode"] = (
        df["payment_mode"]
        .map(normalize_payment)
    )

    for column in [
        "origin_pincode",
        "destination_pincode"
    ]:

        df[column] = (
            df[column]
            .map(normalize_pincode)
        )

    df["weight_g"] = pd.to_numeric(
        df["weight_g"],
        errors="coerce"
    )

    # Same unit correction rule used earlier.
    # Training weights have already been cleaned.

    df["weight_unit_corrected"] = (
        df["weight_g"].gt(0)
        & df["weight_g"].lt(10)
    )

    df.loc[
        df["weight_unit_corrected"],
        "weight_g"
    ] *= 1000

    df["invalid_weight"] = (
        df["weight_g"].isna()
        | df["weight_g"].le(0)
        | ~np.isfinite(df["weight_g"])
    )

    df.loc[
        df["invalid_weight"],
        "weight_g"
    ] = np.nan

    df["pickup_datetime"] = pd.to_datetime(
        df["pickup_datetime"].map(parse_ist),
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

    df["pickup_date"] = (
        df["pickup_datetime"]
        .dt.tz_localize(None)
        .dt.normalize()
    )

    for prefix in ["origin", "destination"]:

        pin = prefix + "_pincode"

        df[prefix + "_city"] = (
            df[pin].map(city_map)
            .fillna("UNKNOWN")
        )

        df[prefix + "_state"] = (
            df[pin].map(state_map)
            .fillna("UNKNOWN")
        )

        df[prefix + "_mapping_source"] = (
            df[pin].map(mapping_source)
            .fillna("UNMAPPED")
        )

    # Geographical zone

    known_geography = (
        df["origin_city"].ne("UNKNOWN")
        & df["destination_city"].ne("UNKNOWN")
        & df["origin_state"].ne("UNKNOWN")
        & df["destination_state"].ne("UNKNOWN")
    )

    same_city = (
        df["origin_city"].eq(
            df["destination_city"]
        )
        & df["origin_state"].eq(
            df["destination_state"]
        )
    )

    same_state = (
        df["origin_state"].eq(
            df["destination_state"]
        )
    )

    df["shipping_zone"] = np.select(
        [
            known_geography & same_city,
            known_geography & same_state,
            known_geography & ~same_state
        ],
        [
            "Intracity",
            "Intrastate",
            "Interstate"
        ],
        default="Unknown"
    )

    df["city_lane"] = (
        df["origin_city"]
        + " -> "
        + df["destination_city"]
    )

    df["state_lane"] = (
        df["origin_state"]
        + " -> "
        + df["destination_state"]
    )

    df["pincode_lane"] = (
        df["origin_pincode"]
        + " -> "
        + df["destination_pincode"]
    )

    # Pickup calendar features

    dt = df["pickup_datetime"].dt

    df["pickup_hour"] = dt.hour
    df["pickup_minute"] = dt.minute
    df["pickup_day_of_week"] = dt.day_of_week
    df["pickup_weekday"] = dt.day_name()
    df["pickup_month"] = dt.month
    df["pickup_day_of_month"] = dt.day

    df["is_weekend"] = (
        df["pickup_day_of_week"]
        .isin([5, 6])
        .astype(int)
    )

    df["is_evening_pickup"] = (
        df["pickup_hour"].ge(17)
        .astype(int)
    )

    df["pickup_time_slot"] = np.select(
        [
            df["pickup_hour"].lt(12),
            df["pickup_hour"].lt(17),
            df["pickup_hour"].lt(20),
            df["pickup_hour"].ge(20)
        ],
        [
            "Morning",
            "Afternoon",
            "Evening",
            "Late evening"
        ],
        default="Unknown"
    )

    # Exploratory calendar windows from EDA.
    # No future delay descriptions are used.

    df["october_festive_window"] = (
        df["pickup_date"].between(
            pd.Timestamp("2026-10-16"),
            pd.Timestamp("2026-10-25")
        ).astype(int)
    )

    df["november_festive_window"] = (
        df["pickup_date"].between(
            pd.Timestamp("2026-11-02"),
            pd.Timestamp("2026-11-15")
        ).astype(int)
    )

    # Weight features

    df["log_weight"] = np.log1p(
        df["weight_g"]
    )

    df["weight_category"] = pd.cut(
        df["weight_g"],
        bins=[
            0, 250, 500, 1000,
            2000, 5000, np.inf
        ],
        labels=[
            "0-250g",
            "251-500g",
            "501g-1kg",
            "1-2kg",
            "2-5kg",
            "Above 5kg"
        ]
    ).astype("string").fillna("UNKNOWN")

    for column in CATEGORICAL_FEATURES:

        df[column] = (
            df[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

    return df

train_features = prepare_features(
    train,
    "TRAIN"
)

test_features = prepare_features(
    test,
    "TEST"
)

# ==========================================
# STEP 6A.4: LABEL METADATA
# ==========================================

metadata_columns = [
    "shipment_id",
    "target_source",
    "target_confidence",
    "target_weight",
    "pickup_confidence",
    "target_evidence_available_at",
    "final_first_attempt_date",
    "high_confidence_training_eligible"
]

train_features = train_features.merge(
    metadata[metadata_columns],
    on="shipment_id",
    how="left",
    validate="one_to_one"
)

train_features["target_days"] = pd.to_numeric(
    train_features["target_days"],
    errors="raise"
)

train_features["target_evidence_available_at"] = (
    pd.to_datetime(
        train_features[
            "target_evidence_available_at"
        ].map(parse_ist),
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")
)

train_features["final_first_attempt_date"] = (
    pd.to_datetime(
        train_features["final_first_attempt_date"],
        errors="coerce"
    ).dt.normalize()
)

train_features[
    "high_confidence_training_eligible"
] = (
    train_features[
        "high_confidence_training_eligible"
    ].astype(str).str.lower().eq("true")
)

train_features["target_weight"] = pd.to_numeric(
    train_features["target_weight"],
    errors="raise"
)

# ==========================================
# STEP 6A.5: TRAIN AND TEST QUALITY AUDIT
# ==========================================

quality_records = []

for name, df in [
    ("TRAIN", train_features),
    ("TEST", test_features)
]:

    issues = {
        "Unknown courier":
            df["courier"].eq("UNKNOWN"),

        "Unknown payment mode":
            df["payment_mode"].eq("UNKNOWN"),

        "Invalid origin pincode":
            df["origin_pincode"].eq("UNKNOWN"),

        "Invalid destination pincode":
            df["destination_pincode"].eq("UNKNOWN"),

        "Unmapped origin":
            df["origin_mapping_source"]
            .eq("UNMAPPED"),

        "Unmapped destination":
            df["destination_mapping_source"]
            .eq("UNMAPPED"),

        "Inferred origin mapping":
            df["origin_mapping_source"]
            .eq("INFERRED"),

        "Inferred destination mapping":
            df["destination_mapping_source"]
            .eq("INFERRED"),

        "Weight unit corrected":
            df["weight_unit_corrected"],

        "Invalid weight":
            df["invalid_weight"],

        "Invalid pickup timestamp":
            df["pickup_datetime"].isna(),

        "Pickup after extraction":
            df["pickup_datetime"].gt(CUTOFF),

        "Unknown shipping zone":
            df["shipping_zone"].eq("Unknown")
    }

    for issue, mask in issues.items():

        quality_records.append({
            "dataset": name,
            "issue": issue,
            "records": int(mask.sum())
        })

quality = pd.DataFrame(
    quality_records
)

report(
    "TRAIN AND TEST DATA QUALITY",
    quality,
    "model_feature_quality.csv"
)

test_issues = test_features.loc[
    test_features["courier"].eq("UNKNOWN")
    | test_features["payment_mode"].eq("UNKNOWN")
    | test_features["invalid_weight"]
    | test_features["pickup_datetime"].isna()
    | test_features["shipping_zone"].eq("Unknown")
].copy()

test_issues.to_csv(
    OUTPUT / "test_feature_issues.csv",
    index=False
)

# ==========================================
# STEP 6A.6: UNSEEN CATEGORY ANALYSIS
# ==========================================

category_records = []
unseen_records = []

for column in CATEGORICAL_FEATURES:

    train_values = set(
        train_features[column]
    )

    test_values = set(
        test_features[column]
    )

    unseen_values = (
        test_values - train_values
    )

    unseen_mask = (
        test_features[column]
        .isin(unseen_values)
    )

    category_records.append({
        "feature": column,
        "train_unique_values": len(train_values),
        "test_unique_values": len(test_values),
        "unseen_test_values": len(unseen_values),
        "affected_test_shipments": int(
            unseen_mask.sum()
        )
    })

    for row in test_features.loc[
        unseen_mask,
        ["shipment_id", column]
    ].itertuples(index=False, name=None):

        unseen_records.append({
            "shipment_id": row[0],
            "feature": column,
            "unseen_value": row[1]
        })

category_summary = pd.DataFrame(
    category_records
)

report(
    "UNSEEN TEST CATEGORIES",
    category_summary,
    "model_unseen_categories.csv"
)

pd.DataFrame(
    unseen_records,
    columns=[
        "shipment_id",
        "feature",
        "unseen_value"
    ]
).to_csv(
    OUTPUT / "test_unseen_category_records.csv",
    index=False
)

# ==========================================
# STEP 6A.7: HISTORICAL LANE SUPPORT
# ==========================================

lane_records = []

lane_levels = {
    "Courier": [
        "courier"
    ],
    "Courier and zone": [
        "courier",
        "shipping_zone"
    ],
    "Courier and destination": [
        "courier",
        "destination_city"
    ],
    "City lane": [
        "city_lane"
    ],
    "Courier and city lane": [
        "courier",
        "city_lane"
    ],
    "Pincode lane": [
        "pincode_lane"
    ],
    "Courier and pincode lane": [
        "courier",
        "pincode_lane"
    ]
}

for level, columns in lane_levels.items():

    counts = (
        train_features.groupby(
            columns,
            dropna=False
        )
        .size()
        .rename("historical_count")
        .reset_index()
    )

    support = test_features[
        ["shipment_id"] + columns
    ].merge(
        counts,
        on=columns,
        how="left",
        validate="many_to_one"
    )

    support["historical_count"] = (
        support["historical_count"]
        .fillna(0).astype(int)
    )

    support["level"] = level

    lane_records.append({
        "level": level,
        "test_shipments": len(support),
        "no_history": int(
            support["historical_count"]
            .eq(0).sum()
        ),
        "history_1_to_4": int(
            support["historical_count"]
            .between(1, 4).sum()
        ),
        "history_5_to_9": int(
            support["historical_count"]
            .between(5, 9).sum()
        ),
        "history_10_or_more": int(
            support["historical_count"]
            .ge(10).sum()
        )
    })

lane_support = pd.DataFrame(
    lane_records
)

report(
    "TEST SHIPMENT HISTORICAL LANE SUPPORT",
    lane_support,
    "model_lane_support.csv"
)

# Counts above are diagnostic only.
# They are not point-in-time model features.

# ==========================================
# STEP 6A.8: TEMPORAL DISTRIBUTION
# ==========================================

print("\n========== DATE RANGES ==========")

for name, df in [
    ("TRAIN", train_features),
    ("TEST", test_features)
]:

    print(
        name,
        "pickup range:",
        df["pickup_datetime"].min(),
        "to",
        df["pickup_datetime"].max()
    )

train_start = (
    train_features["pickup_datetime"].min()
)

train_end = (
    train_features["pickup_datetime"].max()
)

test_inside_train_range = (
    test_features["pickup_datetime"]
    .between(train_start, train_end)
)

print(
    "Test pickups within historical train range:",
    test_inside_train_range.sum()
)

print(
    "Test pickups before train range:",
    test_features["pickup_datetime"]
    .lt(train_start).sum()
)

print(
    "Test pickups after train range:",
    test_features["pickup_datetime"]
    .gt(train_end).sum()
)

monthly_train = (
    train_features.groupby("pickup_month")
    .size()
    .rename("train_shipments")
    .reset_index()
)

monthly_test = (
    test_features.groupby("pickup_month")
    .size()
    .rename("test_shipments")
    .reset_index()
)

monthly_distribution = monthly_train.merge(
    monthly_test,
    on="pickup_month",
    how="outer"
).fillna(0)

report(
    "MONTHLY TRAIN TEST DISTRIBUTION",
    monthly_distribution,
    "model_monthly_distribution.csv"
)

# ==========================================
# STEP 6A.9: TIME-AWARE VALIDATION PLAN
# ==========================================

# Proposed expanding-window validation.
# Historical labels must be available before
# the validation period begins.

folds = [
    (
        "FOLD_1",
        "2026-10-01",
        "2026-10-14"
    ),
    (
        "FOLD_2",
        "2026-10-15",
        "2026-10-31"
    ),
    (
        "FOLD_3",
        "2026-11-01",
        "2026-11-15"
    )
]

fold_records = []
membership_records = []

for fold, start, end in folds:

    start = pd.Timestamp(
        start,
        tz="Asia/Kolkata"
    )

    end_exclusive = (
        pd.Timestamp(
            end,
            tz="Asia/Kolkata"
        )
        + pd.Timedelta(days=1)
    )

    historical_pickup = (
        train_features["pickup_datetime"]
        .lt(start)
    )

    known_label = (
        train_features[
            "target_evidence_available_at"
        ].notna()
        & train_features[
            "target_evidence_available_at"
        ].lt(start)
    )

    completed_before_start = (
        train_features[
            "final_first_attempt_date"
        ].lt(start.tz_localize(None).normalize())
    )

    # Master-only labels have unknown historical
    # availability and are excluded from fold training.

    historical_mask = (
        historical_pickup
        & known_label
        & completed_before_start
        & train_features["target_source"]
        .eq("TRACKING_PROXY")
    )

    validation_mask = (
        train_features["pickup_datetime"]
        .ge(start)
        & train_features["pickup_datetime"]
        .lt(end_exclusive)
    )

    fold_train = train_features.loc[
        historical_mask
    ]

    fold_validation = train_features.loc[
        validation_mask
    ]

    assert not (
        set(fold_train["shipment_id"])
        & set(fold_validation["shipment_id"])
    )

    fold_records.append({
        "fold": fold,
        "validation_start": str(start),
        "validation_end_exclusive": str(
            end_exclusive
        ),
        "historical_pickups": int(
            historical_pickup.sum()
        ),
        "eligible_training_rows": len(fold_train),
        "excluded_historical_rows": int(
            historical_pickup.sum()
            - len(fold_train)
        ),
        "validation_rows": len(fold_validation),
        "high_confidence_train_rows": int(
            fold_train[
                "high_confidence_training_eligible"
            ].sum()
        ),
        "high_confidence_validation_rows": int(
            fold_validation[
                "high_confidence_training_eligible"
            ].sum()
        )
    })

    for shipment_id in fold_train["shipment_id"]:

        membership_records.append({
            "fold": fold,
            "shipment_id": shipment_id,
            "role": "TRAIN"
        })

    for shipment_id in fold_validation["shipment_id"]:

        membership_records.append({
            "fold": fold,
            "shipment_id": shipment_id,
            "role": "VALIDATION"
        })

fold_summary = pd.DataFrame(
    fold_records
)

report(
    "PROPOSED TEMPORAL VALIDATION FOLDS",
    fold_summary,
    "model_temporal_validation_plan.csv"
)

pd.DataFrame(
    membership_records
).to_csv(
    OUTPUT / "model_temporal_fold_membership.csv",
    index=False
)

# ==========================================
# STEP 6A.10: FEATURE MANIFEST
# ==========================================

manifest = pd.DataFrame(
    [
        {
            "feature": column,
            "type": "CATEGORICAL",
            "available_at_pickup": True
        }
        for column in CATEGORICAL_FEATURES
    ]
    + [
        {
            "feature": column,
            "type": "NUMERIC",
            "available_at_pickup": True
        }
        for column in NUMERIC_FEATURES
    ]
)

manifest.to_csv(
    OUTPUT / "model_feature_manifest.csv",
    index=False
)

# ==========================================
# STEP 6A.11: FINAL VALIDATION
# ==========================================

forbidden_features = {
    "target_days",
    "target_weight",
    "target_source",
    "target_confidence",
    "target_evidence_available_at",
    "first_attempt_date",
    "final_first_attempt_date",
    "delivery_date",
    "current_status",
    "pickup_confidence",
    "shipment_id",
    "awb",
    "hub_dwell_hours",
    "recorded_festive_delay"
}

train_missing = (
    train_features[MODEL_FEATURES]
    .isna().sum().sum()
)

test_missing = (
    test_features[MODEL_FEATURES]
    .isna().sum().sum()
)

target_reconstructed = (
    train_features["final_first_attempt_date"]
    - train_features["pickup_date"]
).dt.days

checks = {
    "All training rows preserved":
        len(train_features) == len(train),

    "All test rows preserved":
        len(test_features) == len(test),

    "Expected training count":
        len(train_features) == 2529,

    "Expected test count":
        len(test_features) == 450,

    "Unique training IDs":
        train_features["shipment_id"].is_unique,

    "Unique test IDs":
        test_features["shipment_id"].is_unique,

    "Original test order preserved":
        test_features["shipment_id"].tolist()
        == original_test_ids,

    "No train test ID overlap":
        len(overlapping_ids) == 0,

    "Identical train test feature structure":
        list(train_features[MODEL_FEATURES].columns)
        == list(test_features[MODEL_FEATURES].columns),

    "No forbidden model features":
        not bool(
            set(MODEL_FEATURES)
            & forbidden_features
        ),

    "No missing training features":
        train_missing == 0,

    "No missing test features":
        test_missing == 0,

    "No unknown training courier":
        train_features["courier"]
        .ne("UNKNOWN").all(),

    "No unknown test courier":
        test_features["courier"]
        .ne("UNKNOWN").all(),

    "No invalid training weight":
        not train_features["invalid_weight"].any(),

    "No invalid test weight":
        not test_features["invalid_weight"].any(),

    "All training targets positive":
        train_features["target_days"].gt(0).all(),

    "Target duration matches label dates":
        target_reconstructed.eq(
            train_features["target_days"]
        ).all(),

    "All target metadata available":
        train_features["target_source"].notna().all()
        & train_features["target_confidence"].notna().all()
        & train_features["target_weight"].notna().all(),

    "All validation folds have training records":
        fold_summary["eligible_training_rows"]
        .gt(0).all(),

    "All validation folds have validation records":
        fold_summary["validation_rows"]
        .gt(0).all()
}

validation = pd.DataFrame([
    {
        "check": name,
        "status": "PASS" if passed else "FAIL"
    }
    for name, passed in checks.items()
])

report(
    "FINAL FEATURE VALIDATION",
    validation,
    "model_feature_validation.csv"
)

# ==========================================
# STEP 6A.12: SAVE OUTPUTS
# ==========================================

train_features.to_csv(
    OUTPUT / "engineered_train.csv",
    index=False
)

test_features.to_csv(
    OUTPUT / "engineered_test.csv",
    index=False
)

train_features.loc[
    train_features[
        "high_confidence_training_eligible"
    ]
].to_csv(
    OUTPUT / "engineered_high_confidence_train.csv",
    index=False
)

train_features[
    ["shipment_id"] + MODEL_FEATURES
    + ["target_days"]
].to_csv(
    OUTPUT / "model_train_features.csv",
    index=False
)

test_features[
    ["shipment_id"] + MODEL_FEATURES
].to_csv(
    OUTPUT / "model_test_features.csv",
    index=False
)

failed = validation["status"].eq("FAIL").sum()

print("\n========== FINAL SUMMARY ==========")

print("Training shipments:", len(train_features))
print("Test shipments:", len(test_features))

print(
    "High confidence training shipments:",
    train_features[
        "high_confidence_training_eligible"
    ].sum()
)

print(
    "Categorical features:",
    len(CATEGORICAL_FEATURES)
)

print(
    "Numeric features:",
    len(NUMERIC_FEATURES)
)

print(
    "Total candidate model features:",
    len(MODEL_FEATURES)
)

print(
    "Missing training feature values:",
    train_missing
)

print(
    "Missing test feature values:",
    test_missing
)

print("Passed checks:", len(checks) - failed)
print("Failed checks:", failed)
print("Original datasets modified: 0")

print("\n========== LIMITATIONS ==========")

print("Geographical zones are administrative proxies.")
print("Two pincode mappings are inferred.")
print("Weight correction below 10g is an assumption.")
print("Festive windows are exploratory calendar features.")
print("Unseen lanes require model fallback.")
print("Historical lane support is diagnostic only.")
print("No future tracking fields are model inputs.")
print("Temporal label availability is an estimated proxy.")
print("No prediction model has been trained yet.")

if failed == 0:

    print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY.")

else:

    print("\nVALIDATION FAILED. REVIEW BEFORE MODEL TRAINING.")
