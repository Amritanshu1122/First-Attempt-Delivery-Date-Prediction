
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"
CHARTS = BASE / "charts"

CHARTS.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")

def load(name):
    return pd.read_csv(
        OUTPUT / name,
        dtype={
            "shipment_id": str,
            "awb": str,
            "origin_pincode": str,
            "destination_pincode": str
        },
        low_memory=False
    )

master = load("final_labeled_shipments.csv")
train = load("model_ready_train.csv")
high = load("high_confidence_train.csv")
tracking = load("usable_tracking_events.csv")
api = load("api_courier_response_summary.csv")
webhook = load("webhook_courier_delay_summary.csv")

assert master["shipment_id"].is_unique
assert train["shipment_id"].is_unique

df = master.loc[
    master["training_eligible"].eq(True)
].copy()

df["target_days"] = pd.to_numeric(
    df["target_days"], errors="raise"
)

df["weight_g"] = pd.to_numeric(
    df["weight_g"], errors="raise"
)

df["pickup_datetime"] = pd.to_datetime(
    df["actual_pickup_datetime"],
    format="mixed",
    utc=True,
    errors="coerce"
).dt.tz_convert("Asia/Kolkata")

df["pickup_date"] = (
    df["pickup_datetime"]
    .dt.tz_localize(None)
    .dt.normalize()
)

df["pickup_hour"] = df["pickup_datetime"].dt.hour

df["pickup_weekday"] = (
    df["pickup_datetime"].dt.day_name()
)

df["pickup_month"] = (
    df["pickup_datetime"].dt.strftime("%Y-%m")
)

df["pickup_week"] = (
    df["pickup_date"]
    .dt.to_period("W-SUN")
    .astype(str)
)

df["pickup_day_type"] = np.where(
    df["pickup_datetime"].dt.day_of_week >= 5,
    "Weekend",
    "Weekday"
)

df["within_3_days"] = df["target_days"].le(3)
df["within_5_days"] = df["target_days"].le(5)
df["over_7_days"] = df["target_days"].gt(7)

df["route"] = (
    df["origin_pincode"].astype(str)
    + " -> "
    + df["destination_pincode"].astype(str)
)

df["city_route"] = (
    df["origin_city"].fillna("Unknown")
    + " -> "
    + df["destination_city"].fillna("Unknown")
)

df["shipping_zone"] = np.select(
    [
        df["origin_city"].isna()
        | df["destination_city"].isna()
        | df["origin_state"].isna()
        | df["destination_state"].isna(),

        df["origin_city"].str.strip().str.lower()
        .eq(
            df["destination_city"]
            .str.strip().str.lower()
        ),

        df["origin_state"].str.strip().str.lower()
        .eq(
            df["destination_state"]
            .str.strip().str.lower()
        )
    ],
    [
        "Unknown",
        "Intracity",
        "Intrastate"
    ],
    default="Interstate"
)

df["weight_category"] = pd.cut(
    df["weight_g"],
    bins=[0, 250, 500, 1000, 2000, 5000, np.inf],
    labels=[
        "0-250g",
        "251-500g",
        "501g-1kg",
        "1-2kg",
        "2-5kg",
        "Above 5kg"
    ]
)

df["pickup_time_slot"] = pd.cut(
    df["pickup_hour"],
    bins=[-1, 5, 11, 15, 19, 23],
    labels=[
        "Night",
        "Morning",
        "Afternoon",
        "Evening",
        "Late evening"
    ]
)

df["high_confidence_record"] = (
    df["shipment_id"].isin(high["shipment_id"])
)

def save_chart(filename):
    plt.tight_layout()
    plt.savefig(
        CHARTS / filename,
        dpi=250,
        bbox_inches="tight"
    )
    plt.close()

def summarize(columns):

    result = (
        df.groupby(
            columns,
            observed=True,
            dropna=False
        )
        .agg(
            shipments=("shipment_id", "size"),
            mean_days=("target_days", "mean"),
            median_days=("target_days", "median"),
            std_days=("target_days", "std"),
            p90_days=(
                "target_days",
                lambda x: x.quantile(0.90)
            ),
            within_3_days_pct=(
                "within_3_days", "mean"
            ),
            within_5_days_pct=(
                "within_5_days", "mean"
            ),
            over_7_days_pct=(
                "over_7_days", "mean"
            )
        )
        .reset_index()
    )

    for column in [
        "within_3_days_pct",
        "within_5_days_pct",
        "over_7_days_pct"
    ]:
        result[column] *= 100

    return result

def report(title, table, filename):

    print("\n========== " + title + " ==========")

    print(
        table.round(3).to_string(index=False)
    )

    table.to_csv(
        OUTPUT / filename,
        index=False
    )

def mean_bar(table, category, title, filename):

    if table.empty:
        return

    plot_data = table.copy()

    plt.figure(figsize=(10, 5))

    ax = sns.barplot(
        data=plot_data,
        x=category,
        y="mean_days",
        color="#3979B9"
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f")

    plt.title(title)
    plt.xlabel("")
    plt.ylabel("Mean first attempt duration (days)")
    plt.xticks(rotation=25, ha="right")

    save_chart(filename)

print("========== EDA INPUT VALIDATION ==========")

print("Master shipments:", len(master))
print("Training shipments:", len(df))
print("High-confidence shipments:", len(high))
print("Usable tracking events:", len(tracking))

assert set(df["shipment_id"]) == set(
    train["shipment_id"]
)

assert df["pickup_datetime"].notna().all()
assert df["target_days"].ge(0).all()

# ==========================================
# STEP 5A: TARGET DISTRIBUTION
# ==========================================

print("\n========== TARGET DISTRIBUTION ==========")

print(df["target_days"].describe().to_string())

print(
    "Skewness:",
    round(df["target_days"].skew(), 3)
)

target_distribution = (
    df["target_days"]
    .value_counts()
    .sort_index()
    .rename_axis("target_days")
    .reset_index(name="shipments")
)

target_distribution["percentage"] = (
    target_distribution["shipments"]
    / len(df) * 100
)

target_distribution["cumulative_percentage"] = (
    target_distribution["percentage"].cumsum()
)

report(
    "TARGET FREQUENCY",
    target_distribution,
    "eda_target_distribution.csv"
)

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="target_days",
    color="#3979B9"
)

plt.title("Pickup to First Attempt Duration")
plt.xlabel("Calendar days")
plt.ylabel("Shipments")

save_chart("01_target_distribution.png")

plt.figure(figsize=(9, 5))

plt.plot(
    target_distribution["target_days"],
    target_distribution["cumulative_percentage"],
    marker="o"
)

plt.axhline(90, linestyle="--", color="gray")
plt.xlabel("Days after pickup")
plt.ylabel("Cumulative shipments (%)")
plt.title("Cumulative First Attempt Coverage")
plt.ylim(0, 105)

save_chart("02_cumulative_attempt_coverage.png")

# ==========================================
# STEP 5B: COURIER PERFORMANCE
# ==========================================

courier_summary = summarize(
    ["courier"]
).sort_values("mean_days")

report(
    "COURIER PERFORMANCE",
    courier_summary,
    "eda_courier_performance.csv"
)

mean_bar(
    courier_summary,
    "courier",
    "Average First Attempt Duration by Courier",
    "03_courier_average_duration.png"
)

plt.figure(figsize=(11, 6))

sns.boxplot(
    data=df,
    x="courier",
    y="target_days",
    order=courier_summary["courier"].tolist(),
    color="#76A9D5"
)

plt.title("Courier Speed and Consistency")
plt.xlabel("")
plt.ylabel("First attempt duration (days)")
plt.xticks(rotation=20)

save_chart("04_courier_consistency.png")

# High-confidence comparison

confidence_comparison = (
    df.groupby("courier")
    .agg(
        all_shipments=("shipment_id", "size"),
        all_mean_days=("target_days", "mean")
    )
    .join(
        df.loc[df["high_confidence_record"]]
        .groupby("courier")
        .agg(
            high_confidence_shipments=(
                "shipment_id", "size"
            ),
            high_confidence_mean_days=(
                "target_days", "mean"
            )
        )
    )
    .reset_index()
)

report(
    "COURIER CONFIDENCE SENSITIVITY",
    confidence_comparison,
    "eda_courier_confidence_comparison.csv"
)

# ==========================================
# STEP 5C: GEOGRAPHY AND ROUTES
# ==========================================

zone_summary = summarize(["shipping_zone"])

report(
    "SHIPPING ZONES",
    zone_summary,
    "eda_shipping_zones.csv"
)

mean_bar(
    zone_summary,
    "shipping_zone",
    "First Attempt Duration by Shipping Zone",
    "05_shipping_zone_duration.png"
)

origin_summary = summarize(
    ["origin_city"]
).sort_values("shipments", ascending=False)

destination_summary = summarize(
    ["destination_city"]
).sort_values("shipments", ascending=False)

report(
    "ORIGIN CITY PERFORMANCE",
    origin_summary,
    "eda_origin_city_performance.csv"
)

report(
    "DESTINATION CITY PERFORMANCE",
    destination_summary,
    "eda_destination_city_performance.csv"
)

route_summary = summarize(
    ["route"]
).sort_values("shipments", ascending=False)

route_summary.to_csv(
    OUTPUT / "eda_all_pincode_routes.csv",
    index=False
)

city_route_summary = summarize(
    ["city_route"]
).sort_values("shipments", ascending=False)

city_route_summary.to_csv(
    OUTPUT / "eda_all_city_routes.csv",
    index=False
)

# Avoid ranking extremely small route samples

reliable_routes = city_route_summary.loc[
    city_route_summary["shipments"].ge(10)
].copy()

slow_routes = reliable_routes.sort_values(
    "mean_days",
    ascending=False
).head(10)

fast_routes = reliable_routes.sort_values(
    "mean_days"
).head(10)

report(
    "SLOWEST CITY ROUTES MINIMUM 10 SHIPMENTS",
    slow_routes,
    "eda_slowest_city_routes.csv"
)

report(
    "FASTEST CITY ROUTES MINIMUM 10 SHIPMENTS",
    fast_routes,
    "eda_fastest_city_routes.csv"
)

if not slow_routes.empty:

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=slow_routes,
        x="mean_days",
        y="city_route",
        color="#C87941"
    )

    plt.title("Slowest Observed City Routes")
    plt.xlabel("Mean first attempt duration (days)")
    plt.ylabel("")

    save_chart("06_slowest_routes.png")

# Courier performance on comparable lanes

courier_route = summarize(
    ["route", "courier"]
)

courier_route.to_csv(
    OUTPUT / "eda_courier_pincode_routes.csv",
    index=False
)

comparable = courier_route.loc[
    courier_route["shipments"].ge(5)
].copy()

comparable["eligible_couriers"] = (
    comparable.groupby("route")["courier"]
    .transform("nunique")
)

comparable = comparable.loc[
    comparable["eligible_couriers"].ge(2)
].copy()

comparable["route_rank"] = (
    comparable.groupby("route")["mean_days"]
    .rank(method="min")
)

report(
    "COMPARABLE COURIER ROUTES",
    comparable.sort_values(
        ["route", "route_rank"]
    ).head(30),
    "eda_comparable_route_preview.csv"
)

comparable.to_csv(
    OUTPUT / "eda_comparable_courier_routes.csv",
    index=False
)

print(
    "Comparable pincode routes:",
    comparable["route"].nunique()
)

# Common shipping zone comparison

courier_zone = summarize(
    ["courier", "shipping_zone"]
)

report(
    "COURIER BY SHIPPING ZONE",
    courier_zone,
    "eda_courier_zone_performance.csv"
)

heatmap_data = courier_zone.loc[
    courier_zone["shipments"].ge(5)
].pivot(
    index="courier",
    columns="shipping_zone",
    values="mean_days"
)

if not heatmap_data.empty:

    plt.figure(figsize=(9, 5))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd"
    )

    plt.title("Courier Performance by Shipping Zone")
    plt.xlabel("Shipping zone")
    plt.ylabel("")

    save_chart("07_courier_zone_heatmap.png")

# ==========================================
# STEP 5D: PICKUP TIMING
# ==========================================

weekday_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

weekday_summary = summarize(
    ["pickup_weekday"]
)

weekday_summary["pickup_weekday"] = pd.Categorical(
    weekday_summary["pickup_weekday"],
    categories=weekday_order,
    ordered=True
)

weekday_summary = weekday_summary.sort_values(
    "pickup_weekday"
)

report(
    "PICKUP WEEKDAY PERFORMANCE",
    weekday_summary,
    "eda_pickup_weekday.csv"
)

mean_bar(
    weekday_summary,
    "pickup_weekday",
    "First Attempt Duration by Pickup Weekday",
    "08_pickup_weekday.png"
)

weekend_summary = summarize(
    ["pickup_day_type"]
)

report(
    "WEEKDAY VS WEEKEND",
    weekend_summary,
    "eda_weekday_weekend.csv"
)

hour_summary = summarize(
    ["pickup_hour"]
).sort_values("pickup_hour")

report(
    "PICKUP HOUR PERFORMANCE",
    hour_summary,
    "eda_pickup_hour.csv"
)

time_slot_summary = summarize(
    ["pickup_time_slot"]
)

report(
    "PICKUP TIME SLOT",
    time_slot_summary,
    "eda_pickup_time_slot.csv"
)

mean_bar(
    time_slot_summary,
    "pickup_time_slot",
    "First Attempt Duration by Pickup Time",
    "09_pickup_time_slot.png"
)

# ==========================================
# STEP 5E: SHIPMENT CHARACTERISTICS
# ==========================================

payment_summary = summarize(
    ["payment_mode"]
)

report(
    "PAYMENT MODE PERFORMANCE",
    payment_summary,
    "eda_payment_mode.csv"
)

mean_bar(
    payment_summary,
    "payment_mode",
    "COD vs Prepaid First Attempt Duration",
    "10_payment_mode.png"
)

weight_summary = summarize(
    ["weight_category"]
)

report(
    "WEIGHT CATEGORY PERFORMANCE",
    weight_summary,
    "eda_weight_category.csv"
)

mean_bar(
    weight_summary,
    "weight_category",
    "First Attempt Duration by Shipment Weight",
    "11_weight_category.png"
)

weight_correlation = df[
    ["weight_g", "target_days"]
].corr(method="spearman")

print("\nWeight Spearman correlation:")

print(weight_correlation.to_string())

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="weight_g",
    y="target_days",
    alpha=0.25
)

plt.xscale("log")
plt.title("Shipment Weight vs First Attempt Duration")
plt.xlabel("Weight in grams (log scale)")
plt.ylabel("Duration in days")

save_chart("12_weight_duration_relationship.png")

# ==========================================
# STEP 5F: TEMPORAL ANALYSIS
# ==========================================

monthly_summary = summarize(
    ["pickup_month"]
).sort_values("pickup_month")

report(
    "MONTHLY PERFORMANCE",
    monthly_summary,
    "eda_monthly_performance.csv"
)

weekly_summary = summarize(
    ["pickup_week"]
).sort_values("pickup_week")

report(
    "WEEKLY PERFORMANCE",
    weekly_summary,
    "eda_weekly_performance.csv"
)

# Recent cohorts may be incomplete due to censoring

cohort = master.copy()

cohort["cohort_pickup_date"] = pd.to_datetime(
    cohort["actual_pickup_date"],
    errors="coerce"
)

cohort["pickup_week"] = (
    cohort["cohort_pickup_date"]
    .dt.to_period("W-SUN")
    .astype(str)
)

cohort_summary = (
    cohort.loc[
        cohort["cohort_pickup_date"].notna()
    ]
    .groupby("pickup_week")
    .agg(
        total_shipments=("shipment_id", "size"),
        labeled_shipments=("training_eligible", "sum")
    )
    .reset_index()
)

cohort_summary["label_coverage_pct"] = (
    cohort_summary["labeled_shipments"]
    / cohort_summary["total_shipments"] * 100
)

weekly_summary = weekly_summary.merge(
    cohort_summary,
    on="pickup_week",
    how="left",
    validate="one_to_one"
)

weekly_summary.to_csv(
    OUTPUT / "eda_weekly_cohort_performance.csv",
    index=False
)

plt.figure(figsize=(12, 5))

sns.lineplot(
    data=weekly_summary,
    x="pickup_week",
    y="mean_days",
    marker="o"
)

plt.title("Weekly First Attempt Duration Trend")
plt.ylabel("Mean duration (days)")
plt.xlabel("Pickup week")
plt.xticks(rotation=65, ha="right")

save_chart("13_weekly_duration_trend.png")

plt.figure(figsize=(12, 5))

sns.lineplot(
    data=weekly_summary,
    x="pickup_week",
    y="label_coverage_pct",
    marker="o"
)

plt.title("Weekly Target Label Coverage")
plt.ylabel("Label coverage (%)")
plt.xlabel("Pickup week")
plt.xticks(rotation=65, ha="right")

save_chart("14_weekly_label_coverage.png")

# ==========================================
# STEP 5G: TRACKING QUALITY
# ==========================================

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

tracking["availability_delay_minutes"] = (
    tracking["first_available_at"]
    - tracking["event_timestamp"]
).dt.total_seconds() / 60

tracking["over_one_hour"] = (
    tracking["availability_delay_minutes"].gt(60)
)

tracking["over_24_hours"] = (
    tracking["availability_delay_minutes"].gt(1440)
)

tracking["missing_location"] = (
    tracking["location"].isna()
)

tracking_summary = (
    tracking.groupby("courier")
    .agg(
        tracking_events=("tracking_event_id", "size"),
        median_delay_minutes=(
            "availability_delay_minutes", "median"
        ),
        p95_delay_minutes=(
            "availability_delay_minutes",
            lambda x: x.quantile(0.95)
        ),
        over_one_hour_pct=("over_one_hour", "mean"),
        over_24_hours_pct=("over_24_hours", "mean"),
        missing_location_pct=("missing_location", "mean")
    )
    .reset_index()
)

for column in [
    "over_one_hour_pct",
    "over_24_hours_pct",
    "missing_location_pct"
]:
    tracking_summary[column] *= 100

report(
    "CONSOLIDATED TRACKING QUALITY",
    tracking_summary,
    "eda_tracking_quality.csv"
)

source_summary = (
    tracking.groupby(["courier", "source"])
    .size()
    .reset_index(name="events")
)

report(
    "TRACKING SOURCE COVERAGE",
    source_summary,
    "eda_tracking_source_coverage.csv"
)

source_pivot = source_summary.pivot(
    index="courier",
    columns="source",
    values="events"
).fillna(0)

source_pivot.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 5)
)

plt.title("Tracking Events by Source and Courier")
plt.ylabel("Tracking events")
plt.xlabel("")
plt.xticks(rotation=20)

save_chart("15_tracking_source_coverage.png")

report(
    "API RESPONSE RELIABILITY",
    api,
    "eda_api_reliability.csv"
)

report(
    "WEBHOOK RELIABILITY",
    webhook,
    "eda_webhook_reliability.csv"
)

# ==========================================
# STEP 5H: FEATURE RELATIONSHIPS
# ==========================================

# Descriptive association only.
# Not validated model feature importance.

def eta_squared(feature):

    data = df[
        [feature, "target_days"]
    ].dropna()

    overall_mean = data["target_days"].mean()

    grouped = (
        data.groupby(feature, observed=True)
        ["target_days"]
        .agg(["count", "mean"])
    )

    between = (
        grouped["count"]
        * (grouped["mean"] - overall_mean) ** 2
    ).sum()

    total = (
        (data["target_days"] - overall_mean) ** 2
    ).sum()

    return between / total if total > 0 else 0

association_features = [
    "courier",
    "shipping_zone",
    "origin_city",
    "destination_city",
    "pickup_weekday",
    "pickup_time_slot",
    "pickup_day_type",
    "payment_mode",
    "weight_category",
    "pickup_month"
]

association = pd.DataFrame([
    {
        "feature": feature,
        "eta_squared": eta_squared(feature),
        "unique_categories": df[feature].nunique()
    }
    for feature in association_features
]).sort_values(
    "eta_squared",
    ascending=False
)

report(
    "DESCRIPTIVE FEATURE ASSOCIATION",
    association,
    "eda_feature_association.csv"
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=association,
    x="eta_squared",
    y="feature",
    color="#3979B9"
)

plt.title("Descriptive Association with Target Duration")
plt.xlabel("Eta squared")
plt.ylabel("")

save_chart("16_feature_association.png")

# ==========================================
# FINAL BUSINESS SUMMARY
# ==========================================

print("\n========== KEY BUSINESS FINDINGS ==========")

print("Total labeled shipments:", len(df))

print(
    "Average first attempt days:",
    round(df["target_days"].mean(), 3)
)

print(
    "Median first attempt days:",
    df["target_days"].median()
)

print(
    "Within 3 days percentage:",
    round(df["within_3_days"].mean() * 100, 2)
)

print(
    "Within 5 days percentage:",
    round(df["within_5_days"].mean() * 100, 2)
)

print(
    "Over 7 days percentage:",
    round(df["over_7_days"].mean() * 100, 2)
)

print(
    "Lowest observed courier mean:",
    courier_summary.iloc[0]["courier"]
)

print(
    "Highest observed courier mean:",
    courier_summary.iloc[-1]["courier"]
)

print(
    "Eligible comparable routes:",
    comparable["route"].nunique()
)

print(
    "Weight Spearman correlation:",
    round(
        weight_correlation.loc[
            "weight_g", "target_days"
        ],
        4
    )
)

print("\n========== FINAL VALIDATION ==========")

print("Original master rows:", len(master))
print("EDA shipment rows:", len(df))

print(
    "EDA shipment IDs unique:",
    df["shipment_id"].is_unique
)

print(
    "EDA and training IDs match:",
    set(df["shipment_id"]) == set(train["shipment_id"])
)

print(
    "Negative target durations:",
    df["target_days"].lt(0).sum()
)

print(
    "Missing target durations:",
    df["target_days"].isna().sum()
)

print(
    "Missing pickup timestamps:",
    df["pickup_datetime"].isna().sum()
)

print("Original datasets modified: 0")

df.to_csv(
    OUTPUT / "eda_analysis_dataset.csv",
    index=False
)

print("\nEDA completed successfully.")
