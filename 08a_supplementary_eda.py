
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"
CHARTS = BASE / "charts"

CHARTS.mkdir(exist_ok=True)

CUTOFF = pd.Timestamp(
    "2026-11-25 23:59:59",
    tz="Asia/Kolkata"
)

sns.set_theme(style="whitegrid")

def load(name):

    return pd.read_csv(
        OUTPUT / name,
        dtype={
            "shipment_id": str,
            "awb": str,
            "origin_pincode": str,
            "destination_pincode": str,
            "tracking_event_id": str
        },
        low_memory=False
    )

def report(title, data, filename, limit=None):

    print("\n========== " + title + " ==========")

    data.to_csv(
        OUTPUT / filename,
        index=False
    )

    preview = data if limit is None else data.head(limit)

    print(
        preview.round(3).to_string(index=False)
    )

def save_chart(filename):

    plt.tight_layout()

    plt.savefig(
        CHARTS / filename,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()

master = load("final_labeled_shipments.csv")
eda = load("eda_analysis_dataset.csv")
tracking = load("usable_tracking_events.csv")

master["training_eligible"] = (
    master["training_eligible"]
    .astype(str).str.lower().eq("true")
)

master["actual_pickup_date"] = pd.to_datetime(
    master["actual_pickup_date"],
    errors="coerce"
).dt.normalize()

eda["pickup_date"] = pd.to_datetime(
    eda["pickup_date"],
    errors="coerce"
).dt.normalize()

eda["target_days"] = pd.to_numeric(
    eda["target_days"],
    errors="raise"
)

for column in [
    "event_timestamp",
    "first_available_at"
]:

    tracking[column] = pd.to_datetime(
        tracking[column],
        format="mixed",
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

assert master["shipment_id"].is_unique
assert eda["shipment_id"].is_unique
assert tracking["tracking_event_id"].is_unique

print("========== INPUT VALIDATION ==========")

print("Master shipments:", len(master))
print("Labeled shipments:", len(eda))
print("Input tracking events:", len(tracking))

# ==========================================
# STEP 5B.1: CUTOFF AND MASTER COVERAGE
# ==========================================

safe_tracking = tracking.loc[
    tracking["event_timestamp"].notna()
    & tracking["first_available_at"].notna()
    & tracking["event_timestamp"].le(CUTOFF)
    & tracking["first_available_at"].le(CUTOFF)
    & tracking["first_available_at"].ge(
        tracking["event_timestamp"]
    )
].copy()

print(
    "Events excluded by cutoff or timestamp checks:",
    len(tracking) - len(safe_tracking)
)

master_keys = master[
    ["shipment_id", "courier", "awb"]
].copy()

safe_tracking = safe_tracking.drop(
    columns=["shipment_id"],
    errors="ignore"
)

safe_tracking = safe_tracking.merge(
    master_keys,
    on=["courier", "awb"],
    how="left",
    validate="many_to_one"
)

orphan_events = safe_tracking.loc[
    safe_tracking["shipment_id"].isna()
].copy()

events = safe_tracking.loc[
    safe_tracking["shipment_id"].notna()
].copy()

events["availability_delay_hours"] = (
    events["first_available_at"]
    - events["event_timestamp"]
).dt.total_seconds() / 3600

events["event_date"] = (
    events["event_timestamp"]
    .dt.tz_localize(None)
    .dt.normalize()
)

events["has_api"] = events["source"].isin(
    ["PULL_API", "BOTH"]
)

events["has_webhook"] = events["source"].isin(
    ["WEBHOOK", "BOTH"]
)

events["both_sources"] = (
    events["source"].eq("BOTH")
)

events["api_only"] = (
    events["source"].eq("PULL_API")
)

events["webhook_only"] = (
    events["source"].eq("WEBHOOK")
)

events["over_24_hours"] = (
    events["availability_delay_hours"].gt(24)
)

events["location_normalized"] = (
    events["location"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.upper()
    .str.replace(r"\s+", " ", regex=True)
)

events["missing_location"] = (
    events["location_normalized"]
    .isin(["", "-", "NA", "N/A", "NULL", "NONE"])
)

events.loc[
    events["missing_location"],
    "location_normalized"
] = "UNKNOWN"

print("Cutoff-safe events:", len(safe_tracking))
print("Master-linked events:", len(events))
print("Orphan events excluded:", len(orphan_events))

# ==========================================
# STEP 5B.2: CALENDAR EFFECTS
# ==========================================

# Exploratory calendar windows.
# These are not verified courier holiday schedules.

periods = [
    (
        "September baseline",
        "2026-09-01",
        "2026-09-30"
    ),
    (
        "Early October",
        "2026-10-01",
        "2026-10-15"
    ),
    (
        "October festive window",
        "2026-10-16",
        "2026-10-25"
    ),
    (
        "Late October",
        "2026-10-26",
        "2026-11-01"
    ),
    (
        "Early November festive window",
        "2026-11-02",
        "2026-11-15"
    ),
    (
        "Late November",
        "2026-11-16",
        "2026-11-25"
    )
]

def calendar_period(value):

    if pd.isna(value):
        return "Unknown"

    for name, start, end in periods:

        if (
            pd.Timestamp(start)
            <= value
            <= pd.Timestamp(end)
        ):
            return name

    return "Outside defined windows"

master["calendar_period"] = (
    master["actual_pickup_date"]
    .map(calendar_period)
)

eda["calendar_period"] = (
    eda["pickup_date"]
    .map(calendar_period)
)

period_order = [x[0] for x in periods]

calendar_summary = (
    eda.groupby("calendar_period")
    .agg(
        labeled_shipments=("shipment_id", "size"),
        mean_days=("target_days", "mean"),
        median_days=("target_days", "median"),
        p90_days=(
            "target_days",
            lambda x: x.quantile(0.90)
        ),
        within_5_days_pct=(
            "target_days",
            lambda x: x.le(5).mean() * 100
        )
    )
    .reset_index()
)

calendar_totals = (
    master.groupby("calendar_period")
    .agg(
        total_shipments=("shipment_id", "size")
    )
    .reset_index()
)

calendar_summary = calendar_totals.merge(
    calendar_summary,
    on="calendar_period",
    how="left",
    validate="one_to_one"
)

calendar_summary["labeled_shipments"] = (
    calendar_summary["labeled_shipments"]
    .fillna(0).astype(int)
)

calendar_summary["label_coverage_pct"] = (
    calendar_summary["labeled_shipments"]
    / calendar_summary["total_shipments"] * 100
)

calendar_summary["unlabeled_shipments"] = (
    calendar_summary["total_shipments"]
    - calendar_summary["labeled_shipments"]
)

report(
    "CALENDAR PERIOD PERFORMANCE",
    calendar_summary,
    "eda_calendar_period_performance.csv"
)

calendar_plot = (
    calendar_summary.set_index("calendar_period")
    .reindex(period_order)
    .reset_index()
)

plt.figure(figsize=(12, 5))

ax = sns.barplot(
    data=calendar_plot,
    x="calendar_period",
    y="mean_days",
    color="#3979B9"
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f")

plt.title("First Attempt Duration Across Calendar Windows")
plt.ylabel("Mean calendar days")
plt.xlabel("")
plt.xticks(rotation=25, ha="right")

save_chart("17_calendar_period_performance.png")

# ==========================================
# STEP 5B.3: WEEKLY LABEL COVERAGE
# ==========================================

master["pickup_week"] = (
    master["actual_pickup_date"]
    .dt.to_period("W-SUN")
    .astype(str)
)

weekly_coverage = (
    master.loc[
        master["actual_pickup_date"].notna()
    ]
    .groupby("pickup_week")
    .agg(
        total_shipments=("shipment_id", "size"),
        labeled_shipments=("training_eligible", "sum")
    )
    .reset_index()
    .sort_values("pickup_week")
)

weekly_coverage["unlabeled_shipments"] = (
    weekly_coverage["total_shipments"]
    - weekly_coverage["labeled_shipments"]
)

weekly_coverage["label_coverage_pct"] = (
    weekly_coverage["labeled_shipments"]
    / weekly_coverage["total_shipments"] * 100
)

report(
    "WEEKLY LABEL COVERAGE",
    weekly_coverage,
    "eda_verified_weekly_label_coverage.csv"
)

print(
    "\nShipments with unknown pickup dates:",
    master["actual_pickup_date"].isna().sum()
)

# Compare calendar windows within courier and zone

calendar_courier_zone = (
    eda.groupby(
        [
            "calendar_period",
            "courier",
            "shipping_zone"
        ],
        observed=True
    )
    .agg(
        shipments=("shipment_id", "size"),
        mean_days=("target_days", "mean"),
        median_days=("target_days", "median")
    )
    .reset_index()
)

calendar_courier_zone.to_csv(
    OUTPUT / "eda_calendar_courier_zone.csv",
    index=False
)

baseline = calendar_courier_zone.loc[
    calendar_courier_zone["calendar_period"]
    .eq("September baseline")
    & calendar_courier_zone["shipments"].ge(10)
].copy()

baseline = baseline.rename(
    columns={
        "shipments": "baseline_shipments",
        "mean_days": "baseline_mean_days"
    }
)

november = calendar_courier_zone.loc[
    calendar_courier_zone["calendar_period"]
    .eq("Early November festive window")
    & calendar_courier_zone["shipments"].ge(10)
].copy()

calendar_comparison = november.merge(
    baseline[
        [
            "courier",
            "shipping_zone",
            "baseline_shipments",
            "baseline_mean_days"
        ]
    ],
    on=["courier", "shipping_zone"],
    how="inner",
    validate="one_to_one"
)

calendar_comparison["difference_days"] = (
    calendar_comparison["mean_days"]
    - calendar_comparison["baseline_mean_days"]
)

report(
    "NOVEMBER VS SEPTEMBER MATCHED COURIER ZONES",
    calendar_comparison,
    "eda_calendar_matched_comparison.csv"
)

if not calendar_comparison.empty:

    adjusted_difference = np.average(
        calendar_comparison["difference_days"],
        weights=calendar_comparison["shipments"]
    )

    print(
        "\nWeighted within-group difference:",
        round(adjusted_difference, 3),
        "days"
    )

    print(
        "November shipments in eligible matched groups:",
        calendar_comparison["shipments"].sum()
    )

# ==========================================
# STEP 5B.4: OPERATIONAL DELAY REASONS
# ==========================================

events["description_normalized"] = (
    events["description"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

delay_events = events.loc[
    events["event_type"].eq("DELAYED")
].copy()

def classify_delay(description):

    if any(
        x in description
        for x in ["festive", "festival", "surge"]
    ):
        return "FESTIVE_VOLUME"

    if any(
        x in description
        for x in ["rain", "weather", "flood"]
    ):
        return "WEATHER"

    if any(
        x in description
        for x in ["vehicle", "breakdown"]
    ):
        return "VEHICLE_BREAKDOWN"

    if any(
        x in description
        for x in ["misroute", "redirect"]
    ):
        return "MISROUTING"

    if "linehaul" in description:
        return "LINEHAUL_DELAY"

    return "OTHER_DELAY"

delay_events["delay_reason"] = (
    delay_events["description_normalized"]
    .map(classify_delay)
)

delay_summary = (
    delay_events.groupby("delay_reason")
    .agg(
        delay_events=("tracking_event_id", "size"),
        affected_shipments=("shipment_id", "nunique")
    )
    .reset_index()
    .sort_values(
        "affected_shipments",
        ascending=False
    )
)

report(
    "RECORDED OPERATIONAL DELAY REASONS",
    delay_summary,
    "eda_operational_delay_reasons.csv"
)

delay_courier = (
    delay_events.groupby(
        ["courier", "delay_reason"]
    )
    .agg(
        delay_events=("tracking_event_id", "size"),
        affected_shipments=("shipment_id", "nunique")
    )
    .reset_index()
)

report(
    "DELAY REASONS BY COURIER",
    delay_courier,
    "eda_courier_delay_reasons.csv"
)

delay_events["event_month"] = (
    delay_events["event_date"]
    .dt.strftime("%Y-%m")
)

delay_month = (
    delay_events.groupby(
        ["event_month", "delay_reason"]
    )
    .agg(
        delay_events=("tracking_event_id", "size"),
        affected_shipments=("shipment_id", "nunique")
    )
    .reset_index()
)

report(
    "MONTHLY RECORDED DELAY REASONS",
    delay_month,
    "eda_monthly_delay_reasons.csv"
)

if not delay_summary.empty:

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=delay_summary,
        x="affected_shipments",
        y="delay_reason",
        color="#C87941"
    )

    plt.title("Shipments with Recorded Operational Delays")
    plt.xlabel("Unique affected shipments")
    plt.ylabel("")

    save_chart("18_operational_delay_reasons.png")

# Retrospective analysis only.
# Future delay events must not become model inputs.

festive_shipments = set(
    delay_events.loc[
        delay_events["delay_reason"]
        .eq("FESTIVE_VOLUME"),
        "shipment_id"
    ]
)

eda["recorded_festive_delay"] = (
    eda["shipment_id"].isin(festive_shipments)
)

festive_comparison = (
    eda.groupby("recorded_festive_delay")
    .agg(
        shipments=("shipment_id", "size"),
        mean_days=("target_days", "mean"),
        median_days=("target_days", "median")
    )
    .reset_index()
)

report(
    "SHIPMENTS WITH RECORDED FESTIVE DELAYS",
    festive_comparison,
    "eda_festive_delay_comparison.csv"
)

# ==========================================
# STEP 5B.5: SHIPMENT-LEVEL TRACKING COVERAGE
# ==========================================

stage_names = {
    "PICKED_UP": "has_pickup",
    "HUB_ARRIVAL": "has_hub_arrival",
    "HUB_DEPARTURE": "has_hub_departure",
    "OUT_FOR_DELIVERY": "has_ofd",
    "DELIVERY_EXCEPTION": "has_delivery_exception",
    "DELIVERED": "has_delivered"
}

for stage, column in stage_names.items():

    events[column] = (
        events["event_type"].eq(stage)
    )

coverage = (
    events.groupby("shipment_id")
    .agg(
        tracking_events=("tracking_event_id", "size"),
        api_available=("has_api", "any"),
        webhook_available=("has_webhook", "any"),
        has_pickup=("has_pickup", "any"),
        has_hub_arrival=("has_hub_arrival", "any"),
        has_hub_departure=("has_hub_departure", "any"),
        has_ofd=("has_ofd", "any"),
        has_delivery_exception=(
            "has_delivery_exception", "any"
        ),
        has_delivered=("has_delivered", "any")
    )
    .reset_index()
)

shipment_coverage = master[
    ["shipment_id", "courier", "delivery_date"]
].merge(
    coverage,
    on="shipment_id",
    how="left",
    validate="one_to_one"
)

shipment_coverage["tracking_events"] = (
    shipment_coverage["tracking_events"]
    .fillna(0).astype(int)
)

coverage_columns = [
    "api_available",
    "webhook_available",
    "has_pickup",
    "has_hub_arrival",
    "has_hub_departure",
    "has_ofd",
    "has_delivery_exception",
    "has_delivered"
]

for column in coverage_columns:

    shipment_coverage[column] = (
        shipment_coverage[column].eq(True)
    )

shipment_coverage["has_tracking"] = (
    shipment_coverage["tracking_events"].gt(0)
)

shipment_coverage["has_both_sources"] = (
    shipment_coverage["api_available"]
    & shipment_coverage["webhook_available"]
)

shipment_coverage["master_delivery_available"] = (
    shipment_coverage["delivery_date"].notna()
)

shipment_coverage["delivered_scan_missing"] = (
    shipment_coverage["master_delivery_available"]
    & ~shipment_coverage["has_delivered"]
)

courier_coverage = (
    shipment_coverage.groupby("courier")
    .agg(
        shipments=("shipment_id", "size"),
        any_tracking_pct=("has_tracking", "mean"),
        api_coverage_pct=("api_available", "mean"),
        webhook_coverage_pct=(
            "webhook_available", "mean"
        ),
        both_sources_pct=("has_both_sources", "mean"),
        pickup_scan_pct=("has_pickup", "mean"),
        hub_arrival_pct=("has_hub_arrival", "mean"),
        hub_departure_pct=("has_hub_departure", "mean"),
        ofd_scan_pct=("has_ofd", "mean"),
        delivered_scan_pct=("has_delivered", "mean"),
        master_delivered_shipments=(
            "master_delivery_available", "sum"
        ),
        missing_delivered_scans=(
            "delivered_scan_missing", "sum"
        )
    )
    .reset_index()
)

for column in courier_coverage.columns:

    if column.endswith("_pct"):
        courier_coverage[column] *= 100

courier_coverage["missing_delivered_scan_pct"] = (
    courier_coverage["missing_delivered_scans"]
    / courier_coverage["master_delivered_shipments"]
    .replace(0, np.nan)
    * 100
)

report(
    "SHIPMENT LEVEL TRACKING COVERAGE",
    courier_coverage,
    "eda_courier_shipment_coverage.csv"
)

shipment_coverage.to_csv(
    OUTPUT / "eda_shipment_tracking_coverage.csv",
    index=False
)

coverage_plot = courier_coverage.set_index(
    "courier"
)[
    [
        "pickup_scan_pct",
        "hub_arrival_pct",
        "hub_departure_pct",
        "ofd_scan_pct"
    ]
]

coverage_plot.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Shipment-Level Tracking Stage Coverage")
plt.ylabel("Shipments with observed scan (%)")
plt.xlabel("")
plt.xticks(rotation=20)
plt.ylim(0, 110)

save_chart("19_courier_stage_coverage.png")

# ==========================================
# STEP 5B.6: HUB LEVEL TRACKING COVERAGE
# ==========================================

hub_events = events.loc[
    events["event_type"].isin(
        ["HUB_ARRIVAL", "HUB_DEPARTURE"]
    )
].copy()

unknown_hub_events = hub_events.loc[
    hub_events["missing_location"]
].copy()

known_hubs = hub_events.loc[
    ~hub_events["missing_location"]
].copy()

known_hubs["is_arrival"] = (
    known_hubs["event_type"].eq("HUB_ARRIVAL")
)

known_hubs["is_departure"] = (
    known_hubs["event_type"].eq("HUB_DEPARTURE")
)

hub_summary = (
    known_hubs.groupby(
        ["courier", "location_normalized"]
    )
    .agg(
        hub_events=("tracking_event_id", "size"),
        observed_shipments=("shipment_id", "nunique"),
        arrival_events=("is_arrival", "sum"),
        departure_events=("is_departure", "sum"),
        api_coverage_pct=("has_api", "mean"),
        webhook_coverage_pct=("has_webhook", "mean"),
        both_sources_pct=("both_sources", "mean"),
        api_only_pct=("api_only", "mean"),
        over_24_hours_pct=("over_24_hours", "mean"),
        median_availability_hours=(
            "availability_delay_hours", "median"
        ),
        p95_availability_hours=(
            "availability_delay_hours",
            lambda x: x.quantile(0.95)
        )
    )
    .reset_index()
)

for column in hub_summary.columns:

    if column.endswith("_pct"):
        hub_summary[column] *= 100

# Shipment-hub combinations, not confirmed visits

hub_visit_coverage = (
    known_hubs.groupby(
        [
            "courier",
            "location_normalized",
            "shipment_id"
        ]
    )
    .agg(
        arrival_observed=("is_arrival", "any"),
        departure_observed=("is_departure", "any")
    )
    .reset_index()
)

hub_visit_coverage["both_stages_observed"] = (
    hub_visit_coverage["arrival_observed"]
    & hub_visit_coverage["departure_observed"]
)

hub_visit_coverage["arrival_only"] = (
    hub_visit_coverage["arrival_observed"]
    & ~hub_visit_coverage["departure_observed"]
)

hub_visit_coverage["departure_only"] = (
    hub_visit_coverage["departure_observed"]
    & ~hub_visit_coverage["arrival_observed"]
)

hub_stage_summary = (
    hub_visit_coverage.groupby(
        ["courier", "location_normalized"]
    )
    .agg(
        shipment_hub_combinations=(
            "shipment_id", "size"
        ),
        both_stages_pct=(
            "both_stages_observed", "mean"
        ),
        arrival_only_pct=("arrival_only", "mean"),
        departure_only_pct=("departure_only", "mean")
    )
    .reset_index()
)

for column in [
    "both_stages_pct",
    "arrival_only_pct",
    "departure_only_pct"
]:

    hub_stage_summary[column] *= 100

hub_summary = hub_summary.merge(
    hub_stage_summary,
    on=["courier", "location_normalized"],
    how="left",
    validate="one_to_one"
)

hub_summary = hub_summary.sort_values(
    "hub_events",
    ascending=False
)

report(
    "HUB LEVEL TRACKING COVERAGE",
    hub_summary,
    "eda_hub_tracking_coverage.csv",
    limit=30
)

print(
    "\nTotal observed courier-hub combinations:",
    len(hub_summary)
)

print(
    "Hub events with unknown location:",
    len(unknown_hub_events)
)

unknown_hub_events.to_csv(
    OUTPUT / "eda_unknown_hub_events.csv",
    index=False
)

# Minimum volume for exploratory hub comparisons

eligible_hubs = hub_summary.loc[
    hub_summary["observed_shipments"].ge(20)
].copy()

weak_hubs = eligible_hubs.sort_values(
    "both_stages_pct"
).head(15)

late_hubs = eligible_hubs.sort_values(
    "over_24_hours_pct",
    ascending=False
).head(15)

report(
    "HUBS WITH LOW OBSERVED STAGE COVERAGE",
    weak_hubs,
    "eda_weak_hub_coverage.csv"
)

report(
    "HUBS WITH LATE TRACKING AVAILABILITY",
    late_hubs,
    "eda_late_hub_tracking.csv"
)

if not late_hubs.empty:

    plot_data = late_hubs.copy()

    plot_data["courier_hub"] = (
        plot_data["courier"]
        + " | "
        + plot_data["location_normalized"]
    )

    plt.figure(figsize=(11, 7))

    sns.barplot(
        data=plot_data,
        x="over_24_hours_pct",
        y="courier_hub",
        color="#C87941"
    )

    plt.title("Hub Tracking Events Available Over 24 Hours Late")
    plt.xlabel("Observed hub events (%)")
    plt.ylabel("")

    save_chart("20_hub_tracking_delays.png")

# ==========================================
# STEP 5B.7: CONSERVATIVE HUB DWELL PAIRING
# ==========================================

# Pair adjacent hub arrival/departure scans.
# Require the same known hub and positive duration.
# Never reuse an arrival or departure event.
# Ambiguous sequences are retained for audit.

pair_records = []
unpaired_records = []

ordered_hubs = hub_events.sort_values(
    [
        "shipment_id",
        "event_timestamp",
        "tracking_event_id"
    ]
)

for shipment_id, group in ordered_hubs.groupby(
    "shipment_id",
    sort=False
):

    pending = None

    for row in group.itertuples(index=False):

        if row.missing_location:

            if pending is not None:

                unpaired_records.append({
                    "shipment_id": shipment_id,
                    "tracking_event_id":
                        pending.tracking_event_id,
                    "reason":
                        "INTERRUPTED_BY_UNKNOWN_HUB"
                })

                pending = None

            unpaired_records.append({
                "shipment_id": shipment_id,
                "tracking_event_id":
                    row.tracking_event_id,
                "reason": "UNKNOWN_HUB_LOCATION"
            })

            continue

        if row.event_type == "HUB_ARRIVAL":

            if pending is not None:

                unpaired_records.append({
                    "shipment_id": shipment_id,
                    "tracking_event_id":
                        pending.tracking_event_id,
                    "reason":
                        "ARRIVAL_WITHOUT_NEXT_DEPARTURE"
                })

            pending = row

        elif row.event_type == "HUB_DEPARTURE":

            if pending is None:

                unpaired_records.append({
                    "shipment_id": shipment_id,
                    "tracking_event_id":
                        row.tracking_event_id,
                    "reason": "NO_PRECEDING_ARRIVAL"
                })

                continue

            if (
                pending.location_normalized
                != row.location_normalized
            ):

                unpaired_records.extend([
                    {
                        "shipment_id": shipment_id,
                        "tracking_event_id":
                            pending.tracking_event_id,
                        "reason": "HUB_LOCATION_MISMATCH"
                    },
                    {
                        "shipment_id": shipment_id,
                        "tracking_event_id":
                            row.tracking_event_id,
                        "reason": "HUB_LOCATION_MISMATCH"
                    }
                ])

                pending = None

                continue

            dwell_hours = (
                row.event_timestamp
                - pending.event_timestamp
            ).total_seconds() / 3600

            if dwell_hours <= 0:

                unpaired_records.extend([
                    {
                        "shipment_id": shipment_id,
                        "tracking_event_id":
                            pending.tracking_event_id,
                        "reason": "NON_POSITIVE_DWELL"
                    },
                    {
                        "shipment_id": shipment_id,
                        "tracking_event_id":
                            row.tracking_event_id,
                        "reason": "NON_POSITIVE_DWELL"
                    }
                ])

                pending = None

                continue

            pair_records.append({
                "shipment_id": shipment_id,
                "courier": row.courier,
                "hub": row.location_normalized,
                "arrival_event_id":
                    pending.tracking_event_id,
                "departure_event_id":
                    row.tracking_event_id,
                "arrival_timestamp":
                    pending.event_timestamp,
                "departure_timestamp":
                    row.event_timestamp,
                "arrival_source": pending.source,
                "departure_source": row.source,
                "dwell_hours": dwell_hours,
                "over_24_hours": dwell_hours > 24,
                "over_72_hours": dwell_hours > 72
            })

            pending = None

    if pending is not None:

        unpaired_records.append({
            "shipment_id": shipment_id,
            "tracking_event_id":
                pending.tracking_event_id,
            "reason": "NO_SUBSEQUENT_DEPARTURE"
        })

pair_columns = [
    "shipment_id",
    "courier",
    "hub",
    "arrival_event_id",
    "departure_event_id",
    "arrival_timestamp",
    "departure_timestamp",
    "arrival_source",
    "departure_source",
    "dwell_hours",
    "over_24_hours",
    "over_72_hours"
]

pairs = pd.DataFrame(
    pair_records,
    columns=pair_columns
)

unpaired = pd.DataFrame(
    unpaired_records,
    columns=[
        "shipment_id",
        "tracking_event_id",
        "reason"
    ]
)

pairs.to_csv(
    OUTPUT / "eda_hub_dwell_pairs.csv",
    index=False
)

unpaired.to_csv(
    OUTPUT / "eda_unpaired_hub_events.csv",
    index=False
)

print("\n========== HUB DWELL PAIRING ==========")

print("Total hub events:", len(hub_events))
print("Valid dwell pairs:", len(pairs))
print("Paired hub events:", len(pairs) * 2)
print("Unpaired hub events:", len(unpaired))

if len(hub_events) > 0:

    print(
        "Paired event percentage:",
        round(
            len(pairs) * 2
            / len(hub_events) * 100,
            2
        )
    )

print("\nUnpaired event reasons:")

print(
    unpaired["reason"]
    .value_counts().to_string()
)

if not pairs.empty:

    print("\nDwell duration distribution (hours):")

    print(
        pairs["dwell_hours"]
        .describe(
            percentiles=[0.5, 0.9, 0.95, 0.99]
        )
        .to_string()
    )

    dwell_summary = (
        pairs.groupby(["courier", "hub"])
        .agg(
            paired_visits=("arrival_event_id", "size"),
            unique_shipments=("shipment_id", "nunique"),
            mean_dwell_hours=("dwell_hours", "mean"),
            median_dwell_hours=("dwell_hours", "median"),
            p90_dwell_hours=(
                "dwell_hours",
                lambda x: x.quantile(0.90)
            ),
            over_24_hours_pct=("over_24_hours", "mean"),
            over_72_hours_pct=("over_72_hours", "mean")
        )
        .reset_index()
    )

    for column in [
        "over_24_hours_pct",
        "over_72_hours_pct"
    ]:

        dwell_summary[column] *= 100

    dwell_summary = dwell_summary.sort_values(
        "paired_visits",
        ascending=False
    )

    report(
        "HUB DWELL PERFORMANCE",
        dwell_summary,
        "eda_hub_dwell_summary.csv",
        limit=30
    )

    slow_dwell = dwell_summary.loc[
        dwell_summary["unique_shipments"].ge(20)
    ].sort_values(
        "median_dwell_hours",
        ascending=False
    ).head(15)

    report(
        "HUBS WITH LONG OBSERVED DWELL",
        slow_dwell,
        "eda_long_dwell_hubs.csv"
    )

    if not slow_dwell.empty:

        plot_data = slow_dwell.copy()

        plot_data["courier_hub"] = (
            plot_data["courier"]
            + " | "
            + plot_data["hub"]
        )

        plt.figure(figsize=(11, 7))

        sns.barplot(
            data=plot_data,
            x="median_dwell_hours",
            y="courier_hub",
            color="#3979B9"
        )

        plt.title("Median Observed Hub Dwell Time")
        plt.xlabel("Hours")
        plt.ylabel("")

        save_chart("21_hub_dwell_time.png")

# ==========================================
# STEP 5B.8: HUB AND TARGET ASSOCIATION
# ==========================================

# Only include hub events before the target date.
# Same-day events are excluded because the target
# is a calendar date, not a verified timestamp.

target_dates = master[
    [
        "shipment_id",
        "final_first_attempt_date"
    ]
].copy()

target_dates["final_first_attempt_date"] = (
    pd.to_datetime(
        target_dates["final_first_attempt_date"],
        errors="coerce"
    ).dt.normalize()
)

pre_attempt_hubs = known_hubs.merge(
    target_dates,
    on="shipment_id",
    how="inner",
    validate="many_to_one"
)

pre_attempt_hubs = pre_attempt_hubs.loc[
    pre_attempt_hubs["event_date"]
    .lt(pre_attempt_hubs["final_first_attempt_date"])
].copy()

hub_target = (
    pre_attempt_hubs[
        [
            "shipment_id",
            "courier",
            "location_normalized"
        ]
    ]
    .drop_duplicates()
    .merge(
        eda[
            [
                "shipment_id",
                "target_days",
                "shipping_zone"
            ]
        ],
        on="shipment_id",
        how="inner",
        validate="many_to_one"
    )
)

hub_target_summary = (
    hub_target.groupby(
        ["courier", "location_normalized"]
    )
    .agg(
        shipments=("shipment_id", "size"),
        mean_target_days=("target_days", "mean"),
        median_target_days=("target_days", "median")
    )
    .reset_index()
)

hub_target_summary = hub_target_summary.sort_values(
    "shipments",
    ascending=False
)

report(
    "PRE ATTEMPT HUB AND TARGET ASSOCIATION",
    hub_target_summary,
    "eda_hub_target_association.csv",
    limit=30
)

# ==========================================
# FINAL VALIDATION
# ==========================================

paired_ids = (
    pairs["arrival_event_id"].tolist()
    + pairs["departure_event_id"].tolist()
)

unpaired_ids = unpaired[
    "tracking_event_id"
].tolist()

all_hub_ids = set(
    hub_events["tracking_event_id"]
)

checks = {
    "All master shipment IDs unique":
        master["shipment_id"].is_unique,

    "EDA and training eligible IDs match":
        set(eda["shipment_id"])
        == set(
            master.loc[
                master["training_eligible"],
                "shipment_id"
            ]
        ),

    "All shipment coverage rows preserved":
        len(shipment_coverage) == len(master),

    "No orphan events in shipment analysis":
        events["shipment_id"].notna().all(),

    "All analyzed events within extraction cutoff":
        events["event_timestamp"].le(CUTOFF).all()
        & events["first_available_at"].le(CUTOFF).all(),

    "No negative availability delays":
        not events["availability_delay_hours"]
        .lt(0).any(),

    "No reused paired hub events":
        len(paired_ids) == len(set(paired_ids)),

    "No repeated unpaired hub events":
        len(unpaired_ids) == len(set(unpaired_ids)),

    "No overlap between paired and unpaired events":
        len(set(paired_ids) & set(unpaired_ids)) == 0,

    "All hub events accounted for":
        set(paired_ids) | set(unpaired_ids)
        == all_hub_ids,

    "All paired dwell durations positive":
        pairs["dwell_hours"].gt(0).all(),

    "All calendar shipments accounted for":
        calendar_summary["total_shipments"].sum()
        == len(master),

    "All labeled calendar shipments accounted for":
        calendar_summary["labeled_shipments"].sum()
        == len(eda)
}

validation = pd.DataFrame([
    {
        "check": name,
        "status": "PASS" if passed else "FAIL"
    }
    for name, passed in checks.items()
])

report(
    "FINAL SUPPLEMENTARY EDA VALIDATION",
    validation,
    "eda_supplementary_validation.csv"
)

failed = validation["status"].eq("FAIL").sum()

print("\nPassed checks:", len(checks) - failed)
print("Failed checks:", failed)
print("Original datasets modified: 0")

print("\n========== ANALYTICAL LIMITATIONS ==========")

print("Calendar windows are exploratory assumptions.")
print("Recorded delay reasons are not independent proof.")
print("Recent cohorts may have incomplete outcomes.")
print("Hub coverage uses observed scans only.")
print("Unobserved hub visits cannot be measured.")
print("Dwell pairs are conservative scan-based estimates.")
print("Hub associations do not establish causality.")
print("Future tracking information is not a model feature.")

if failed == 0:

    print("\nSUPPLEMENTARY EDA COMPLETED SUCCESSFULLY.")

else:

    print("\nVALIDATION FAILED. REVIEW BEFORE MODELING.")
