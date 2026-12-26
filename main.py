from pathlib import Path
import subprocess
import sys
import time
import os

BASE=Path(__file__).resolve().parent

os.chdir(BASE)

for folder in ["outputs","charts","submission","report"]:
    (BASE/folder).mkdir(exist_ok=True)

required_files=[
    "data/shipments.csv",
    "data/test_shipments.csv",
    "data/webhook_events.csv",
    "data/pincode_directory.csv",
    "data/pull_api_responses.jsonl",
    "submission_template.csv"
]

scripts=[
    "01_data_inspection.py",

    "02_clean_master.py",
    "02a_validate_master.py",
    "02b_check_weights.py",
    "02c_finalize_master.py",

    "03a_inspect_api.py",
    "03b_check_api_errors.py",
    "03c_parse_api.py",

    "04a_inspect_webhooks.py",
    "04b_recover_webhook_status.py",
    "04c_clean_webhooks.py",
    "04d_validate_webhooks.py",
    "04e_remove_webhook_duplicates.py",
    "04f_treat_webhook_delays.py",

    "05a_compare_tracking_sources.py",
    "05b_investigate_missing_api.py",
    "05c_analyze_timestamp_matching.py",
    "05d_remove_api_duplicates.py",
    "05e_consolidate_tracking_events.py",
    "05f_validate_tracking_timestamps.py",
    "05g_recover_tracking_timestamps.py",
    "05h_merge_recovered_events.py",

    "06a_correct_master_dates.py",
    "06b_validate_shipment_chronology.py",
    "06c_recover_missing_dates.py",

    "07a_analyze_first_attempt.py",
    "07b_prepare_final_target.py",
    "07c_validate_final_target.py",

    "08_exploratory_data_analysis.py",
    "08a_supplementary_eda.py",

    "09a_prepare_model_features.py",
    "09b_baseline_models.py",
    "09c_machine_learning_models.py",
    "09d_model_calibration.py",

    "10_generate_final_predictions.py",
    "11_export_final_deliverables.py"
]

missing=[
    file for file in required_files+scripts
    if not (BASE/file).is_file()
]

if missing:
    print("Missing required files:")
    for file in missing:
        print(file)
    sys.exit(1)

print("="*60)
print("FIRST ATTEMPT DATE ESTIMATION")
print("="*60)

start=time.time()

env=os.environ.copy()
env["PYTHONIOENCODING"]="utf-8"
env["MPLBACKEND"]="Agg"

for i,script in enumerate(scripts,1):

    print(f"\n[{i}/{len(scripts)}] Running {script}")

    log=BASE/"outputs"/f"{Path(script).stem}_run.log"

    with open(log,"w",encoding="utf-8") as f:
        result=subprocess.run(
            [sys.executable,str(BASE/script)],
            cwd=BASE,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env
        )

    if result.returncode!=0:
        print(f"FAILED: {script}")
        print(f"Check log: {log}")
        sys.exit(result.returncode)

    print("Completed successfully")

required_outputs=[
    "clean_scan_table.csv",
    "data_quality_log.csv",
    "predictions.csv"
]

missing_outputs=[
    file for file in required_outputs
    if not (BASE/"submission"/file).is_file()
]

if missing_outputs:
    print("Expected deliverables not found:")
    for file in missing_outputs:
        print(file)
    sys.exit(1)

print("\n"+"="*60)
print("PIPELINE COMPLETED SUCCESSFULLY")
print(f"Total execution time: {(time.time()-start)/60:.2f} minutes")
print(f"Final deliverables: {BASE/'submission'}")
print("="*60)