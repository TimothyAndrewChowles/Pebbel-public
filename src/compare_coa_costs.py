"""Compare scenario costs using published rates and editable workload assumptions."""

import argparse
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def simulate(config):
    months = config["months"]
    rate = config["labor_usd_per_hour"]
    api = config["api"]
    hosted = config["self_hosted"]

    api_setup = api["setup_hours"] * rate
    hosted_setup = (
        hosted["setup_hours"] * rate
        + hosted["training_gpu_hours"] * hosted["training_usd_per_gpu_hour"]
    )
    api_per_label = (
        api["input_tokens_per_label"] * api["input_usd_per_million_tokens"]
        + api["billed_output_tokens_per_label"] * api["output_usd_per_million_tokens"]
    ) / 1_000_000
    api_fixed = api_setup / months + api["monthly_maintenance_hours"] * rate
    storage = hosted["persistent_storage_gb"] * hosted["storage_usd_per_gb_month"]
    hosted_fixed = hosted_setup / months + hosted["monthly_maintenance_hours"] * rate
    dedicated_infra = (
        hosted["dedicated_gpu_hours_per_month"] * hosted["dedicated_usd_per_gpu_hour"]
        + storage
    )
    serverless_fixed = (
        hosted["serverless_overhead_gpu_hours_per_month"]
        * hosted["serverless_usd_per_gpu_hour"] + storage
    )
    labels_per_hour = 3600 * hosted["labels_per_active_gpu_second"]
    serverless_per_label = hosted["serverless_usd_per_gpu_hour"] / labels_per_hour
    dedicated_capacity = labels_per_hour * hosted["dedicated_gpu_hours_per_month"]

    rows = []
    for labels in config["monthly_labels"]:
        if labels > dedicated_capacity:
            raise ValueError(f"{labels:,} labels/month exceeds dedicated worker capacity")
        api_infra = labels * api_per_label
        serverless_infra = serverless_fixed + labels * serverless_per_label
        rows.append({
            "labels_per_month": int(labels),
            "api_infra_usd_month": api_infra,
            "dedicated_infra_usd_month": dedicated_infra,
            "serverless_infra_usd_month": serverless_infra,
            "api_total_usd_month": api_fixed + api_infra,
            "dedicated_total_usd_month": hosted_fixed + dedicated_infra,
            "serverless_total_usd_month": hosted_fixed + serverless_infra,
        })

    base = next(row for row in rows if row["labels_per_month"] == config["base_case_monthly_labels"])
    correction = config["sensitivity"]["correction_usd_per_error"]
    differences = []
    for gap in config["sensitivity"]["api_accuracy_advantage_percentage_points"]:
        correction_difference = base["labels_per_month"] * correction * gap / 100
        differences.append({
            "api_accuracy_advantage_pp_assumed": int(gap),
            "dedicated_minus_api_usd_month": (
                base["dedicated_total_usd_month"] - base["api_total_usd_month"]
                + correction_difference
            ),
            "serverless_minus_api_usd_month": (
                base["serverless_total_usd_month"] - base["api_total_usd_month"]
                + correction_difference
            ),
        })

    dedicated_break_even = (
        (hosted_fixed + dedicated_infra - api_fixed) / api_per_label
        if api_per_label > 0 else None
    )
    return {
        "monthly_cost_scenarios": rows,
        "base_case_correction_sensitivity": differences,
        "equal_quality_break_even_labels_per_month": {
            "dedicated": (
                dedicated_break_even
                if dedicated_break_even is not None and dedicated_break_even <= dedicated_capacity
                else None
            ),
            "serverless": (
                (hosted_fixed + serverless_fixed - api_fixed) / (api_per_label - serverless_per_label)
                if api_per_label > serverless_per_label else None
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/coa_cost_assumptions.json")
    parser.add_argument("--csv", action="store_true", help="Print the monthly cost table as CSV")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"), parse_int=Decimal, parse_float=Decimal)
    result = simulate(config)
    if args.csv:
        rows = result["monthly_cost_scenarios"]
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.2f}" if isinstance(value, Decimal) else value
                             for key, value in row.items()})
    else:
        print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
