"""Score model prediction CSVs on the same held-out synthetic labels."""

import argparse
import csv
import json
from pathlib import Path

from evaluate import evaluate


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path, required_columns):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected columns {', '.join(sorted(required_columns))}")
        return list(reader)


def score(gold, prediction_path):
    rows = read_csv(prediction_path, {"example_id", "predicted_label"})
    predictions = {row["example_id"]: row for row in rows}
    if len(predictions) != len(rows):
        raise ValueError(f"{prediction_path}: duplicate example IDs")
    missing = gold.keys() - predictions.keys()
    extra = predictions.keys() - gold.keys()
    if missing or extra:
        raise ValueError(
            f"{prediction_path}: {len(missing)} missing and {len(extra)} unexpected test IDs"
        )

    allowed_labels = set(gold.values())
    comparison = []
    for example_id, gold_label in gold.items():
        row = predictions[example_id]
        label = (row["predicted_label"] or "").strip().upper()
        comparison.append({
            "gold_label": gold_label,
            "predicted_label": label if label in allowed_labels else "",
            "latency_ms": row.get("latency_ms") or "",
        })
    metrics = evaluate(comparison)
    return {"predictions": str(prediction_path), **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/synthetic_coa_benchmark.csv")
    args = parser.parse_args()
    try:
        dataset = read_csv(args.dataset, {"example_id", "split", "gold_label"})
        test_rows = [row for row in dataset if row["split"] == "test"]
        gold = {row["example_id"]: row["gold_label"] for row in test_rows}
        if not gold or len(gold) != len(test_rows):
            raise ValueError("Expected a nonempty test split with unique example IDs")
        print(json.dumps([score(gold, path) for path in args.predictions], indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
