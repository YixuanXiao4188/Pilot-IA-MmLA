#!/usr/bin/env python3
"""Describe real participant summaries; no model fitting or significance tests.

Python 3.9+, standard library only. CSV goes to stdout; validation information
goes to stderr. Missing cells are excluded feature-by-feature, never zero-filled.
"""
import argparse
import csv
import math
from pathlib import Path
import statistics
import sys


def unit_and_scale(feature):
    if feature.endswith("_fraction") or feature.endswith("_occupancy"):
        return "percent of qualified opportunity", 100.0, "percentage points"
    if feature.endswith("_deg_s"):
        return "degrees/second", 1.0, "degrees/second"
    if feature.endswith("_deg"):
        return "degrees", 1.0, "degrees"
    if feature.endswith("_per_valid_minute"):
        return "onsets/valid minute", 1.0, "onsets/valid minute"
    if feature.endswith("_count"):
        return "mean candidates/events per qualified 5-second window", 1.0, "same as mean unit"
    raise ValueError("Unknown example feature unit: " + feature)


def number(value):
    if value is None or value.strip() == "":
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("A numeric cell is not finite")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(__file__).with_name("real-data-example.csv"))
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames or []
    if not rows or not {"participant_id", "assigned_assisted"}.issubset(fields):
        raise ValueError("Expected non-empty data with participant_id and assigned_assisted")
    aliases = [row["participant_id"] for row in rows]
    if len(aliases) != len(set(aliases)):
        raise ValueError("Duplicate participant rows would overweight people")
    if any(row["assigned_assisted"] not in {"0", "1"} for row in rows):
        raise ValueError("assigned_assisted must contain only 0 or 1")
    groups = {label: [row for row in rows if row["assigned_assisted"] == label] for label in ("1", "0")}
    if not all(groups.values()):
        raise ValueError("Both assigned conditions are required")
    features = [field for field in fields if field not in {"participant_id", "assigned_assisted"}]
    missing = sum(number(row[field]) is None for row in rows for field in features)
    print(f"{len(rows)} independent participant rows; assigned-assisted={len(groups['1'])}, "
          f"unassisted={len(groups['0'])}; {missing} missing feature cells.", file=sys.stderr)
    print("Descriptive equal-person means only. No model fitting, p-values or new test-set claims.", file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["feature", "mean_unit", "assisted_mean", "unassisted_mean", "assisted_minus_unassisted",
                     "difference_unit", "n_assisted", "n_unassisted"])
    for feature in features:
        unit, scale, difference_unit = unit_and_scale(feature)
        observed = {label: [value for row in group if (value := number(row[feature])) is not None]
                    for label, group in groups.items()}
        means = {label: statistics.mean(values) * scale if values else None for label, values in observed.items()}
        delta = means["1"] - means["0"] if all(v is not None for v in means.values()) else None
        show = lambda value: "" if value is None else f"{value:.6f}"
        writer.writerow([feature, unit, show(means["1"]), show(means["0"]), show(delta), difference_unit,
                         len(observed["1"]), len(observed["0"])])


if __name__ == "__main__":
    main()
