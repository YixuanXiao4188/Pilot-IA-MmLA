"""Join source-aligned outputs without silently filling absent measurements."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .common import read_jsonl, write_json, write_jsonl
from .registry import catalog


def _key(row):
    start, end = row.get("start"), row.get("end")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (start, end)) or end <= start:
        raise ValueError("Invalid feature window")
    return round(start, 6), round(end, 6)


def _numeric(value):
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value))


def _component_rows(result):
    if result.get("status") not in {"complete", "ok", "partial"}:
        return []
    path = result.get("windows_file")
    if not path or not Path(path).is_file():
        return []
    return list(read_jsonl(path))


def flatten_contexts(contexts):
    output = {}
    for component, streams in contexts.items():
        if not isinstance(streams, dict):
            continue
        for stream, span in streams.items():
            if isinstance(span, dict):
                for field in ("start", "end"):
                    value = span.get(field)
                    if value is None or _numeric(value):
                        output[f"context.{component}.{stream}.{field}"] = value
    return output


def assemble(primary_rows, components, output_dir, *, source_id, source_sha256, metadata=None, selected_regions=None):
    """Exact-interval joins only; broader-context measures retain their own clocks.

    Values from a different interval are not repeated into smaller windows.
    The complete raw native-clock artifacts remain available in component paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    primary = {}
    for row in primary_rows:
        key = _key(row)
        if key in primary:
            raise ValueError(f"Duplicate primary window: {key}")
        primary[key] = row
    maps = {"primary": primary}
    names, join_notes = {}, []
    for component, result in components.items():
        if component == "primary":
            continue
        mapping = {}
        for row in _component_rows(result):
            key = _key(row)
            if key in mapping:
                raise ValueError(f"Duplicate {component} window: {key}")
            mapping[key] = row
        maps[component] = mapping
    all_keys = sorted(set(maps["primary"]))
    for component, mapping in maps.items():
        declared = components.get(component, {}).get("metadata", {})
        declared_names = declared.get("feature_names", declared.get("window_features", []))
        names[component] = sorted({name for row in mapping.values() for name in row.get("features", {})}
                                  | {name for name in declared_names if isinstance(name, str)})
        omitted = sorted(set(mapping) - set(all_keys))
        if omitted:
            join_notes.append({"component": component, "native_windows_outside_primary_grid": len(omitted),
                               "policy": "preserved in native artifact; not silently broadcast"})
    joined = []
    for key in all_keys:
        row = {"source_id": source_id, "source_sha256": source_sha256, "start": key[0], "end": key[1],
               "features": {}, "valid_fraction": {}, "missing_reasons": {}, "contexts": {}}
        for component, mapping in maps.items():
            native = mapping.get(key)
            native_contexts = native.get("contexts", {}) if native else {}
            if native_contexts:
                row["contexts"][component] = native_contexts
            for name in names[component]:
                full_name = f"{component}.{name}"
                value = native.get("features", {}).get(name) if native else None
                context_error = None
                for stream, context_span in native_contexts.items():
                    if not name.startswith(stream + "_"):
                        continue
                    try:
                        a, b = _key(context_span)
                    except (ValueError, TypeError, AttributeError):
                        context_error = "invalid_source_context"
                        continue
                    if selected_regions is not None and not any(start <= a + 1e-6 and b <= end + 1e-6 for start, end in selected_regions):
                        context_error = "context_crosses_excluded_source_region"
                if context_error:
                    value = None
                if not _numeric(value):
                    raise ValueError(f"Expanded features must be finite numeric or null: {full_name}")
                row["features"][full_name] = value
                row["valid_fraction"][full_name] = native.get("valid_fraction", {}).get(name) if native else None
                if context_error:
                    row["valid_fraction"][full_name] = 0.0
                if value is None:
                    row["missing_reasons"][full_name] = context_error or (native.get("missing_reasons", {}).get(name, "not_observed") if native else
                        "component_unavailable" if components.get(component, {}).get("status") not in {"complete", "ok", "partial"} else "no_exact_source_time_window")
        joined.append(row)
    fields = sorted({name for row in joined for name in row["features"]})
    context_fields = sorted({name for row in joined for name in flatten_contexts(row["contexts"])})
    windows_path, csv_path = output_dir / "complete_windows.jsonl.gz", output_dir / "complete_features.csv"
    write_jsonl(windows_path, joined)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_id", "source_sha256", "start", "end"] + context_fields + fields)
        writer.writeheader()
        for row in joined:
            writer.writerow({**{k: row[k] for k in ("source_id", "source_sha256", "start", "end")},
                             **flatten_contexts(row["contexts"]), **row["features"]})
    events = []
    for component, result in components.items():
        if result.get("status") not in {"complete", "ok", "partial"}:
            continue
        path = result.get("events_file")
        if path and Path(path).is_file():
            for row in read_jsonl(path):
                event = {**row, "component": component, "source_id": source_id}
                a, b = row.get("start", row.get("t")), row.get("end")
                if selected_regions is not None and isinstance(a, (int, float)) and isinstance(b, (int, float)) and b >= a:
                    from .intervals import duration, intersect
                    overlap = duration(intersect([[a, b]], selected_regions))
                    event["selected_response_overlap_seconds"] = overlap
                    event["response_admission"] = (("inside" if any(lo <= a < hi for lo, hi in selected_regions) else "outside") if b == a else
                                                   "inside" if overlap >= b - a - 1e-6 else "outside" if overlap <= 1e-9 else "partial")
                events.append(event)
    events.sort(key=lambda row: (row.get("start", row.get("t", 0)) or 0, row["component"]))
    events_path = output_dir / "complete_events.jsonl.gz"
    write_jsonl(events_path, events)
    with (output_dir / "complete_events.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_id", "component", "type", "start", "end", "evidence_json"])
        writer.writeheader()
        for row in events:
            writer.writerow({"source_id": source_id, "component": row["component"], "type": row.get("type", row.get("event_type", "")),
                             "start": row.get("start", row.get("t")), "end": row.get("end"),
                             "evidence_json": json.dumps(row, separators=(",", ":"), allow_nan=False)})
    availability = {name: {"observed_windows": sum(row["features"].get(name) is not None for row in joined),
                           "total_windows": len(joined)} for name in fields}
    statuses = {name: value.get("status", "not_run") for name, value in components.items()}
    result = {"status": "complete", "windows_file": str(windows_path.resolve()), "csv_file": str(csv_path.resolve()),
              "events_file": str(events_path.resolve()), "window_count": len(joined), "feature_count": len(fields),
              "event_count": len(events), "component_statuses": statuses, "feature_availability": availability,
              "join_notes": join_notes, "source_metadata": metadata or {}, "measurement_accuracy_verified": False,
              "context_metadata_columns": context_fields,
              "context_policy": "Native estimator context clocks are retained outside predictors; broader context crossing excluded regions is not admitted into selected-window features.",
              "interpretation": "Raw measurements, rule-defined candidates and pretrained model scores remain distinct; missing is not absence."}
    write_json(output_dir / "quality.json", result)
    write_json(output_dir / "catalog.json", catalog(components))
    return result
