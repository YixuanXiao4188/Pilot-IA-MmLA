"""Local, source-preserving QA artifacts for machine and visual inspection."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .common import read_jsonl, write_json


def quality_report(extraction, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    profile = extraction.get("profile", "full")
    if profile == "research":
        requested = ("visual", "openface", "audio", "visual_events", "openface_summaries", "acoustics", "language", "research")
    else:
        requested = ("visual", "openface", "audio") if profile == "core" else (
            "visual", "openface", "audio", "visual_events", "gesture_tracks", "gestures", "openface_summaries", "acoustics", "language", "ez")
    components = {name: extraction.get(name, {}) for name in requested}
    if profile == "research":
        for name in ("visual_events", "openface_summaries", "acoustics", "language"):
            components["all_content." + name] = extraction.get("all_content", {}).get(name, {})
        requested = tuple(components)
    statuses = {name: result.get("status", "not_run") for name, result in components.items()}
    expanded = extraction.get("expanded", {})
    availability = expanded.get("feature_availability", extraction.get("feature_availability", {}))
    unavailable = [name for name, values in availability.items() if not values["observed_windows"]]
    partial = [name for name, values in availability.items() if 0 < values["observed_windows"] < values["total_windows"]]
    result = {"schema_version": 1, "status": "complete", "source": extraction.get("source"), "scope": extraction.get("scope"),
              "profile": extraction.get("profile", "full"), "requested_components": list(requested),
              "not_requested_components": extraction.get("skipped_components", {}),
              "component_statuses": statuses, "all_requested_engines_executed": all(s in {"complete", "ok"} for s in statuses.values()),
              "unavailable_features": unavailable, "partly_available_features": partial,
              "feature_availability": availability,
              "component_warnings": {name: value.get("warnings", []) for name, value in components.items()},
              "automatic_regions": extraction.get("admission"), "measurement_accuracy_verified": False,
              "qa_interpretation": "Engine execution, observation availability, estimator uncertainty and scientific validation are separate quantities.",
              "review_tasks": ["Inspect source-time alignment and visible/audio quality on sampled frames and event clips.",
                               "Compare transcript and event candidates with the recording; retain disagreement and unknowns.",
                               "Use independent references to measure missed/false events before interpreting psychological or physiological estimates."]}
    write_json(output_dir / "quality_report.json", result)
    return result


def contact_sheet(media_path, output_dir, duration_seconds, *, event_files=(), count=12):
    """Seek representative/event frames locally; never copy or upload a video."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, (int, float)) or not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive and finite")
    import av
    import numpy as np
    from PIL import Image, ImageDraw
    from .media import _origin, _time, upright_rgb
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    times = [float(x) for x in np.linspace(0, max(0, duration_seconds - .1), min(6, count))]
    seen_types = set()
    for file in event_files:
        if file and Path(file).is_file():
            for row in read_jsonl(file):
                kind = row.get("type", row.get("event_type"))
                a, b = row.get("start", row.get("t")), row.get("end")
                if kind in seen_types or not isinstance(a, (int, float)) or not math.isfinite(a):
                    continue
                t = (a + b) / 2 if isinstance(b, (int, float)) and math.isfinite(b) else a
                if 0 <= t <= duration_seconds:
                    seen_types.add(kind)
                    times.append(t)
                if len(times) >= count:
                    break
        if len(times) >= count:
            break
    times = sorted(set(round(t, 3) for t in times))[:count]
    width, height, columns = 320, 240, 3
    canvas = Image.new("RGB", (columns * width, math.ceil(max(1, len(times)) / columns) * (height + 28)), "#121820")
    draw, records = ImageDraw.Draw(canvas), []
    for index, target in enumerate(times):
        try:
            with av.open(str(media_path)) as container:
                origin = _origin(container)
                container.seek(max(0, round((target + origin) * 1_000_000)), backward=True)
                chosen = None
                for frame in container.decode(container.streams.video[0]):
                    if _time(frame, origin) >= target - .04:
                        chosen = frame
                        break
                if chosen is None:
                    raise ValueError("No decoded frame at requested source time")
                actual_t = _time(chosen, origin)
                image = Image.fromarray(upright_rgb(chosen))
                thumb = image.copy(); thumb.thumbnail((width, height))
                x, y = (index % columns) * width, (index // columns) * (height + 28)
                canvas.paste(thumb, (x + (width - thumb.width) // 2, y + (height - thumb.height) // 2))
                draw.text((x + 7, y + height + 5), f"Source {actual_t:.3f} s", fill="white")
                gray = np.asarray(image.convert("L"), dtype=float)
                records.append({"requested_t": target, "decoded_t": actual_t, "mean_luminance_0_255": float(gray.mean()),
                                "luminance_std": float(gray.std()), "status": "decoded"})
        except Exception as exc:
            records.append({"requested_t": target, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    path = output_dir / "contact_sheet.jpg"
    canvas.save(path, quality=88)
    result = {"status": "complete" if all(r["status"] == "decoded" for r in records) else "partial",
              "image_file": str(path.resolve()), "frames": records,
              "interpretation": "Representative/event visual evidence; creation of this sheet is not a completed accuracy review."}
    write_json(output_dir / "contact_sheet.json", result)
    return result
