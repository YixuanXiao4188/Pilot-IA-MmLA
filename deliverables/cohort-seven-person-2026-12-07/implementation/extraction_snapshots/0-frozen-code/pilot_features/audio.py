"""Local, source-clock audio measurements; no participant/prompt classification.

Optional inference libraries are imported only when the corresponding component
runs. Silero is executed directly with ONNX Runtime, so PyTorch is not required.
Outputs are draft measurements and retain explicit component failure states.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import metadata as package_metadata
import hashlib
import math
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

SILERO_VERSION = "v6.0"
SILERO_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/"
    f"{SILERO_VERSION}/src/silero_vad/data/silero_vad.onnx"
)
# Digest of the pinned official v6.0 artifact, independently recorded at setup.
SILERO_SHA256 = "597d30b3ec076608d059477bb14cfeffdf951bf5cae370d38f65d33bbfe82004"
SAMPLE_RATE = 16000
VAD_HOP = 512
PITCH_STEP = 0.01
PITCH_FLOOR = 60.0
PITCH_CEILING = 500.0
ENGLISH_MODELS = {"tiny.en", "base.en", "small.en", "medium.en"}


def _version(name: str) -> str | None:
    try:
        return package_metadata.version(name)
    except package_metadata.PackageNotFoundError:
        return None


@lru_cache(maxsize=64)
def _cached_hash(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_hash(path: Path) -> str:
    stat = path.stat()
    return _cached_hash(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def _normalize_intervals(intervals, duration: float) -> list[list[float]]:
    """Clip and union known-valid source intervals, without inventing exposure."""
    clean = []
    for start, end in intervals:
        start, end = float(start), float(end)
        if not math.isfinite(start) or not math.isfinite(end):
            continue
        start, end = max(0.0, start), min(duration, end)
        if end > start:
            clean.append([start, end])
    merged: list[list[float]] = []
    for start, end in sorted(clean):
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def _sample_ranges(intervals, sample_rate: int, sample_count: int):
    # Only samples inside the reported valid interval may enter an extractor.
    for start, end in intervals:
        first = max(0, int(math.ceil(start * sample_rate - 1e-7)))
        last = min(sample_count, int(math.floor(end * sample_rate + 1e-7)))
        if last > first:
            yield first, last


def _speech_from_probabilities(
    probabilities, sample_count: int, sample_rate: int = SAMPLE_RATE,
    *, threshold: float = 0.5, exit_threshold: float = 0.35,
    min_speech_s: float = 0.25, min_silence_s: float = 0.1,
) -> list[list[float]]:
    """Hysteretic, unpadded intervals on the 512-sample Silero clock.

    The low-probability boundary is retained after the silence confirmation
    delay; that delay is not added to the detected speech interval.
    """
    active_start = None
    pending_end = None
    intervals = []
    for index, probability in enumerate(probabilities):
        position = index * VAD_HOP
        if position >= sample_count:
            break
        probability = float(probability)
        if not math.isfinite(probability):
            raise ValueError("Silero produced a nonfinite speech probability")
        if probability >= threshold:
            if active_start is None:
                active_start = position
            pending_end = None
        elif active_start is not None and probability < exit_threshold:
            if pending_end is None:
                pending_end = position
            if position - pending_end >= min_silence_s * sample_rate:
                if pending_end - active_start >= min_speech_s * sample_rate:
                    intervals.append([active_start / sample_rate, pending_end / sample_rate])
                active_start = pending_end = None
    if active_start is not None:
        end = pending_end if pending_end is not None else sample_count
        if end - active_start >= min_speech_s * sample_rate:
            intervals.append([active_start / sample_rate, end / sample_rate])
    return intervals


def _ensure_silero_model(model_dir: Path) -> Path:
    destination = model_dir / f"silero-vad-{SILERO_VERSION}.onnx"
    if destination.is_file() and destination.stat().st_size > 100000:
        if _file_hash(destination) != SILERO_SHA256:
            raise ValueError("Cached Silero model differs from the pinned official v6.0 SHA-256")
        return destination
    model_dir.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=model_dir, prefix="silero-", suffix=".download", delete=False) as target:
            temp_name = target.name
            request = Request(SILERO_URL, headers={"User-Agent": "InterviewPilot-research-extractor/1"})
            with urlopen(request, timeout=120) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    target.write(chunk)
        if Path(temp_name).stat().st_size < 100000:
            raise RuntimeError("Official Silero model response was unexpectedly small")
        if _file_hash(Path(temp_name)) != SILERO_SHA256:
            raise ValueError("Downloaded Silero model failed the pinned SHA-256 check")
        os.replace(temp_name, destination)
        return destination
    finally:
        if temp_name and Path(temp_name).exists():
            Path(temp_name).unlink()


@lru_cache(maxsize=2)
def _load_silero(model_dir: str):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    path = _ensure_silero_model(Path(model_dir))
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    return session, {
        "name": "Silero VAD", "version": SILERO_VERSION,
        "source_url": SILERO_URL, "model_file": str(path),
        "sha256": _file_hash(path), "onnxruntime_version": ort.__version__,
        "provider": "CPUExecutionProvider", "sample_rate": SAMPLE_RATE,
        "hop_samples": VAD_HOP, "threshold": 0.5, "exit_threshold": 0.35,
        "min_speech_s": 0.25, "min_silence_s": 0.1, "speech_padding_s": 0,
    }


def detect_speech(waveform, sample_rate: int, valid_intervals, model_dir: Path):
    """Run official Silero ONNX separately on each contiguous valid span."""
    import numpy as np
    if sample_rate != SAMPLE_RATE:
        raise ValueError("Silero input must be source-clock 16000 Hz mono audio")
    session, provenance = _load_silero(str(model_dir.resolve()))
    speech, probability_rows = [], []
    for first, last in _sample_ranges(valid_intervals, sample_rate, len(waveform)):
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, 64), dtype=np.float32)
        probabilities = []
        for index in range(first, last, VAD_HOP):
            frame = np.zeros((1, VAD_HOP), dtype=np.float32)
            count = min(VAD_HOP, last - index)
            frame[0, :count] = waveform[index:index + count]
            model_input = np.concatenate((context, frame), axis=1)
            output, state = session.run(None, {
                "input": model_input, "state": state,
                "sr": np.array(sample_rate, dtype=np.int64),
            })
            probability = float(np.asarray(output).reshape(-1)[0])
            probabilities.append(probability)
            probability_rows.append({"t": index / sample_rate,
                                     "end": (index + count) / sample_rate,
                                     "speech_probability": probability})
            context = model_input[:, -64:].copy()
        offset = first / sample_rate
        speech.extend([[start + offset, end + offset] for start, end in
                       _speech_from_probabilities(probabilities, last - first, sample_rate)])
    return speech, probability_rows, provenance


def measure_pitch_rms(waveform, sample_rate: int, valid_intervals):
    """Praat autocorrelation F0 and linear, uncalibrated waveform RMS.

    Rows describe 10 ms source-time cells. F0 is sampled at the cell center;
    undefined/unvoiced pitch remains null. Gaps never become acoustic silence.
    """
    import numpy as np
    import parselmouth
    rows = []
    pitch_failures = []
    for first, last in _sample_ranges(valid_intervals, sample_rate, len(waveform)):
        sound = parselmouth.Sound(np.asarray(waveform[first:last], dtype=np.float64), sampling_frequency=sample_rate)
        duration = (last - first) / sample_rate
        pitch = None
        if duration >= 3.0 / PITCH_FLOOR:
            try:
                pitch = sound.to_pitch_ac(time_step=PITCH_STEP, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
            except parselmouth.PraatError as exc:
                pitch_failures.append({"start": first / sample_rate, "end": last / sample_rate,
                                       "error": str(exc)})
        offset = first / sample_rate
        for frame in range(int(math.ceil(duration / PITCH_STEP - 1e-9))):
            start = frame * PITCH_STEP
            end = min(duration, (frame + 1) * PITCH_STEP)
            center = (start + end) / 2
            value = float(pitch.get_value_at_time(center)) if pitch is not None else float("nan")
            voiced = math.isfinite(value) and value > 0
            rms = float(sound.get_root_mean_square(from_time=start, to_time=end))
            rows.append({"t": offset + start, "end": offset + end,
                         "f0_hz": value if voiced else None,
                         "rms": rms if math.isfinite(rms) else None,
                         "voiced": bool(voiced)})
    return rows, {
        "engine": "Praat via Parselmouth", "parselmouth_version": parselmouth.__version__,
        "praat_version": parselmouth.PRAAT_VERSION, "pitch_method": "autocorrelation",
        "pitch_floor_hz": PITCH_FLOOR, "pitch_ceiling_hz": PITCH_CEILING,
        "row_step_s": PITCH_STEP, "rms_units": "linear full-scale amplitude, not calibrated SPL",
        "voiced_definition": "finite positive Praat F0; intersect with detected speech for speech-only features",
        "pitch_failures": pitch_failures,
    }


@lru_cache(maxsize=1)
def _load_whisper(model_name: str, model_dir: str):
    if model_name not in ENGLISH_MODELS:
        raise ValueError(f"Use an official English model: {sorted(ENGLISH_MODELS)}")
    from faster_whisper import WhisperModel
    from faster_whisper.utils import download_model
    from huggingface_hub.errors import LocalEntryNotFoundError
    cache_dir = str(Path(model_dir) / "faster-whisper")
    try:
        downloaded = Path(download_model(model_name, cache_dir=cache_dir, local_files_only=True))
    except LocalEntryNotFoundError:
        # A cached model must remain usable without an HTTP metadata check.
        # Only an actual cache miss permits the official model download.
        downloaded = Path(download_model(model_name, cache_dir=cache_dir, local_files_only=False))
    model = WhisperModel(str(downloaded), device="cpu", compute_type="int8",
                         cpu_threads=min(4, os.cpu_count() or 1), num_workers=1)
    artifacts = {str(path.relative_to(downloaded)): _file_hash(path)
                 for path in sorted(downloaded.rglob("*")) if path.is_file() and ".cache" not in path.parts}
    return model, {
        "engine": "faster-whisper", "version": _version("faster-whisper"),
        "ctranslate2_version": _version("ctranslate2"), "model": model_name,
        "source_url": f"https://huggingface.co/Systran/faster-whisper-{model_name}",
        "snapshot_revision": downloaded.name if downloaded.parent.name == "snapshots" else None,
        "model_artifact_sha256": artifacts, "device": "cpu", "compute_type": "int8",
        "language": "en", "word_timestamps": True, "condition_on_previous_text": False,
        "beam_size": 5, "temperature": 0, "suppress_blank": False,
        "asr_context_padding_s": 0.2,
    }


def transcribe_draft(waveform, sample_rate: int, valid_intervals, speech_intervals,
                     model_dir: Path, model_name: str):
    """Preserve draft text and word timings; never claim verbatim correctness."""
    model, provenance = _load_whisper(model_name, str(model_dir.resolve()))
    words, segments, untimed_words = [], [], []
    for first, last in _sample_ranges(valid_intervals, sample_rate, len(waveform)):
        offset, duration = first / sample_rate, (last - first) / sample_rate
        # Context padding applies only to ASR decoding, never to the VAD timeline.
        clips = _normalize_intervals(
            [[max(0, start - offset - 0.2), min(duration, end - offset + 0.2)]
             for start, end in speech_intervals if end > offset and start < offset + duration], duration)
        if not clips:
            continue
        clip_timestamps = [point for interval in clips for point in interval]
        iterator, _info = model.transcribe(
            waveform[first:last], language="en", task="transcribe", word_timestamps=True,
            vad_filter=False, clip_timestamps=clip_timestamps, condition_on_previous_text=False,
            beam_size=5, temperature=0, suppress_blank=False, suppress_tokens=[],
        )
        for segment in iterator:
            segments.append({"start": offset + float(segment.start),
                             "end": offset + float(segment.end), "text": segment.text,
                             "avg_logprob": float(segment.avg_logprob),
                             "no_speech_probability": float(segment.no_speech_prob)})
            for word in segment.words or []:
                start, end = float(word.start), float(word.end)
                probability = float(word.probability)
                row = {"start": offset + start, "end": offset + end,
                       "word": word.word, "probability": probability if math.isfinite(probability) else None}
                if (not math.isfinite(start) or not math.isfinite(end) or
                        start < -1e-6 or end > duration + 1e-6 or end <= start):
                    # Keep the exact draft word in a separate unresolved track.
                    row["start"] = offset + start if math.isfinite(start) else None
                    row["end"] = offset + end if math.isfinite(end) else None
                    untimed_words.append(row)
                else:
                    row["start"], row["end"] = max(offset, row["start"]), min(offset + duration, row["end"])
                    words.append(row)
    return words, segments, untimed_words, provenance


def extract_audio(media_path: Path, output_dir: Path, model_dir: Path, *, asr: bool = True,
                  whisper_model: str = "small.en", max_seconds: float | None = None) -> dict:
    """Extract local audio artifacts with explicit statuses and source-time masks.

    A failed component is reported as unavailable, not silently replaced by
    zeros or a proxy. A successful inference run still needs human validation.
    """
    from .common import write_jsonl
    from .media import read_audio
    import numpy as np

    media_path, output_dir, model_dir = Path(media_path), Path(output_dir), Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pitch_file, words_file = output_dir / "pitch_rms.jsonl.gz", output_dir / "words_draft.jsonl.gz"
    probability_file = output_dir / "vad_probabilities.jsonl.gz"
    segments_file = output_dir / "transcript_segments_draft.jsonl.gz"
    untimed_file, text_file = output_dir / "words_untimed_draft.jsonl.gz", output_dir / "transcript_draft.txt"
    warnings = [
        "Audio contains all recorded sources. Human source-time response-region masks must exclude spoken prompts, background voices and technical gaps.",
        "ASR is an English draft and can omit fillers, partial words and repetitions or hallucinate text. Word probabilities are not accuracy guarantees.",
    ]
    result = {
        "status": "unavailable", "vad_status": "not_run", "pitch_status": "not_run",
        "asr_status": "not_run" if asr else "disabled", "speech_intervals": [], "valid_intervals": [],
        "pitch_file": str(pitch_file), "words_file": str(words_file),
        "vad_probabilities_file": str(probability_file), "transcript_segments_file": str(segments_file),
        "untimed_words_file": str(untimed_file), "transcript_file": str(text_file),
        "metadata": {"sample_rate": SAMPLE_RATE, "source_time": "seconds from media container origin; gaps excluded by valid_intervals",
                     "asr_corrected": False, "max_seconds": max_seconds}, "warnings": warnings,
    }
    # Initialize artifacts so a failed/deferred component never leaves stale data.
    for path in (pitch_file, words_file, probability_file, segments_file, untimed_file):
        write_jsonl(path, [])
    text_file.write_text("", encoding="utf-8")
    try:
        waveform, sample_rate, valid = read_audio(media_path, sample_rate=SAMPLE_RATE, max_seconds=max_seconds)
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim != 1 or sample_rate != SAMPLE_RATE or not np.isfinite(waveform).all():
            raise ValueError("read_audio must return finite 16000 Hz mono source-clock samples")
    except Exception as exc:
        result["warnings"].append(f"Audio decode unavailable: {type(exc).__name__}: {exc}")
        return result
    duration = len(waveform) / sample_rate
    valid = _normalize_intervals(valid, duration)
    result["valid_intervals"] = valid
    result["metadata"].update({"duration_s": duration, "valid_audio_s": sum(end - start for start, end in valid),
                                "sample_count": len(waveform)})
    if not valid:
        result["warnings"].append("No valid decoded audio exposure")
        return result
    result["status"] = "partial"
    try:
        speech, probabilities, provenance = detect_speech(waveform, sample_rate, valid, model_dir)
        result["speech_intervals"], result["vad_status"] = speech, "complete"
        result["metadata"]["vad"] = provenance
        result["metadata"]["detected_speech_s"] = sum(end - start for start, end in speech)
        write_jsonl(probability_file, probabilities)
    except Exception as exc:
        result["vad_status"] = "unavailable"
        result["warnings"].append(f"Silero unavailable: {type(exc).__name__}: {exc}")
    try:
        rows, provenance = measure_pitch_rms(waveform, sample_rate, valid)
        result["pitch_status"] = "partial" if provenance["pitch_failures"] else "complete"
        result["metadata"]["pitch_rms"] = provenance
        write_jsonl(pitch_file, rows)
    except Exception as exc:
        result["pitch_status"] = "unavailable"
        result["warnings"].append(f"Praat unavailable: {type(exc).__name__}: {exc}")
    if asr:
        if result["vad_status"] != "complete":
            result["asr_status"] = "blocked_vad_unavailable"
        elif result["metadata"].get("detected_speech_s", 0) < 0.5:
            result["asr_status"] = "insufficient_speech"
        else:
            try:
                words, segments, untimed, provenance = transcribe_draft(
                    waveform, sample_rate, valid, result["speech_intervals"], model_dir, whisper_model)
                write_jsonl(words_file, words)
                write_jsonl(segments_file, segments)
                write_jsonl(untimed_file, untimed)
                text_file.write_text("".join(segment["text"] for segment in segments).strip() + "\n", encoding="utf-8")
                result["metadata"]["asr"] = provenance
                result["metadata"].update({"timed_word_count": len(words), "untimed_word_count": len(untimed)})
                result["asr_status"] = ("complete_with_untimed_words" if untimed else "complete") if words else "unusable_timing_or_empty"
            except Exception as exc:
                result["asr_status"] = "unavailable"
                result["warnings"].append(f"Whisper unavailable: {type(exc).__name__}: {exc}")
    if (result["vad_status"] == "complete" and result["pitch_status"] == "complete" and
            result["asr_status"] in {"disabled", "complete", "complete_with_untimed_words", "insufficient_speech"}):
        result["status"] = "complete"
    return result
