"""Deterministic response-region selection with retained source-time evidence."""
from __future__ import annotations

from difflib import SequenceMatcher
import math
from pathlib import Path
import re

from .common import read_jsonl

TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
RULE_VERSION = "prompt-admission-v1"


def _tokens(text):
    return TOKEN.findall(str(text).casefold().replace("’", "'"))


def select_regions(audio_result, duration_seconds, context=None):
    """Exclude a strongly matched initial spoken prompt, otherwise preserve all.

    This does not invent a speaker identity or detect silent prompt reading.
    Full raw tracks always precede admission and are retained by the pipeline.
    """
    if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, (int, float)) or not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("A positive finite source duration is required")
    context = context or {}
    result = {"status": "complete", "rule_version": RULE_VERSION, "regions": [[0.0, float(duration_seconds)]],
              "selection": "full_recording", "automated": True, "independent_review": False,
              "excluded_intervals": [], "prompt_match": None,
              "rules": {"initial_search_seconds": 60, "minimum_prompt_tokens": 6,
                        "minimum_matching_prompt_fraction": .8, "minimum_match_density": .65,
                        "post_prompt_margin_seconds": .15},
              "limitations": ["Speech-source identity and silent prompt reading are not established by ASR.",
                              "Automatic prompt alignment is an operational exclusion, not a human-certified response mask."]}
    prompt = _tokens(context.get("prompt", ""))
    path = audio_result.get("words_file")
    if len(prompt) < 6 or audio_result.get("asr_status") != "complete" or not path or not Path(path).is_file():
        result["reason"] = "no_usable_known_prompt_alignment; all recording evidence retained"
        return result
    words, owners = [], []
    for word in read_jsonl(path):
        a, b = word.get("start"), word.get("end")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (a, b)) or b <= a or a < 0 or b > min(duration_seconds, 60):
            continue
        for token in _tokens(word.get("word", "")):
            words.append(token)
            owners.append([float(a), float(b)])
    blocks = [block for block in SequenceMatcher(None, prompt, words, autojunk=False).get_matching_blocks() if block.size]
    matched = sum(block.size for block in blocks)
    if not blocks:
        result["reason"] = "known_prompt_not_recognized; all recording evidence retained"
        return result
    first, last = min(b.b for b in blocks), max(b.b + b.size - 1 for b in blocks)
    coverage, density = matched / len(prompt), matched / (last - first + 1)
    result["prompt_match"] = {"prompt_token_fraction": coverage, "source_token_density": density,
                              "start": owners[first][0], "end": owners[last][1], "matched_tokens": matched}
    if coverage >= .8 and density >= .65 and owners[first][0] <= 15:
        end = min(duration_seconds, owners[last][1] + .15)
        result.update(selection="after_automatically_matched_initial_prompt", regions=[[end, float(duration_seconds)]] if end < duration_seconds else [],
                      excluded_intervals=[[0.0, end]], reason="strong_known_prompt_ASR_match")
    else:
        result["reason"] = "prompt_match_below_frozen_threshold; all recording evidence retained"
    return result
