"""FE04–FE08/FE18 measurements from saved source-clock ASR/VAD/acoustics.

No models run here. Lexical, restart, repair and prolongation outputs are draft
observable candidates, never inferred private cognition or verified phonetics.
Qualification is a channel/opportunity decision, separate from event presence.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from .common import read_jsonl, sha256, write_json, write_jsonl
from .features import TOKEN_PATTERN
from .intervals import duration, intersect, normalize_regions, union, windows as grid_windows

RULE_VERSION = "research-speech-v1.1"
MIN_SOURCE_FRACTION = .8
MIN_PAUSE = .2
MAX_SEQUENCE_GAP = 2.0
MIN_PITCH_EXPOSURE = .5
MIN_RATIO_TOKENS = 5
FILLERS = frozenset({"uh", "um", "er", "erm", "hmm", "hm"})
PREFIXES = (
    "let me think", "let me see", "i think", "i guess", "i'm not sure", "i am not sure",
)
LEXICONS = {
    "repair": ("what i mean", "let me rephrase", "i mean", "or rather", "no wait", "sorry"),
    "tentative": ("i think", "i guess", "i suppose", "i'm not sure", "i am not sure", "maybe", "perhaps", "probably"),
    "committed": ("i know", "i'm certain", "i am certain", "definitely", "certainly"),
    "conditional": ("if", "unless", "assuming that", "provided that"),
    "metadiscursive": ("let me think", "let me see", "let me work this out", "in other words", "first of all", "as i said"),
}
FEATURE_DEFINITIONS = {}


def _define(name, family, definition, unit, gate):
    FEATURE_DEFINITIONS[name] = {"family": family, "definition": definition, "unit": unit,
                                 "qualifying_rule": gate, "status": "draft_measurement"}


for name, family, definition, unit, gate in (
    ("silent_pause_count", "FE05", "Observed fully bookended VAD gaps >=0.2s, assigned by onset.", "count", "complete VAD; >=80% valid source audio"),
    ("silent_pause_rate_per_valid_minute", "FE05", "Pause onsets / valid source minutes; zero is no observed candidate.", "count/min", "complete VAD; >=80% valid source audio"),
    ("silent_pause_fraction", "FE05", "Overlap of fully observed internal pauses / valid audio duration.", "fraction", "complete VAD; >=80% valid source audio"),
    ("silent_pause_duration_median_s", "FE05", "Median duration of full pause events with onset in window.", "s", "VAD prerequisite and >=1 complete internal pause"),
    ("silent_pause_duration_p90_s", "FE05", "Nearest-rank interpolated 90th percentile of full pause durations.", "s", "VAD prerequisite and >=1 complete internal pause"),
    ("pause_sentence_boundary_candidate_fraction", "FE05", "Fraction of text-assessable pauses after ASR .!? punctuation; punctuation is draft.", "fraction", "VAD+complete English timed ASR and >=1 text-assessable pause"),
    ("pause_within_sentence_candidate_count", "FE05", "Pause onsets with neighboring words but no ASR sentence/clause punctuation.", "count", "VAD+complete English timed ASR; >=5 words"),
    ("pause_per_100_asr_sentence_boundaries", "FE05", "Observed sentence-boundary pause count /100 ASR .!? word boundaries.", "count/100 boundaries", "VAD+ASR prerequisite and >=1 eligible ASR sentence boundary"),
    ("filled_pause_count", "FE06", "Recognized uh/um/er/erm/hmm/hm tokens; not exhaustive acoustic filler annotation.", "count", "complete English timed ASR; >=80% valid source audio"),
    ("filled_pause_per_100_tokens", "FE06", "Draft filler tokens /100 recognized tokens.", "count/100 tokens", "ASR prerequisite and >=5 tokens"),
    ("filled_pause_duration_median_s", "FE06", "ASR alignment duration of filler tokens, not phone duration.", "s", "ASR prerequisite and >=1 filler"),
    ("filled_pause_preceding_silence_median_s", "FE06", "VAD silence immediately preceding a filler near a VAD onset (<=0.2s).", "s", "ASR+VAD prerequisite and >=1 uncensored flanking-silence opportunity"),
    ("filled_pause_following_silence_median_s", "FE06", "VAD silence after a filler near a VAD offset (<=0.2s).", "s", "ASR+VAD prerequisite and >=1 uncensored flanking-silence opportunity"),
    ("immediate_repetition_count", "FE07", "Exact adjacent repeated token, longest matching repeated span first.", "count", "complete English timed ASR; >=80% valid source audio"),
    ("phrase_repetition_count", "FE07", "Exact adjacent repeated 2..5-token phrase, longest-first.", "count", "complete English timed ASR; >=80% valid source audio"),
    ("repetition_per_100_tokens", "FE07", "Token/phrase repeat episodes /100 recognized tokens; deliberate emphasis remains possible.", "count/100 tokens", "ASR prerequisite and >=5 tokens"),
    ("restart_candidate_count", "FE07", "Written cutoff+prefix continuation, or retraced prefix across a filler; not verified syntax.", "count", "complete English timed ASR; >=80% valid source audio"),
    ("repair_cue_candidate_count", "FE07", "Bounded edit-term phrases with context; no inference that a repair actually occurred.", "count", "complete English timed ASR; >=80% valid source audio"),
    ("repair_resumption_gap_median_s", "FE04", "Time from repair cue end to next observed lexical token in same contiguous span.", "s", "ASR prerequisite and >=1 repair cue with observed following token"),
    ("prolongation_acoustic_candidate_count", "FE07", "Long aligned word with >=0.4s contiguous stable speech voicing; not phonetic truth.", "count", "ASR+acoustic prerequisite and >=0.5s speech-voiced exposure"),
    ("prolongation_acoustic_candidate_duration_median_s", "FE07", "Duration of stable-voicing run within candidate long word.", "s", "ASR+acoustic prerequisite and >=1 candidate"),
    ("tentative_phrase_candidate_count", "FE08", "Longest-first English tentative lexical phrases, without semantic stance verification.", "count", "complete English timed ASR; >=80% valid source audio"),
    ("committed_phrase_candidate_count", "FE08", "Longest-first English commitment lexical phrases, without semantic stance verification.", "count", "complete English timed ASR; >=80% valid source audio"),
    ("conditional_phrase_candidate_count", "FE08", "English conditional lexical forms, not validated reasoning clauses.", "count", "complete English timed ASR; >=80% valid source audio"),
    ("metadiscursive_phrase_candidate_count", "FE08", "Explicit metadiscursive phrases; quoted/prompt/rhetorical use remains possible.", "count", "complete English timed ASR; >=80% valid source audio"),
    ("epistemic_phrases_per_100_tokens", "FE08", "Tentative+committed+conditional+metadiscursive phrase hits /100 tokens.", "count/100 tokens", "ASR prerequisite and >=5 tokens"),
    ("first_vocalization_from_region_start_s", "FE04", "Observed VAD onset minus region start; not exact prompt offset or thought duration.", "s", "VAD prerequisite; region-start-to-onset fully valid; no left-clipped ongoing speech; onset in window"),
    ("first_recognized_token_from_region_start_s", "FE04", "First aligned ASR token minus region start, when entire latency interval is observed.", "s", "ASR prerequisite; contiguous observed latency and event onset in window"),
    ("heuristic_content_token_from_region_start_s", "FE04", "First token after frozen filler/discourse prefixes; NOT a substantive-answer onset.", "s", "ASR prerequisite; contiguous observed latency and event onset in window"),
    ("matched_prompt_to_vocalization_s", "FE04", "First new VAD run after automatically matched prompt end; excludes prompt-spanning run.", "s", "complete VAD+accepted prompt match; entire intervening source audio valid; event onset in window"),
    ("matched_prompt_to_first_token_s", "FE04", "First observed post-prompt ASR token minus matched prompt end.", "s", "complete English ASR+accepted prompt match; valid source latency; event onset in window"),
    ("substantive_answer_onset_s", "FE04", "Unavailable without independently specified semantic answer reference.", "s", "independent semantic answer annotation (not supplied by current ASR)"),
    ("self_directed_talk_count", "FE08", "Unavailable without contextual addressee/action reference; lexical self-reference is insufficient.", "count", "independent addressee/function reference (not supplied)"),
    ("f0_speech_median_hz", "FE18", "Median finite positive F0 in detected speech.", "Hz", ">=80% source+acoustic coverage; >=0.5s speech-voiced exposure"),
    ("f0_speech_iqr_semitones", "FE18", "IQR of12log2(F0/1Hz) in speech; not cycle jitter.", "semitones", ">=80% source+acoustic coverage; >=0.5s speech-voiced exposure"),
    ("f0_speech_range_semitones", "FE18", "Range of12log2(F0/1Hz) in speech.", "semitones", ">=80% source+acoustic coverage; >=0.5s speech-voiced exposure"),
    ("f0_contiguous_slope_median_st_per_s", "FE18", "Median OLS slope across individual contiguous voiced runs >=0.2s; no gap-bridging regression.", "semitones/s", "pitch prerequisite and >=1 contiguous >=0.2s voiced run"),
    ("speech_rms_dbfs_median", "FE18", "Median20log10(RMS) in VAD speech; uncalibrated full-scale level, not SPL.", "dBFS", ">=80% source+acoustic coverage; >=0.5s finite RMS in speech"),
    ("speech_rms_dbfs_range", "FE18", "Within-window speech full-scale-level range; not cycle shimmer.", "dBFS", ">=80% source+acoustic coverage; >=0.5s finite RMS in speech"),
    ("recognized_tokens_per_speech_second", "FE18", "Timed ASR token midpoints in VAD speech / detected-speech seconds; not phonetic articulation rate.", "tokens/s", "ASR+VAD prerequisite and >=0.5s speech opportunity"),
    ("aligned_word_duration_median_s", "FE18", "Median full ASR word interval assigned by midpoint, not true phoneme duration.", "s", "ASR prerequisite and >=1 full timed word"),
):
    _define(name, family, definition, unit, gate)

for _definition in FEATURE_DEFINITIONS.values():
    _definition["qualifying_rule"] = _definition["qualifying_rule"].replace(
        "complete English timed ASR", "successfully completed English timed ASR outside timing-uncertain segments").replace(
        "complete English ASR", "successfully completed English ASR outside timing-uncertain segments")


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _percentile(values, p):
    values = sorted(values)
    if not values: return None
    x = (len(values)-1)*p
    i = int(x)
    return values[i] + (values[min(i+1, len(values)-1)]-values[i])*(x-i)


def _owner(a, b, spans):
    return next((i for i,(s,e) in enumerate(spans) if a >= s-1e-7 and b <= e+1e-7), None)


def _observed(a, b, valid):
    return b >= a and duration(intersect([[a,b]], valid)) >= b-a-1e-6


def _read_component(component, key, warnings, *, word=False):
    path = component.get(key)
    if not path:
        warnings.append(f"Missing saved {key}")
        return [], None
    rows = []
    try:
        previous = -math.inf
        for raw in read_jsonl(path):
            a,b = raw.get("start" if word else "t"),raw.get("end")
            if not _finite(a) or not _finite(b) or a < 0 or b <= a or a < previous-1e-6:
                raise ValueError("malformed/nonmonotonic source-time row")
            previous = a
            rows.append(raw)
        return rows, {"path": str(Path(path).resolve()), "sha256": sha256(path), "rows": len(rows)}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        warnings.append(f"Saved {key} unavailable: {type(exc).__name__}: {exc}")
        return [], None


def _subtract(spans, omitted):
    """Keep source coordinates and explicit breaks around uncertain ASR spans."""
    result = []
    for a,b in union(spans):
        cursor = a
        for s,e in union(omitted):
            if e <= cursor or s >= b:continue
            if s > cursor:result.append([cursor,min(s,b)])
            cursor = max(cursor,e)
            if cursor >= b:break
        if cursor < b:result.append([cursor,b])
    return result


def _asr_uncertainty(audio, warnings):
    """Use ASR segments as conservative uncertainty bounds, never word timing.

    The original unresolved word is retained exactly in a separate output. An
    anchor shared by segment boundaries masks ALL containing segments. Missing,
    reversed, negative or uncontained anchors cause a global ASR abstention.
    """
    path = audio.get("untimed_words_file")
    raw, proof, reasons = [], None, []
    expected = audio.get("asr_status") == "complete_with_untimed_words" or bool(audio.get("metadata",{}).get("untimed_word_count"))
    if path:
        try:
            raw = list(read_jsonl(path))
            proof = {"path":str(Path(path).resolve()),"sha256":sha256(path),"rows":len(raw)}
        except (OSError,ValueError,TypeError) as exc:
            reasons.append("untimed_words_artifact_unreadable")
            warnings.append(f"Untimed ASR words unavailable: {type(exc).__name__}: {exc}")
    elif expected:
        reasons.append("untimed_words_artifact_missing")
    if expected and not raw:reasons.append("source_reports_untimed_words_without_readable_records")
    segments, segment_proof = ([],None)
    if raw:
        segments,segment_proof = _read_component(audio,"transcript_segments_file",warnings,word=True)
        if not segment_proof or not segments:reasons.append("ASR_segments_unavailable_for_localization")
    spans, records = [], []
    for index,word in enumerate(raw):
        a,b = (word.get("start"),word.get("end")) if isinstance(word,dict) else (None,None)
        anchors_ok = _finite(a) and _finite(b) and a >= 0 and b >= a
        containing = [[s["start"],s["end"]] for s in segments if anchors_ok and s["start"] <= a+1e-7 and b <= s["end"]+1e-7]
        reason = None if containing else "untimed_word_anchor_unknown_or_not_contained_in_saved_ASR_segment"
        if reason:reasons.append(reason)
        spans.extend(containing)
        records.append({"untimed_word_index":index,"raw_untimed_word":word,
                        "localization_status":"localized_segment" if containing else "requires_global_ASR_mask",
                        "containing_segment_intervals":containing,"reason":reason,
                        "word_timing_imputed":False})
    global_mask = bool(reasons)
    metadata = {"localization_status":"global_ASR_mask" if global_mask else "localized_segments" if raw else "no_untimed_words",
                "global_mask":global_mask,"reasons":sorted(set(reasons)),"untimed_word_count":len(raw),
                "localized_word_count":sum(bool(r["containing_segment_intervals"]) for r in records),
                "uncertain_segment_intervals":union(spans),"timing_imputed":False,
                "policy":"Any overlap with a containing ASR segment masks all ASR-dependent window features; unknown localization masks ASR globally. Physical VAD/acoustic features retain their own gates."}
    if raw or global_mask:warnings.append("Untimed ASR words preserved without invented timing; "+metadata["localization_status"])
    return metadata,records,proof,segment_proof


def _tokens(raw, valid, regions):
    output = []; dropped = 0
    for index,word in enumerate(raw):
        a,b = float(word["start"]),float(word["end"])
        owner, span = _owner(a,b,regions),_owner(a,b,valid)
        if owner is None or span is None:
            if any(a<e and b>s for s,e in regions): dropped += 1
            continue
        text = str(word.get("word", "")).replace("’", "'")
        parts = TOKEN_PATTERN.findall(text.casefold())
        for part_index,part in enumerate(parts):
            output.append({"start":a,"end":b,"word":text,"token":part,"raw_word_index":index,
                           "part_index":part_index,"probability":word.get("probability"),
                           "region_index":owner,"audio_span":span,
                           "sentence_end_candidate":part_index==len(parts)-1 and bool(re.search(r"[.!?][\"')]*\s*$",text)),
                           "clause_end_candidate":part_index==len(parts)-1 and bool(re.search(r"[,;:][\"')]*\s*$",text)),
                           "cutoff_rendered":bool(re.search(r"[A-Za-z][\-—–]\s*$",text))})
    return output,dropped


def _groups(tokens):
    groups=[]
    for token in tokens:
        if (not groups or token["region_index"]!=groups[-1][-1]["region_index"] or
            token["audio_span"]!=groups[-1][-1]["audio_span"] or
            token["start"]-groups[-1][-1]["end"]>MAX_SEQUENCE_GAP): groups.append([])
        groups[-1].append(token)
    return groups


def _context(event, tokens):
    before = [t for t in tokens if t["end"] <= event["start"]+1e-6 and
              t["region_index"]==event["region_index"] and t["audio_span"]==event.get("audio_span")]
    after = [t for t in tokens if t["start"] >= event["end"]-1e-6 and
             t["region_index"]==event["region_index"] and t["audio_span"]==event.get("audio_span")]
    before,after = before[-5:],after[:5]
    event.update(context_before=" ".join(t["token"] for t in before), context_after=" ".join(t["token"] for t in after))
    previous = before[-1] if before else None
    following = after[0] if after else None
    if previous is None:
        position = "no_preceding_timed_word"
    elif previous["sentence_end_candidate"]:
        position = "asr_sentence_boundary_candidate"
    elif previous["clause_end_candidate"]:
        position = "asr_clause_punctuation_candidate"
    else:
        position = "within_asr_sentence_candidate" if following else "no_following_timed_word"
    event["position_candidate"] = position
    event["position_evidence"] = "ASR punctuation/neighbors; not independently measured syntax or intonation"
    event["preceding_raw_word_index"] = previous["raw_word_index"] if previous else None
    event["position_anchor_time"] = (previous["start"]+previous["end"])/2 if previous else None
    return previous,following


def _event(kind, seq, **extra):
    return {"type":kind,"start":seq[0]["start"],"end":seq[-1]["end"],
            "region_index":seq[0]["region_index"],"audio_span":seq[0]["audio_span"],
            "text":" ".join(t["token"] for t in seq),"raw_word_indices":sorted({t["raw_word_index"] for t in seq}),
            "status":"draft_candidate","evidence":"saved timed ASR; wording/alignment/function unverified",**extra}


def _flanks(token, speech, valid, region):
    # A gap is silence only when VAD supplies both bounding runs and source is valid.
    index = next((i for i,(a,b) in enumerate(speech) if a-.2 <= token["start"] and token["end"] <= b+.2), None)
    if index is None: return None,None
    a,b = speech[index];before=after=0.0
    if abs(token["start"]-a) <= .2:
        before = a-speech[index-1][1] if index and speech[index-1][1]>=region[0] and _observed(speech[index-1][1],a,valid) else None
    if abs(token["end"]-b) <= .2:
        after = speech[index+1][0]-b if index+1<len(speech) and speech[index+1][0]<=region[1] and _observed(b,speech[index+1][0],valid) else None
    return before,after


def _lexical_events(tokens, speech, valid, regions):
    events=[]
    for group in _groups(tokens):
        for token in group:
            if token["token"] in FILLERS:
                before,after=_flanks(token,speech,valid,regions[token["region_index"]])
                events.append(_event("filled_pause_candidate",[token],filler_type=token["token"],
                                     aligned_duration_s=token["end"]-token["start"],
                                     preceding_silence_s=before,following_silence_s=after))
        i=1
        while i<len(group):
            n=next((n for n in range(min(5,i,len(group)-i),0,-1)
                    if [t["token"] for t in group[i-n:i]]==[t["token"] for t in group[i:i+n]]),None)
            if n:
                events.append(_event("immediate_repetition_candidate" if n==1 else "phrase_repetition_candidate",
                                     group[i-n:i+n],repeat_onset=group[i]["start"],repeated_tokens=n))
                i+=n
            else:i+=1
        for kind, phrases in LEXICONS.items():
            phrases=sorted((p.split() for p in phrases),key=lambda p:(-len(p),p));i=0
            while i<len(group):
                match=next((p for p in phrases if [t["token"] for t in group[i:i+len(p)]]==p),None)
                if match:
                    seq=group[i:i+len(match)]
                    event=_event("repair_cue_candidate" if kind=="repair" else kind+"_phrase_candidate",seq,matched_phrase=" ".join(match))
                    # For repairs, the next lexical item is an observable resumption,
                    # not proof that a semantic repair was completed.
                    j=i+len(match)
                    while j<len(group) and group[j]["token"] in FILLERS:j+=1
                    event["resumption_start"] = group[j]["start"] if j<len(group) else None
                    event["resumption_gap_s"] = max(0.,group[j]["start"]-seq[-1]["end"]) if j<len(group) else None
                    events.append(event);i+=len(match)
                else:i+=1
        for a,b in zip(group,group[1:]):
            if a["cutoff_rendered"] and b["token"].startswith(a["token"]) and len(b["token"])>len(a["token"]):
                events.append(_event("restart_candidate",[a,b],restart_rule="rendered_cutoff_prefix_continuation"))
        # A filled hesitation followed by a recently used prefix is a retracing
        # candidate, kept separate from exact adjacent repetition.
        for j,t in enumerate(group):
            if t["token"] not in FILLERS or j+2>=len(group):continue
            k=j+1
            while k<len(group) and group[k]["token"] in FILLERS:k+=1
            if k+1>=len(group):continue
            previous=next((i for i in range(j-1,max(-1,j-7),-1)
                           if group[i]["token"]==group[k]["token"] and not any(x["sentence_end_candidate"] for x in group[i:j])),None)
            if previous is not None:
                events.append(_event("restart_candidate",group[previous:k+2],restart_rule="prefix_retracing_across_filler",
                                     restart_onset=group[k]["start"],interpretation="draft retracing; not verified abandoned construction"))
    for event in events:_context(event,tokens)
    return events


def _voiced_runs(rows):
    runs=[];active=[]
    for row in rows:
        good=row.get("speech_voiced") is True and _finite(row.get("f0_hz")) and row["f0_hz"]>0
        if not good or (active and (abs(row["t"]-active[-1]["end"])>1e-5 or row.get("region_index")!=active[-1].get("region_index"))):
            if active:runs.append(active)
            active=[]
        if good:active.append(row)
    if active:runs.append(active)
    return runs


def _slope(rows):
    if len(rows)<3 or rows[-1]["end"]-rows[0]["t"]<.2-1e-6:return None
    t=[(r["t"]+r["end"])/2 for r in rows]; y=[12*math.log2(r["f0_hz"]) for r in rows]
    mt=sum(t)/len(t);my=sum(y)/len(y);den=sum((x-mt)**2 for x in t)
    return sum((x-mt)*(v-my) for x,v in zip(t,y))/den if den else None


def _prolongations(tokens, acoustic):
    events=[]
    for token in tokens:
        if token["part_index"] or token["end"]-token["start"]<.5:continue
        rows=[r for r in acoustic if r["t"]>=token["start"]-1e-7 and r["end"]<=token["end"]+1e-7]
        runs=[run for run in _voiced_runs(rows) if run[-1]["end"]-run[0]["t"]>=.4-1e-6]
        for run in runs:
            pitch=[12*math.log2(r["f0_hz"]) for r in run]
            rms=[r["rms"] for r in run if _finite(r.get("rms")) and r["rms"]>0]
            if len(rms)<.8*len(run):continue
            mean=sum(rms)/len(rms);cv=math.sqrt(sum((v-mean)**2 for v in rms)/len(rms))/mean
            iqr=_percentile(pitch,.75)-_percentile(pitch,.25)
            if iqr<=1.5 and cv<=.5:
                event=_event("prolongation_acoustic_candidate",[token],voiced_start=run[0]["t"],voiced_end=run[-1]["end"],
                             duration_s=run[-1]["end"]-run[0]["t"],f0_iqr_semitones=iqr,rms_cv=cv,
                             interpretation="long aligned word with stable voicing; no independent phone segmentation or prolongation judgment")
                _context(event,tokens);events.append(event)
    return events


def _latencies(receipt, tokens, raw_speech, valid, regions, *, asr_valid=None):
    asr_valid = valid if asr_valid is None else asr_valid
    events=[]
    for i,(a,b) in enumerate(regions):
        regional=[t for t in tokens if t["region_index"]==i]
        runs=[(s,e) for s,e in raw_speech if a<=s<b]
        ongoing=any(s<a<e for s,e in raw_speech)
        if runs and not ongoing and _observed(a,runs[0][0],valid):
            events.append({"type":"first_vocalization_from_region_start","start":runs[0][0],"end":runs[0][0],"region_index":i,
                           "latency_s":runs[0][0]-a,"reference_time":a,"status":"draft_measurement","evidence":"new VAD onset; boundary is region start, not exact prompt offset"})
        if regional and _observed(a,regional[0]["start"],asr_valid):
            for kind,index in [("first_recognized_token_from_region_start",0)]:
                events.append({"type":kind,"start":regional[index]["start"],"end":regional[index]["start"],"region_index":i,
                               "latency_s":regional[index]["start"]-a,"reference_time":a,"status":"draft_candidate","evidence":"timed ASR; region boundary is not semantic response onset"})
            index=0
            while index<len(regional):
                if regional[index]["token"] in FILLERS|{"well","so","okay","ok","right","yes","yeah"}:index+=1;continue
                p=next((p.split() for p in PREFIXES if [t["token"] for t in regional[index:index+len(p.split())]]==p.split()),None)
                if p:index+=len(p);continue
                break
            if index<len(regional) and _observed(a,regional[index]["start"],asr_valid):
                events.append({"type":"heuristic_content_token_from_region_start","start":regional[index]["start"],"end":regional[index]["start"],
                               "region_index":i,"latency_s":regional[index]["start"]-a,"reference_time":a,
                               "status":"draft_candidate","evidence":"frozen prefix-skipping heuristic; NOT substantive-answer onset"})
    admission=receipt.get("admission",{})
    prompt=admission.get("prompt_match") or {}
    offset=prompt.get("end")
    if admission.get("selection")=="after_automatically_matched_initial_prompt" and _finite(offset):
        # Do not use the remainder of the question's own VAD run as an answer.
        voice=next(((s,e) for s,e in raw_speech if s>=offset and any(a<=s<b for a,b in regions)),None)
        word=next((t for t in tokens if t["start"]>=offset),None)
        for kind,t in [("matched_prompt_to_vocalization",voice[0] if voice else None),("matched_prompt_to_first_token",word["start"] if word else None)]:
            observed = valid if kind=="matched_prompt_to_vocalization" else asr_valid
            if t is not None and _observed(offset,t,observed):
                events.append({"type":kind,"start":t,"end":t,"latency_s":t-offset,"reference_time":offset,
                               "region_index":next(i for i,(a,b) in enumerate(regions) if a<=t<b),"status":"draft_candidate",
                               "evidence":"automatic ASR prompt match end and subsequent onset; no diarization, independent prompt/answer verification or semantic-onset claim"})
    return events


def derive_research_speech(receipt: dict, output_dir: Path, regions: list | None = None, *, window_seconds=5, windows=None) -> dict:
    """Derive source-clock events and exact-grid windows from saved raw artifacts.

    ``windows`` optionally supplies exact ``{start,end}`` rows or ``[start,end]``
    pairs. It does not change event scope; full event context is built first.
    Whole-source acoustic tracks are preferred over response-trimmed tracks.
    """
    output_dir=Path(output_dir)
    regions=normalize_regions(receipt.get("regions",[]) if regions is None else regions)
    if windows is None: requested=list(grid_windows(regions,window_seconds))
    else:
        requested=[]
        for item in windows:
            a,b=(item["start"],item["end"]) if isinstance(item,dict) else item
            normalize_regions([[a,b]])
            if not _observed(a,b,regions):raise ValueError("Requested window is outside requested source regions")
            requested.append([float(a),float(b)])
        if len({tuple(x) for x in requested})!=len(requested):raise ValueError("Duplicate requested window")
    warnings=["Draft automatic measurements; no independent transcript, phonetic, syntactic, semantic or mental-state validation is implied.",
              "All-source analysis includes spoken prompts/background voices; speaker identity is not established.",
              "Counts of lexical candidates can be zero despite omitted ASR disfluencies. Semantic onset and self-directed-talk labels remain unknown without independent references."]
    audio=receipt.get("audio",{})
    acoustic=receipt.get("all_content",{}).get("acoustics") or receipt.get("acoustics",{})
    words,word_provenance=_read_component(audio,"words_file",warnings,word=True)
    raw_acoustic,acoustic_provenance=_read_component(acoustic,"tracks_file",warnings)
    uncertainty,uncertainty_records,untimed_provenance,segment_provenance=_asr_uncertainty(audio,warnings)
    for provenance in (word_provenance,acoustic_provenance,untimed_provenance,segment_provenance):
        if provenance and output_dir.resolve() in Path(provenance["path"]).parents:
            raise ValueError("Output directory cannot contain/replace saved raw input artifacts")
    valid=intersect(audio.get("valid_intervals",[]),regions)
    raw_valid=union(audio.get("valid_intervals",[]))
    vad_ok=audio.get("vad_status")=="complete"
    raw_speech=union(audio.get("speech_intervals",[])) if vad_ok else []
    speech=intersect(raw_speech,valid)
    asr_completed=audio.get("asr_status") in {"complete","complete_with_untimed_words"}
    asr_ok=asr_completed and word_provenance is not None
    uncertain_spans = raw_valid if uncertainty["global_mask"] else uncertainty["uncertain_segment_intervals"]
    asr_valid = _subtract(raw_valid,uncertain_spans) if asr_ok else []
    tokens,dropped=_tokens(words,intersect(asr_valid,regions),regions)
    language=audio.get("metadata",{}).get("asr",{}).get("language")
    english=language in {"en","english","English"}
    if not english:warnings.append("English lexical rules disabled for non-English/unknown ASR language")
    acoustic_rows=[]
    for row in raw_acoustic:
        owner=_owner(row["t"],row["end"],valid)
        if owner is None:continue
        row=dict(row);row["region_index"]=_owner(row["t"],row["end"],regions)
        row["speech_voiced"]=bool(row.get("speech_voiced") and duration(intersect([[row["t"],row["end"]]],speech))>=.8*(row["end"]-row["t"])-1e-8)
        acoustic_rows.append(row)
    events=_lexical_events(tokens,raw_speech,asr_valid,regions) if english and asr_ok else []
    # Pauses cannot cross decoded gaps, omitted regions or censored VAD bounds.
    if vad_ok:
        for i,region in enumerate(regions):
            runs=[(s,e) for s,e in raw_speech if s<region[1] and e>region[0]]
            for (_,e),(s,_) in zip(runs,runs[1:]):
                if s-e<MIN_PAUSE-1e-7 or e<region[0] or s>region[1] or not _observed(e,s,valid):continue
                event={"type":"silent_pause","start":e,"end":s,"duration_s":s-e,"region_index":i,"audio_span":_owner(e,s,intersect(asr_valid,regions)),
                       "status":"computed_measurement","evidence":"fully bookended unpadded VAD gap; no breathing/intonation classification"}
                _context(event,tokens);events.append(event)
    if acoustic_provenance and asr_ok and english:events.extend(_prolongations(tokens,acoustic_rows))
    events.extend(_latencies(receipt,tokens if english else [],raw_speech,raw_valid,regions,asr_valid=asr_valid))
    events.sort(key=lambda e:(e["start"],e["end"],e["type"]))
    output=[]
    for a,b in requested:
        valid_s=duration(intersect(valid,[[a,b]]));fraction=min(1.,valid_s/(b-a))
        local=[t for t in tokens if a<=(t["start"]+t["end"])/2<b]
        event_rows=[e for e in events if a<=e.get("repeat_onset",e.get("restart_onset",e["start"]))<b]
        by_type={kind:[e for e in event_rows if e["type"]==kind] for kind in {e["type"] for e in event_rows}}
        rows=[r for r in acoustic_rows if r["t"]>=a-1e-7 and r["end"]<=b+1e-7]
        acoustic_s=duration([[r["t"],r["end"]] for r in rows]);acoustic_fraction=min(1.,acoustic_s/(b-a))
        voiced=[r for r in rows if r["speech_voiced"] and _finite(r.get("f0_hz")) and r["f0_hz"]>0]
        voiced_s=duration(intersect([[r["t"],r["end"]] for r in voiced],speech))
        speech_s=duration(intersect(speech,[[a,b]]))
        rms=[r for r in rows if _finite(r.get("rms")) and r["rms"]>=0 and duration(intersect([[r["t"],r["end"]]],speech))>=.8*(r["end"]-r["t"])-1e-8]
        rms_s=duration(intersect([[r["t"],r["end"]] for r in rms],speech))
        bad_words=any(w["start"]<b and w["end"]>a and (_owner(w["start"],w["end"],raw_valid) is None) for w in words)
        uncertain_s=duration(intersect(uncertain_spans,[[a,b]]))
        asr_problem = ("ASR_source_execution_incomplete_or_timed_artifact_untrusted" if not asr_ok else
                       "nonEnglish_or_unknown_ASR_language" if not english else
                       "ASR_timing_uncertainty_global" if uncertainty["global_mask"] else
                       "ASR_timing_uncertainty_in_containing_segment" if uncertain_s>0 else
                       "boundary_ambiguous_ASR_word" if bad_words else None)
        channel={"source":None if fraction>=MIN_SOURCE_FRACTION-1e-7 else "less_than_80_percent_valid_source_audio",
                 "vad":None if vad_ok else "VAD_unavailable", "asr":asr_problem,
                 "acoustic":None if acoustic_provenance and acoustic_fraction>=MIN_SOURCE_FRACTION-1e-7 else "less_than_80_percent_acoustic_track_coverage"}
        row={"start":a,"end":b,"features":{},"valid_fraction":{},"missing_reasons":{},"qualification":{},"qualification_reasons":{},
             "opportunities":{"valid_audio_s":valid_s,"recognized_tokens":len(local),"detected_speech_s":speech_s,
                              "speech_voiced_s":voiced_s,"acoustic_track_s":acoustic_s,"complete_pause_onsets":len(by_type.get("silent_pause",[])),
                              "asr_timing_uncertain_s":uncertain_s,"asr_timing_valid_s":duration(intersect(asr_valid,[[a,b]])),
                              "asr_channel_qualified":asr_problem is None,
                              "asr_sentence_boundaries":sum(t["sentence_end_candidate"] for t in local)}}
        def add(name,value,requires=(),opportunity=True,reason="no_event_opportunity",exposure=None):
            problem=channel["source"] or next((channel[c] for c in requires if channel[c]),None) or (None if opportunity else reason)
            qualified=problem is None
            row["qualification"][name]=qualified
            row["valid_fraction"][name]=float(exposure if exposure is not None else fraction) if qualified else 0.0
            row["features"][name]=float(value) if qualified and _finite(value) else None
            if not qualified:row["qualification_reasons"][name]=problem
            if row["features"][name] is None:row["missing_reasons"][name]=problem or "nonfinite_or_missing_estimate_despite_qualification"
        pauses=by_type.get("silent_pause",[]);ds=[e["duration_s"] for e in pauses]
        add("silent_pause_count",len(pauses),("vad",));add("silent_pause_rate_per_valid_minute",len(pauses)*60/valid_s if valid_s else None,("vad",))
        overlap=duration(intersect([[e["start"],e["end"]] for e in events if e["type"]=="silent_pause"],[[a,b]]))
        add("silent_pause_fraction",overlap/valid_s if valid_s else None,("vad",))
        add("silent_pause_duration_median_s",median(ds) if ds else None,("vad",),bool(ds))
        add("silent_pause_duration_p90_s",_percentile(ds,.9),("vad",),bool(ds))
        positioned=[e for e in pauses if e.get("position_candidate") in {"asr_sentence_boundary_candidate","asr_clause_punctuation_candidate","within_asr_sentence_candidate"}]
        boundary=sum(e.get("position_candidate")=="asr_sentence_boundary_candidate" for e in positioned)
        add("pause_sentence_boundary_candidate_fraction",boundary/len(positioned) if positioned else None,("vad","asr"),bool(positioned))
        add("pause_within_sentence_candidate_count",sum(e.get("position_candidate")=="within_asr_sentence_candidate" for e in positioned),("vad","asr"),len(local)>=MIN_RATIO_TOKENS,"fewer_than_5_timed_tokens")
        boundaries=row["opportunities"]["asr_sentence_boundaries"]
        # Assign the numerator to the same ASR boundary as the denominator,
        # even if the VAD gap starts on the other side of a window edge.
        paused_boundaries={e["preceding_raw_word_index"] for e in events if e["type"]=="silent_pause"
                           and e.get("position_candidate")=="asr_sentence_boundary_candidate"
                           and _finite(e.get("position_anchor_time")) and a<=e["position_anchor_time"]<b}
        add("pause_per_100_asr_sentence_boundaries",len(paused_boundaries)*100/boundaries if boundaries else None,("vad","asr"),bool(boundaries),"no_ASR_sentence_boundary_opportunity")
        fillers=by_type.get("filled_pause_candidate",[])
        add("filled_pause_count",len(fillers),("asr",));add("filled_pause_per_100_tokens",len(fillers)*100/len(local) if local else None,("asr",),len(local)>=MIN_RATIO_TOKENS,"fewer_than_5_timed_tokens")
        add("filled_pause_duration_median_s",median([e["aligned_duration_s"] for e in fillers]) if fillers else None,("asr",),bool(fillers))
        for side in ("preceding","following"):
            values=[e[side+"_silence_s"] for e in fillers if _finite(e.get(side+"_silence_s"))]
            add("filled_pause_"+side+"_silence_median_s",median(values) if values else None,("vad","asr"),bool(values),"no_uncensored_flanking_silence_opportunity")
        repeats=sum(len(by_type.get(k,[])) for k in ("immediate_repetition_candidate","phrase_repetition_candidate"))
        for key,kind in (("immediate_repetition_count","immediate_repetition_candidate"),("phrase_repetition_count","phrase_repetition_candidate"),
                         ("restart_candidate_count","restart_candidate"),("repair_cue_candidate_count","repair_cue_candidate")):
            add(key,len(by_type.get(kind,[])),("asr",))
        add("repetition_per_100_tokens",repeats*100/len(local) if local else None,("asr",),len(local)>=MIN_RATIO_TOKENS,"fewer_than_5_timed_tokens")
        resumptions=[e["resumption_gap_s"] for e in by_type.get("repair_cue_candidate",[]) if _finite(e.get("resumption_gap_s"))]
        add("repair_resumption_gap_median_s",median(resumptions) if resumptions else None,("asr",),bool(resumptions),"no_repair_cue_with_observed_resumption")
        prolonged=by_type.get("prolongation_acoustic_candidate",[])
        add("prolongation_acoustic_candidate_count",len(prolonged),("asr","acoustic"),voiced_s>=MIN_PITCH_EXPOSURE,"less_than_0_5s_speech_voicing",min(fraction,acoustic_fraction))
        add("prolongation_acoustic_candidate_duration_median_s",median([e["duration_s"] for e in prolonged]) if prolonged else None,("asr","acoustic"),bool(prolonged) and voiced_s>=MIN_PITCH_EXPOSURE,
            "no_candidate_with_sufficient_speech_voicing")
        epistemic=0
        for kind in ("tentative","committed","conditional","metadiscursive"):
            count=len(by_type.get(kind+"_phrase_candidate",[]));epistemic+=count
            add(kind+"_phrase_candidate_count",count,("asr",))
        add("epistemic_phrases_per_100_tokens",epistemic*100/len(local) if local else None,("asr",),len(local)>=MIN_RATIO_TOKENS,"fewer_than_5_timed_tokens")
        for key in ("first_vocalization_from_region_start_s","first_recognized_token_from_region_start_s","heuristic_content_token_from_region_start_s","matched_prompt_to_vocalization_s","matched_prompt_to_first_token_s"):
            selected=by_type.get(key.removesuffix("_s"),[])
            requires=("vad",) if "vocalization" in key else ("asr",)
            add(key,median([e["latency_s"] for e in selected]) if selected else None,requires,bool(selected),"no_fully_observed_boundary_latency_opportunity_in_window")
        add("substantive_answer_onset_s",None,(),False,"independent_semantic_answer_reference_unavailable")
        add("self_directed_talk_count",None,(),False,"independent_addressee_function_reference_unavailable")
        pitches=[r["f0_hz"] for r in voiced];semi=[12*math.log2(x) for x in pitches]
        pitch_gate=voiced_s>=MIN_PITCH_EXPOSURE-1e-7
        for key,value in (("f0_speech_median_hz",median(pitches) if pitches else None),
                          ("f0_speech_iqr_semitones",_percentile(semi,.75)-_percentile(semi,.25) if semi else None),
                          ("f0_speech_range_semitones",max(semi)-min(semi) if semi else None)):
            add(key,value,("vad","acoustic"),pitch_gate,"less_than_0_5s_speech_voicing",min(fraction,acoustic_fraction))
        slopes=[s for run in _voiced_runs(rows) if (s:=_slope(run)) is not None]
        add("f0_contiguous_slope_median_st_per_s",median(slopes) if slopes else None,("vad","acoustic"),pitch_gate and bool(slopes),"no_eligible_contiguous_speech_voicing_run",min(fraction,acoustic_fraction))
        db=[20*math.log10(max(r["rms"],1e-12)) for r in rms]
        for key,value in (("speech_rms_dbfs_median",median(db) if db else None),("speech_rms_dbfs_range",max(db)-min(db) if db else None)):
            add(key,value,("vad","acoustic"),rms_s>=.5-1e-7,"less_than_0_5s_finite_speech_RMS",min(fraction,acoustic_fraction))
        in_speech=sum(any(s<=(t["start"]+t["end"])/2<e for s,e in speech) for t in local)
        add("recognized_tokens_per_speech_second",in_speech/speech_s if speech_s else None,("vad","asr"),speech_s>=.5,"less_than_0_5s_detected_speech")
        word_intervals={t["raw_word_index"]:t["end"]-t["start"] for t in local}
        add("aligned_word_duration_median_s",median(word_intervals.values()) if word_intervals else None,("asr",),bool(word_intervals),"no_full_timed_word_opportunity")
        if set(row["features"])!=set(FEATURE_DEFINITIONS):raise AssertionError("Feature schema mismatch")
        output.append(row)
    paths={name:output_dir/f"research_speech_{name}.jsonl.gz" for name in ("windows","events","tracks")}
    output_dir.mkdir(parents=True,exist_ok=True)
    write_jsonl(paths["windows"],output);write_jsonl(paths["events"],events);write_jsonl(paths["tracks"],tokens)
    uncertainty_file=output_dir/"research_speech_asr_uncertainty.jsonl.gz"
    write_jsonl(uncertainty_file,uncertainty_records)
    coverage={}
    for key in FEATURE_DEFINITIONS:
        qualified=sum(r["qualification"][key] for r in output)
        numeric=sum(r["features"][key] is not None for r in output)
        coverage[key]={"requested_windows":len(output),"qualifying_windows":qualified,"numeric_windows":numeric,
                       "numeric_fraction_of_qualifying":numeric/qualified if qualified else None,
                       "qualifying_fraction_of_all":qualified/len(output) if output else None,
                       "qualification_reasons":dict(Counter(r["qualification_reasons"].get(key) for r in output if not r["qualification"][key]))}
    result={"status":"complete" if vad_ok and asr_ok and acoustic_provenance else "partial",
            **{key+"_file":str(path) for key,path in paths.items()},"asr_uncertainty_file":str(uncertainty_file),"warnings":warnings,
            "metadata":{"rule_version":RULE_VERSION,"measurement_accuracy_verified":False,"modeling_ready":False,
                        "source_time":"original media source seconds; no compressed gaps or reset origins",
                        "source_sha256":receipt.get("source",{}).get("sha256"),"regions":regions,"window_count":len(output),
                        "requested_windows":requested,"event_count":len(events),"event_type_counts":dict(Counter(e["type"] for e in events)),
                        "feature_families":{k:v["family"] for k,v in FEATURE_DEFINITIONS.items()},"feature_definitions":FEATURE_DEFINITIONS,
                        "feature_coverage":coverage,"input_provenance":{"words":word_provenance,"acoustic_tracks":acoustic_provenance,
                                                                     "untimed_words":untimed_provenance,"transcript_segments":segment_provenance},
                        "asr_uncertainty":{**uncertainty,"source_execution_completed":asr_completed,"timed_artifact_readable":word_provenance is not None,
                                           "timed_word_count":len(words),"retained_timed_token_count":len(tokens),
                                           "ASR_masked_requested_windows":sum(not r["opportunities"]["asr_channel_qualified"] for r in output),
                                           "uncertain_overlap_requested_windows":sum(r["opportunities"]["asr_timing_uncertain_s"]>0 for r in output)},
                        "source_status":{"vad":audio.get("vad_status"),"asr":audio.get("asr_status"),"acoustics":acoustic.get("status")},
                        "qualification_policy":"Every requested window retained. Channel/opportunity gates fixed before event values; no-event counts zero when qualified, conditional durations unknown without events. No semantic/addressee references manufactured.",
                        "rules":{"minimum_source_fraction":MIN_SOURCE_FRACTION,"pause_minimum_s":MIN_PAUSE,"sequence_gap_maximum_s":MAX_SEQUENCE_GAP,
                                 "ratio_minimum_tokens":MIN_RATIO_TOKENS,"minimum_pitch_exposure_s":MIN_PITCH_EXPOSURE,
                                 "prolongation_candidate":{"aligned_word_minimum_s":.5,"contiguous_voicing_minimum_s":.4,"f0_iqr_maximum_semitones":1.5,"rms_cv_maximum":.5},
                                 "lexicons":LEXICONS,"fillers":sorted(FILLERS),"prefixes":PREFIXES},
                        "dropped_boundary_crossing_words":dropped,"language":language}}
    write_json(output_dir/"research_speech_result.json",result)
    return result
