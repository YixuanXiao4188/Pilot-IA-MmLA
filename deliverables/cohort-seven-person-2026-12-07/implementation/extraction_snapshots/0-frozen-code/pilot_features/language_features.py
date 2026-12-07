"""Draft-ASR lexical/event measurements; cue candidates are not mental labels."""
from __future__ import annotations

import math
from pathlib import Path

from .common import read_jsonl, write_json, write_jsonl
from .features import TOKEN_PATTERN
from .intervals import duration, intersect, internal_pauses, windows

FILLERS = frozenset({"uh", "um", "er", "erm"})
DISCOURSE_PREFIX = FILLERS | {"well", "so", "okay", "ok", "right", "yes", "yeah", "hmm"}
CUE_LEXICONS = {
    "repair_cue": ("i mean", "rather", "sorry", "no wait", "let me rephrase", "what i mean", "actually"),
    "hedge_cue": ("maybe", "perhaps", "probably", "i think", "i guess", "sort of", "kind of", "roughly", "approximately", "about"),
    "recall_cue": ("i remember", "i recall", "as i recall", "if i remember", "i don't remember", "i cannot remember", "i can't remember"),
    "nonanswer_cue": ("i don't know", "i do not know", "i'm not sure", "i am not sure", "i can't answer", "i cannot answer", "no idea", "i don't remember"),
    "source_admission_cue": ("cluely", "chatgpt", "i used ai", "i'm using ai", "i am using ai", "ai suggested", "the ai says",
                             "i'm reading the suggestion", "i am reading the suggestion"),
}
PREFIX_PHRASES = ("let me think", "let me see", "i think", "i guess", "i'm not sure", "i am not sure")
MAX_ADJACENT_GAP = 2.0
WINDOW_FEATURES = (
    "recognized_tokens_per_elapsed_minute", "recognized_tokens_per_detected_speech_minute",
    "type_token_ratio", "moving_average_type_token_ratio20", "hapax_token_fraction", "mean_token_characters",
    "mean_aligned_word_duration_s", "filled_pause_rate_per_minute", "filled_pause_aligned_duration_fraction",
    "immediate_repeat_rate_per_minute", "repeated_ngram_candidate_rate_per_minute",
    *[f"{name}_rate_per_minute" for name in CUE_LEXICONS],
)


def _finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def _regions(regions):
    out=[]
    for a,b in sorted(regions):
        if not _finite(a) or not _finite(b) or a<0 or b<=a: raise ValueError("Invalid source-time response region")
        if out and a<out[-1][1]-1e-9: out[-1][1]=max(float(b),out[-1][1])
        else: out.append([float(a),float(b)])
    return out


def _owner(t,regions):
    return next((i for i,(a,b) in enumerate(regions) if a<=t<b),None)


def _group(tokens):
    out=[]
    for token in tokens:
        if (not out or token["region_index"]!=out[-1][-1]["region_index"] or
                token["audio_span"]!=out[-1][-1]["audio_span"] or token["start"]-out[-1][-1]["end"]>MAX_ADJACENT_GAP):
            out.append([])
        out[-1].append(token)
    return out


def _event(kind,sequence,**extra):
    return {"type":kind,"start":sequence[0]["start"],"end":sequence[-1]["end"],
            "text":" ".join(token["token"] for token in sequence),"region_index":sequence[0]["region_index"],
            "status":"computed_candidate","evidence":"raw timed English ASR; wording/alignment/meaning unverified",**extra}


def _matching_events(tokens):
    events=[]
    for group in _group(tokens):
        for previous,current in zip(group,group[1:]):
            if previous["token"]==current["token"]:
                events.append(_event("immediate_repeat_candidate",[previous,current],repeat_onset=current["start"]))
        index=1
        while index<len(group):
            length=next((n for n in range(min(5,index,len(group)-index),1,-1)
                         if [t["token"] for t in group[index-n:index]]==[t["token"] for t in group[index:index+n]]),None)
            if length:
                events.append(_event("repeated_ngram_candidate",group[index-length:index+length],ngram_tokens=length,
                                     repeat_onset=group[index]["start"],interpretation="exact adjacent repeated phrase; not confirmed repair"))
                index+=length
            else: index+=1
        for kind,phrases in CUE_LEXICONS.items():
            phrase_tokens=sorted((tuple(phrase.split()) for phrase in phrases),key=lambda sequence:(-len(sequence),sequence))
            index=0
            while index<len(group):
                matched=next((phrase for phrase in phrase_tokens if tuple(t["token"] for t in group[index:index+len(phrase)])==phrase),None)
                if matched:
                    events.append(_event(kind,group[index:index+len(matched)],matched_phrase=" ".join(matched)))
                    index+=len(matched)
                else: index+=1
    return events


def _flanking_silence(word,speech,valid,region):
    """Approximate silence around a filler-containing VAD segment, not phonemes."""
    utterances=intersect(speech,[region])
    containing=next((index for index,(a,b) in enumerate(utterances) if a<=word["midpoint"]<b),None)
    if containing is None: return None,None
    a,b=utterances[containing]
    before=after=0.0
    if abs(word["start"]-a)<=.2+1e-9:
        boundary=utterances[containing-1][1] if containing else region[0]
        before=a-boundary if duration(intersect([[boundary,a]],valid))>=a-boundary-1e-6 else None
    if abs(b-word["end"])<=.2+1e-9:
        boundary=utterances[containing+1][0] if containing+1<len(utterances) else region[1]
        after=boundary-b if duration(intersect([[b,boundary]],valid))>=boundary-b-1e-6 else None
    return before,after


def derive_language(audio_result: dict,out_dir: Path,regions: list,*,window_seconds=5)->dict:
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    paths={name:out_dir/f"language_{name}.jsonl.gz" for name in ("windows","events","tracks")}
    warnings=["ASR can omit/hallucinate fillers, repeats and words; draft cues and alignments require independent transcription checks.",
              "Source-admission/recall/hedge/repair/nonanswer cue hits are lexical candidates, not verified use, intention or cognition.",
              "First-content-token timing is a frozen lexical heuristic, not a confirmed substantive-answer onset."]
    metadata={"schema_version":1,"measurement_accuracy_verified":False,"modeling_ready":False,
              "token_pattern":TOKEN_PATTERN.pattern,"numeric_caveat":"Numeric ASR renderings count as one token; rates do not reconstruct spoken number words.",
              "filler_tokens":sorted(FILLERS),"cue_lexicons":{key:list(value) for key,value in CUE_LEXICONS.items()},
              "content_prefix_tokens":sorted(DISCOURSE_PREFIX),"content_prefix_phrases":list(PREFIX_PHRASES),
              "content_rule":"Skip leading discourse/filler tokens and listed prefix phrases; onset of next timed ASR token; not semantic answer detection",
              "sequence_rule":"Same response and contiguous valid audio span; gaps between adjacent ASR tokens <=2s; numeric/apostrophe forms retained",
              "ngram_rule":"Exact consecutive repeated ngrams length2..5, longest-first; repeated token/phrase is not necessarily a repair",
              "filler_duration_rule":"ASR word end-minus-start, not forced phonetic alignment; flanking silence from containing VAD segment only when filler endpoint within0.2s of segment endpoint",
              "mattr_window_tokens":20,"window_features":list(WINDOW_FEATURES),"response_regions":regions}
    result={"status":"unavailable",**{key+"_file":str(path) for key,path in paths.items()},"metadata":metadata,"warnings":warnings}
    for path in paths.values(): write_jsonl(path,[])
    try:
        regions=_regions(regions)
        asr_status=audio_result.get("asr_status")
        if asr_status not in {"complete","complete_with_untimed_words"}: raise ValueError(f"ASR not available: {asr_status}")
        valid=intersect(audio_result.get("valid_intervals",[]),regions)
        if not valid:raise ValueError("No valid source audio exposure in supplied response regions")
        vad_ok=audio_result.get("vad_status")=="complete"
        speech=intersect(audio_result.get("speech_intervals",[]),valid) if vad_ok else []
        tokens=[]; words=[]; previous=-math.inf; boundary_drops=0
        for raw in read_jsonl(audio_result["words_file"]):
            a,b=raw.get("start"),raw.get("end")
            if not _finite(a) or not _finite(b) or a<previous-1e-6 or b<=a: raise ValueError("Malformed/nonmonotonic timed ASR words")
            previous=a; middle=(a+b)/2; owner=_owner(middle,regions); span=_owner(middle,valid)
            if owner is None or span is None: continue
            if a<max(regions[owner][0],valid[span][0])-1e-6 or b>min(regions[owner][1],valid[span][1])+1e-6:
                boundary_drops+=1; continue
            word={"start":float(a),"end":float(b),"midpoint":middle,"word":str(raw.get("word") or ""),"probability":raw.get("probability"),
                  "region_index":owner,"audio_span":span}
            words.append(word)
            for token in TOKEN_PATTERN.findall(word["word"].casefold().replace("’","'")):
                tokens.append({**word,"token":token})
        events=_matching_events(tokens)
        for token in tokens:
            if token["token"] in FILLERS:
                before,after=_flanking_silence(token,speech,valid,regions[token["region_index"]]) if vad_ok else (None,None)
                events.append(_event("filled_pause_candidate",[token],aligned_duration_s=token["end"]-token["start"],
                                     preceding_silence_s=before,following_silence_s=after))
        for owner,region in enumerate(regions):
            regional=[token for token in tokens if token["region_index"]==owner]
            runs=intersect(speech,[region])
            if runs:
                events.append({"type":"first_vocalization","start":runs[0][0],"end":runs[0][0],"region_index":owner,
                               "latency_from_response_region_s":runs[0][0]-region[0],"status":"computed_measurement","evidence":"Silero onset; not exact prompt offset"})
            if regional:
                events.append(_event("first_recognized_token",regional[:1],latency_from_response_region_s=regional[0]["start"]-region[0]))
                index=0
                phrases=sorted((phrase.split() for phrase in PREFIX_PHRASES),key=len,reverse=True)
                while index<len(regional):
                    if regional[index]["token"] in DISCOURSE_PREFIX: index+=1; continue
                    phrase=next((phrase for phrase in phrases if [t["token"] for t in regional[index:index+len(phrase)]]==phrase),None)
                    if phrase: index+=len(phrase); continue
                    break
                if index<len(regional):
                    events.append(_event("heuristic_first_content_token",regional[index:index+1],
                                         latency_from_response_region_s=regional[index]["start"]-region[0],skipped_prefix_tokens=index))
        events.sort(key=lambda event:(event["start"],event["end"],event["type"]))
        output_rows=[]
        complete=asr_status=="complete" and not boundary_drops
        if not complete: warnings.append("Some ASR words are untimed or cross region/source boundaries: candidate events retained, normalized window features stay missing.")
        for region in regions:
            for a,b in windows([region],window_seconds):
                eligible=[token for token in tokens if a<=token["midpoint"]<b]
                count=len(eligible); elapsed=duration(intersect(valid,[[a,b]])); voiced=duration(intersect(speech,[[a,b]]))
                frequencies={token["token"]:0 for token in eligible}
                for token in eligible: frequencies[token["token"]]+=1
                mattr=[len(set(t["token"] for t in eligible[index:index+20]))/20 for index in range(max(0,count-19))]
                row={"start":a,"end":b,"features":{},"valid_fraction":{},"missing_reasons":{}}
                def add(name,value,requires_tokens=False,requires_vad=False):
                    reason=None
                    if not complete: reason="incomplete_or_boundary_ambiguous_ASR"
                    elif elapsed/(b-a)<.8-1e-9: reason="less_than_80_percent_valid_source"
                    elif requires_vad and not vad_ok: reason="VAD_unavailable"
                    elif requires_tokens and not count: reason="no_recognized_token_opportunity"
                    elif value is None: reason="no_valid_opportunity"
                    row["features"][name]=float(value) if reason is None and _finite(value) else None
                    row["valid_fraction"][name]=min(1.,elapsed/(b-a))
                    if row["features"][name] is None: row["missing_reasons"][name]=reason or "nonfinite_estimate"
                add("recognized_tokens_per_elapsed_minute",count*60/elapsed if elapsed else None)
                speech_tokens=sum(any(s<=token["midpoint"]<e for s,e in speech) for token in eligible)
                add("recognized_tokens_per_detected_speech_minute",speech_tokens*60/voiced if voiced>=.5 else None,requires_vad=True)
                add("type_token_ratio",len(frequencies)/count if count else None,True)
                add("moving_average_type_token_ratio20",sum(mattr)/len(mattr) if mattr else None,True)
                add("hapax_token_fraction",sum(value==1 for value in frequencies.values())/count if count else None,True)
                add("mean_token_characters",sum(len(token["token"]) for token in eligible)/count if count else None,True)
                current_words=[word for word in words if a<=word["midpoint"]<b]
                add("mean_aligned_word_duration_s",sum(word["end"]-word["start"] for word in current_words)/len(current_words) if current_words else None,True)
                for kind,name in (("filled_pause_candidate","filled_pause_rate_per_minute"),("immediate_repeat_candidate","immediate_repeat_rate_per_minute"),
                                  ("repeated_ngram_candidate","repeated_ngram_candidate_rate_per_minute"),*[(key,f"{key}_rate_per_minute") for key in CUE_LEXICONS]):
                    selected=[event for event in events if event["type"]==kind and a<=event.get("repeat_onset",event["start"])<b]
                    add(name,len(selected)*60/elapsed if elapsed else None)
                filler_exposure=duration(intersect([[event["start"],event["end"]] for event in events if event["type"]=="filled_pause_candidate"],[[a,b]]))
                add("filled_pause_aligned_duration_fraction",filler_exposure/elapsed if elapsed else None)
                output_rows.append(row)
        write_jsonl(paths["tracks"],tokens);write_jsonl(paths["events"],events);write_jsonl(paths["windows"],output_rows)
        metadata.update({"timed_word_count":len(words),"lexical_token_count":len(tokens),"boundary_ambiguous_word_count":boundary_drops,
                         "window_count":len(output_rows),"event_count":len(events),"source_asr_status":asr_status,"source_vad_status":audio_result.get("vad_status"),
                         "valid_intervals":valid,"internal_pause_intervals":[pause for region in regions for pause in internal_pauses(speech,valid,[region],minimum=.5)] if vad_ok else []})
        result["status"]="complete" if complete and vad_ok else "partial"
    except Exception as exc:
        warnings.append(f"Extended language unavailable: {type(exc).__name__}: {exc}")
    write_json(out_dir/"language_metadata.json",result)
    return result
