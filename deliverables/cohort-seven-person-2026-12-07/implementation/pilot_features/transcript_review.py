"""Explicit transcript reference import, immutable revisions, and WER/CER.

Drafts never become independent references automatically. Independence is an
explicit reviewer attestation retained in provenance, not an algorithmic fact.
"""
from __future__ import annotations

from datetime import datetime, timezone
import difflib
import json
import math
from pathlib import Path
import shutil
import unicodedata
from uuid import uuid4

from .common import read_jsonl, sha256, write_json, write_jsonl
from .features import TOKEN_PATTERN


def _now():
    return datetime.now(timezone.utc).isoformat()


def _text_words(text):
    return TOKEN_PATTERN.findall(unicodedata.normalize("NFKC",text).casefold().replace("’","'"))


def _characters(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def _edit_counts(reference,hypothesis):
    """Levenshtein alignment; ties prefer match/substitution, deletion, insertion."""
    previous=[(index,0,0,index) for index in range(len(hypothesis)+1)]
    for ref_index,ref in enumerate(reference,1):
        current=[(ref_index,0,ref_index,0)]
        for hyp_index,hyp in enumerate(hypothesis,1):
            diagonal=previous[hyp_index-1]
            substitution=(diagonal[0]+(ref!=hyp),diagonal[1]+(ref!=hyp),diagonal[2],diagonal[3])
            deletion=(previous[hyp_index][0]+1,previous[hyp_index][1],previous[hyp_index][2]+1,previous[hyp_index][3])
            insertion=(current[hyp_index-1][0]+1,current[hyp_index-1][1],current[hyp_index-1][2],current[hyp_index-1][3]+1)
            current.append(min((substitution,deletion,insertion),key=lambda item:item[0]))
        previous=current
    errors,substitutions,deletions,insertions=previous[-1]
    return {"errors":int(errors),"substitutions":int(substitutions),"deletions":int(deletions),"insertions":int(insertions)}


def _character_distance(reference,hypothesis):
    """Exact bit-vector Levenshtein distance, avoiding a quadratic CER matrix."""
    if not reference:return len(hypothesis)
    masks={}
    for index,char in enumerate(reference):masks[char]=masks.get(char,0)|(1<<index)
    mask=(1<<len(reference))-1; positive=mask; negative=0; score=len(reference); high=1<<(len(reference)-1)
    for char in hypothesis:
        equal=masks.get(char,0); combined=equal|negative
        horizontal=(((equal&positive)+positive)^positive)|equal
        pos=negative|~(horizontal|positive); neg=positive&horizontal
        if pos&high:score+=1
        elif neg&high:score-=1
        pos=(pos<<1)|1;neg<<=1
        positive=(neg|~(combined|pos))&mask;negative=(pos&combined)&mask
    return score


def prepare_review(audio_result:dict,out_dir:Path)->dict:
    """Expose draft snapshots and an empty reference template without inventing gold."""
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    review_id=uuid4().hex
    destination=out_dir/f"draft-{review_id}.txt"
    source=audio_result.get("transcript_file")
    text=Path(source).read_text(encoding="utf-8") if source and Path(source).is_file() else ""
    destination.write_text(text,encoding="utf-8")
    words_path=out_dir/f"draft-{review_id}.words.jsonl.gz"
    words=list(read_jsonl(audio_result["words_file"])) if audio_result.get("words_file") and Path(audio_result["words_file"]).is_file() else []
    write_jsonl(words_path,words)
    template=out_dir/f"reference-template-{review_id}.json"
    write_json(template,{"schema_version":1,"text":None,"words":None,
                         "instructions":"Supply independently transcribed text and/or word records {start,end,word}; do not label an edited ASR draft as independent."})
    result={"status":"prepared","review_id":review_id,"created_utc":_now(),"draft_text_file":str(destination),
            "draft_words_file":str(words_path),"reference_template_file":str(template),"reference_supplied":False,
            "independent_reference":False,"source_asr_status":audio_result.get("asr_status"),
            "source_draft_sha256":sha256(destination),"metadata":{"timing_basis":"original clip seconds; never inferred for untimed text"}}
    receipt=out_dir/f"review-preparation-{review_id}.json";result["receipt_file"]=str(receipt);write_json(receipt,result)
    return result


def _load_reference(path):
    path=Path(path)
    if path.suffix.lower()==".txt":return path.read_text(encoding="utf-8"),[],{}
    if path.name.endswith((".jsonl",".jsonl.gz")):
        payload={"words":list(read_jsonl(path))}
    else:
        payload=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload,dict):raise ValueError("Reference JSON must be an object with text and/or words")
    text=payload.get("text");raw_words=payload.get("words") or [];words=[];previous=-math.inf
    if not isinstance(raw_words,list):raise ValueError("Reference words must be a list")
    for raw in raw_words:
        a,b,word=raw.get("start"),raw.get("end"),raw.get("word")
        if (isinstance(a,bool) or isinstance(b,bool) or not isinstance(a,(int,float)) or not isinstance(b,(int,float))
                or not math.isfinite(a) or not math.isfinite(b) or a<0 or b<=a or a<previous-1e-9 or not isinstance(word,str) or not word.strip()):
            raise ValueError("Reference words need finite nonnegative monotonic start/end and nonempty word text")
        words.append({"start":float(a),"end":float(b),"word":word});previous=a
    if text is None and words:text=" ".join(word["word"].strip() for word in words)
    if not isinstance(text,str):raise ValueError("Supply explicit reference text (empty is allowed for silence) or timed words")
    return text,words,{"supplied_metadata":payload.get("metadata",{})}


def import_reference(reference_path:Path,out_dir:Path,*,reviewer:str,independent_reference:bool,previous_review=None)->dict:
    """Import TXT, JSON {text,words}, or timed JSONL, preserving revision history.

    ``previous_review`` may be the preceding receipt dict or its JSON file path.
    No existing reference revision is edited or replaced.
    """
    if not isinstance(reviewer,str) or not reviewer.strip():raise ValueError("A reviewer identity is required")
    if not isinstance(independent_reference,bool):raise ValueError("independent_reference must be an explicit boolean attestation")
    reference_path=Path(reference_path)
    text,words,supplied_metadata=_load_reference(reference_path)
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    previous=None
    if previous_review is not None:
        previous=json.loads(Path(previous_review).read_text()) if isinstance(previous_review,(str,Path)) else dict(previous_review)
        if previous.get("kind")!="transcript_reference":raise ValueError("Previous review must be a transcript reference receipt")
        previous_text=Path(previous["text_file"]).read_text(encoding="utf-8")
        if sha256(previous["text_file"])!=previous["text_sha256"]:raise ValueError("Previous reference snapshot changed; history integrity check failed")
        if sha256(previous["words_file"])!=previous["words_sha256"]:raise ValueError("Previous reference word timings changed; history integrity check failed")
    else:previous_text=""
    revision_id=uuid4().hex
    text_file=out_dir/f"reference-{revision_id}.txt";words_file=out_dir/f"reference-{revision_id}.words.jsonl.gz"
    text_file.write_text(text,encoding="utf-8");write_jsonl(words_file,words)
    suffix="".join(reference_path.suffixes) or ".source"
    source_snapshot=out_dir/f"reference-{revision_id}.source{suffix}"
    shutil.copyfile(reference_path,source_snapshot)
    previous_words=list(read_jsonl(previous["words_file"])) if previous else []
    diff=list(difflib.unified_diff(previous_text.splitlines(),text.splitlines(),fromfile="previous_reference",tofile="imported_reference",lineterm="")) if previous else []
    result={"status":"imported","kind":"transcript_reference","schema_version":1,"revision_id":revision_id,"imported_utc":_now(),
            "reviewer":reviewer.strip(),"independent_reference":independent_reference,
            "independence_note":"Reviewer attestation retained; independence is not verified automatically and must not be asserted for an edited ASR draft.",
            "text_file":str(text_file),"words_file":str(words_file),"timing_status":"supplied_word_timings" if words else "untimed_no_timestamps_fabricated",
            "source_file":str(reference_path.resolve()),"source_sha256":sha256(reference_path),"source_snapshot_file":str(source_snapshot),
            "text_sha256":sha256(text_file),"words_sha256":sha256(words_file),"previous_revision_id":previous.get("revision_id") if previous else None,
            "previous_receipt_file":previous.get("receipt_file") if previous else None,
            "edit_history":{"text_unified_diff":diff,"timed_words_changed":previous_words!=words if previous else None},
            "metadata":supplied_metadata}
    receipt=out_dir/f"reference-{revision_id}.json";result["receipt_file"]=str(receipt);write_json(receipt,result)
    return result


def score_reference(audio_result:dict,reference_result:dict|str|Path,out_dir:Path)->dict:
    """WER/CER are reported only against a supplied, attested independent reference."""
    if isinstance(reference_result,(str,Path)):reference_result=json.loads(Path(reference_result).read_text())
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    result={"status":"not_eligible","wer":None,"cer":None,"reference_revision_id":reference_result.get("revision_id"),
            "independent_reference":reference_result.get("independent_reference") is True,"created_utc":_now(),
            "metadata":{"word_normalization":"NFKC casefold; English apostrophe lexical tokens and numeric ASR renderings; punctuation ignored except numeric punctuation",
                        "character_normalization":"NFKC casefold, whitespace collapsed to one space; punctuation and interword spaces retained",
                        "numeric_caveat":"Numerals versus spelled-out numbers remain distinct; no number-word reconstruction",
                        "empty_reference_rule":"Undefined WER/CER for zero reference denominator; never silently zero",
                        "interpretation":"Transcript agreement only, not validation of activity labels or cognition"}}
    reason=None
    if reference_result.get("kind")!="transcript_reference":reason="No imported transcript reference receipt"
    elif reference_result.get("independent_reference") is not True:reason="Independent reference not attested; edited drafts are not independent accuracy references"
    elif audio_result.get("asr_status") not in {"complete","complete_with_untimed_words"}:reason="ASR draft is incomplete/unavailable"
    elif not audio_result.get("transcript_file"):reason="No ASR draft text artifact"
    if reason is None:
        if sha256(reference_result["text_file"])!=reference_result["text_sha256"]:raise ValueError("Reference text changed after import")
        if sha256(reference_result["words_file"])!=reference_result["words_sha256"]:raise ValueError("Reference word timings changed after import")
        reference=Path(reference_result["text_file"]).read_text(encoding="utf-8")
        hypothesis=Path(audio_result["transcript_file"]).read_text(encoding="utf-8")
        ref_words,hyp_words=_text_words(reference),_text_words(hypothesis)
        counts=_edit_counts(ref_words,hyp_words);ref_chars,hyp_chars=_characters(reference),_characters(hypothesis)
        character_errors=_character_distance(ref_chars,hyp_chars)
        result.update({"status":"scored","wer":counts["errors"]/len(ref_words) if ref_words else None,
                       "cer":character_errors/len(ref_chars) if ref_chars else None,"word_alignment":counts,
                       "reference_word_count":len(ref_words),"hypothesis_word_count":len(hyp_words),"character_errors":character_errors,
                       "reference_character_count":len(ref_chars),"draft_sha256":sha256(audio_result["transcript_file"]),
                       "reference_text_sha256":reference_result["text_sha256"]})
    else:result["reason"]=reason
    path=out_dir/f"transcript-score-{uuid4().hex}.json";result["receipt_file"]=str(path);write_json(path,result)
    return result
