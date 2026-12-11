#!/usr/bin/env python3
"""Build source-backed scientific figures; never fit or rerun a model.

Run with a Python environment containing matplotlib and numpy. The default
source is a normal repository's public reproducibility snapshot; this private
working tree can fall back to its sanitized publication checkout. Override with
--source-repo /path/to/repository. Only aliased numeric values
and relative elapsed times are written to figure-data/.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Ellipse, Arc, Polygon
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODES = ["taking-in", "remembering", "working-out", "wording", "following", "mixed"]
MODE_LABELS = ["Taking in", "Remembering", "Working out", "Wording", "Following", "Mixed"]
MODE_COLORS = ["#4177aa", "#8b7db3", "#be702a", "#478674", "#a95670", "#768c39"]
GAZE = "research_visual.model_gaze_pitch_mean_deg"
PAUSE = "research_speech.silent_pause_fraction"
COLOR_A, COLOR_U = "#b65b27", "#336d9f"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "svg.fonttype": "none",
    "svg.hashsalt": "pilot-illustrated-2026-12-10",
    "savefig.facecolor": "white", "figure.facecolor": "white",
})


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_csv(path, rows, columns=None):
    if columns is None:
        columns = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, name):
    folder = HERE / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / (name + ".svg"), metadata={"Date": None})
    fig.savefig(folder / (name + ".png"), dpi=300)
    plt.close(fig)


def source_record(root, relative):
    path = root / relative
    return {"path": relative, "sha256": sha(path), "bytes": path.stat().st_size}


def build_protocol():
    """An explicitly schematic protocol/pipeline, not fabricated camera data."""
    fig = plt.figure(figsize=(7, 2.3))
    ax = fig.add_axes([.005, .015, .99, .97])
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    positions = [(.005, .310), (.349, .302), (.685, .310)]
    titles = ["1  Answer the question", "2  Record camera + microphone", "3  Replay + report activities"]
    for (x,w),title in zip(positions,titles):
        ax.add_patch(FancyBboxPatch((x,.425),w,.56,
                     boxstyle="round,pad=0.004,rounding_size=.009",
                     facecolor="#f4f6f8", edgecolor="#a8b3bd", linewidth=.65))
        ax.text(x+.010,.955,title,ha="left",va="top",fontsize=8.0,weight="bold")
    # Exact public question-bank wording, reflowed; all screen geometry/icons
    # are explicitly schematic rather than screenshots or participant images.
    ax.add_patch(Rectangle((.020,.506),.280,.365,facecolor="white",edgecolor="#c6cdd3",lw=.6))
    ax.add_patch(Rectangle((.020,.825),.280,.046,facecolor="#dce7ef",edgecolor="none"))
    ax.text(.030,.849,"case-01  •  Case studies",fontsize=6.9,va="center",color="#34546d")
    ax.text(.032,.795,"A local ice cream shop wants\n"
            "to increase its revenue during\n"
            "the winter months. What are\n"
            "three practical ways it could\n"
            "do so?",fontsize=7.2,ha="left",va="top",linespacing=1.3)
    ax.text(.160,.464,"Prompt shown while recording",fontsize=6.7,ha="center",va="center")
    # Webcam monitor with a neutral line-drawn person, not a real image.
    ax.add_patch(FancyBboxPatch((.370,.598),.260,.275,
                 boxstyle="round,pad=0.003,rounding_size=.008",facecolor="#e5ebef",edgecolor="#8d9aa5",lw=.7))
    ax.add_patch(Ellipse((.500,.886),.006,.018,facecolor="#536a7c",edgecolor="none"))
    ax.add_patch(Ellipse((.500,.763),.044,.127,facecolor="#c5d1d9",edgecolor="#596f7f",lw=.8))
    ax.add_patch(Arc((.500,.606),.132,.215,theta1=0,theta2=180,color="#596f7f",lw=1.1))
    ax.add_patch(Rectangle((.487,.568),.026,.027,facecolor="#8d9aa5",edgecolor="none"))
    ax.plot([.457,.543],[.565,.565],color="#8d9aa5",lw=1.4)
    # Microphone icon and recording status, no artificial signal trajectory.
    ax.add_patch(Ellipse((.394,.505),.012,.042,facecolor="#657f91",edgecolor="none"))
    ax.add_patch(Arc((.394,.504),.022,.067,theta1=180,theta2=360,color="#657f91",lw=.8))
    ax.plot([.394,.394],[.469,.482],color="#657f91",lw=.8)
    ax.add_patch(Ellipse((.429,.505),.009,.027,facecolor="#b84c40",edgecolor="none"))
    ax.text(.442,.505,"84 clips · 127.43 min",ha="left",va="center",fontsize=7.0)
    ax.text(.500,.445,"7 people: 3 assigned AI / 4 unassisted",ha="center",va="center",fontsize=6.5)
    # Replay controls, interval timeline and activity chips are schematic.
    ax.add_patch(Rectangle((.705,.734),.080,.132,facecolor="#e2e8ec",edgecolor="#9daab4",lw=.6))
    ax.add_patch(Polygon([[.732,.763],[.732,.837],[.759,.800]],facecolor="#657f91",edgecolor="none"))
    ax.text(.800,.809,"Play / pause",ha="left",va="center",fontsize=7.1)
    ax.text(.800,.750,"Quote ≤10 s; labels overlap",ha="left",va="center",fontsize=6.3)
    ax.plot([.710,.970],[.692,.692],color="#8d9aa5",lw=.9)
    for xx in np.linspace(.710,.970,6):ax.plot([xx,xx],[.681,.701],color="#8d9aa5",lw=.55)
    ax.add_patch(Rectangle((.720,.640),.075,.022,facecolor=MODE_COLORS[2],edgecolor="none"))
    ax.add_patch(Rectangle((.780,.608),.095,.022,facecolor=MODE_COLORS[3],edgecolor="none"))
    ax.add_patch(Rectangle((.852,.576),.094,.022,facecolor=MODE_COLORS[4],edgecolor="none"))
    for x,w,label,color in [(.706,.087,"Working out",MODE_COLORS[2]),(.802,.070,"Wording",MODE_COLORS[3]),(.881,.097,"Following",MODE_COLORS[4])]:
        ax.add_patch(FancyBboxPatch((x,.513),w,.041,boxstyle="round,pad=.002,rounding_size=.004",facecolor=color,edgecolor="none",alpha=.16))
        ax.text(x+w/2,.534,label,ha="center",va="center",fontsize=5.8,color="#25343f")
    ax.text(.713,.455,"6 protocol modes",ha="left",va="center",fontsize=6.7)
    ax.add_patch(FancyBboxPatch((.886,.437),.089,.040,boxstyle="round,pad=.003,rounding_size=.004",facecolor="#3d6e97",edgecolor="none"))
    ax.text(.930,.457,"Save quote",ha="center",va="center",fontsize=6.2,color="white")
    for a,b in [(.317,.347),(.654,.683)]:
        ax.add_patch(FancyArrowPatch((a,.718),(b,.718),arrowstyle="-|>",mutation_scale=9,color="#56636e",lw=.8))
    # Compact lower model branches, with separate dashed training-reference link.
    boxes=[(.035,.135,.240,.155,"Qualified 5-s\naudio / visual features"),
           (.355,.230,.300,.102,"6 mode scores → 18 summaries"),
           (.355,.105,.300,.102,"Direct 18 inputs or selected 1–3"),
           (.803,.135,.188,.155,"Person's assigned\ncondition")]
    for x,y,w,h,label in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.003,rounding_size=.005",facecolor="#edf2f5",edgecolor="#8c9da9",lw=.6))
        ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=7.1,linespacing=1.15)
    for xy1,xy2 in [((.276,.259),(.350,.281)),((.276,.166),(.350,.156)),((.658,.281),(.798,.238)),((.658,.156),(.798,.184)),((.405,.425),(.230,.296))]:
        ax.add_patch(FancyArrowPatch(xy1,xy2,arrowstyle="-|>",mutation_scale=8,color="#56636e",lw=.7))
    ax.add_patch(FancyArrowPatch((.838,.425),(.585,.335),arrowstyle="-|>",mutation_scale=8,
                 color="#876344",lw=.8,linestyle=(0,(3,2)),connectionstyle="arc3,rad=.05"))
    ax.text(.695,.370,"reports: training reference only",ha="center",va="center",fontsize=6.2,color="#7e5a3d")
    ax.text(.156,.350,"12 fixed questions + final reading task",ha="center",va="center",fontsize=6.5,color="#344553")
    ax.text(.5,.047,"SCHEMATIC, not screenshots or participant images. Whole-person holdout; fit preprocessing/selection on training people only.",
            ha="center",va="center",fontsize=6.7,color="#344553")
    save_figure(fig, "fig1-study-pipeline")
    return {
        "caption": "Study protocol and two analysis routes (schematic). Seven participants were assigned one condition each and completed twelve fixed mock-interview questions, followed by reading/paraphrasing. Camera/microphone recordings and retrospective replay reports are separate evidence sources. Reports provide Stage1 training references; a held-out participant's reports do not enter its score generator. The mode route uses six model-score sequences summarized by mean, standard deviation and adjacent absolute change; the direct route uses eighteen behavioral inputs, optionally selecting one to three within training folds. Both predict participant-level assigned condition under participant holdout; actual AI exposure/uptake is unverified.",
        "size_inches": [7, 2.3], "kind": "source-faithful schematic; exact public case-01 prompt; generic screen layout/person/microphone icons; no participant image or measured trajectory simulated",
    }


def build_participant_patterns(root, data_dir):
    profile_rel = "research/feature-relatedness-2026-12-07/reported-modes/participant_mode_profiles.csv"
    feature_rel = "research/feature-relatedness-2026-12-07/redundancy/selected_person_feature_matrix.csv"
    profiles = read_csv(root / profile_rel)
    features = {r["participant_id"]: r for r in read_csv(root / feature_rel)}
    rows = []
    for r in sorted(profiles, key=lambda r: r["alias"]):
        alias = r["alias"]
        assert alias.startswith("P") and len(alias) == 3
        rows.append({"participant_alias": alias, "assigned_assisted": int(r["target"]),
                     "wording_reported_percent": 100 * float(r["wording"]),
                     "working_out_reported_percent": 100 * float(r["working-out"]),
                     "camera_gaze_pitch_deg": float(features[alias][GAZE])})
    assert len(rows) == 7 and sum(r["assigned_assisted"] for r in rows) == 3
    write_csv(data_dir / "fig3-participant-patterns.csv", rows)
    specs = [
        ("wording_reported_percent", "(a) Choosing wording", "Reported time (%)", (0, 64)),
        ("working_out_reported_percent", "(b) Working out", "Reported time (%)", (0, 64)),
        ("camera_gaze_pitch_deg", "(c) Estimated gaze pitch", "Camera-relative degrees", (-5, 5)),
    ]
    expected = {"wording_reported_percent": [30.73, 10.82],
                "working_out_reported_percent": [12.97, 34.28],
                "camera_gaze_pitch_deg": [1.96, -1.65]}
    means = {}
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.0))
    fig.subplots_adjust(left=.067, right=.982, bottom=.29, top=.84, wspace=.43)
    for ax, (field, title, ylabel, ylim) in zip(axes, specs):
        ax.set_title(title, loc="left", weight="bold", pad=5, fontsize=8.6)
        means[field] = {}
        for x, condition, color, marker in [(0, 1, COLOR_A, "^"), (1, 0, COLOR_U, "o")]:
            group = [r for r in rows if r["assigned_assisted"] == condition]
            offsets = np.linspace(-.13, .13, len(group))
            for offset, r in zip(offsets, group):
                y = r[field]
                ax.scatter(x + offset, y, s=23, marker=marker, c=color,
                           edgecolors="white", linewidths=.4, zorder=4)
                adjustments = {
                    ("wording_reported_percent","P04"):(-3,-2,"right"),
                    ("wording_reported_percent","P05"):(3,3,"left"),
                    ("working_out_reported_percent","P02"):(-3,5,"right"),
                    ("working_out_reported_percent","P04"):(3,5,"left"),
                    ("working_out_reported_percent","P05"):(3,-3,"left"),
                    ("working_out_reported_percent","P03"):(-3,5,"right"),
                    ("working_out_reported_percent","P06"):(3,-3,"left"),
                    ("camera_gaze_pitch_deg","P02"):(-3,-3,"right"),
                    ("camera_gaze_pitch_deg","P04"):(3,4,"left"),
                }
                dx,dy,ha = adjustments.get((field,r["participant_alias"]),(3,0,"left"))
                ax.annotate(r["participant_alias"], (x + offset, y),
                            xytext=(dx,dy), textcoords="offset points",ha=ha,
                            fontsize=6.2, va="center", color="#25343f")
            mean = float(np.mean([r[field] for r in group]))
            means[field]["A" if condition else "U"] = mean
            ax.plot([x-.23, x+.23], [mean, mean], color="black", lw=1.45, zorder=3)
        assert all(round(means[field][k],2)==v for k,v in zip(["A","U"],expected[field])), (field, means[field])
        vals = [(f"{means[field][k]:+.2f}" if field=="camera_gaze_pitch_deg" else f"{means[field][k]:.2f}") for k in ["A","U"]]
        ax.set(xlim=(-.4, 1.45), ylim=ylim, xticks=[0, 1],
               xticklabels=["A (n=3)\nmean "+vals[0],"U (n=4)\nmean "+vals[1]])
        ax.tick_params(axis="x",labelsize=7.1,pad=4)
        ax.set_ylabel(ylabel, fontsize=7.6)
        ax.grid(axis="y", color="#e0e4e8", linewidth=.45, zorder=0)
        ax.tick_params(length=2.5)
        ax.spines["bottom"].set_position(("outward", 2))
    fig.text(.51, .012, "Each point is one participant; black bars show group means.  A/U are assigned conditions.",
             ha="center", va="bottom", fontsize=7.0)
    save_figure(fig, "fig3-participant-patterns")
    return {
        "caption": "Individual participants and descriptive group means. A denotes assigned AI assistance (n=3); U denotes assigned no external assistance (n=4), not authenticated use. Reported shares are each activity's interval union divided by the six-protocol-report union within a response; usable responses are averaged equally within each person, then people equally within groups. Cross-label overlap is permitted. Gaze is an uncalibrated camera-relative estimate averaged over qualified selected windows within responses, then equally over responses and people. Black bars and values beneath the groups are group means; no confidence interval or corrected group effect is claimed.",
        "size_inches": [7, 2.0], "sources": [source_record(root, profile_rel), source_record(root, feature_rel)],
        "group_means": means, "data": "figure-data/fig3-participant-patterns.csv",
    }


def window_key(r):
    return (r["participant_id"], r["response_id"], float(r["start"]), float(r["end"]))


def question_key(question):
    family, number = question.rsplit("-", 1)
    return ({"case": 0, "fermi": 1, "estimation": 1, "logic": 2, "behavioral": 3}.get(family, 9), int(number))


def merged_spans(spans):
    result = []
    for start, end in sorted(spans):
        if result and start <= result[-1][1] + 1e-8:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def build_real_excerpt(root, data_dir):
    prefix = "reproducibility/cohort-seven-person-2026-12-07/"
    feature_rel = prefix + "features/all_source_windows.jsonl.gz"
    label_rel = prefix + "models/labels/temporal_all_source_windows.jsonl.gz"
    probability_rel = prefix + "models/recording_probability_sequences.jsonl.gz"
    features = {window_key(r): r for r in read_jsonl(root/feature_rel) if r.get("role") == "interview"}
    labels = {window_key(r): r for r in read_jsonl(root/label_rel) if r.get("role") == "interview"}
    recordings = [r for r in read_jsonl(root/probability_rel) if r.get("role") == "interview"]
    recordings.sort(key=lambda r: (r["participant_id"], question_key(r["question_id"])))
    chosen = None
    # Select strictly by alias, protocol question order and earliest contiguous
    # qualifying interval. No target values or prediction success rank candidates.
    for recording in recordings:
        runs, run = [], []
        for w in sorted(recording["windows"], key=lambda w: w["start"]):
            key = (recording["participant_id"], recording["response_id"], float(w["start"]), float(w["end"]))
            f, lab = features.get(key), labels.get(key)
            good = f is not None and lab is not None
            if good:
                context = f["context"]["research_activity"]
                good = (bool(f.get("analysis_selected")) and
                        f["qualification"].get(PAUSE) is True and f["qualification"].get(GAZE) is True and
                        finite(f["features"].get(PAUSE)) and finite(f["features"].get(GAZE)) and
                        finite(context.get("source_speech_fraction")) and context["source_valid_audio_fraction"] >= .8 and
                        all(lab["target_masks"].get(mode) is True and finite(lab["target_fractions"].get(mode)) and
                            finite(w["probabilities"].get(mode)) for mode in MODES))
            if good:
                if run and abs(run[-1]["w"]["end"]-w["start"]) > 1e-8:
                    runs.append(run); run=[]
                run.append({"f": f, "l": lab, "w": w})
            elif run:
                runs.append(run); run=[]
        if run: runs.append(run)
        for run in runs:
            if run[-1]["w"]["end"]-run[0]["w"]["start"] >= 45:
                chosen = (recording, run[:12]); break
        if chosen: break
    assert chosen is not None, "No qualifying >=45-second real excerpt"
    recording, run = chosen
    alias, question = recording["participant_id"], recording["question_id"]
    start, end = run[0]["w"]["start"], run[-1]["w"]["end"]
    safe_rows, span_rows = [], []
    protocol_spans = {mode: [] for mode in MODES}
    training_people = set()
    for item in run:
        f, lab, w = item["f"], item["l"], item["w"]
        context = f["context"]["research_activity"]
        provenance = w["prediction_provenance"]
        assert provenance["out_of_fold"] is True and provenance["probability_calibrated"] is False
        assert alias not in provenance["training_participants"]
        assert alias in provenance["held_out_participants"]
        assert all(p.startswith("P") and len(p)==3 for p in provenance["training_participants"])
        training_people.update(provenance["training_participants"])
        row = {"participant_alias": alias, "question_id": question,
               "start_s": w["start"], "end_s": w["end"], "analysis_selected": True,
               "source_audio_valid_fraction": context["source_valid_audio_fraction"],
               "gaze_valid_fraction": f["valid_fraction"][GAZE],
               "vad_speech_fraction": context["source_speech_fraction"],
               "internal_pause_fraction": f["features"][PAUSE],
               "gaze_pitch_deg": f["features"][GAZE],
               "pause_qualified": f["qualification"][PAUSE],
               "gaze_qualified": f["qualification"][GAZE],
               "known_report_seconds": lab["report_coverage"]["substantive_known_seconds"],
               "report_targets_qualified": all(lab["target_masks"][m] for m in MODES),
               "prediction_person_held_out": True, "scores_calibrated": False}
        for mode in MODES:
            row["reported_occupancy_"+mode] = lab["target_fractions"][mode]
            row["heldout_score_"+mode] = w["probabilities"][mode]
        for segment in lab["report_segments"]:
            for mode in MODES:
                if mode in segment["substantive_label_ids"]:
                    protocol_spans[mode].append([max(start,segment["start"]),min(end,segment["end"])])
        safe_rows.append(row)
    for mode in MODES:
        protocol_spans[mode] = merged_spans(protocol_spans[mode])
        span_rows.extend({"participant_alias":alias,"question_id":question,"reported_mode":mode,
                          "start_s":a,"end_s":b} for a,b in protocol_spans[mode])
    write_csv(data_dir/"fig2-real-window-data.csv", safe_rows)
    write_csv(data_dir/"fig2-reported-interval-unions.csv", span_rows)
    # A single exact source row is supplied for an editable paper table.
    example = {k:safe_rows[0][k] for k in ["participant_alias","question_id","start_s","end_s",
               "vad_speech_fraction","internal_pause_fraction","gaze_pitch_deg","known_report_seconds",
               "reported_occupancy_working-out","heldout_score_taking-in","heldout_score_working-out",
               "source_audio_valid_fraction","gaze_valid_fraction"]}
    write_csv(data_dir/"fig2-example-first-window.csv", [example])

    fig = plt.figure(figsize=(7, 2.5))
    grid = fig.add_gridspec(3, 1, left=.137, right=.894, bottom=.14, top=.845,
                           hspace=.25, height_ratios=[.82,1,1])
    ax = fig.add_subplot(grid[0]); ar = fig.add_subplot(grid[1],sharex=ax); ap = fig.add_subplot(grid[2],sharex=ax)
    edges = [r["start_s"] for r in safe_rows]+[safe_rows[-1]["end_s"]]
    speech = [r["vad_speech_fraction"] for r in safe_rows]
    pauses = [r["internal_pause_fraction"] for r in safe_rows]
    gaze = [r["gaze_pitch_deg"] for r in safe_rows]
    ls = ax.stairs(speech, edges, color="#386f9b", lw=1.15, label="VAD speech")
    lp = ax.stairs(pauses, edges, color="#825a9d", lw=1.15, label="Internal pause")
    ax.set(ylim=(-.04,1.06),yticks=[0,1]); ax.set_ylabel("Audio\nfraction",rotation=0,ha="right",va="center",labelpad=16,fontsize=7)
    ag = ax.twinx(); lg = ag.stairs(gaze, edges,color="#b75f26",lw=1.1,label="Gaze pitch")
    ag.spines["right"].set_visible(True); ag.spines["top"].set_visible(False)
    ag.tick_params(axis="y",labelsize=6.5,length=2,colors="#965020")
    ag.set_ylabel("Gaze pitch (°)",fontsize=7,rotation=90,labelpad=5,color="#965020")
    ax.tick_params(axis="y",labelsize=6.5,length=2)
    ax.legend([ls,lp,lg],["VAD speech","Internal pause","Gaze pitch"],loc="lower left",bbox_to_anchor=(0,1.03),
              frameon=False,ncol=3,fontsize=6.8,handlelength=1.6,columnspacing=1.1,borderpad=0)
    ax.text(1.0,1.34,f"{alias} · {question} · {start:g}–{end:g} s",transform=ax.transAxes,
            ha="right",va="bottom",fontsize=8.1,weight="bold")
    for i,mode in enumerate(MODES):
        ar.add_patch(Rectangle((start,i-.42),end-start,.84,facecolor="#f0f1f3",edgecolor="none"))
        for a,b in protocol_spans[mode]:
            ar.add_patch(Rectangle((a,i-.42),b-a,.84,facecolor=MODE_COLORS[i],edgecolor="none"))
    ar.set(ylim=(5.5,-.5),yticks=range(6),yticklabels=MODE_LABELS)
    ar.tick_params(axis="y",length=0,labelsize=6.6,pad=3)
    box=ar.get_position();fig.text(.018,(box.y0+box.y1)/2,"Reports",ha="center",va="center",rotation=90,fontsize=7.1,weight="bold")
    matrix = np.array([[r["heldout_score_"+mode] for r in safe_rows] for mode in MODES])
    mesh = ap.pcolormesh(edges,np.arange(7)-.5,matrix,cmap="Blues",vmin=0,vmax=1,shading="flat",linewidth=0)
    ap.set(ylim=(5.5,-.5),yticks=range(6),yticklabels=MODE_LABELS)
    ap.tick_params(axis="y",length=0,labelsize=6.6,pad=3)
    box=ap.get_position();fig.text(.018,(box.y0+box.y1)/2,"Scores",ha="center",va="center",rotation=90,fontsize=7.1,weight="bold")
    cax=fig.add_axes([.91,.14,.012,.228]); cb=fig.colorbar(mesh,cax=cax,ticks=[0,.5,1])
    cb.ax.tick_params(length=2,labelsize=6.2,pad=2)
    cb.ax.set_title("Score",fontsize=6.6,pad=3)
    for a in [ax,ar,ap]:
        a.set_xlim(start,end);a.spines["top"].set_visible(False);a.spines["right"].set_visible(False)
        a.spines["left"].set_visible(a is ax)
    for a in [ax,ar]:a.tick_params(axis="x",bottom=False,labelbottom=False);a.spines["bottom"].set_visible(False)
    ap.set_xticks(np.arange(start,end+1,10));ap.tick_params(axis="x",length=2.3,labelsize=7)
    ap.set_xlabel("Elapsed recording time (s)",fontsize=7.3,labelpad=2)
    save_figure(fig,"fig2-real-recording-excerpt")
    assert all(r["pause_qualified"] and r["gaze_qualified"] and r["report_targets_qualified"] for r in safe_rows)
    return {
        "caption": "A real, deterministically selected recording excerpt: the lowest participant alias's first protocol response with at least 45 contiguous qualified seconds (P01, first case question, 0–50 s). It was not selected for successful prediction and is not claimed representative. The upper traces are five-second VAD speech fraction, internal bounded-pause fraction and camera-relative gaze pitch; pause is not all silence and is not the complement of speech. The middle bands show all six replay-report tracks at their recorded boundaries, merging adjacent same-mode selections only for display; empty gray tracks mean no substantive report of that mode during known time, not missing data or psychological absence. The lower heatmap shows the six continuous participant-held-out scores (trained without P01), not calibrated probabilities. All ten displayed windows meet the shown audio/gaze/report eligibility rules; no unqualified window is substituted with zero. Reports are retrospective accounts, not independent cognitive ground truth.",
        "size_inches":[7,2.5],"sources":[source_record(root,p) for p in [feature_rel,label_rel,probability_rel]],
        "selection_rule":"Lowest alias, protocol question order, earliest contiguous >=45-second run satisfying finite qualified pause/gaze, >=80% valid audio, assessable six-mode reports and finite participant-held-out scores; show at most60seconds. Target values/prediction success never rank candidates.",
        "selected":{"participant_alias":alias,"question_id":question,"start_s":start,"end_s":end,
                    "recording_duration_s":recording["source_duration_seconds"],"windows":len(safe_rows),
                    "training_participant_aliases":sorted(training_people),"held_out_alias":alias,
                    "all_windows_qualified":True,"all_known_report_seconds":[r["known_report_seconds"] for r in safe_rows],
                    "report_interval_unions":protocol_spans},
        "example_first_window":example,
        "data":["figure-data/fig2-real-window-data.csv","figure-data/fig2-reported-interval-unions.csv","figure-data/fig2-example-first-window.csv"],
        "alignment":"Exact join on original participant,response,start,end within source copies, followed by removal of source identifiers; all display times are recording-relative seconds, not wall clock.",
        "field_semantics":{
            "vad_speech_fraction":"source VAD speech seconds / valid source-audio seconds; explanatory context descriptor, not an additional original18 predictor",
            "internal_pause_fraction":"fully observed internal bounded-pause overlap / valid source-audio duration; excludes unbounded leading/trailing silence",
            "gaze_pitch_deg":"OpenFace camera-relative mean pitch in degrees; not anatomically calibrated screen position",
            "reported_occupancy_MODE":"mode-specific report interval union / substantive known report union in the window; modes overlap",
            "heldout_score_MODE":"saved independent sigmoid score from a Stage1 model excluding this participant; uncalibrated",
            "source_audio_valid_fraction":"valid source-audio seconds /5; >=0.8 throughout this excerpt",
            "gaze_valid_fraction":"valid model-gaze seconds /5",
            "qualification_flags":"copied feature-specific eligibility flags; all shown are true, zero values remain observed zeros",
        },
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    fallback=REPO/".local-data/github-publish"
    default=REPO if (REPO/"reproducibility/cohort-seven-person-2026-12-07").exists() else fallback
    parser.add_argument("--source-repo","--source-root",dest="source_root",type=Path,
                        default=default if default.exists() else REPO)
    parser.add_argument("--only",choices=["all","fig1"],default="all",
                        help="Refresh only the schematic while preserving existing measured figure bytes")
    args=parser.parse_args(); root=args.source_root.resolve()
    data_dir=HERE/"figure-data";data_dir.mkdir(parents=True,exist_ok=True)
    previous_path=data_dir/"figure-provenance.json"
    measured_before={p.name:sha(p) for p in (HERE/"figures").glob("fig[23]-*")}
    if args.only=="fig1":
        previous=json.loads(previous_path.read_text())
        figures=previous["figures"]
        figures["fig1-study-pipeline"]=build_protocol()
    else:
        figures={"fig1-study-pipeline":build_protocol(),
                 "fig2-real-recording-excerpt":build_real_excerpt(root,data_dir),
                 "fig3-participant-patterns":build_participant_patterns(root,data_dir)}
    manifest={"purpose":"Source-backed scientific illustrations; no extraction, model fitting, selection experiment or validation rerun",
              "created_date":"2026-12-10","png_dpi":300,"svg_text_editable":True,
              "privacy":"Only repository aliases, question aliases, relative elapsed seconds and derived numeric measurements. No faces,audio,transcript,original response/source identifiers or local source paths copied into figure data.",
              "figures":figures}
    sourcepaths=["research/pilot-report-readiness-2026-12-07/ia-design/protocol-audit.md",
                 "research/pilot-report-2026-12-07/contributions/numeric-manifest.json",
                 "Sources/InterviewPilot/Resources/questions.json",
                 "Sources/InterviewPilot/AnnotationEditor.swift",
                 "Sources/InterviewPilot/InterviewPilotApp.swift"]
    question_bank=json.loads((root/sourcepaths[2]).read_text())
    prompt=next(q["prompt"] for q in question_bank["questions"] if q["id"]=="case-01")
    assert prompt=="A local ice cream shop wants to increase its revenue during the winter months. What are three practical ways it could do so?"
    manifest["figures"]["fig1-study-pipeline"]["sources"]=[source_record(root,p) for p in sourcepaths]
    manifest["figures"]["fig1-study-pipeline"]["public_question_prompt_verbatim"]=prompt
    captions=["# Figure captions and source-data guide",""]
    for name,data in manifest["figures"].items():captions.extend(["## "+name,"",data["caption"],""])
    (data_dir/"CAPTIONS.md").write_text("\n".join(captions),encoding="utf-8")
    manifest["outputs"]=[{"path":str(p.relative_to(HERE)),"sha256":sha(p),"bytes":p.stat().st_size}
                         for folder in [HERE/"figures",data_dir] for p in sorted(folder.iterdir()) if p.is_file() and p.name!="figure-provenance.json"]
    (data_dir/"figure-provenance.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if args.only=="fig1":
        assert measured_before=={p.name:sha(p) for p in (HERE/"figures").glob("fig[23]-*")},"Measured figures changed during schematic-only refresh"
    print(json.dumps({"figures":list(manifest["figures"]),"real_example":manifest["figures"]["fig2-real-recording-excerpt"]["selected"],"group_means":manifest["figures"]["fig3-participant-patterns"]["group_means"]},indent=2))


if __name__=="__main__":main()
