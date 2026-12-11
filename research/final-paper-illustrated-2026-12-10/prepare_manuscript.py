"""Prepare the illustrated short paper from the reviewed revision and frozen facts."""
from pathlib import Path
import csv
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PUB = ROOT if (ROOT / 'reproducibility/cohort-seven-person-2026-12-07').is_dir() else ROOT / '.local-data/github-publish'
BASE = 'fcf300040946a639c0f2bee36aad875a619119bb'
old = json.loads(subprocess.check_output([
    'git', 'show', BASE + ':research/final-submission-2026-12-08/manuscript.json'
], cwd=PUB))
para = lambda text: {'type': 'paragraph', 'text': text}
figure = lambda number, name, caption: {
    'type': 'figure', 'id': 'fig' + str(number),
    'path': 'figures/' + name + '.png', 'span': 'full',
    'width_inches': 7, 'caption': 'Figure ' + str(number) + '. ' + caption,
    'alt': caption,
}

paper = {
    'title': old['title'], 'authors': old['authors'],
    'affiliation': 'Northwestern University',
    'abstract': (
        'Can camera and microphone recordings help explain how people construct an interview answer when AI assistance is available? '
        'Seven participants answered twelve mock-interview questions in a desktop application and reported their activities while replaying each response. '
        'Three were assigned AI assistance and four were assigned no external assistance. '
        'A 20-field measurement core qualified in 90.2% of selected five-second windows. '
        'Assisted participants reported a larger share of choosing wording and a smaller share of working out answers; neither contrast survived correction for multiple comparisons. '
        'Language patterns varied by task, and camera-relative gaze differences had plausible contextual alternatives. '
        'Automatic activity recognition was weak. Two condition models each classified five of seven people correctly, against four for always predicting unassisted, with different errors. '
        'We contribute an implemented pipeline, inspectable aligned data and specific measurement checks for a better-controlled study, rather than a validated detector of actual AI use.'
    ),
    'keywords': ['Multimodal learning analytics', 'interaction analysis', 'AI assistance', 'participant-held-out validation'],
    'ccs': 'Human-centered computing → Empirical studies in HCI.',
    'sections': [
        {'heading': 'Introduction and research questions', 'blocks': [
            para("An interview answer can combine a respondent's own work with external suggestions. If the answer is used to judge that person's ability, how it was produced matters. A pause or a downward glance could accompany reading, remembering, planning or checking notes. Our motivation is to investigate observable evidence of undisclosed assistance while testing whether those cues have more ordinary explanations."),
            para('We studied this problem in a self-guided mock interview, using camera/microphone recordings and participant replay reports. We asked: RQ1, which measurements meet explicit quality rules? RQ2, how do reported activities and measured behavior differ across assigned conditions? RQ3, can compact models recognize reported activities and predict the condition of a new participant, directly from behavior or through predicted activities? Figure 1 shows what participants did and what the two modeling routes receive.'),
            para('The target is assigned condition. We did not authenticate when participants saw or used individual AI suggestions. The activity reports are retrospective references, not direct observations of private thought.'),
        ]},
        {'heading': 'Background and analytical rationale', 'blocks': [
            para('Heller studies embodied displays of thinking; Nielsen examines how talk and note-taking overlap, stop and resume [4,7]. These studies motivate gaze, posture, speech and intermittency measurements interpreted in context. They do not validate our six report categories. Interaction analysis (IA) informs the measurement design; detailed sequence-level IA remains future work.'),
            para('Multimodal learning analytics (MMLA) motivates synchronizing sensory streams, while EZ-MMLA provides practical tools and cautions about measurement limits [8,12]. Our custom offline pipeline combines interpretable speech, lexical and visual features with qualification masks. Research on filled pauses motivates inspecting disfluency candidates [2]; conditional phrases remain exploratory lexical probes. Cognitive offloading and task-dependent AI-work results motivate a redistribution hypothesis, without equating assistance with less thinking [3,9].'),
            para('Each outer training fold has only six people. We use L2-regularized logistic models for coefficient shrinkage [6], independent sigmoid outputs for overlapping reports, and compact sequence summaries rather than training a new deep sequence classifier. The extractors include pretrained neural models. Entire participants are held out to match prediction for a new person [10]. Preprocessing, ranking and tuning repeat inside training folds [13,14]; earlier feature development and repeated inspection of this cohort still limit evaluation [1]. Class-specific errors expose failures hidden by overall accuracy [11].'),
        ]},
        {'heading': 'Study design and collected data', 'blocks': [
            figure(1, 'fig1-study-pipeline', 'Study and analysis overview (schematic). Each answer produces a camera/microphone clip and replay intervals. Both condition-prediction routes use participant-held-out evaluation. Assigned assistance is distinct from verified suggestion uptake.'),
            para('Our exploratory expectation was a larger reported wording share and smaller working-out share with assistance. Activity scores might provide an interpretable intermediate representation. No dated pre-data hypothesis record is available, so these expectations organize exploratory analysis rather than confirmatory tests.'),
            para('We analyzed seven participants: three researcher-assigned Cluely assistance and four assigned no external assistance. The desktop app displayed twelve fixed-order prompts: three case, three estimation, three logic and three behavioral questions. For example: "A local ice cream shop wants to increase its revenue during the winter months. What are three practical ways it could do so?" Participants answered aloud and could write notes. The app recorded camera and microphone directly; a video call was unnecessary. Prompts remained visible after recording began, with an optional Read prompt aloud control. The study did not capture screen content or a timestamped feed of AI suggestions.'),
            para("The assisted instructions specified Cluely's free plan as the only external assistance, a fresh session for each answer, and stopping it before replay and the final reading task. Unassisted instructions prohibited AI, searches and prepared material. These instructions and confirmations do not verify compliance. A final task asked participants to consult a short library-booking passage and explain its rules in their own words."),
            para('After an answer, the participant replayed the clip, selected an interval and labeled what they remembered doing. Choices were taking in information, remembering, working out an answer, choosing wording, following existing wording and mixed activity; custom and uncertain reports were allowed. Different labels could overlap, and each individual selection was capped at ten seconds. Thus "following wording" is a participant report, not proof of reading AI text.'),
            para('The corpus contains 84 interview responses (127.43 media minutes), within 105 movies including practice, final reading and device checks. Reviewed-time coverage was 96.31%, but 678 of 827 intervals lasted at least 9.9 seconds, and reporting delays ranged from seconds to days. High coverage therefore does not validate timing or shared label meanings.'),
        ]},
        {'heading': 'Measurements and learning pipeline', 'blocks': [
            para('A recording is the response-level unit; its elapsed-time intervals align audio, video-derived measurements and replay reports. The pipeline creates five-second rows containing participant alias, response ID, start/end time, feature values, qualification flags and reported occupancy. Saved held-out predictions add six mode scores. Condition is a person-level target, repeated across that person\'s responses, not a new independent outcome for every window.'),
            para('We use Silero voice-activity detection (VAD), Praat/Parselmouth acoustics, faster-whisper automatic speech recognition (ASR), lexical rules, MediaPipe head/body descriptors and OpenFace 3.0 gaze [5]. Features require sufficient observed audio, visible tracking or event opportunities; failed prerequisites remain missing. Internal pauses are fully observed VAD gaps of at least 0.2 s between speech segments. There are 79 numeric fields: 64 observed behavioral fields, 13 with no qualified measurement and two quality diagnostics. Table 1 distinguishes the original 18 model inputs from the later 20-field availability core. Exact names, units and rules accompany the submission.'),
            {'type': 'table', 'id': 'features', 'columns': ['Family and examples', 'Model', 'Core'], 'rows': [
                ['Speech: pauses; word/phrase repetitions; conditional and tentative candidates', '7', '12'],
                ['Head: pitch, yaw, angular speed; model also uses relative hold', '4', '3'],
                ['Gaze: pitch/yaw; relative excursion occupancy/count and returns', '7', '5'],
            ], 'caption': 'Table 1. Different inventories: model 18, descriptive core 20. The core adds five lexical counts and omits head hold, gaze speed and non-speech gaze-excursion occupancy. Angles are uncalibrated camera-relative estimates; lexical hits are candidates.'},
            para('Figure 2 makes one real response inspectable. It shows the first 50 seconds of P01\'s first case answer, selected by alias and question order. Adjacent replay selections are combined visually. Speech, gaze and the report bands share the same recording clock, whereas the features and predicted scores use five-second windows. This example illustrates the data structure, not a representative performance estimate.'),
            figure(2, 'fig2-real-recording-excerpt', 'Real aligned excerpt: P01, first case response, 0–50 s. Upper traces are five-second summaries. Reports combine adjacent selections; model scores come from a fold excluding P01. They are independent, uncalibrated sigmoid scores and need not sum to one. First-window values are described below; all ten rows are supplied as CSV. No participant image or transcript is reproduced.'),
            para('For 0–5 s, P01 reports working out throughout the known interval. Detected-speech fraction is 0; internal-pause fraction is also 0 because leading silence is not a bounded internal pause. Estimated gaze pitch is -1.39 degrees. The model scores taking-in at .396 and working-out at .089. A low working-out score despite that report makes the recognition problem visible.'),
            para('Reported group shares divide each mode\'s interval union by time covered by any of the six nonuncertain protocol reports, then average usable responses within people and people within groups. Shares can overlap. Stage 1 instead predicts each mode\'s occupancy within substantive known report time, including custom reports. A window needs four known seconds out of five; 1,423 of 1,487 full-source windows from 82 responses qualify. The remaining 64 are excluded from mode fitting and metrics, not labeled negative. Each response contributes total weight one. Six independent L2 sigmoid models use C = 1. For precision/recall, reference-positive means reported occupancy >= .5; prediction cutoffs are assessed separately.'),
            para('Stage 2 summarizes each response\'s six score sequences by mean, standard deviation and mean adjacent absolute change, then averages response descriptors within a person. These 18 descriptors enter a C = 1 L2 logistic condition model. Nested participant cross-fitting keeps held-out reports out of their score generator. Direct models instead aggregate observed features within responses and people. Sparse models rank by absolute training-fold rank-biserial separation; inner participant holdout selects k in {1,2,3} and C in {.01,.1,1} by mean Brier loss (squared probability error). Imputation and scaling also exclude the held-out person.'),
            para('A later automatic prompt-region mask yields 1,410 selected-response windows; it checks sensitivity to prompt-related content, without verifying speaker identity. Exploratory comparisons enumerate all 35 assignments of three of seven people, with separate corrections for reported modes and raw features. These exchangeability references are not causal randomization tests.'),
        ]},
        {'heading': 'Preliminary results', 'blocks': [
            para('RQ1: the 20-field core jointly qualifies in 1,272/1,410 selected windows (90.2%). This measures availability, not measurement accuracy. The original 18 inputs are jointly available in only 76.2%. Conditional body/hand measures have fewer opportunities. Pupil response and calibrated target-specific gaze remain unavailable.'),
            figure(3, 'fig3-participant-patterns', 'Every participant, not independent windows: assigned assisted (n = 3) and unassisted (n = 4). Points show person summaries; bars show equal-person group means. Report shares use protocol-labeled time. Gaze is a model-angle estimate. These descriptive contrasts do not survive their respective multiple-testing corrections.'),
            para('RQ2: Figure 3 shows larger reported wording share for assigned-assisted people (30.73% versus 10.82%, +19.91 percentage points) and smaller working-out share (12.97% versus 34.28%, -21.31 points). No mode contrast survives six-mode correction; wording Benjamini-Hochberg q = .3429. P01, assigned unassisted, reports the most following-existing-wording time (54.11%). The reported category does not uniquely identify the assigned-assisted group.'),
            para('Gaze pitch differs by 3.61 degrees (+1.96 versus -1.65). A 1.68-degree difference also appears in the final task. The interview-minus-final change contrast is +1.93 degrees but becomes -0.10 when P05 is omitted; P05 remains in our analyses. Conditional-candidate rates also reverse by task: assisted/unassisted means per 1,000 tokens are 10.76/1.53 for estimation, but 5.76/8.61 for case questions. These contextual checks weaken a general psychological interpretation. Complete observed rank separation for gaze and the original conditional-count descriptor still yields only 4/7 and 5/7 single-feature held-out decisions. No raw-feature comparison survives correction; underlying associations remain unresolved.'),
            para('RQ3: all six mode models have worse cross-entropy (probability loss) than using each mode\'s frequency in the training data. Lowering the prediction cutoff from .5 to .3 increases taking-in recall from 6.9% to 39.2%, with 37.1% precision at .3; remembering recall remains zero. Stage 2 uses continuous scores throughout. Table 2 preserves both successful and failed condition outcomes. The original direct model fits all six training people in each fold but predicts only 1/7 held-out people correctly. The two 5/7 results have different class errors and only one more correct decision than always predicting unassisted.'),
            {'type': 'table', 'id': 'models', 'columns': ['Model and scope', 'Correct', 'A found', 'U correct'], 'rows': [
                ['Always predict U', '4/7', '0/3', '4/4'],
                ['Mode scores, full', '5/7', '1/3', '4/4'],
                ['Direct 18, selected', '1/7', '0/3', '1/4'],
                ['Sparse nested, full', '3/7', '0/3', '3/4'],
                ['Sparse nested, selected', '5/7', '2/3', '3/4'],
            ], 'caption': 'Table 2. Leave-one-participant-out condition decisions at .5. A/U denote assigned conditions. Full and selected-response scopes differ. These are seven people, not thousands of independent cases.'},
        ]},
        {'heading': 'Discussion and future work', 'blocks': [
            para('The study supports a feasible measurement process and contextual hypotheses, rather than assistance-specific behavioral markers. More reported wording is compatible with adapting external material, but following-wording reports, task reversals and final-task gaze differences show why plausible cues require context. Weak mode recognition prevents interpreting the intermediate scores as validated cognitive modes. The best direct and two-stage results also use different window scopes, so their comparison does not isolate a benefit from the intermediate representation.'),
            para('A follow-up should record actual suggestion exposure and uptake, document screen geometry, counterbalance task order and add a within-person comparison where feasible. Synchronized transcript/video/report cases should examine disagreements like Figure 2. Independent review of the 117 lexical candidates plus sampled non-events would estimate event precision and misses. A compact model should then be frozen before testing new participants. Pupil response is a possible extension after validating diameter estimates and controlling illumination and baseline. Other researchers can reuse the extraction and qualification code, aligned example and contextual checks; the present thresholds remain development settings.'),
        ]},
        {'heading': 'Limitations', 'blocks': [
            para('Seven people in one condition each cannot establish generalization or causality. More windows do not enlarge that independent sample. Fixed task order mixes task with practice/fatigue; cohort-informed feature development and repeated inspection limit evaluation. ASR, gaze, candidate-event accuracy and independent report coding remain unvalidated, and answer quality was not scored. The final reading task is neither pretreatment nor a calibrated gaze baseline. Available records do not establish recruitment, demographics or formal ethical-review details; the app\'s consent gate is not evidence of approval. Assignment does not establish actual tool use.'),
        ]},
        {'heading': 'Conclusion', 'blocks': [
            para('This pilot implements an inspectable route from recordings and replay reports to qualified features and participant-held-out predictions. It identifies workable measurements, context-dependent patterns and a weak activity-recognition step. Reliable detection of actual AI use remains unestablished. Code, derived examples, complete feature definitions and frozen results accompany this submission at https://github.com/YixuanXiao4188/Pilot-IA-MmLA; raw recordings and transcript context are excluded.'),
        ]},
    ],
    'references': old['references'],
}

# Explain the participant task before the full-width overview so page 1 is
# concrete and its second column can continue naturally into the study design.
study_blocks = next(s['blocks'] for s in paper['sections'] if s['heading'] == 'Study design and collected data')
study_overview = study_blocks.pop(0)
study_blocks.insert(2, study_overview)

for ref in paper['references']:
    ref['text'] = ref['text'].replace('10.1016/j.tics.2016.07.004', '10.1016/j.tics.2016.07.002').replace('10.1016/j.tics.2016.07.2002', '10.1016/j.tics.2016.07.002')
    match = re.search(r'https?://\S+', ref['text'])
    if match:
        ref['url'] = match.group()

OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'manuscript.json').write_text(json.dumps(paper, ensure_ascii=False, indent=2) + '\n')
lines = ['# ' + paper['title'], '', ', '.join(paper['authors']), paper['affiliation'], '', '## Abstract', paper['abstract'], '', '**Keywords:** ' + '; '.join(paper['keywords']), '', '**CCS Concepts:** ' + paper['ccs'], '']
for section in paper['sections']:
    lines += ['## ' + section['heading'], '']
    for b in section['blocks']:
        if b['type'] == 'paragraph':
            lines += [b['text'], '']
        elif b['type'] == 'figure':
            lines += ['![' + b['alt'] + '](' + b['path'] + ')', '', b['caption'], '']
        else:
            lines += ['| ' + ' | '.join(b['columns']) + ' |', '| ' + ' | '.join(['---'] * len(b['columns'])) + ' |']
            lines += ['| ' + ' | '.join(row) + ' |' for row in b['rows']]
            lines += ['', b['caption'], '']
lines += ['## References', ''] + [f"[{v['number']}] {v['text']}" for v in paper['references']]
(OUT / 'manuscript.md').write_text('\n'.join(lines) + '\n')

# Exact inventories and definitions, separate from the compact in-paper family table.
selection = json.loads((PUB / 'reproducibility/cohort-seven-person-2026-12-07/features/ml/feature_selection.json').read_text())
model = json.loads((PUB / 'reproducibility/cohort-seven-person-2026-12-07/models/stage1_feature_policy.json').read_text())['names']
definitions = json.loads((ROOT / 'research/pilot-report-2026-12-07/contributions/feature-appendix.json').read_text())['rows']
by_field = {v['field']: v for v in definitions}
with (OUT / 'feature-inventories.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=['feature', 'model18', 'core20', 'unit', 'definition', 'qualifying_rule'])
    writer.writeheader()
    for field in sorted(set(model) | set(selection['core'])):
        v = by_field[field]
        writer.writerow({'feature': field, 'model18': int(field in model), 'core20': int(field in selection['core']),
                         'unit': v['original_unit'], 'definition': v['definition'], 'qualifying_rule': v['qualifying_rule']})
all_text = ' '.join([paper['title'], ', '.join(paper['authors']), paper['affiliation'], '; '.join(paper['keywords']), paper['ccs'], paper['abstract']] + [s['heading'] for s in paper['sections']] + [b.get('text', '') + ' ' + b.get('caption', '') + ' ' + ' '.join(b.get('columns', [])) + ' ' + ' '.join(' '.join(row) for row in b.get('rows', [])) for s in paper['sections'] for b in s['blocks']] + [x['text'] for x in paper['references']])
body = ' '.join([paper['abstract']] + [b.get('text', '') for s in paper['sections'] for b in s['blocks']])
print(json.dumps({'narrative_words': len(body.split()), 'total_visible_words': len(all_text.split()), 'figures': 3, 'tables': 2, 'references': len(paper['references']), 'feature_union': len(set(model) | set(selection['core']))}))
