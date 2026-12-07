"""Render the independently read R06--R10 evidence records; no participant data."""
from pathlib import Path
import hashlib
import json
import re

BASE = Path(__file__).resolve().parents[1]

records = [
    {
        "id": "R06",
        "citation": "Clark, H. H., & Fox Tree, J. E. (2002). Using uh and um in spontaneous speaking. Cognition, 84(1), 73–111.",
        "doi": "10.1016/S0010-0277(02)00017-3",
        "publisher_url": "https://doi.org/10.1016/S0010-0277(02)00017-3",
        "full_text_url": "https://www.columbia.edu/~rmk7/HC/HC_Readings/Clark_Fox.pdf",
        "source_file": "sources/R06.pdf",
        "text_file": "sources/R06.txt",
        "version_and_access": "Publisher-formatted original paper, publicly hosted in a Columbia University course reading directory; 39 PDF pages, printed pp.73–111. Retrieved 2026-12-06. This is the original paper, not a course summary.",
        "read_coverage": "All 39 PDF pages read, including corpus definitions (§3), delay results (§4), contextual interpretations (§5), language/register variation (§6), planning/location/individual-difference analyses (§7), formulation (§8), conclusions (§9), tables and references. Figures 1–6 read through their captions and adjoining numerical analyses; no graph digitization.",
        "question_and_evidence_type": "Corpus-based argument about fillers as publicly available linguistic resources for managing speech delays. Mechanistic/pragmatic theory supported by observational corpus analyses; not a validated detector of private thinking.",
        "design_sample_unit": [
            "Main London–Lund (LL) material: 170,000 words from 50 British face-to-face conversations recorded 1961–1976, mostly academics, in two- to six-person settings. Speakers known to be aware of recording were excluded. Main delay analyses include 93 speakers; some tests use category-eligible subsets.",
            "3,904 retained LL fillers: 898 normal uh, 1,213 prolonged uh, 530 normal um, 1,263 prolonged um. Individual-rate analyses use 65 speakers with >1,000 words each.",
            "Auxiliary sources: answering-machine corpus, 5,000 words/63 calls/319 fillers; Switchboard, 2.7 million words/79,623 fillers; Pear narratives, 20 people/282 fillers. These differ in transcript detail, setting and dialect; they are not four identically measured replications."
        ],
        "feature_operationalization": [
            "Keep uh versus um distinct from normal versus perceptually prolonged productions. LL trained coders categorized prolongation contextually rather than applying a fixed millisecond cutoff.",
            "A pause means silence; a delay can include silence and fillers. LL brief pauses were assigned 0.5 rhythm units and unit pauses 1 unit; these are perceptual timing categories relative to speech rate, not seconds. Pear pauses were measured to nearest 0.05 s.",
            "Locate a filler at an intonation-unit boundary, after its first non-filler word, or later. Rates per opportunity explicitly account for different numbers of word positions; do not compare raw counts at these locations.",
            "Additional observable features are pause occurrence/length before and after fillers, cliticization to a preceding word, surrounding repair and response sequence."
        ],
        "reference_or_label": "Reference observations are independently prepared corpus transcripts and prosodic judgments, not an objective thought label. Planning interpretations derive from linguistic position, subsequent delay, contextual examples and an explicit theory; corpus coders worked before the current hypotheses. No numerical inter-rater coefficient for these reanalyses is reported (NR).",
        "verified_results": [
            {"finding": "In LL, um was followed by a delay more often than uh.", "value": "61% versus 29%; F(1,342)=106, p<.001", "anchor": "PDF p.10 / printed p.82, §4.1"},
            {"finding": "Mean following pause was longer after um, in rhythm units.", "value": "0.68 versus 0.25 units; F(1,57)=51.3, p<.001", "anchor": "PDF p.10 / printed p.82, §4.1"},
            {"finding": "Combined filler rate decreased across boundary, after-first-word, and later positions, using opportunity denominators.", "value": "43, 27, 13 per 1,000 opportunities; chi-square(2)=1268, p<.001", "anchor": "PDF p.22 / printed p.94, §7.1"},
            {"finding": "Strong speaker heterogeneity in filler rate.", "value": "1.2–88.5 fillers/1,000 words; median17.3, N=65", "anchor": "PDF p.25 / printed p.97, §7.3"},
            {"finding": "Across speakers, the four filler rates together explained some, not all, pausing variation.", "value": "Multiple r=.50; F(4,60)=5.09, p<.0013; variance explained25%", "anchor": "PDF pp.25–26 / printed pp.97–98, Table3"}
        ],
        "negative_findings_and_alternatives": [
            "Most pauses were not preceded by fillers. Boundary, local disruption and register affect whether a delay is signaled; a silent interval is not interchangeable with a filler token.",
            "The auxiliary Pear comparison of following pause length (um0.80 s versus uh0.52 s) was not significant, F(1,60)=2.4. Do not describe every cross-corpus contrast as replicated.",
            "The same filler can help hold a turn, yield it, request completion, mark repair, or manage an answer. The authors treat these interpretations as context-dependent implications, not mutually exclusive state labels.",
            "Speaker rates/preferences, dialect, discourse type, formality and recording awareness limit transportability. Proposed meanings and monitoring mechanisms are an argued explanation of behavior, not experimentally established access to a particular person's hidden intention."
        ],
        "validation_and_generalization": "There is convergence across different corpora for some filler-delay relations, but no held-out-person or held-out-task classifier, sensitivity/specificity, calibration or event-level thinking-label validation. Corpus-level significance cannot set an individual detection threshold. Filler coding is measurement of an audible token; validity of a latent planning-state inference remains a separate question.",
        "appraisal_profile": {"target_relevance": "High for public speech-delay management; indirect for thinking itself.", "measurement_validity": "Rich prosodic annotation, but perceptual units and heterogeneous annotation conventions.", "confound_control": "Explicit local-position and opportunity analyses; observational context and individual differences remain.", "independence": "Tokens nested in speakers/conversations; no prediction benchmark.", "transportability": "English conversation evidence; not an interview-specific rule and not language universal."},
        "feature_decision": "Priority: distinguish observable filler categories and their timing/placement within a task-linked interactional episode. Conditional descriptor: local delay and repair context. Exclude raw filler rate, um presence, or an absolute silence threshold as a standalone thinking/planning classifier.",
        "capture_prerequisites": ["Unedited intelligible audio with a verbatim, time-aligned transcript preserving fillers, fragments and repairs.", "Auditory/prosodic coding of unit boundaries and prolongation, plus exact acoustic timing when measured in seconds.", "Speaker and task baselines; preceding question, response opportunity, turn position and subsequent continuation; denominators for eligible word/unit positions."],
        "paraphrase_anchors": ["§3, PDF pp.8–9: LL pause/prolongation measures are perceptual categories and differ from the other corpora.", "§§4.1–4.3, PDF pp.10–14: filler choice and prolongation relate differently to surrounding delays.", "§§5.2,7.1–7.4, PDF pp.16–19,22–27: interpretation depends on sequence, opportunity, speaker and speaking context."],
        "not_established": "No evidence here for identifying actual AI use, clinical states, deception, a unique processing stage, or whether any specific silent interval contains private thought.",
        "direct_quote_words": 0
    },
    {
        "id": "R07",
        "citation": "Bortfeld, H., Leon, S. D., Bloom, J. E., Schober, M. F., & Brennan, S. E. (2001). Disfluency rates in conversation: Effects of age, relationship, topic, role, and gender. Language and Speech, 44(2), 123–147.",
        "doi": "10.1177/00238309010440020101",
        "publisher_url": "https://doi.org/10.1177/00238309010440020101",
        "full_text_url": "https://heatherbortfeld.com/wp-content/uploads/2016/09/bortfeld_etal_ls2001.pdf",
        "source_file": "sources/R07-Bortfeld-2001.pdf",
        "text_file": "sources/R07-Bortfeld-2001.txt",
        "version_and_access": "Original 25-page journal paper publicly hosted by the first author; printed pp.123–147. Retrieved2026-12-06. Ignore a spurious earlier-volume production line on the title page; the article/publisher identify2001,44(2).",
        "read_coverage": "All25 PDF pages read, including the prior-evidence discussion, corpus/tasks and participants, transcript/coding/reliability, all Results, Tables1–3, General Discussion and references. Numerics below were checked in the Results, not inferred from the abstract.",
        "question_and_evidence_type": "Controlled task-conversation corpus analysis separating production-planning burden from interpersonal coordination. Observational/within-task contrasts in surface disfluency; no individual cognitive-state detector.",
        "design_sample_unit": [
            "48 mixed-gender pairs,96 speakers:16 pairs each in young, middle-aged and older groups;24 married pairs and24 stranger pairs. Mean ages about28y10m,47y11m,67y2m. Participants were married, college educated, and without significant reported hearing loss.",
            "Each pair completed four card-matching trials. Unfamiliar tangrams versus familiar photos of children were crossed with director/matcher roles; role and domain presentation were counterbalanced. A visual barrier allowed speech but prevented direct view of the partner's layout.",
            "Approximately192,000 words. One lost trial for one pair left94 speakers with complete data for the factorial ANOVAs. Units are speakers/trials/turns with repeated observations, not192,000 independent people."
        ],
        "feature_operationalization": [
            "Surface-coded repetitions, restart/repair, and fillers (including uh,ah,um,er). Editing expressions were coded but too rare for the reported analyses. Definitions deliberately avoid inferred motivation.",
            "Rates per100 words include fillers, fragments and repeated/restarted material in the denominator. A repeated stretch counts as one repetition event, with consecutive repeats treated separately.",
            "Silent pauses and fine phonetic/prosodic phenomena were not coded. This study cannot validate an automatic silence, F0 or RMS feature.",
            "Turn length, task role, domain difficulty, overlap and filler location are contextual measurements; filler location covers turn onset/end, solitary tokens, fluent phrase boundaries, repair/repeat, or interrupted phrases."
        ],
        "reference_or_label": "Reference is manually audited stereo-tape transcription and surface annotation. Two coding teams double-coded12.5% of trials, blind to experimental cells:92.8% agreement, Cohen's kappa=.91. Task difficulty was supported by matching errors and ratings; it was not a direct thinking-state ground truth. Interpersonal-coordination explanations are interpretations of the observed contrasts.",
        "verified_results": [
            {"finding": "Overall disfluency rate was higher for tangrams than children photos.", "value": "6.37 versus5.55/100 words; F(1,82)=14.67,p<.001", "anchor": "PDF p.13 / printed p.135, Results"},
            {"finding": "Fillers ran in the opposite direction to overall disfluency and expected simple difficulty ordering.", "value": "Children2.74 versus tangrams2.38/100 words; F(1,82)=8.00,p=.006", "anchor": "PDF p.13 / printed p.135"},
            {"finding": "Directors produced more fillers than matchers.", "value": "3.30 versus1.81/100 words; F(1,82)=101.59,p<.001", "anchor": "PDF p.13 / printed p.135"},
            {"finding": "After matching turns of6–10 words, filler role difference remained, but restart and repeat differences did not.", "value": "Fillers F(1,4)=19.42,p=.01; restarts F(1,4)=.164,n.s.; repeats F(1,4)=.05,n.s.", "anchor": "PDF p.15 / printed p.137; df pertains to the reported length-matched aggregate comparison"},
            {"finding": "Filler rate was not significantly associated with simultaneous speech rate.", "value": "r=.195,n.s.", "anchor": "PDF p.16 / printed p.138"}
        ],
        "negative_findings_and_alternatives": [
            "The subtype reversal is central: greater task difficulty does not imply a monotonically higher filler rate. Repeats/restarts and fillers should not be collapsed into one psychological scale.",
            "Directors' turns were longer (11.4 versus5.7 words on average). Length can account for a role difference in restart/repeat rates; filler role effects were more persistent.",
            "No relationship effect (married versus stranger) appeared for any disfluency category. Overlap did not support a simple filler-as-turn-competition explanation; overlaps can also be collaborative.",
            "Age/gender differences are sample- and role-dependent group contrasts, not personal traits to infer. The authors explicitly call for replication of their post-hoc account of a gender pattern.",
            "A transcription-reliability coefficient validates reproducibility of surface coding, not the correctness of a hidden planning/coordination label. Domain familiarity, role, utterance length and interlocutor conduct remain essential alternative explanations."
        ],
        "validation_and_generalization": "Counterbalanced within-task contrasts provide stronger context control than unconstrained filler correlations, but there is no independent person/task test set, individual calibration, precision/recall or validated mapping from a disfluency to an episode of thinking. The restricted population and card task do not establish interview transportability.",
        "appraisal_profile": {"target_relevance": "High for how planning and coordination jointly shape public disfluency.", "measurement_validity": "Strongly documented surface-coding reliability; no latent-state reference.", "confound_control": "Role/domain counterbalancing and length-matched secondary analysis; different communicative demands remain.", "independence": "Speaker/pair repeated design; word count is exposure, not independent N.", "transportability": "One restricted English task-conversation corpus; no out-of-task validation."},
        "feature_decision": "Priority: preserve disfluency subtype, position and rate denominator alongside role, utterance length and task/domain context. Use as observable speech organization in an annotated episode. Exclude undifferentiated filler frequency as a standalone thinking/load measure, and do not use demographic group patterns as classification rules.",
        "capture_prerequisites": ["Complete verbatim audio transcript retaining repeated/restarted material and unintelligibility.", "Explicit, reproducible event coding with human reliability checks and a declared word-count denominator.", "Task role, speaker turns, utterance length, domain familiarity and interlocutor responses/overlaps; comparable response opportunities."],
        "paraphrase_anchors": ["Methods, PDF pp.7–10 / printed pp.129–132: participants, counterbalanced matching task, surface definitions and reliability.", "Results, PDF pp.13–16 / printed pp.135–138: subtype reversal, role/length analysis and weak overlap relation.", "Discussion, PDF pp.18–21 / printed pp.140–143: limitations of one-to-one mappings and interacting cognitive/social functions."],
        "not_established": "A thought-state, intention, competence, clinical or demographic inference about an individual; validity of silent-pause/acoustic features; a universal detector.",
        "direct_quote_words": 0
    },
    {
        "id": "R08",
        "citation": "Schnadt, M. J., & Corley, M. (2006). The influence of lexical, conceptual and planning based factors on disfluency production. Proceedings of the Annual Meeting of the Cognitive Science Society,28,750–755.",
        "doi": None,
        "doi_status": "No DOI established from the paper or institutional record; use the repository permalink, not an invented DOI.",
        "publisher_url": "https://escholarship.org/uc/item/9337x2hk",
        "full_text_url": "https://martincorley.org/offprints/schnadt.corley_06.pdf",
        "source_file": "sources/R08-Schnadt-Corley-2006.pdf",
        "text_file": "sources/R08-Schnadt-Corley-2006.txt",
        "version_and_access": "Author-posted six-page proceedings paper with a UC eScholarship cover sheet,7 PDF pages total, printed pp.750–755. Retrieved2026-12-06. eScholarship marks the proceedings item peer reviewed.",
        "read_coverage": "All content pages(PDF2–7), cover metadata, both Methods/Results, Tables1–4, General Discussion and references read. Table2 was additionally rendered and visually checked (sources/R08-table2.png).",
        "question_and_evidence_type": "Two elicited-speech experiments manipulate naming accessibility and path-selection demands. Causal task-manipulation evidence for local surface disfluency; preliminary processing interpretation, not latent thinking-state classification.",
        "design_sample_unit": [
            "Two separate groups of20 native British English Edinburgh students. Speakers described a moving red marker's route through pictured-object networks to a hidden confederate listener. A marker traversed each network in30 s; speakers had to keep up, use complete sentences, and could not obtain listener requests for clarification.",
            "Experiment1 used high-frequency/high-name-agreement versus low-frequency/low-name-agreement targets: the two lexical attributes deliberately covaried.720 target observations minus29 unnamed targets left691 analyzed.",
            "Experiment2 counterbalanced clear versus Gaussian-blurred versions of the same lexical targets while holding naming properties relatively constant.960 target observations minus23 unnamed targets left937 analyzed. A secondary analysis examined one,two or three possible connecting paths in suitably counterbalanced experiment2 items."
        ],
        "feature_operationalization": [
            "Manually code filled pauses(uh/um), prolongations(e.g. lengthened articles/prepositions), and repairs(repeats/corrections), distinguishing immediately pre-object-name positions from path-description and utterance-onset positions.",
            "Primary outcomes are target-position disfluency proportions/category occurrences, and secondary path outcomes are mean numbers of disfluencies per path utterance. These are different denominators and cannot be pooled without redefinition.",
            "First author coded;20% of data were independently checked, with84% agreement in experiment1 and87% in experiment2; disagreements adjudicated. Percent agreement is not a chance-corrected latent-state validation."
        ],
        "reference_or_label": "Ground truth is assigned lexical/name-agreement condition, visual blur condition, or count of candidate paths, plus auditory surface annotation. No independent label establishes that a particular disfluency equals thinking, nor which internal processing stage caused it.",
        "verified_results": [
            {"finding": "Experiment1 low-accessibility targets elicited more pre-name prolongations.", "value": "F1(1,19)=25.33,p<.001; F2(1,34)=24.83,p<.001", "anchor": "PDF p.4 / printed p.752, Table2 and Results"},
            {"finding": "Experiment1 filler contrast did not reach conventional significance in the participant analysis, though it did by items.", "value": "F1(1,19)=3.23,p=.088; F2(1,34)=6.43,p=.016; only27 fillers(7 high/20 low) versus160 prolongations", "anchor": "PDF p.4 / printed p.752"},
            {"finding": "Experiment2 blurred targets elicited more pre-name prolongations, but not reliably more fillers or repairs.", "value": "Prolongations F1(1,19)=7.14,p=.015; F2(1,47)=6.68,p=.013. Fillers/repairs all p>.1", "anchor": "PDF p.5 / printed p.753, Table3"},
            {"finding": "More candidate paths increased disfluencies per path utterance.", "value": "Means .048,.172,.243 for1,2,3 paths; overall F1(2,38)=10.6,p<.01; F2(2,37)=7.74,p<.005", "anchor": "PDF p.6 / printed p.754, Table4"},
            {"finding": "Filler path-complexity effect was marginal by participants; blur did not affect path descriptions.", "value": "Fillers F1(2,38)=3.159,p=.054; F2(2,37)=5.065,p<.01. Path-description blur comparison F1,F2<.1,p>.5", "anchor": "PDF p.6 / printed p.754"}
        ],
        "negative_findings_and_alternatives": [
            "Experiment1 cannot isolate lexical frequency from name agreement. Calling it a pure word-frequency effect would overstate the manipulation.",
            "Lexical/name agreement and visual-conceptual difficulty both produced similar prolongation patterns. Surface subtype does not uniquely identify a processing level.",
            "The conceptual manipulation did not yield a significant filler increase; the experimental filler counts were low. Repairs did not differ for the naming manipulations.",
            "Pace pressure, forced complete sentences and pre-object articles make prolongation a particularly available strategy. Blur also increases perceptual recognition difficulty, so do not equate the contrast with general cognitive load.",
            "Omission exclusions were asymmetric by condition; results describe named targets. Table2's reported total and subtype percentages are not used here to create a new summed effect size because their event/utterance reconciliation is not explained. Its entries were checked against the original rendering rather than silently corrected."
        ],
        "validation_and_generalization": "By-participant and by-item analyses test experimental contrasts, not out-of-person or out-of-task predictive performance. Two small cohorts, one elicitation paradigm and sparse fillers constrain transfer. No threshold, sensitivity/specificity, unseen-person classifier or interview validation was established.",
        "appraisal_profile": {"target_relevance": "High for local planning/naming displays under specified task demands.", "measurement_validity": "Explicit surface categories and modest double-coding; no latent-state criterion.", "confound_control": "Counterbalanced lexical-target blur manipulation is useful; experiment1 combines frequency and name agreement.", "independence": "Targets nested in20 people per experiment; separate participant/item tests, not target-count sample inflation.", "transportability": "Task pacing, syntax and limited population strongly constrain spontaneous-interview transfer."},
        "feature_decision": "Priority candidate: time-aligned pre-name prolongation and disfluency subtype linked to a known naming/path choice opportunity. Conditional: fillers and repairs with location/task covariates. Exclude a universal filler-count load rule and exclude assigning lexical versus conceptual difficulty solely from a surface disfluency.",
        "capture_prerequisites": ["Intelligible verbatim audio with human-checked prolongation, filler and repair boundaries.", "Known target referents, word onset, path/choice structure and utterance position; continuous source timing.", "Explicit eligible-target/path denominators, omitted/unnamed-target flags, pace and language context; task-specific validation."],
        "paraphrase_anchors": ["PDF pp.3–4 / printed pp.751–752: naming manipulations, counts, category coding and experiment1 effects.", "PDF p.5 / printed p.753: blur experiment produces a prolongation effect with null filler/repair tests.", "PDF pp.6–7 / printed pp.754–755: path-selection analyses and caution about unique causes and lexical confounding."],
        "not_established": "A universal mapping from filler/prolongation to private thinking, processing stage, reading or actual AI use.",
        "direct_quote_words": 0
    },
    {
        "id": "R09",
        "citation": "Oviatt, S. (1995). Predicting spoken disfluencies during human–computer interaction. Computer Speech & Language,9(1),19–35.",
        "doi": "10.1006/csla.1995.0002",
        "publisher_url": "https://www.sciencedirect.com/science/article/pii/S0885230885700022",
        "full_text_url": "https://www.justinecassell.com/discourse/pdfs/oviatt95predicting.pdf",
        "source_file": "sources/R09-Oviatt-1995.pdf",
        "text_file": "sources/R09-Oviatt-1995.txt",
        "version_and_access": "Academic-hosted author manuscript,17 PDF pages, dated26September1995. Publisher metadata identifies the journal article as January1995,9(1),19–35. Final publisher version was not read; manuscript page numbers below are not claimed to be final journal-page anchors. Referenced Figures1–4 are absent from this retrieved PDF; Table1 and full Methods/Results/Discussion body are present.",
        "read_coverage": "All17 rendered manuscript pages visually read, including Methods, reliability, Results, Table1, Discussion and references. Embedded Type3 font mapping makes pypdf/pdfplumber text extraction unusable; sources/R09-p01.png through R09-p17.png preserve the actual pages read. Do not treat the garbled .txt as an evidence transcript. No result requiring the absent figures was digitized.",
        "question_and_evidence_type": "Three simulated HCI studies test whether input modality, presentation structure and utterance length affect surface disfluency. This is interface/task evidence with a descriptive regression, not a cognitive-state recognition accuracy study.",
        "design_sample_unit": [
            "44 paid native-English adults across three factorial repeated-measures studies, broad white-collar occupations excluding computer scientists, approximatelymid20s to60+, gender balanced. Individual-study enrolled Ns are not explicitly separated in the retrieved Methods; analysis Ns vary and are reported with tests.",
            "528 service-transaction tasks; >19,000 words and >200 disfluencies. Conditions crossed speech-only, pen-only or pen/voice with structured form fields versus unconstrained workspace. First two studies used verbal-temporal transactions; study3 used computational-numeric transactions. Task/condition order counterbalanced.",
            "An informed assistant simulated a responsive system; mean response delay0.4 s, always<1 s. Spoken input required stylus click-to-speak. Participants reported believing the system operational.",
            "Separate historical comparators were reanalyzed:12 speakers in paired two-person versus interpreted three-person telephone conditions, and a10-subject between-person water-pump instruction comparison of face-to-face versus noninteractive monologue. These are not randomized HCI-versus-human conditions in one common sample."
        ],
        "feature_operationalization": [
            "Count content self-corrections, grammatical false starts, verbatim repetitions and filled pauses separately; minor mispronunciations/prolonged or slurred sounds were not coded. Writing also had spelling/abbreviation categories.",
            "Rates per100 online words; rates for comparing verbal/numeric content additionally corrected for average syllables per word. Report utterance length and the exact denominator alongside the rate.",
            "Utterance boundaries used syntax plus disengagement cues including stylus lift and gaze away, and for speech also pause/intonation. These gaze cues help define the unit; they are not independently validated thinking labels.",
            "Task-information items per utterance and order relative to form/reference materials were macroplanning proxies. Both are consequences of the interface/task structure rather than direct private-state measurements."
        ],
        "reference_or_label": "Human verbatim transcription and category annotation; second scorer independently coded17% of each reported measure, equally sampled across conditions. All reported agreement proportions>=.83;90%>.88. No chance-corrected coefficient is provided. Reference conditions are interface format/task properties, not a thought-state ground truth.",
        "verified_results": [
            {"finding": "Speech disfluency rates were lower for structured than unconstrained input in both content domains.", "value": "Verbal .78 versus1.74/100 words; numeric .87 versus1.87. Wilcoxon tests reported one-tailed p<.015 for each domain(N14 andN13)", "anchor": "Manuscript pp.10–11, §2.2.4; Table1 p.13"},
            {"finding": "Longer utterance bins had higher disfluency rates, even after using a per-word denominator.", "value": "1–6,7–12,13–18-word bins: .66,2.14,3.80/100 words. Short/medium t(10)=3.09,p<.006; medium/long t(8)=2.06,p<.04, both one-tailed", "anchor": "Manuscript p.10"},
            {"finding": "A descriptive relation between utterance length and disfluency rate was fitted.", "value": "Reported rho-squared=.77,N=16 in the rate-by-length analysis; predicted rate Y=-.32+.26X where X is utterance length in words. The allocation of the16 plotted observations could not be independently checked in the absent Figure4", "anchor": "Manuscript pp.10–11,13. This is NOT77% individual cognitive-state classification accuracy"},
            {"finding": "Format still differed in a length-matched analysis.", "value": "paired t(5)=2.42,p<.03,one-tailed", "anchor": "Manuscript p.11"},
            {"finding": "Only a small share of spoken disfluencies had an explicit lexical edit signal.", "value": "5%; click-to-speak could move such signals off-line", "anchor": "Manuscript p.11"}
        ],
        "negative_findings_and_alternatives": [
            "No significant overall speech-versus-writing rate difference was found for either domain, although their category distributions differed; writing rates did not show the same length/format effect.",
            "Interface design changes both planning support and response length. Length matching helps isolate a residual format difference but does not establish a unitary latent load variable.",
            "The .77 result summarizes a rate-versus-length relation; exact plotted-point allocation cannot be checked because Figure4 is absent. It supplies no held-out evaluation and must not be reported as77% accuracy for people or mental states. The negative intercept also makes literal extrapolation to arbitrary very short/long utterances inappropriate.",
            "Human–human comparator rates differ across older datasets/tasks/participant groups. Matching definitions and retranscription reduce measurement differences but do not remove all contextual confounding.",
            "Fast reliable wizard feedback, click-to-speak, familiar transactions, unusually short utterances and original English sample limit transfer to free interview answers. Some signals were deliberately produced off-line and would be absent in the counted input.",
            "The absent figures and author-manuscript version are access/reporting limitations; final-layout agreement was not verified."
        ],
        "validation_and_generalization": "Replication across verbal/numeric and unimodal/multimodal conditions provides bounded task evidence. It is not external person/task validation of a classifier; no discrimination, calibration, confusion matrix or independent thinking labels are reported. The direction demonstrated is interface/utterance constraints changing disfluency, not disfluency identifying private planning.",
        "appraisal_profile": {"target_relevance": "Useful for task/format and denominator confounds in speech-planning displays.", "measurement_validity": "Verbatim multimodal record and documented agreement; no independent latent-state reference.", "confound_control": "Counterbalanced repeated conditions and length-matched check; macroplanning proxies and archival comparator confounds remain.", "independence": "44 participants, tasks/words nested; N16 rate-by-length regression, with plotted-point allocation not independently verified.", "transportability": "Simulated service transactions; absent final figures/version uncertainty; no interview detector validation."},
        "feature_decision": "Priority covariates: response/utterance length, task format, input gating, opportunity denominator and separate disfluency categories. Conditional descriptor: local disfluency density in a task-linked episode. Exclude a universal rate threshold, conversion of the fitted regression to a psychological score, or use of edit words alone to identify all disfluencies.",
        "capture_prerequisites": ["Continuous audio and a verbatim transcript, not only gated online speech; preserve off-line speech/missingness explicitly if recording is gated.", "A documented utterance segmentation rule, word/syllable denominator, and manual checks of fillers/repairs.", "Interface prompts/structure, task content, response timing and interlocutor/system feedback; participant/task-separated validation before making a detection claim."],
        "paraphrase_anchors": ["Manuscript pp.5–8, §§2.1.1–2.1.5:44 participants, simulation, unit definitions, categories and reliability.", "Manuscript pp.9–11, §2.2: format, length, rate/regression and off-line edit-signal findings.", "Manuscript pp.12–15, §§3–4: archived comparator differences and importance of task, modality and normalized rates."],
        "not_established": "77% mental-state accuracy, individual planning classification, a general filler/prosody detector, or equivalence of HCI and interview behavior.",
        "direct_quote_words": 0
    },
    {
        "id": "R10",
        "citation": "Lively, S. E., Pisoni, D. B., Van Summers, W., & Bernacki, R. H. (1993). Effects of cognitive workload on speech production: Acoustic analyses and perceptual consequences. The Journal of the Acoustical Society of America,93(5),2962–2973.",
        "doi": "10.1121/1.405815",
        "publisher_url": "https://doi.org/10.1121/1.405815",
        "full_text_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3499954/",
        "source_file": "sources/R10.html",
        "text_file": "sources/R10.txt",
        "version_and_access": "Full NIH/PMC author-manuscript HTML, PMCID PMC3499954, NIHMS418708, PMID8315159; accessed2026-12-06. The HTML title drops the final c in Acoustic; citation here normalizes that transcription typo using the article/lab bibliographic record. DOI is1.405815, not1.407333.",
        "read_coverage": "Full substantive HTML body read: Introduction, JEX task, Methods, acoustic Results/Discussion A–G, perceptual identification Methods/Results, General Discussion, TableI, Appendix/TableAI and footnotes. Source line anchors refer to the preserved401-line R10.txt. Numerical results are from text/captions, not graph digitization; figure images were not independently measured.",
        "question_and_evidence_type": "Within-speaker dual-task manipulation tests how externally imposed visual tracking demand alters controlled spoken phrases, and whether acoustic changes alter intelligibility. Mechanistic acoustic experiment; useful negative evidence for a universal F0/RMS workload marker. Not a cognitive-state classifier.",
        "design_sample_unit": [
            "Production N=5 male native-English talkers(three graduate students,two lab staff); repeated fixed carrier phrases containing10 vowels in hVd words. A compensatory visual-tracking task was trained for several days and nominally set around80% of each speaker's personal maximum.",
            "Two sessions, alternating JEX/control blocks, four blocks of20 trials per session; planned8 tokens per phrase per condition. One talker's first session was excluded because tracking appeared insufficiently difficult, leaving4 tokens per phrase/condition for that talker. Per-outcome usable N varies; repeated tokens are not independent speakers.",
            "Perception N=76 undergraduate native-English listeners identifying400 excised vowel tokens. Workload/talker/vowel were within-listener factors; amplitude normalization and three signal-to-noise ratios were between-listener factors. This validates a perceptual consequence, not a new workload detector."
        ],
        "feature_operationalization": [
            "Phrase/segment rms amplitude and across-token amplitude SD; these are not the same as within-frame energy variability. Fixed headset microphone4 inches from lips in a sound-attenuated booth.",
            "Voiced-frame F0 and within-utterance F0 SD, phrase/segment durations from manually located boundaries, spectral tilt inferred from vowel energy differences across40-Hz bands, and LPC-derived first3 formant frequencies/bandwidths.",
            "Recordings were16-bit,10kHz after4.8kHz low-pass filtering. LPC used25.6ms Hamming windows every12.8ms,14 coefficients, with a separate pitch algorithm and voiced/unvoiced classification. Do not assume modern descriptor implementations are numerically identical.",
            "F0-contour SD is explicitly distinguished from cycle-to-cycle jitter. Shorter fixed phrases imply faster delivery in this paradigm, not a direct measure of spontaneous formulation time."
        ],
        "reference_or_label": "Reference condition is calibrated external visual-tracking demand versus speaking alone, not self-reported thought content or an interview planning label. Task difficulty was adjusted across blocks and one session excluded. Perceptual reference is10-choice vowel identification under noise, not perceived/actual cognition.",
        "verified_results": [
            {"finding": "Only one talker showed a significant phrase-mean F0 increase under workload.", "value": "1/5; MC F(1,113)=12.09,p<.01. Two talkers showed an hVd-vowel F0 increase", "anchor": "R10.txt L0122–L0127, §II.D/Fig4"},
            {"finding": "Phrase amplitude increased reliably for three talkers; across-utterance amplitude SD was not directionally universal.", "value": "Phrase amplitude3/5. Amplitude SD increased for MC,ME,SL(t9=2.74,3.76,3.04; p<.05,.01,.05), decreased for TG(t9=-2.29,p<.05), and did not reliably change for EG", "anchor": "L0103–L0114, §II.A–B/Figs1–2"},
            {"finding": "Within-phrase F0 SD fell for three speakers; no consistent acoustic variable changed across all five.", "value": "3/5 significant phrase-contour variability reduction; main text states no examined variable consistent across all5", "anchor": "L0128–L0133 andL0143"},
            {"finding": "Phrase duration usually shortened, but one talker changed in the other direction; formants did not change reliably.", "value": "4/5 shorter,1/5 longer; no significant frequency/bandwidth change for F1–F3 in any talker", "anchor": "L0134–L0141, §II.F–G"},
            {"finding": "Perceptual benefit was small and talker-specific, and changed with amplitude normalization.", "value": "2–5percentage-point intelligibility increase for3/5 talkers; TG favored control. Workload×amplitude-normalization interactions:MC F(1,70)=6.27,p<.05; ME4.64,p<.05; SL5.82,p<.05. Tukey tests did not localize interaction sources", "anchor": "L0155–L0166, §V/Figs7–8"}
        ],
        "negative_findings_and_alternatives": [
            "Mean F0 was largely null across speakers; amplitude SD and duration had reversals. Large within-speaker token Ns do not establish consistency across people. The authors explicitly stress substantial intersubject variability.",
            "The workload task was attention to tracking while reading/repeating a visible fixed phrase, not choosing what to say. It cannot by itself support an inference that F0/energy identifies conceptual planning in spontaneous interview answers.",
            "Amplitude depends on recording gain, distance, vocal effort, noise and intelligibility goals. The study controlled microphone geometry; uncalibrated recordings do not share that protection. The discussion contrasts overlap with stress, noise/Lombard speech, clear speech and shouting, underscoring non-specificity.",
            "All male,N5,lab familiarity, task-specific adjustments, no fully randomized condition order, and one post-hoc session exclusion constrain generalization. Speech and tracking priorities/adaptation can differ across people.",
            "The HTML has incomplete/occasionally suspect reported statistic strings(e.g. an omitted F value for one F0-SD test and a duration F/p pair); those are not silently completed here. No new pooled effect size is calculated from figure bars."
        ],
        "validation_and_generalization": "Calibrated within-person manipulation and a perceptual amplitude-normalization check support a causal task/acoustic relation for some speakers. There is no held-out speaker/task evaluation, automatic state classification, sensitivity/specificity, calibration or independent planning-label test.76 listeners do not raise the production-speaker N above5.",
        "appraisal_profile": {"target_relevance": "Indirect for spontaneous public planning; directly relevant to confounds in acoustic inference.", "measurement_validity": "Controlled repeated phonetic content and microphone geometry; tracking condition is a limited construct reference.", "confound_control": "Useful fixed-content/within-speaker control; adaptive load, alternating blocks and session exclusion remain.", "independence": "N5 speakers despite many tokens; analyzed per talker, not validated out of person.", "transportability": "Small all-male laboratory cohort and visually read fixed phrases; no interview transfer established."},
        "feature_decision": "Keep F0, intensity, duration and spectral descriptors only as exploratory, speaker-normalized acoustic context. They may help describe an independently annotated episode but are not specific thinking/planning markers. Exclude raw RMS/F0 cutoffs and any universal direction-of-change rule; do not equate F0 SD with jitter.",
        "capture_prerequisites": ["Continuous intelligible audio with stable gain/microphone geometry or explicit calibration and quality flags; noise/voice-activity tracking.", "Within-speaker baseline and matched phonetic/content context, reliable voicing and pitch tracking, explicit definitions of SD/tilt and segment timing.", "Independently labeled observable planning/reading episodes, task/event alignment, nuisance covariates and person/task-separated validation before any detector claim."],
        "paraphrase_anchors": ["L0086–L0102: calibrated JEX tracking, five-speaker repeated-phrase design, microphone geometry and signal processing.", "L0108–L0143: mean F0 mostly null, directional reversals and absence of any consistent acoustic change across all5 talkers.", "L0157–L0178 andL0299–L0307: talker-specific intelligibility, amplitude normalization, acknowledged individual variation, alternative speech environments and excluded session."],
        "not_established": "A psychological or medical diagnosis, an individual thinking/planning detector, general acoustic specificity, or direct transfer to spontaneous interview recordings.",
        "direct_quote_words": 0
    }
]


def clean_prose(value):
    """Keep the evidence notes readable without touching URLs, IDs or source bytes."""
    if isinstance(value, list):
        return [clean_prose(v) for v in value]
    if isinstance(value, dict):
        return {k: clean_prose(v) for k,v in value.items()}
    if not isinstance(value, str):
        return value
    for old,new in {"26September1995":"26 September 1995", "approximatelymid":"approximately mid", "andN13":"and N=13", "a10-subject":"a 10-subject", "andL0143":"and L0143", "test.76":"test. 76", "t9=":"t(9)="}.items():
        value = value.replace(old,new)
    value = re.sub(r"\b([A-Za-z]{2,})(?=\d)", r"\1 ", value)
    value = re.sub(r"(\d)(?=[A-Za-z]{2,}\b)", r"\1 ", value)
    value = re.sub(r"\bN(?=\d)", "N=", value)
    value = re.sub(r",(?=[A-Za-z0-9])", ", ", value)
    value = re.sub(r";(?=[A-Za-z0-9])", "; ", value)
    value = re.sub(r":(?=[A-Za-z0-9])", ": ", value)
    value = re.sub(r"(?<=\d), (?=\d{3}(?!\d))", ",", value)
    return value


def render(record):
    lines = [f"# {record['id']} — {record['citation']}", "", f"DOI: {record['doi'] or 'not established'}. [Primary full text]({record['full_text_url']}); [publisher or institutional record]({record['publisher_url']}).", "", "## Source and reading status", "", record["version_and_access"], "", record["read_coverage"], "", f"Source SHA-256: `{record['source_sha256']}`. All numerical values below are author-reported unless explicitly marked as reviewer interpretation. NR means not reported or not established; no direct quotations are used."]
    fields = [("Question and evidence type", "question_and_evidence_type"), ("Design, sample and independent unit", "design_sample_unit"), ("Observable features and operational definitions", "feature_operationalization"), ("Reference or labels", "reference_or_label"), ("Verified results", "verified_results"), ("Negative findings, confounds and context", "negative_findings_and_alternatives"), ("Validation and generalization", "validation_and_generalization"), ("Qualitative appraisal", "appraisal_profile"), ("Strongest justified feature decision", "feature_decision"), ("Capture prerequisites", "capture_prerequisites"), ("Paraphrase evidence anchors", "paraphrase_anchors"), ("Not established", "not_established")]
    for title,key in fields:
        lines += ["", f"## {title}", ""]
        value = record[key]
        if isinstance(value, list):
            for entry in value:
                if isinstance(entry,dict):
                    lines += [f"- {entry['finding']} {entry['value']}. Anchor: {entry['anchor']}."]
                else: lines += [f"- {entry}"]
        elif isinstance(value,dict):
            lines += [f"- **{k.replace('_',' ').capitalize()}:** {v}" for k,v in value.items()]
        else: lines += [value]
    lines += ["", "The feature decisions and capture prerequisites are reviewer proposals drawn from the study's limits, not previously validated detector specifications.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    (BASE/"appraisals").mkdir(exist_ok=True)
    (BASE/"records").mkdir(exist_ok=True)
    for record in records:
        for key in ["citation", "version_and_access", "read_coverage", "question_and_evidence_type", "design_sample_unit", "feature_operationalization", "reference_or_label", "verified_results", "negative_findings_and_alternatives", "validation_and_generalization", "appraisal_profile", "feature_decision", "capture_prerequisites", "paraphrase_anchors", "not_established"]:
            record[key] = clean_prose(record[key])
        source = BASE/record['source_file']
        record['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        record['source_bytes'] = source.stat().st_size
        record['access_date'] = "2026-12-06"
        record['scope'] = "Independent literature review of observable thinking/planning/reading displays; no existing extraction code, available features or participant outcomes used to choose the evidence."
        record['reviewer'] = "AI-assisted independent speech/planning reading stream; not two independent human reviewers."
        (BASE/"records"/f"{record['id']}.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n")
        (BASE/"appraisals"/f"{record['id']}.md").write_text(render(record))
        print(record['id'], source.stat().st_size, record['source_sha256'])
