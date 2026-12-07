# Unreviewed speech-candidate validation packet

117 existing machine candidates:7 immediate token repetitions and110 conditional phrase hits. They come only from the same1,316 qualified selected interview windows per feature used in the token-normalization supplement. No human has validated these rows. The inventory does not include assigned condition or model predictions.

Open the original local ZIP/member given by source_locator and inspect the original source seconds. No source video was copied, decoded, re-timed or uploaded. Event start/end and the owning5s window are separate: repeated-token episodes belong by repeat_onset, which can differ from the episode start. The packet exactly reconciles every qualifying window and all84 recording totals with the saved supplement.

ASR words, probabilities and context are reproduced from existing machine artifacts, not newly transcribed speech. Review audible lexical occurrence, timing, speaker/prompt/quotation and ASR errors; for repetitions distinguish exact repeats from deliberate emphasis. Conditional hits mean if/unless/assuming that/provided that, not verified conditional reasoning. Leave human_verdict blank until independent review.

This positive-candidate packet can support a precision challenge, including identifying errors. It cannot estimate recall, specificity, population prevalence, cognitive state or assistance use: it contains no sampled machine-negative intervals and ASR may omit true events. A separate source-sampled negative/reference annotation protocol is needed for those questions. Do not use these same feature-selected cases as independent detector validation.

Reproduce from project root with python3 research/pilot-report-readiness-2026-12-07/validation-packet/build_candidate_packet.py. packet_receipt.json binds the source artifacts, ownership/count proof, script and output hashes. No original result, source, or fitted model is changed.
