import json
from pathlib import Path
import random
import tempfile
import unittest

from pilot_features.common import read_jsonl,write_json,write_jsonl
from pilot_features.transcript_review import prepare_review,import_reference,score_reference,_character_distance,_edit_counts


class TranscriptReviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        draft=self.root/"draft.txt";draft.write_text("I have three apples.")
        words=self.root/"words.jsonl.gz";write_jsonl(words,[])
        self.audio={"transcript_file":str(draft),"words_file":str(words),"asr_status":"complete"}

    def test_preparation_does_not_fabricate_an_independent_reference(self):
        result=prepare_review(self.audio,self.root/"review")
        self.assertFalse(result["reference_supplied"])
        self.assertFalse(result["independent_reference"])
        template=json.loads(Path(result["reference_template_file"]).read_text())
        self.assertIsNone(template["text"])
        self.assertEqual(Path(result["draft_text_file"]).read_text(),"I have three apples.")

    def test_wer_and_cer_require_explicit_independent_reference(self):
        reference=self.root/"reference.txt";reference.write_text("I have two apples.")
        edited=import_reference(reference,self.root/"review",reviewer="rater-1",independent_reference=False)
        score=score_reference(self.audio,edited,self.root/"scores")
        self.assertEqual(score["status"],"not_eligible");self.assertIsNone(score["wer"]);self.assertIsNone(score["cer"])
        independent=import_reference(reference,self.root/"review",reviewer="rater-2",independent_reference=True)
        score=score_reference(self.audio,independent,self.root/"scores")
        self.assertEqual(score["status"],"scored")
        self.assertEqual(score["wer"],.25)
        self.assertEqual(score["word_alignment"],{"errors":1,"substitutions":1,"deletions":0,"insertions":0})
        self.assertGreater(score["cer"],0)
        self.assertEqual(list(read_jsonl(independent["words_file"])),[])
        self.assertEqual(independent["timing_status"],"untimed_no_timestamps_fabricated")

    def test_timed_reference_and_immutable_revision_history(self):
        source=self.root/"reference.json"
        write_json(source,{"words":[{"start":1,"end":1.4,"word":"one"},{"start":1.5,"end":1.8,"word":"two"}]})
        first=import_reference(source,self.root/"review",reviewer="rater-1",independent_reference=True)
        write_json(source,{"words":[{"start":1,"end":1.4,"word":"one"},{"start":1.6,"end":1.9,"word":"three"}]})
        second=import_reference(source,self.root/"review",reviewer="rater-1",independent_reference=True,previous_review=first["receipt_file"])
        self.assertNotEqual(first["revision_id"],second["revision_id"])
        self.assertEqual(Path(first["text_file"]).read_text(),"one two")
        self.assertEqual(Path(second["text_file"]).read_text(),"one three")
        self.assertEqual(second["previous_revision_id"],first["revision_id"])
        self.assertTrue(second["edit_history"]["timed_words_changed"])
        self.assertTrue(any(line=="-one two" for line in second["edit_history"]["text_unified_diff"]))

    def test_malformed_word_times_and_reference_mutation_fail_explicitly(self):
        source=self.root/"reference.json"
        write_json(source,{"words":[{"start":-1,"end":1,"word":"one"}]})
        with self.assertRaises(ValueError):import_reference(source,self.root/"review",reviewer="rater",independent_reference=True)
        source.write_text(json.dumps({"text":"one two"}))
        reference=import_reference(source,self.root/"review",reviewer="rater",independent_reference=True)
        Path(reference["text_file"]).write_text("tampered")
        with self.assertRaisesRegex(ValueError,"changed"):
            score_reference(self.audio,reference,self.root/"scores")

    def test_empty_word_denominator_is_undefined_not_perfect(self):
        source=self.root/"reference.txt";source.write_text("...")
        reference=import_reference(source,self.root/"review",reviewer="rater",independent_reference=True)
        score=score_reference(self.audio,reference,self.root/"scores")
        self.assertIsNone(score["wer"])
        self.assertGreater(score["cer"],0)

    def test_exact_character_distance_matches_independent_dynamic_programming(self):
        generator=random.Random(20261206)
        for _ in range(100):
            reference="".join(generator.choice("abcd ") for _ in range(generator.randrange(30)))
            hypothesis="".join(generator.choice("abcd ") for _ in range(generator.randrange(30)))
            with self.subTest(reference=reference,hypothesis=hypothesis):
                self.assertEqual(_character_distance(reference,hypothesis),_edit_counts(reference,hypothesis)["errors"])

    def test_word_alignment_distinguishes_insertion_and_deletion(self):
        self.assertEqual(_edit_counts(["one","two"],["one"]),{"errors":1,"substitutions":0,"deletions":1,"insertions":0})
        self.assertEqual(_edit_counts(["one"],["one","two"]),{"errors":1,"substitutions":0,"deletions":0,"insertions":1})


if __name__=="__main__":unittest.main()
