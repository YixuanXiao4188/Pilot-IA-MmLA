"""Eight regressions for the actual supplementary comparator code paths.

Run: python3 -m unittest discover -s PATH/TO/direct_vs_two_stage -p 'test_comparator.py' -v
"""
import copy
import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("comparator_under_test", Path(__file__).with_name("compare_direct_fixed18.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def window(person, response, value, selected=True):
    return dict(participant_id=person, response_id=response, source_sha256=response,
                analysis_selected=selected, features={"x":value})


class ComparatorRegressionTests(unittest.TestCase):
    def test_equal_clip_aggregation_not_pooled_windows(self):
        # Pooling all windows would return 4 rather than the correct clip mean 6.
        windows = [window("a","one",0),window("a","one",0),window("a","two",12)]
        clips, people = c.aggregate(windows,["x"],["a"])
        self.assertEqual(len(clips),2)
        self.assertEqual(people[0]["features"]["x"],6.)

    def test_selected_scope_is_applied_before_clip_mean(self):
        # Ignoring selection, or selecting after averaging, returns 5 not 2.
        windows=[window("a","one",2),window("a","one",8,False)]
        _, full=c.aggregate(windows,["x"],["a"],selected=False)
        _, selected=c.aggregate(windows,["x"],["a"],selected=True)
        self.assertEqual(full[0]["features"]["x"],5.)
        self.assertEqual(selected[0]["features"]["x"],2.)

    def test_unobserved_recordings_stay_unknown_not_zero(self):
        # Zero filling an unavailable clip would halve participant a's value.
        windows=[window("a","one",None),window("a","two",4),window("b","three",None)]
        _, people=c.aggregate(windows,["x"],["a","b"])
        self.assertEqual(people[0]["features"]["x"],4.)
        self.assertEqual(people[0]["observed_recordings"]["x"],1)
        self.assertIsNone(people[1]["features"]["x"])

    def test_observed_training_moments_disable_constant_and_empty_columns(self):
        # Filling missing cells with zero before moments changes mean/SD.
        rows=[dict(participant_id=str(i),target=y,features=dict(x=x,k=7.,u=None))
              for i,(x,y) in enumerate([(0.,0),(2.,0),(None,1),(4.,1)])]
        model=c.fit(rows,["x","k","u"])
        self.assertEqual(model["enabled"],[True,False,False])
        self.assertEqual(model["means"],[2.,7.,0.])
        self.assertAlmostEqual(model["scales"][0],math.sqrt(8/3))
        self.assertEqual(len(model["coefficients"]),1)

    def test_prediction_uses_training_mean_and_ignores_target_metadata(self):
        # Replacing null with raw zero, or reading the target, changes p.
        model=dict(features=["x","z"],enabled=[True,True],means=[2.,4.],scales=[1.,2.],
                   coefficients=[1.,3.],intercept=.2)
        row=dict(target=0,features=dict(x=3.,z=None))
        p=c.predict(model,row)["probability"]
        self.assertAlmostEqual(p,1/(1+math.exp(-1.2)))
        changed=copy.deepcopy(row);changed["target"]=1
        self.assertEqual(p,c.predict(model,changed)["probability"])
        changed["features"]["z"]=4.
        self.assertEqual(p,c.predict(model,changed)["probability"])

    def test_all_informative_missing_abstains_even_if_disabled_feature_observed(self):
        # Returning the intercept/prior or treating disabled inputs as usable fails.
        model=dict(features=["x","constant"],enabled=[True,False],means=[1.,3.],scales=[1.,1.],
                   coefficients=[1.],intercept=.2)
        result=c.predict(model,dict(features=dict(x=None,constant=3.)))
        self.assertIsNone(result["probability"])
        self.assertEqual(result["abstention_reason"],"all_informative_held_inputs_missing")
        self.assertIsNone(c.metrics([0,1],[None,.2]))

    def test_training_guards_duplicate_people_and_single_class(self):
        # Allowing duplicate participant rows would silently pseudoreplicate.
        rows=[dict(participant_id="a",target=0,features={"x":0.}),
              dict(participant_id="a",target=1,features={"x":1.})]
        with self.assertRaisesRegex(ValueError,"one row per participant"):
            c.fit(rows,["x"])
        rows[1]["participant_id"]="b";rows[1]["target"]=0
        with self.assertRaisesRegex(ValueError,"Both classes"):
            c.fit(rows,["x"])

    def test_losses_metrics_and_half_threshold(self):
        # Swapped classes, >= to >, or scoring hard labels as probabilities fails.
        m=c.metrics([0,1],[.2,.8])
        self.assertEqual(m["accuracy"],1.)
        self.assertEqual(m["balanced_accuracy"],1.)
        self.assertAlmostEqual(m["brier"],.04)
        self.assertAlmostEqual(m["cross_entropy"],-math.log(.8))
        self.assertEqual(c.metrics([0,1],[.5,.5])["tp"],1)
        self.assertEqual(c.metrics([0,1],[.5,.5])["fp"],1)


if __name__ == "__main__":
    unittest.main()
