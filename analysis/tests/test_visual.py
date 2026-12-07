"""Synthetic controls exercise geometry/missingness, not biological detection."""

import math
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch

from pilot_features.visual import (MotionTracker, build_sample, ensure_models,
                                   rotation_to_euler, shoulder_geometry)


def rotation(pitch, yaw, roll, scale=1):
    x, y, z = [math.radians(a) for a in (pitch, yaw, roll)]
    cx, cy, cz, sx, sy, sz = math.cos(x), math.cos(y), math.cos(z), math.sin(x), math.sin(y), math.sin(z)
    return [[scale * value for value in row] for row in (
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx])]


def landmark(x=.5, y=.5, z=0, visibility=1., presence=1.):
    return NS(x=x, y=y, z=z, visibility=visibility, presence=presence)


def detections(*, face_count=1, clip=False, pose=True, visibility=1., matrix=None):
    face_points = [landmark() for _ in range(478)]
    face_points[1] = landmark(.5, .25)
    if clip:
        face_points[10] = landmark(.999, .5)
    face = NS(face_landmarks=[face_points for _ in range(face_count)],
              face_blendshapes=[], facial_transformation_matrixes=[rotation(0, 0, 0) if matrix is None else matrix])
    poses = [landmark() for _ in range(33)]
    poses[11], poses[12] = landmark(.25, .75, visibility=visibility), landmark(.75, .75, visibility=visibility)
    return face, NS(pose_landmarks=[poses] if pose else [], pose_world_landmarks=[]), NS(hand_landmarks=[], hand_world_landmarks=[], handedness=[])


class VisualGeometryTests(unittest.TestCase):
    def test_euler_known_rotations_and_positive_scale(self):
        for expected in [(0, 0, 0), (20, 0, 0), (0, -30, 0), (0, 0, 45), (15, -25, 35)]:
            with self.subTest(expected=expected):
                actual = rotation_to_euler(rotation(*expected, scale=2))
                for value, target in zip(actual, expected):
                    self.assertAlmostEqual(value, target, places=6)

    def test_euler_rejects_reflection_and_nonfinite(self):
        for matrix in ([[1, 0, 0], [0, 1, 0], [0, 0, -1]],
                       [[float('nan'), 0, 0], [0, 1, 0], [0, 0, 1]],
                       [[1, .5, 0], [0, 1, 0], [0, 0, 1]]):
            with self.assertRaises(ValueError):
                rotation_to_euler(matrix)

    def test_gimbal_lock_is_explicit_finite_convention(self):
        result = rotation_to_euler(rotation(0, 90, 20))
        self.assertEqual(result[0], 0)
        self.assertAlmostEqual(result[1], 90)
        self.assertAlmostEqual(result[2], 20)

    def test_aspect_corrected_shoulder_normalization(self):
        row = build_sample(0, .1, 200, 100, *detections(), MotionTracker())
        self.assertTrue(row['face_valid'])
        self.assertTrue(row['shoulders_valid'])
        self.assertAlmostEqual(row['head_relative_shoulder_x'], 0)
        # 50 vertical pixels / 100 shoulder pixels, not normalized-image ratio 1.
        self.assertAlmostEqual(row['head_relative_shoulder_y'], -.5)
        self.assertEqual(row['shoulder_tilt_deg'], 0)
        self.assertIsNone(row['head_relative_shoulder_speed'])

    def test_shoulder_tilt_uses_image_right_order(self):
        points = [{'x': .5, 'y': .5, 'z': 0., 'visibility': 1., 'presence': 1.} for _ in range(33)]
        points[11].update(x=.75, y=.75)
        points[12].update(x=.25, y=.25)
        geom = shoulder_geometry(points, 100, 100)
        self.assertAlmostEqual(geom['shoulder_tilt_deg'], 45)

    def test_missing_ambiguous_clipped_face_remains_missing(self):
        for options in ({'face_count': 0}, {'face_count': 2}, {'clip': True}):
            row = build_sample(0, .1, 100, 100, *detections(**options), MotionTracker())
            self.assertFalse(row['face_valid'])
            self.assertIsNone(row['head_pitch_deg'])
            self.assertIsNone(row['head_relative_shoulder_y'])
            self.assertEqual(len(row['face_landmarks']), options.get('face_count', 1))

    def test_low_confidence_shoulders_do_not_become_valid_zeroes(self):
        row = build_sample(0, .1, 100, 100, *detections(visibility=.2), MotionTracker())
        self.assertTrue(row['face_valid'])
        self.assertFalse(row['shoulders_valid'])
        self.assertIsNone(row['head_relative_shoulder_x'])
        self.assertIsNone(row['head_relative_shoulder_speed'])

    def test_invalid_matrix_leaves_angles_missing(self):
        row = build_sample(0, .1, 100, 100, *detections(matrix=[[0, 0, 0]] * 3), MotionTracker())
        self.assertTrue(row['face_valid'])
        self.assertFalse(row['head_pose_valid'])
        self.assertIsNone(row['head_pitch_deg'])

    def test_speed_uses_seconds_and_does_not_bridge_missingness(self):
        tracker = MotionTracker()
        self.assertIsNone(tracker.update(0, .1, (0, 0)))
        self.assertAlmostEqual(tracker.update(.1, .2, (.3, .4)), 5)
        self.assertIsNone(tracker.update(.2, .3, None))
        self.assertIsNone(tracker.update(.3, .4, (1, 1)))
        self.assertIsNone(tracker.update(1, 1.1, (2, 2)))

    def test_projected_hand_distance_and_raw_blendshapes(self):
        face, pose, hand = detections()
        # All synthetic face points are x=.5. A projected hand at x=.6 is
        # exactly 20 px away on a 200 px image, or .2 shoulder widths.
        hand.hand_landmarks = [[landmark(.6, .5) for _ in range(21)]]
        face.face_blendshapes = [[NS(category_name='jawOpen', display_name='', score=.4, index=25)]]
        row = build_sample(0, .1, 200, 100, face, pose, hand, MotionTracker())
        proximity = row['hand_proximity'][0]
        self.assertTrue(proximity['hand_valid'])
        self.assertAlmostEqual(proximity['min_face_distance_pixels'], 20)
        self.assertAlmostEqual(proximity['min_face_distance_shoulder_widths'], .2)
        self.assertEqual(row['face_blendshapes'][0][0]['category_name'], 'jawOpen')
        self.assertNotIn('gaze', row)
        self.assertNotIn('action_units', row)

    def test_valid_hand_without_face_has_missing_distance(self):
        face, pose, hand = detections(face_count=0)
        hand.hand_landmarks = [[landmark() for _ in range(21)]]
        row = build_sample(0, .1, 200, 100, face, pose, hand, MotionTracker())
        self.assertTrue(row['hand_proximity'][0]['hand_valid'])
        self.assertIsNone(row['hand_proximity'][0]['min_face_distance_pixels'])

    def test_cached_model_hash_change_is_rejected(self):
        # No network: all three fake model files are preseeded and only provenance
        # verification is exercised, never model inference.
        from pilot_features.visual import MODEL_URLS, MODEL_SHA256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in MODEL_URLS:
                (root / name).write_bytes(b'not a biological detection fixture')
            checksum = hashlib.sha256(b'not a biological detection fixture').hexdigest()
            with patch.dict(MODEL_SHA256, {name: checksum for name in MODEL_URLS}, clear=True):
                records = ensure_models(root)
                self.assertTrue(all(record['source'] == 'preexisting_asset_origin_unverified' for record in records.values()))
                (root / 'face_landmarker.task').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'hash differs'):
                    ensure_models(root)


if __name__ == '__main__':
    unittest.main()
