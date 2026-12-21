import tempfile
import unittest

import numpy as np

from utils.tracking_filters import (
    InsufficientFullBodyKeypointsError,
    _dominant_track,
    filter_frames_by_keypoints,
    handle_multi_person_tracking,
)


def track(frames, scale, confidence=0.95):
    keypoints = np.zeros((len(frames), 25, 3))
    keypoints[:, :, :2] = np.linspace([200, 200], [300, 400], 25) * scale
    keypoints[:, :, 2] = confidence
    return {
        "frame_id": frames,
        "keypoints": keypoints,
        "bbox": np.tile([250 * scale, 300 * scale, scale], (len(frames), 1)),
    }


class ParticipantSelectionTests(unittest.TestCase):
    def select(self, tracks):
        with tempfile.TemporaryDirectory() as folder:
            return handle_multi_person_tracking(tracks, "unused.avi", 25, 100, folder)

    def test_larger_late_passerby_does_not_replace_participant(self):
        primary = track(np.arange(98), 1.0)
        tracks = {0: track(np.arange(70, 90), 1.6), 8: primary}
        result = self.select(tracks)
        self.assertEqual(list(result), [0])
        for field in ("frame_id", "bbox", "keypoints"):
            np.testing.assert_array_equal(result[0][field], primary[field])
        self.assertEqual(result[0]["features"], [])

    def test_multiple_brief_overlaps(self):
        frames = {2: np.arange(100), 3: np.arange(10), 4: np.arange(65, 85)}
        self.assertEqual(_dominant_track(frames, 100), 2)

    def test_ambiguous_or_fragmented_tracks_require_box_tracking(self):
        for frames in (
            {0: np.arange(100), 1: np.arange(50, 100)},
            {0: np.arange(100), 1: np.arange(100)},
            {0: np.arange(70), 1: np.arange(70, 100)},
            {0: np.delete(np.arange(100), 40), 1: np.arange(70, 90)},
        ):
            with self.subTest(frames=frames):
                self.assertIsNone(_dominant_track(frames, 100))

    def test_selection_does_not_bypass_visibility_check(self):
        tracks = {1: track(np.arange(100), 1.0, 0.4), 2: track(np.arange(75, 90), 1.6)}
        with self.assertRaises(InsufficientFullBodyKeypointsError):
            filter_frames_by_keypoints(self.select(tracks))

    def test_single_person_remains_unchanged(self):
        primary = track(np.arange(20, 90), 1.0)
        self.assertIs(self.select({7: primary})[0], primary)


if __name__ == "__main__":
    unittest.main()
