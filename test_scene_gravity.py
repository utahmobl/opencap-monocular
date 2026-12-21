import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch
from kornia.geometry import conversions

from utils import scene_gravity as gravity
from utils.optimization_formulations import (
    _camera_rotation,
    _stance_offsets,
    _standing_weights,
)


K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]])
DIST = np.array([0.08, -0.12, 0.001, -0.001, 0.05])


def verticals(up):
    # Calibrated projections of physical verticals at different depths.
    points = np.column_stack(
        (np.linspace(-2.4, 2.4, 16), np.full(16, 0.7), np.linspace(3.8, 4.5, 16))
    )
    ends = np.stack((points, points + 1.5 * up), axis=1)
    pixels, _ = cv2.projectPoints(
        ends.reshape(-1, 3), np.zeros(3), np.zeros(3), K, DIST
    )
    return pixels.reshape(-1, 4)


class SceneGravityTests(unittest.TestCase):
    def test_calibrated_lines_recover_up_with_outliers(self):
        up = np.array([0.04, -1.0, -0.085])
        up /= np.linalg.norm(up)
        lines = verticals(up)
        lines[:3, 2] += [80, -50, 90]
        result = gravity._vertical_from_lines(lines, K, DIST, 1280)
        self.assertLess(np.degrees(np.arccos(result @ up)), 0.5)

    def test_parallel_verticals_and_insufficient_support(self):
        up = np.array([0.0, -1.0, 0.0])
        lines = verticals(up)
        np.testing.assert_allclose(
            gravity._vertical_from_lines(lines, K, DIST, 1280), up, atol=1e-5
        )
        for sample in (lines[:4], np.repeat(lines[:2], 10, axis=0), np.zeros((12, 4))):
            self.assertIsNone(gravity._vertical_from_lines(sample, K, DIST, 1280))

    def test_motion_or_untracked_background_disables_constraint(self):
        for static, valid, moving in [(False, 6, 4), (True, 0, 0), (True, 6, 1)]:
            motion = SimpleNamespace(
                is_static=static, valid_pairs=valid, moving_pairs=moving
            )
            with patch.object(gravity, "detect_static_camera", return_value=motion):
                self.assertIsNone(
                    gravity.estimate_camera_up("video", None, {}, [], [], None)
                )

    @patch.object(gravity, "detect_static_camera")
    def test_tracked_interval_and_background_only(self, motion):
        motion.return_value = SimpleNamespace(
            is_static=True, valid_pairs=6, moving_pairs=0
        )
        cap = Mock()
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        cap.read.return_value = (True, image)
        intrinsics = dict(fx=450.0, fy=450.0, cx=320.0, cy=180.0)
        points = np.ones((3, 25, 3))
        points[:, :12, :2] = [220, 20]
        points[:, 12:, :2] = [420, 340]
        args = ("video", cap, intrinsics, [9, 10, 11], points)
        up = np.array([0.0, -1.0, 0.0])
        for x in range(240, 401, 15):
            cv2.line(image, (x, 40), (x + 20, 300), (255, 255, 255), 3)
        self.assertIsNone(gravity.estimate_camera_up(*args, up))
        self.assertEqual([c.args[1] for c in cap.set.call_args_list], [9, 10, 11])
        for x in [20, 50, 110, 140, 480, 510, 580, 620]:
            cv2.line(image, (x, 30), (x, 320), (255, 255, 255), 3)
        np.testing.assert_allclose(
            gravity.estimate_camera_up(*args, up), up, atol=0.002
        )
        self.assertIsNone(gravity.estimate_camera_up(*args, -up))

    def test_reuse_requires_same_session_view_and_consistent_vertical(self):
        refs = gravity._SessionReferences()
        frame = np.random.default_rng(9).integers(0, 256, (360, 640), dtype=np.uint8)
        mask = np.full(frame.shape, 255, np.uint8)
        mask[:, 230:410] = 0
        up = np.array([0.0, -1.0, 0.0])
        nearby = np.array([0.0, -np.cos(0.01), np.sin(0.01)])
        self.assertIs(refs.resolve("first", frame, mask, up), up)
        changed = frame.copy()
        changed[:, 250:390] = 0
        self.assertIs(refs.resolve("first", changed, mask, nearby), up)
        self.assertIs(refs.resolve("other", changed, mask, nearby), nearby)
        moved = np.roll(frame, 15, axis=1)
        self.assertIs(refs.resolve("first", moved, mask, nearby), nearby)
        tilted = np.array([0.0, -np.cos(0.1), np.sin(0.1)])
        self.assertIs(refs.resolve("first", moved, mask, tilted), tilted)


class StanceDriftTests(unittest.TestCase):
    def setUp(self):
        self.points = torch.zeros(60, 25, 3)
        self.points[:, [11, 14], 0] = torch.tensor([-0.12, 0.12])
        self.points[:, [10, 13], 0] = torch.tensor([-0.10, 0.14])
        self.points[:, [10, 13], 1] = 0.4
        self.points[:, [9, 12], 0] = torch.tensor([-0.08, 0.16])
        self.points[:, [9, 12], 1] = 0.8
        self.points[:, [2, 5], 0] = 0.09
        self.planted = torch.ones(60, dtype=torch.bool)

    def test_nonzero_asymmetry_forward_flexion_and_weight_shifts(self):
        weights = _standing_weights(self.points, self.planted, 60)
        expected = torch.tensor([0.04, 0.09])
        torch.testing.assert_close(_stance_offsets(self.points, weights), expected)
        self.points[:, [2, 5], 2] += 0.3
        self.points[:, [2, 5], 0] += torch.linspace(-0.1, 0.1, 60)[:, None]
        torch.testing.assert_close(_stance_offsets(self.points, weights), expected)
        self.points[:, [2, 5], 0] += 0.05
        self.points.requires_grad_()
        drift = _stance_offsets(self.points, weights) - expected
        torch.testing.assert_close(drift, torch.tensor([0.0, 0.05]))
        drift.square().sum().backward()
        self.assertTrue(torch.isfinite(self.points.grad).all())
        self.assertTrue((self.points.grad[:, 2, 0] > 0).all())

    def test_excludes_seated_or_unplanted_frames_and_skips_short_support(self):
        self.assertIsNone(_standing_weights(self.points, None, 60))
        self.points[:20, [10, 13], 2] = 0.4
        self.planted[20:25] = False
        weights = _standing_weights(self.points, self.planted, 60)
        self.assertFalse(weights[:25].any())
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
        self.planted[:31] = False
        self.assertIsNone(_standing_weights(self.points, self.planted, 60))


class CameraVerticalTests(unittest.TestCase):
    def test_locked_vertical_preserves_heading_and_gradients(self):
        up = torch.nn.functional.normalize(torch.tensor([0.03, -1.0, -0.06]), dim=0)
        for axis_angle in ([3.1, 0.1, 0.3], [2.8, -0.05, -0.4]):
            quat = conversions.axis_angle_to_quaternion(torch.tensor(axis_angle))
            quat.requires_grad_(True)
            rotation = _camera_rotation(quat, up)
            torch.testing.assert_close(rotation[:, 1], up)
            torch.testing.assert_close(rotation.T @ rotation, torch.eye(3))
            torch.testing.assert_close(torch.det(rotation), torch.tensor(1.0))
            torch.testing.assert_close(_camera_rotation(-quat, up), rotation)
            rotation[0, 2].backward()
            self.assertTrue(torch.isfinite(quat.grad).all())
            self.assertGreater(quat.grad.norm().item(), 0.1)

    def test_unconstrained_and_already_aligned_rotations_are_unchanged(self):
        quat = conversions.axis_angle_to_quaternion(torch.tensor([2.9, 0.15, 0.8]))
        expected = conversions.quaternion_to_rotation_matrix(quat)
        torch.testing.assert_close(_camera_rotation(quat, None), expected)
        torch.testing.assert_close(_camera_rotation(quat, expected[:, 1]), expected)

    def test_opposite_vertical_still_gives_a_rotation(self):
        rotation = _camera_rotation(
            torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([0.0, -1.0, 0.0])
        )
        torch.testing.assert_close(rotation.T @ rotation, torch.eye(3))
        torch.testing.assert_close(torch.det(rotation), torch.tensor(1.0))


if __name__ == "__main__":
    unittest.main()
