import unittest
from unittest.mock import patch

import torch
from kornia.geometry import conversions

from utils import utils_optim as ut
from utils.optimization_formulations import _fixed_camera_quaternion


class CameraExtrinsicsTests(unittest.TestCase):
    def setUp(self):
        # Non-involutory rotations: identity and a pure 180° flip would hide
        # an accidental world/camera inversion.
        self.rotation = conversions.axis_angle_to_rotation_matrix(
            torch.tensor([[2.8, 0.3, 0.2], [2.9, -0.1, 0.4]])
        )
        self.translation = torch.tensor([[0.2, 0.4, 3.0], [-0.1, 0.3, 3.4]])
        root = conversions.axis_angle_to_rotation_matrix(
            torch.tensor([[0.1, 0.7, 0.2], [0.4, -0.2, 0.3]])
        )
        position = torch.tensor([[0.3, 0.8, -0.5], [0.1, 1.0, 0.2]])
        self.wham = {
            "poses_root_world": root,
            "trans_world": position,
            "poses_root_cam": self.rotation @ root,
            "trans_cam": (self.rotation @ position[..., None]).squeeze(-1)
            + self.translation,
        }

    def test_world_points_project_to_camera_observations(self):
        r, t = ut.wham_camera_extrinsics(self.wham)
        torch.testing.assert_close(r, self.rotation)
        torch.testing.assert_close(t, self.translation)
        local = torch.tensor([[0.2, 0.5, 0.1], [-0.2, 0.5, -0.1]])
        world = (
            local @ self.wham["poses_root_world"].mT + self.wham["trans_world"][:, None]
        )
        cam = local @ self.wham["poses_root_cam"].mT + self.wham["trans_cam"][:, None]
        intrinsics = dict(fx=900, fy=900, cx=640, cy=360)
        projected = ut.reproject(intrinsics, r, t, world)[0]
        expected = 900 * cam[..., :2] / cam[..., 2:] + torch.tensor([640, 360])
        torch.testing.assert_close(projected, expected, atol=1e-3, rtol=1e-5)

    def test_static_mode_uses_first_frame(self):
        r, t = ut.wham_camera_extrinsics(self.wham, static_cam=True)
        torch.testing.assert_close(r, self.rotation[:1].expand_as(self.rotation))
        torch.testing.assert_close(t, self.translation[:1].expand_as(self.translation))

    def test_opposite_quaternion_signs_do_not_cancel(self):
        q = conversions.rotation_matrix_to_quaternion(self.rotation[0])
        with patch.object(
            conversions,
            "rotation_matrix_to_quaternion",
            return_value=torch.stack([q, -q]),
        ):
            mean = _fixed_camera_quaternion(self.rotation[:1].expand(2, -1, -1))
        torch.testing.assert_close(
            conversions.quaternion_to_rotation_matrix(mean), self.rotation[0]
        )


class PlantedFootDriftTests(unittest.TestCase):
    def setUp(self):
        self.image = torch.zeros(100, 25, 3)
        self.image[..., 2] = 0.9
        self.image[:, [11, 14], 1] = 100
        self.contact = torch.ones(100, 4)
        self.motion = torch.zeros(100, 25, 3)
        self.motion[:, 11, 0] = -0.15
        self.motion[:, 14, 0] = 0.15
        # Include genuine side and forward lean as the pelvis rises.
        phase = torch.linspace(0, 1, 100)
        self.motion[:, 8, 1] = 0.5 + 0.4 * phase
        self.motion[:, 1, 1] = self.motion[:, 8, 1] + 0.45
        self.motion[:, 1, 0] = 0.12 * phase
        self.motion[:, 1, 2] = 0.25 * phase
        drift = (phase[:, None] - 0.5) * torch.tensor([1.2, -0.5, 0.9])
        self.world = self.motion + drift[:, None]

    def test_removes_translation_without_changing_posture(self):
        drift = ut.planted_foot_drift(self.image, self.world, self.contact)
        torch.testing.assert_close(self.world - drift[:, None], self.motion)

    def test_leaves_small_motion_alone(self):
        small = 0.95 * self.motion + 0.05 * self.world
        self.assertIsNone(ut.planted_foot_drift(self.image, small, self.contact))

    def test_skips_when_one_foot_steps(self):
        self.image[50:, 11, 0] += 40
        self.assertIsNone(ut.planted_foot_drift(self.image, self.world, self.contact))

    def test_skips_unreliable_ankles_or_intermittent_contact(self):
        self.image[:20, 14, 2] = 0.1
        self.assertIsNone(ut.planted_foot_drift(self.image, self.world, self.contact))
        self.image[:20, 14, 2] = 0.9
        self.contact[25:50, 2] = 0
        self.assertIsNone(ut.planted_foot_drift(self.image, self.world, self.contact))


if __name__ == "__main__":
    unittest.main()
