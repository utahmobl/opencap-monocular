"""Estimate world +Y in camera coordinates from stationary background lines."""

from collections import OrderedDict
from threading import Lock

import cv2
import numpy as np
from loguru import logger
from scipy.optimize import least_squares

from utils.camera_motion import detect_static_camera


def _vertical_from_lines(lines, intrinsic, distortion, width):
    """Fit the common vanishing direction, including a vanishing point at infinity."""
    if len(lines) < 8:
        return None
    points = cv2.undistortPoints(
        lines.reshape(-1, 1, 2).astype(float), intrinsic, distortion
    ).reshape(-1, 2, 2)
    rays = np.concatenate((points, np.ones((*points.shape[:2], 1))), axis=2)
    normals = np.cross(rays[:, 0], rays[:, 1])
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths < 1e-8):
        return None
    normals /= lengths[:, None]

    # A vertical edge's two rays and camera-up lie in the same plane.
    # In OpenCV axes image up is -Y. Robustly fit n · [a, -1, b] = 0.
    weights = np.sqrt(lengths / np.median(lengths))
    fit = least_squares(
        lambda ab: weights * (normals[:, [0, 2]] @ ab - normals[:, 1]),
        np.zeros(2),
        loss="soft_l1",
        f_scale=np.sin(np.deg2rad(0.4)),
    )
    up = np.array([fit.x[0], -1.0, fit.x[1]])
    up /= np.linalg.norm(up)
    if not fit.success or -up[1] < np.cos(np.deg2rad(20)):
        return None

    # Require independent support across the image. Many parallel edges on
    # one door frame alone cannot reliably distinguish roll from pitch.
    good = np.abs(normals @ up) < np.sin(np.deg2rad(1.25))
    if good.sum() < 8 or lengths[good].sum() < 0.6 * lengths.sum():
        return None
    x = lines[good, ::2].mean(axis=1) / width
    if (x < 0.35).sum() < 2 or (x > 0.65).sum() < 2 or np.ptp(x) < 0.5:
        return None
    return up


def _background(cap, frame_ids, keypoints):
    """Sample the tracked interval, excluding the participant from the evidence."""
    if len(frame_ids) < 3 or len(keypoints) != len(frame_ids):
        return None
    frames = []
    for i in np.unique(np.linspace(0, len(frame_ids) - 1, 7, dtype=int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_ids[i]))
        ok, frame = cap.read()
        if not ok:
            continue
        if not frames:
            height, width = frame.shape[:2]
            scale = min(1.0, 1280 / max(height, width))
            size = (round(width * scale), round(height * scale))
            mask = np.full(size[::-1], 255, np.uint8)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.resize(gray, size, interpolation=cv2.INTER_AREA))
        points = keypoints[i]
        visible = points[np.isfinite(points).all(1) & (points[:, 2] > 0.3), :2]
        if len(visible) < 6:
            return None
        margin = 0.04 * height
        lo = ((visible.min(0) - margin) * scale).astype(int)
        hi = ((visible.max(0) + margin) * scale).astype(int)
        cv2.rectangle(mask, tuple(lo), tuple(hi), 0, -1)
    if len(frames) < 3:
        return None
    return np.median(frames, axis=0).astype(np.uint8), mask, scale


class _SessionReferences:
    """Bounded, process-local references. Retain descriptors, never video frames."""

    def __init__(self):
        self._entries = OrderedDict()
        self._lock = Lock()

    def resolve(self, key, image, mask, up):
        corners, descriptors = cv2.ORB_create(nfeatures=600).detectAndCompute(
            image, mask
        )
        if descriptors is None or len(corners) < 30:
            return up
        xy = np.array([p.pt for p in corners])
        with self._lock:
            previous = self._entries.get(key)
            if previous is not None:
                ref_xy, ref_desc, ref_up = previous
                matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(
                    descriptors, ref_desc
                )
                # Match stationary features at their original pixel locations,
                # not just the same room after the phone was repositioned.
                still = [
                    xy[m.queryIdx]
                    for m in matches
                    if m.distance < 45
                    and np.linalg.norm(xy[m.queryIdx] - ref_xy[m.trainIdx]) < 2.5
                ]
                if (
                    len(still) >= max(30, len(matches) * 0.6)
                    and np.ptp(still, axis=0)[0] >= image.shape[1] * 0.5
                    and ref_up @ up > np.cos(np.deg2rad(2))
                ):
                    self._entries.move_to_end(key)
                    logger.info("Reusing verified session camera vertical.")
                    return ref_up
            self._entries[key] = (xy, descriptors, up)
            self._entries.move_to_end(key)
            if len(self._entries) > 32:
                self._entries.popitem(last=False)
        return up


_references = _SessionReferences()


def estimate_camera_up(
    video_path,
    cap,
    intrinsics,
    frame_ids,
    keypoints,
    initial_up,
    session_id=None,
    rotation=None,
):
    """Return a unit camera-space vertical, or None to keep the unconstrained fit."""
    try:
        motion = detect_static_camera(video_path)
        if not motion.is_static or motion.valid_pairs < 2 or motion.moving_pairs:
            return None
        sample = _background(cap, frame_ids, keypoints)
        if sample is None:
            return None
        image, mask, scale = sample
        lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(image)[0]
        if lines is None:
            return None
        lines = lines[:, 0]
        dx, dy = (lines[:, 2:] - lines[:, :2]).T
        # A segment can intersect the participant even with a midpoint outside
        # the mask. Check both endpoints as well as its center.
        samples = np.stack(
            (lines[:, :2], lines[:, 2:], (lines[:, :2] + lines[:, 2:]) / 2)
        )
        x, y = (
            np.clip(samples, 0, np.array(image.shape[::-1]) - 1)
            .astype(int)
            .transpose(2, 0, 1)
        )
        keep = (
            (np.abs(dy) > 0.055 * image.shape[0])
            & (np.abs(dx) < 0.28 * np.abs(dy))
            & (mask[y, x] != 0).all(axis=0)
        )
        fx, fy, cx, cy = (intrinsics[k] for k in ("fx", "fy", "cx", "cy"))
        intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        distortion = np.array(
            [intrinsics.get(k, 0) for k in ("k1", "k2", "p1", "p2", "k3")], dtype=float
        )
        up = _vertical_from_lines(
            lines[keep] / scale, intrinsic, distortion, image.shape[1] / scale
        )
        if up is None:
            return None
        # Even a coherent set of slanted structures can be misleading. Reject
        # gross disagreement with the independent WHAM rotation estimate.
        if not np.isfinite(initial_up).all() or up @ initial_up < np.cos(
            np.deg2rad(20)
        ):
            return None
        if session_id:
            key = (
                session_id,
                rotation,
                image.shape,
                scale,
                fx,
                fy,
                cx,
                cy,
                *distortion,
            )
            up = _references.resolve(key, image, mask, up)
        return up
    except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
        logger.warning(
            f"Scene vertical unavailable; keeping unconstrained camera: {exc}"
        )
        return None
