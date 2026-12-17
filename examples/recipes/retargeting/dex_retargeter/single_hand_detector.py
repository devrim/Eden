"""MediaPipe wrapper that detects a single hand and returns MANO keypoints.

Adapted from ``dex-retargeting``'s ``example/vector_retargeting/single_hand_detector.py`` (minus the SAPIEN
imports) so the Eden examples can be run without cloning the upstream repository. See the AnyTeleop paper for the
orientation-estimation derivation, which is upstream's unchanged.

Upstream runs MediaPipe's legacy Solutions API (``mp.solutions.hands``), which MediaPipe removed in 0.10.15; PyPI
no longer serves any 0.x release. This port runs the Tasks API's ``HandLandmarker`` in video mode instead. Its
model, ``hand_landmarker.task``, is not in the wheel: it is downloaded on first use into Eden's cache
(:func:`fetch_hand_landmarker_model`).

On DexYCB clips the two APIs give the same keypoints to within a millimetre on most frames, with one difference
that matters here: the handedness label. The legacy API labelled a hand as if the image were mirrored, so a right
hand in a plain camera frame read "Left" and upstream inverted the label unless ``selfie``. The Tasks API labels
the hand as it appears in the image it is given (a right hand reads "Right"; mirrored, it reads "Left"), so the
inversion now applies only to ``selfie`` images.
"""

from __future__ import annotations

import glob
import hashlib
import os
import shutil
import tempfile
import time
import urllib.request

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from eden.utils.misc import get_cache_dir

#: MediaPipe's hand landmarker bundle (palm detector + landmark model), version 1, and its SHA-256.
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
#: Seconds the download may wait on the server, per connection attempt and per read.
DOWNLOAD_TIMEOUT_S = 60.0
#: A temp file of an earlier download left unmodified this long is an abandoned one (a killed process); a live
#: download writes to its own continuously, or fails within ``DOWNLOAD_TIMEOUT_S``.
STALE_PART_S = 3600.0

OPERATOR2MANO_RIGHT = np.array(
    [
        [0, 0, -1],
        [-1, 0, 0],
        [0, 1, 0],
    ]
)

OPERATOR2MANO_LEFT = np.array(
    [
        [0, 0, -1],
        [1, 0, 0],
        [0, -1, 0],
    ]
)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_hand_landmarker_model() -> str:
    """Path to ``hand_landmarker.task`` in Eden's cache, downloaded from MediaPipe's model storage on first use."""
    path = get_cache_dir("mediapipe", "hand_landmarker.task")
    if os.path.isfile(path) and _sha256(path) == HAND_LANDMARKER_SHA256:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for stale in glob.glob(os.path.join(os.path.dirname(path), "hand_landmarker.*.part")):
        try:
            if time.time() - os.path.getmtime(stale) > STALE_PART_S:
                os.remove(stale)
        except OSError:  # another process removed or renamed it first
            pass
    # A file of this process's own, renamed into place once verified: two processes fetching at once each write their
    # own, and either rename leaves a complete model.
    fd, partial = tempfile.mkstemp(prefix="hand_landmarker.", suffix=".part", dir=os.path.dirname(path))
    try:
        try:
            with (
                os.fdopen(fd, "wb") as out,
                urllib.request.urlopen(HAND_LANDMARKER_URL, timeout=DOWNLOAD_TIMEOUT_S) as r,
            ):
                shutil.copyfileobj(r, out)
        except OSError as e:  # URLError, HTTPError and socket timeouts are all OSErrors
            raise RuntimeError(
                f"Could not download MediaPipe's hand landmarker model from {HAND_LANDMARKER_URL} (timeout "
                f"{DOWNLOAD_TIMEOUT_S:g} s): {e}. Download it by hand to {path}, or pass "
                "SingleHandDetector(model_path=...)."
            ) from e
        if (got := _sha256(partial)) != HAND_LANDMARKER_SHA256:
            raise RuntimeError(
                f"The hand landmarker model downloaded from {HAND_LANDMARKER_URL} has SHA-256 {got}, not the expected "
                f"{HAND_LANDMARKER_SHA256}. Nothing was saved; retry, or pass SingleHandDetector(model_path=...)."
            )
        os.replace(partial, path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return path


class SingleHandDetector:
    """One hand's MANO keypoints from a stream of RGB frames. A context manager: leaving it releases the model.

    ``hand_type`` is ``"Right"`` or ``"Left"``, the hand to report; ``selfie`` says the frames are mirrored, as a
    front camera's preview usually is.
    """

    def __init__(
        self,
        hand_type: str = "Right",
        min_detection_confidence: float = 0.8,
        min_tracking_confidence: float = 0.8,
        selfie: bool = False,
        model_path: str | None = None,
    ) -> None:
        if hand_type not in ("Right", "Left"):
            fix = (
                f" Pass hand_type={hand_type.capitalize()!r}, as from a CLI value: hand_type=value.capitalize()."
                if isinstance(hand_type, str) and hand_type.capitalize() in ("Right", "Left")
                else ""
            )
            raise ValueError(
                f"SingleHandDetector: hand_type={hand_type!r} is not 'Right' or 'Left' (capitalised, as MediaPipe "
                f"labels hands).{fix}"
            )
        self.hand_detector = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path or fetch_hand_landmarker_model()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        )
        self.selfie = selfie
        self.operator2mano = OPERATOR2MANO_RIGHT if hand_type == "Right" else OPERATOR2MANO_LEFT
        inverse_hand_dict = {"Right": "Left", "Left": "Right"}
        # The label the hand carries in the image as given: mirrored (selfie), a right hand reads "Left".
        self.detected_hand_type = inverse_hand_dict[hand_type] if selfie else hand_type
        self._last_timestamp_ms = -1

    @staticmethod
    def draw_skeleton_on_image(image, keypoint_2d, style: str = "default"):
        if style == "default":
            vision.drawing_utils.draw_landmarks(
                image,
                keypoint_2d,
                vision.HandLandmarksConnections.HAND_CONNECTIONS,
                vision.drawing_styles.get_default_hand_landmarks_style(),
                vision.drawing_styles.get_default_hand_connections_style(),
            )
            return image

        DrawingSpec = vision.drawing_utils.DrawingSpec
        landmark_style = {
            landmark: DrawingSpec(color=(255, 48, 48), circle_radius=4, thickness=-1) for landmark in range(21)
        }
        connection_style = {
            (c.start, c.end): DrawingSpec(thickness=2) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS
        }
        vision.drawing_utils.draw_landmarks(
            image, keypoint_2d, vision.HandLandmarksConnections.HAND_CONNECTIONS, landmark_style, connection_style
        )
        return image

    def detect(self, rgb, timestamp_ms: int | None = None):
        """Detect the hand in one RGB frame of a stream.

        ``timestamp_ms`` is the frame's time in the stream; frames must come in increasing time order. ``None``
        takes the host clock, for a live camera; pass the frame's own time when reading a video faster or slower
        than real time.
        """
        if timestamp_ms is None:
            timestamp_ms = int(time.monotonic() * 1000)
        # Video mode refuses a timestamp that does not increase.
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        results = self.hand_detector.detect_for_video(image, timestamp_ms)
        if not results.hand_landmarks:
            return 0, None, None, None

        desired = -1
        for i, handedness in enumerate(results.handedness):
            if handedness[0].category_name == self.detected_hand_type:
                desired = i
                break
        if desired < 0:
            return 0, None, None, None

        keypoint_3d = results.hand_world_landmarks[desired]
        keypoint_2d = results.hand_landmarks[desired]
        num_box = len(results.hand_landmarks)

        keypoint_3d_array = self._parse_keypoint_3d(keypoint_3d)
        keypoint_3d_array = keypoint_3d_array - keypoint_3d_array[0:1, :]
        mediapipe_wrist_rot = self._estimate_frame_from_hand_points(keypoint_3d_array)
        joint_pos = keypoint_3d_array @ mediapipe_wrist_rot @ self.operator2mano

        return num_box, joint_pos, keypoint_2d, mediapipe_wrist_rot

    def close(self) -> None:
        """Release the landmarker's graph."""
        self.hand_detector.close()

    def __enter__(self) -> SingleHandDetector:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    @staticmethod
    def _parse_keypoint_3d(keypoint_3d) -> np.ndarray:
        """The 21 world landmarks (a list of ``Landmark``) as a ``(21, 3)`` array, in metres."""
        return np.array([[p.x, p.y, p.z] for p in keypoint_3d[:21]], dtype=np.float64)

    @staticmethod
    def parse_keypoint_2d(keypoint_2d, img_size) -> np.ndarray:
        """The 21 image landmarks (a list of ``NormalizedLandmark``) in pixels, for an image of ``img_size``."""
        keypoint = np.array([[p.x, p.y] for p in keypoint_2d[:21]], dtype=np.float64)
        return keypoint * np.array([img_size[1], img_size[0]])[None, :]

    @staticmethod
    def _estimate_frame_from_hand_points(keypoint_3d_array: np.ndarray) -> np.ndarray:
        assert keypoint_3d_array.shape == (21, 3)
        points = keypoint_3d_array[[0, 5, 9], :]
        x_vector = points[0] - points[2]

        points = points - np.mean(points, axis=0, keepdims=True)
        _, _, v = np.linalg.svd(points)
        normal = v[2, :]

        x = x_vector - np.sum(x_vector * normal) * normal
        x = x / np.linalg.norm(x)
        z = np.cross(x, normal)

        if np.sum(z * (points[1] - points[2])) < 0:
            normal *= -1
            z *= -1
        return np.stack([x, normal, z], axis=1)
