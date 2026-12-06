"""Pose extraction backed by MediaPipe Pose.

MediaPipe is imported lazily inside :func:`extract_pose` so the rest of the
package (angles, metrics, scoring) stays importable without the camera stack
installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

#: MediaPipe Pose landmark indices we care about (33-point model).
JOINT_INDEX: Dict[str, int] = {
    "nose": 0,
    "shoulder_l": 11,
    "shoulder_r": 12,
    "elbow_l": 13,
    "elbow_r": 14,
    "wrist_l": 15,
    "wrist_r": 16,
    "hip_l": 23,
    "hip_r": 24,
    "knee_l": 25,
    "knee_r": 26,
    "ankle_l": 27,
    "ankle_r": 28,
    "heel_l": 29,
    "heel_r": 30,
    "toe_l": 31,
    "toe_r": 32,
}

#: Body midline joints derived from their left/right counterparts.
VIRTUAL_JOINTS: Dict[str, tuple] = {
    "shoulder_mid": ("shoulder_l", "shoulder_r"),
    "hip_mid": ("hip_l", "hip_r"),
    "knee_mid": ("knee_l", "knee_r"),
    "ankle_mid": ("ankle_l", "ankle_r"),
    "elbow_mid": ("elbow_l", "elbow_r"),
    "wrist_mid": ("wrist_l", "wrist_r"),
}

#: Segments drawn on the annotated video.
SKELETON = [
    ("shoulder_l", "shoulder_r"),
    ("shoulder_l", "elbow_l"),
    ("elbow_l", "wrist_l"),
    ("shoulder_r", "elbow_r"),
    ("elbow_r", "wrist_r"),
    ("shoulder_l", "hip_l"),
    ("shoulder_r", "hip_r"),
    ("hip_l", "hip_r"),
    ("hip_l", "knee_l"),
    ("knee_l", "ankle_l"),
    ("ankle_l", "toe_l"),
    ("hip_r", "knee_r"),
    ("knee_r", "ankle_r"),
    ("ankle_r", "toe_r"),
]


@dataclass
class PoseFrame:
    """One tracked video frame."""

    frame: int
    time: float
    coords: Dict[str, np.ndarray]  # 3D, metres when world landmarks available
    visibility: Dict[str, float]
    pixel: Optional[Dict[str, np.ndarray]] = None  # 2D image coords, for drawing


def _add_virtual(points: Dict[str, np.ndarray], visibility: Dict[str, float]) -> None:
    """Add midline joints in place."""
    for name, (a, b) in VIRTUAL_JOINTS.items():
        if a in points and b in points:
            points[name] = (points[a] + points[b]) / 2.0
            if a in visibility and b in visibility:
                visibility[name] = min(visibility[a], visibility[b])


def extract_pose(
    video_path,
    model_complexity: int = 1,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    smooth_landmarks: bool = True,
    progress: bool = True,
    max_frames: Optional[int] = None,
) -> List[PoseFrame]:
    """Run MediaPipe Pose over every frame of ``video_path``.

    Returns one :class:`PoseFrame` per frame in which a person was detected.
    Frames with no detection are simply omitted; every later stage is
    index-based, so gaps do not shift the results.
    """
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1.0)
    height = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1.0)

    frames: List[PoseFrame] = []
    mp_pose = mp.solutions.pose

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=smooth_landmarks,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as pose:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and idx >= max_frames:
                break

            result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if result.pose_landmarks:
                coords: Dict[str, np.ndarray] = {}
                visibility: Dict[str, float] = {}
                pixel: Dict[str, np.ndarray] = {}

                world = getattr(result, "pose_world_landmarks", None)
                for name, i in JOINT_INDEX.items():
                    if world is not None:
                        lm = world.landmark[i]
                        coords[name] = np.array([lm.x, lm.y, lm.z], dtype=float)
                        visibility[name] = float(getattr(lm, "visibility", 1.0))
                    else:
                        lm = result.pose_landmarks.landmark[i]
                        coords[name] = np.array(
                            [lm.x * width, lm.y * height, lm.z * width], dtype=float
                        )
                        visibility[name] = float(lm.visibility)
                    img_lm = result.pose_landmarks.landmark[i]
                    pixel[name] = np.array(
                        [img_lm.x * width, img_lm.y * height], dtype=float
                    )

                _add_virtual(coords, visibility)
                _add_virtual(pixel, visibility)

                frames.append(
                    PoseFrame(
                        frame=idx,
                        time=idx / fps if fps > 0 else 0.0,
                        coords=coords,
                        visibility=visibility,
                        pixel=pixel,
                    )
                )

            if progress and idx % 60 == 0:
                print(f"  pose: frame {idx} ({len(frames)} detections)", flush=True)
            idx += 1

    cap.release()
    return frames


def frames_to_dataframe(frames: List[PoseFrame]):
    """Long-format landmark table: one row per (frame, joint)."""
    import pandas as pd

    rows = []
    for f in frames:
        for name, c in f.coords.items():
            rows.append(
                {
                    "frame": f.frame,
                    "time": f.time,
                    "joint": name,
                    "x": float(c[0]),
                    "y": float(c[1]),
                    "z": float(c[2]),
                    "visibility": float(f.visibility.get(name, float("nan"))),
                }
            )
    return pd.DataFrame(rows)
