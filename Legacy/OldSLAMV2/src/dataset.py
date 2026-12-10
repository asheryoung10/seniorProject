from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class KittiSequence:
    sequence_id: str
    sequence_dir: Path
    left_dir: Path
    right_dir: Path
    calib_file: Path | None
    poses_file: Path | None


class KittiDataset:
    """Small KITTI odometry loader for the visual odometry prototype.

    The loader intentionally supports this project's split download layout:

        Capstone Project Data/
          dataset 2/sequences/00/image_0
          dataset 2/sequences/00/image_1
          dataset 3/poses/00.txt

    It also works with the standard KITTI layout when images and poses are
    under one dataset directory.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"Data root does not exist: {self.root}")

    def find_sequences(self) -> list[str]:
        sequence_ids = set()
        for image_0 in self.root.rglob("image_0"):
            sequence_dir = image_0.parent
            if (sequence_dir / "image_1").is_dir():
                sequence_ids.add(sequence_dir.name)
        return sorted(sequence_ids)

    def sequence(self, sequence_id: str) -> KittiSequence:
        sequence_dir = self._find_sequence_dir(sequence_id)
        return KittiSequence(
            sequence_id=sequence_id,
            sequence_dir=sequence_dir,
            left_dir=sequence_dir / "image_0",
            right_dir=sequence_dir / "image_1",
            calib_file=self._find_calib_file(sequence_id, sequence_dir),
            poses_file=self._find_pose_file(sequence_id, sequence_dir),
        )

    def left_image_paths(self, sequence_id: str) -> list[Path]:
        seq = self.sequence(sequence_id)
        paths = sorted(seq.left_dir.glob("*.png"))
        if not paths:
            raise FileNotFoundError(f"No left images found in {seq.left_dir}")
        return paths

    def right_image_paths(self, sequence_id: str) -> list[Path]:
        seq = self.sequence(sequence_id)
        paths = sorted(seq.right_dir.glob("*.png"))
        if not paths:
            raise FileNotFoundError(f"No right images found in {seq.right_dir}")
        return paths

    def load_left_image(self, sequence_id: str, frame_index: int) -> np.ndarray:
        image_path = self.left_image_paths(sequence_id)[frame_index]
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"OpenCV could not read {image_path}")
        return image

    def load_right_image(self, sequence_id: str, frame_index: int) -> np.ndarray:
        image_path = self.right_image_paths(sequence_id)[frame_index]
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"OpenCV could not read {image_path}")
        return image

    def load_calibration(self, sequence_id: str) -> dict[str, np.ndarray]:
        seq = self.sequence(sequence_id)
        if seq.calib_file is None:
            raise FileNotFoundError(f"No calib.txt found for sequence {sequence_id}")

        calibration: dict[str, np.ndarray] = {}
        for line in seq.calib_file.read_text().splitlines():
            if not line.strip():
                continue

            key, raw_values = line.split(":", maxsplit=1)
            values = np.fromstring(raw_values, sep=" ", dtype=np.float64)
            if values.size == 12:
                calibration[key] = values.reshape(3, 4)
            else:
                calibration[key] = values

        return calibration

    def _find_sequence_dir(self, sequence_id: str) -> Path:
        matches = [
            path
            for path in self.root.rglob(sequence_id)
            if path.is_dir()
            and (path / "image_0").is_dir()
            and (path / "image_1").is_dir()
        ]
        if not matches:
            raise FileNotFoundError(f"Could not find KITTI sequence {sequence_id}")
        return sorted(matches, key=lambda path: (len(path.parts), str(path)))[0]

    def _find_calib_file(self, sequence_id: str, sequence_dir: Path) -> Path | None:
        candidates = [sequence_dir / "calib.txt"]
        candidates.extend(
            path
            for path in self.root.rglob("calib.txt")
            if path.parent.name == sequence_id
        )
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _find_pose_file(self, sequence_id: str, sequence_dir: Path) -> Path | None:
        candidates = [
            sequence_dir / f"{sequence_id}.txt",
            sequence_dir.parent.parent / "poses" / f"{sequence_id}.txt",
        ]
        for ancestor in sequence_dir.parents:
            if ancestor == ancestor.parent:
                break
            candidates.extend(ancestor.glob(f"*/poses/{sequence_id}.txt"))
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None
