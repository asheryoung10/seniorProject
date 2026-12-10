"""Durable calibration sessions and the saved-calibration browser."""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from stat import S_ISDIR, S_ISREG
import time

from PIL import Image

from .files import replace_json, sync_directory, sync_file, write_json
from .recording_names import DATED_NAME, date_name

SESSION_FORMAT = "stereo_calibration_session_v1"
RESULT_FORMAT = "stereo_intrinsics_v1"


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


@dataclass(frozen=True)
class CalibrationEntry:
    path: Path
    count: int
    fitted: bool
    legacy: bool = False

    @property
    def result_path(self):
        return self.path if self.legacy else self.path / "intrinsics.json"

    @property
    def label(self):
        name = self.path.name.removesuffix(".json").removeprefix("intrinsics_")
        return name.replace("_", " ", 1)


def current_fit(path, square_cm):
    try:
        data = read_json(path)
        if data["format"] == RESULT_FORMAT and data["checkerboard"]["square_size_cm"] == square_cm:
            return data
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return None


def calibration_entries(root, recordings):
    entries = []
    for folder in root.glob("*/session.json"):
        try:
            data = read_json(folder)
            if data["format"] != SESSION_FORMAT:
                continue
            path = folder.parent
            count = sum((pair / "pair.json").is_file() for pair in (path / "pairs").glob("[0-9]*"))
            if count:
                fit = current_fit(path / "intrinsics.json", data["checkerboard"]["square_size_cm"])
                entries.append(CalibrationEntry(path, count, fit is not None))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    for path in recordings.glob("intrinsics_*.json"):
        try:
            data = read_json(path)
            if data["format"] == RESULT_FORMAT:
                entries.append(CalibrationEntry(path, int(data["accepted_pairs"]), True, legacy=True))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return sorted(entries, key=lambda entry: entry.label, reverse=True)


def fitted_calibrations(root, recordings, camera_indices):
    candidates = []
    for entry in calibration_entries(root, recordings):
        if not entry.fitted:
            continue
        try:
            result = read_json(entry.result_path)
            saved_order = tuple(result[side]["camera_index"] for side in ("left", "right"))
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if saved_order == camera_indices:
            candidates.append(entry)
    return candidates


def calibration_export_name(entry):
    if DATED_NAME.fullmatch(entry.path.name):
        return entry.path.name
    if entry.legacy:
        name = entry.path.stem.removeprefix("intrinsics_")
        try:
            stamped = datetime.strptime(name, "%Y-%m-%d_%H-%M-%S.%f")
        except ValueError:
            pass
        else:
            return date_name(stamped.timestamp())
    return date_name(entry.path.stat().st_mtime)


def calibration_export_files(entry):
    def regular_file(path):
        if not S_ISREG(path.lstat().st_mode):
            raise ValueError(f"{path.name} is not a regular calibration file")
        return path

    if entry.legacy:
        result = regular_file(entry.path)
        if read_json(result).get("format") != RESULT_FORMAT:
            raise ValueError("Unsupported calibration fit")
        return {Path("intrinsics.json"): result}

    root = entry.path
    pairs = root / "pairs"
    if not S_ISDIR(root.lstat().st_mode) or not S_ISDIR(pairs.lstat().st_mode):
        raise ValueError("Invalid calibration folder")
    manifest = regular_file(root / "session.json")
    metadata = read_json(manifest)
    if metadata.get("format") != SESSION_FORMAT:
        raise ValueError("Unsupported calibration folder")
    files = {Path("session.json"): manifest}
    try:
        result = regular_file(entry.result_path)
    except FileNotFoundError:
        pass
    else:
        if current_fit(result, metadata["checkerboard"]["square_size_cm"]) is not None:
            files[Path("intrinsics.json")] = result
    for pair in sorted(pairs.iterdir()):
        if not pair.name.isdecimal():
            continue
        if not S_ISDIR(pair.lstat().st_mode):
            raise ValueError(f"Invalid calibration pair {pair.name}")
        for name in ("left.png", "right.png", "pair.json"):
            path = pair / name
            files[path.relative_to(root)] = regular_file(path)
    if not any(path.parts[0] == "pairs" for path in files):
        raise ValueError("Calibration has no saved image pairs")
    return files


class CalibrationFolder:
    def __init__(self, path):
        self.path = path
        self.metadata = read_json(path / "session.json")
        if self.metadata["format"] != SESSION_FORMAT:
            raise ValueError("Unsupported calibration folder")
        self.pairs = path / "pairs"
        self.result = path / "intrinsics.json"
        self.next_pair = max((int(item.name) for item in self.pairs.iterdir() if item.name.isdecimal()), default=0) + 1

    @classmethod
    def create(cls, root, size, image_size, camera_indices):
        from .stereo_geometry import BASELINE_M

        root.mkdir(parents=True, exist_ok=True)
        stamp = date_name(time.time())
        index = 0
        while True:
            path = root / (stamp if index == 0 else f"{stamp}_{index}")
            try:
                path.mkdir()
            except FileExistsError:
                index += 1
            else:
                break
        (path / "pairs").mkdir()
        data = {
            "format": SESSION_FORMAT,
            "checkerboard": {"inner_columns": size[0], "inner_rows": size[1], "square_size_cm": None},
            "image_size": image_size,
            "camera_indices": camera_indices,
            "baseline_m": BASELINE_M,
        }
        write_json(path / "session.json", data)
        sync_directory(path)
        sync_directory(root)
        return cls(path)

    @property
    def square_cm(self):
        return self.metadata["checkerboard"]["square_size_cm"]

    def store_square(self, square_cm):
        metadata = {**self.metadata, "checkerboard": {**self.metadata["checkerboard"], "square_size_cm": square_cm}}
        replace_json(self.path / "session.json", metadata)
        sync_directory(self.path)
        self.metadata = metadata

    def store_pair(self, sample, corners):
        destination = self.pairs / f"{self.next_pair:06d}"
        with TemporaryDirectory(dir=self.pairs, prefix=".pair-") as pending:
            pending = Path(pending)
            data = {
                "trigger_ns": sample.frame.trigger,
                "sensor_timestamps_ns": sample.frame.sensor_times,
                "exposure_us": sample.exposure[0],
                "analogue_gain": sample.exposure[1],
            }
            for name, plane, grid in zip(("left", "right"), sample.frame.luma, corners):
                with (pending / f"{name}.png").open("wb") as handle:
                    Image.fromarray(plane).save(handle, format="PNG", compress_level=1)
                    sync_file(handle)
                data[f"{name}_corners_px"] = grid.tolist()
            write_json(pending / "pair.json", data)
            sync_directory(pending)
            pending.rename(destination)
            self.next_pair += 1
            sync_directory(self.pairs)

    def load(self, config, image_size):
        import numpy as np

        from .intrinsics import Observations
        from .stereo_geometry import BASELINE_M, LEGACY_BASELINE_M

        data = self.metadata
        if tuple(data["image_size"]) != image_size or tuple(data["camera_indices"]) != config.camera_indices:
            raise ValueError("Calibration camera order or sensor size differs")
        if data["baseline_m"] not in (BASELINE_M, LEGACY_BASELINE_M):
            raise ValueError(f"Calibration baseline differs from the {BASELINE_M * 100:.2f} cm rig")
        board = data["checkerboard"]
        observations = Observations((board["inner_columns"], board["inner_rows"]), image_size)
        for path in sorted(self.pairs.iterdir()):
            if not path.name.isdecimal() or not (path / "pair.json").is_file():
                continue
            if not all((path / f"{side}.png").is_file() for side in ("left", "right")):
                raise ValueError(f"Pair {path.name} is missing an image")
            result = read_json(path / "pair.json")
            pair = tuple(np.array(result[f"{side}_corners_px"], dtype=np.float32) for side in ("left", "right"))
            observations.append(pair)
        return observations

    def save_result(self, result):
        replace_json(self.result, result)
        baseline = result["stereo"]["baseline_m"]
        if self.metadata["baseline_m"] != baseline:
            metadata = {**self.metadata, "baseline_m": baseline}
            replace_json(self.path / "session.json", metadata)
            self.metadata = metadata
        sync_directory(self.path)
