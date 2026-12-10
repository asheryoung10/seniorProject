from datetime import datetime
import json
import re

DATED_NAME = re.compile(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d\.\d{3}(?:_\d+)?")
LEGACY_NAME = re.compile(r"(\d{8}T\d{6}Z)-[0-9a-f]{8}")


def date_name(timestamp):
    local = datetime.fromtimestamp(timestamp).astimezone()
    return local.strftime("%Y-%m-%d_%H-%M-%S.") + f"{local.microsecond // 1000:03d}"


def export_name(source):
    if DATED_NAME.fullmatch(source.name):
        return source.name
    try:
        manifest = json.loads((source / "session.json").read_text(encoding="utf-8"))
        return date_name(manifest["clock_anchor"]["epoch_ns"] / 1e9)
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        match = LEGACY_NAME.fullmatch(source.name)
        if match:
            stamped = datetime.strptime(match[1] + "+0000", "%Y%m%dT%H%M%SZ%z")
            return date_name(stamped.timestamp())
        try:
            stamped = datetime.strptime(source.name, "%B_%d_%Y_at_%I_%M_%S_%p")
        except ValueError:
            return date_name((source / "stereo.bin").stat().st_mtime)
        return date_name(stamped.timestamp())
