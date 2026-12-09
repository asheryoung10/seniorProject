from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from uuid import uuid4

from .calibration_files import CalibrationEntry, calibration_export_files, calibration_export_name
from .files import sync_directory, sync_file
from .recording_names import export_name
from .recordings import recording_files
from .recordings import FILES as FILES, completed_recordings as completed_recordings


@dataclass(frozen=True)
class UsbMount:
    path: Path
    device: str
    device_number: int
    filesystem: str


def usb_mounts():
    """Return writable mounts on externally connected storage.

    The historic name is retained for callers, but this includes any
    hot-pluggable drive (such as an eSATA/Thunderbolt external SSD) as well as
    USB storage.  Never offer the Pi's MMC SD card or an NVMe disk: their
    partitions inherit the exclusion from the parent disk.
    """
    result = subprocess.run(
        ["lsblk", "--json", "--tree", "--output",
         "PATH,TYPE,TRAN,HOTPLUG,MAJ:MIN,FSTYPE,MOUNTPOINTS"],
        check=True, capture_output=True, text=True, timeout=3,
    )
    mounts = {}

    def visit(node, external=False, excluded=False):
        transport = node.get("tran")
        excluded = excluded or transport in ("mmc", "nvme")
        external = external or transport == "usb" or node.get("hotplug") in (True, 1, "1")
        if external and not excluded and node["type"] in ("disk", "part", "crypt", "lvm") and node.get("fstype"):
            major, minor = map(int, node["maj:min"].split(":"))
            device_number = os.makedev(major, minor)
            for value in node.get("mountpoints") or []:
                if value and value != "/" and not value.startswith("/boot"):
                    path = Path(value)
                    try:
                        if path.stat().st_dev == device_number and os.access(path, os.W_OK | os.X_OK):
                            mounts[path] = UsbMount(path, node["path"], device_number, node["fstype"])
                    except OSError:
                        continue
        for child in node.get("children", []):
            visit(child, external, excluded)

    for node in json.loads(result.stdout)["blockdevices"]:
        visit(node)
    return sorted(mounts.values(), key=lambda drive: drive.path)


def mount_external_drives():
    """Ask udisks to mount safe, unmounted external filesystems.

    This intentionally considers the same USB/hot-plug devices as the export
    picker and propagates the MMC/NVMe exclusion from a disk to its children.
    ``--no-user-interaction`` means the recorder never blocks waiting for a
    password dialog; a system without udisks permission simply leaves the
    drive unmounted and reports the reason in the picker.
    """
    try:
        result = subprocess.run(
            ["lsblk", "--json", "--tree", "--output",
             "PATH,TYPE,TRAN,HOTPLUG,FSTYPE,MOUNTPOINTS"],
            check=True, capture_output=True, text=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return [f"Could not inspect drives: {error}"]

    candidates = []

    def visit(node, external=False, excluded=False):
        transport = node.get("tran")
        excluded = excluded or transport in ("mmc", "nvme")
        external = external or transport == "usb" or node.get("hotplug") in (True, 1, "1")
        mounted = any(node.get("mountpoints") or [])
        if (external and not excluded and not mounted and node.get("fstype")
                and node.get("type") in ("disk", "part", "crypt", "lvm")):
            candidates.append(node["path"])
        for child in node.get("children", []):
            visit(child, external, excluded)

    for node in json.loads(result.stdout)["blockdevices"]:
        visit(node)

    errors = []
    for device in candidates:
        try:
            mounted = subprocess.run(
                ["udisksctl", "mount", "--block", device, "--no-user-interaction"],
                capture_output=True, text=True, timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as error:
            errors.append(f"Could not mount {device}: {error}")
            continue
        if mounted.returncode:
            detail = (mounted.stderr or mounted.stdout).strip()
            if "not authorized" in detail.lower() or "not authorised" in detail.lower():
                errors.append(f"Mount denied for {device}; rerun install-service.sh")
            elif "udisks daemon" in detail.lower():
                errors.append("Mount service unavailable; install/start udisks2")
            else:
                lines = detail.splitlines()
                errors.append(f"Could not mount {device}: {lines[-1] if lines else 'mount failed'}")
    return errors


def export_recording(source, mount, report=None, *, report_sync=None):
    files = {Path(filename): source / filename for filename in recording_files(source)}
    return copy_to_usb(mount, export_name(source), files, report, report_sync=report_sync)


def export_calibration(entry, mount, report=None, *, report_sync=None):
    return copy_to_usb(mount, calibration_export_name(entry), calibration_export_files(entry), report,
                       report_sync=report_sync, category="calibrations")


def copy_to_usb(mount, name, files, report, *, report_sync, category=None):
    if mount not in usb_mounts():
        raise RuntimeError("External drive is no longer mounted")
    with ExitStack() as resources:
        fd = os.open(mount.path, os.O_DIRECTORY | os.O_RDONLY)
        resources.callback(os.close, fd)
        if os.fstat(fd).st_dev != mount.device_number:
            raise RuntimeError("USB mount changed")
        destination = mount.path
        parent_fd = fd
        if category is not None:
            try:
                os.mkdir(category, dir_fd=fd)
            except FileExistsError:
                pass
            parent_fd = os.open(category, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=fd)
            resources.callback(os.close, parent_fd)
            if os.fstat(parent_fd).st_dev != mount.device_number:
                raise RuntimeError("Export folder is on a different filesystem")
            destination /= category
        # Keep the opened destination pinned while copying, even if its mount path is detached.
        root = Path(f"/proc/self/fd/{parent_fd}")
        final = root / name
        if os.path.lexists(final):
            raise FileExistsError(f"{name} is already on this drive")
        sizes = {filename: path.stat().st_size for filename, path in files.items()}
        if mount.filesystem in ("vfat", "msdos") and max(sizes.values()) >= 2**32:
            raise RuntimeError("A file exceeds the FAT32 4 GiB limit")
        total = sum(sizes.values())
        if total > shutil.disk_usage(root).free:
            raise RuntimeError("External drive has insufficient space")
        if report is not None:
            report(0, total)
        copied = 0
        next_update = 0
        staging = root / f".{name}-{uuid4().hex[:8]}.partial"
        staging.mkdir()
        try:
            for filename, path in files.items():
                target = staging / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                with path.open("rb") as src, target.open("xb") as dst:
                    while block := src.read(1024**2):
                        dst.write(block)
                        copied += len(block)
                        if report is not None and (copied == total or time.monotonic() >= next_update):
                            report(copied, total)
                            next_update = time.monotonic() + 0.1
                    if dst.tell() != sizes[filename]:
                        raise RuntimeError(f"{filename} changed during export")
                    if report_sync is not None:
                        report_sync(copied, total)
                    sync_file(dst)
            for directory, _, _ in os.walk(staging, topdown=False):
                sync_directory(directory)
            if os.path.lexists(final):
                raise FileExistsError(f"{name} is already on this drive")
            staging.rename(final)
            os.fsync(parent_fd)
            if parent_fd != fd:
                os.fsync(fd)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return str(destination / name)


def export_worker(source, mount, status, progress):
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    def update(copied, total, syncing=False):
        with progress.get_lock():
            progress.get_obj()[:] = (copied, total, syncing)

    def report_sync(copied, total):
        update(copied, total, syncing=True)

    with status:
        try:
            export = export_calibration if isinstance(source, CalibrationEntry) else export_recording
            status.send((True, export(source, mount, update, report_sync=report_sync)))
        except Exception as error:
            status.send((False, str(error)))
