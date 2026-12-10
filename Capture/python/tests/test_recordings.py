import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageColor

from recorder.app import RecorderApp
from recorder.camera_layout import CameraLayout
from recorder.display import ACCENT, PANEL, Screen
from recorder.export import UsbMount, export_recording, mount_external_drives, usb_mounts
from recorder.files import RAW_IMU_FILE, STEREO_TIMES, sync_file
from recorder.imu_model import AXES
from recorder.recordings import (PlaybackFrame, RecordingPreview, StereoPlayback, completed_recordings,
                                 delete_recording, load_cover, load_preview, _left_thumbnail)
from recorder.session import CONTEXT


def make_recording(folder, *, count=2, legacy=False, tail=False):
    folder.mkdir()
    width, height, stride = (640, 400, 1280) if legacy else (32, 20, 80)
    frame_bytes = stride * height
    metadata = {"format": "stereo_raw_v1", "shape": [height, stride], "dtype": "uint8",
                "frame_bytes": frame_bytes}
    if not legacy:
        metadata.update(pixel_format="R16", sensor_size=[width, height], stride_bytes=stride)
        (folder / "session.json").write_text("{}")
    header = json.dumps(metadata).encode()
    data_offset = 8 + len(header)
    pair_bytes = STEREO_TIMES.size + 2 * frame_bytes

    def image(value):
        rows = np.full((height, stride), 13, dtype=np.uint8)
        rows[:, 1:width * 2:2] = value
        return rows.tobytes()

    with (folder / "stereo.bin").open("wb") as handle:
        handle.write(struct.pack("<Q", len(header)))
        handle.write(header)
        for index, intensity in ((0, 40), (count - 1, 190)):
            handle.seek(data_offset + index * pair_bytes)
            handle.write(STEREO_TIMES.pack(1, 2, 3))
            handle.write(image(intensity))
            handle.write(image(250))
        if tail:
            handle.write(b"incomplete pair")
    (folder / "quaternion.csv").write_text("timestamp_ns,w,x,y,z\n")
    return data_offset, pair_bytes


class RecordingBrowserTests(unittest.TestCase):
    def test_external_drive_discovery_excludes_sd_and_nvme(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            usb, ssd, sd, nvme, internal = (root / name for name in ("usb", "ssd", "sd", "nvme", "internal"))
            for path in (usb, ssd, sd, nvme, internal):
                path.mkdir()
            major, minor = os.major(root.stat().st_dev), os.minor(root.stat().st_dev)

            def disk(path, transport, *, hotplug="0"):
                return {"path": f"/dev/{path.name}", "type": "disk", "tran": transport,
                        "hotplug": hotplug, "maj:min": f"{major}:{minor}", "fstype": None,
                        "mountpoints": [], "children": [{"path": f"/dev/{path.name}1", "type": "part",
                        "tran": None, "hotplug": None, "maj:min": f"{major}:{minor}", "fstype": "ext4",
                        "mountpoints": [str(path)]}]}

            devices = [disk(usb, "usb"), disk(ssd, "sata", hotplug=True), disk(sd, "mmc", hotplug=True),
                       disk(nvme, "nvme", hotplug=True), disk(internal, "sata")]
            result = SimpleNamespace(stdout=json.dumps({"blockdevices": devices}))
            with patch("recorder.export.subprocess.run", return_value=result):
                mounts = usb_mounts()
            self.assertEqual({mount.path for mount in mounts}, {usb, ssd})

    def test_refresh_mounts_only_unmounted_safe_external_filesystems(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            usb, ssd, sd, nvme = (root / name for name in ("usb", "ssd", "sd", "nvme"))
            major, minor = os.major(root.stat().st_dev), os.minor(root.stat().st_dev)

            def disk(name, transport, *, hotplug=True):
                return {"path": f"/dev/{name}", "type": "disk", "tran": transport, "hotplug": hotplug,
                        "fstype": None, "mountpoints": [], "children": [{"path": f"/dev/{name}1",
                        "type": "part", "tran": None, "hotplug": None, "maj:min": f"{major}:{minor}",
                        "fstype": "ext4", "mountpoints": []}]}

            inventory = SimpleNamespace(stdout=json.dumps({"blockdevices": [
                disk(usb.name, "usb"), disk(ssd.name, "sata"), disk(sd.name, "mmc"), disk(nvme.name, "nvme"),
            ]}))
            mounted = SimpleNamespace(returncode=0, stdout="Mounted", stderr="")
            with patch("recorder.export.subprocess.run", side_effect=[inventory, mounted, mounted]) as run:
                self.assertEqual(mount_external_drives(), [])
            self.assertEqual([call.args[0][3] for call in run.call_args_list[1:]], ["/dev/usb1", "/dev/ssd1"])

    def test_gallery_caches_only_visible_covers_and_reads_the_first_left_frame(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(14):
                make_recording(root / f"2026-12-06_12-15-{index:02d}.000", count=6000)
            app = RecorderApp({"stereo": SimpleNamespace(exposure_us=2500)}, root)
            app.select_menu("Recordings")
            screen = Mock()
            with patch("recorder.app.load_cover", wraps=load_cover) as cover, patch(
                    "recorder.recordings._left_thumbnail", wraps=_left_thumbnail) as decode:
                app.draw(screen, "USB")
                app.draw(screen, "USB")
                self.assertEqual(cover.call_count, 9)
                self.assertEqual(decode.call_count, 9)
                cards, selected, first, total, _ = screen.recording_gallery.call_args.args
                self.assertEqual((selected, first, total), (0, 0, 14))
                self.assertTrue(all(image.getpixel((0, 0)) == 40 for _, image in cards))
                app.input("up")
                self.assertEqual((app.page, app.selected), ("recordings", 0))
                for _ in range(3):
                    app.input("right")
                self.assertEqual(app.selected, 2)
                app.input("down")
                app.input("down")
                app.draw(screen, "USB")
                self.assertEqual(cover.call_count, 9)
                self.assertEqual(screen.recording_gallery.call_args.args[1:4], (8, 0, 14))

                app.input("down")
                app.draw(screen, "USB")
                self.assertEqual(cover.call_count, 12)
                self.assertEqual(screen.recording_gallery.call_args.args[1:4], (8, 3, 14))
                app.input("down")
                app.draw(screen, "USB")
                self.assertEqual(cover.call_count, 14)
                self.assertEqual(screen.recording_gallery.call_args.args[1:4], (7, 6, 14))
                app.input("down")
                app.input("right")
                self.assertEqual(app.selected, 13)

                app.input("press")
                self.assertEqual(app.page, "recording_detail")
                app.input("right")
                app.input("right")
                app.input("right")
                app.input("right")
                app.input("press")
                self.assertEqual((app.page, app.selected, app.gallery_first_row), ("recordings", 13, 2))
                for _ in range(3):
                    app.input("up")
                app.draw(screen, "USB")
                self.assertEqual(screen.recording_gallery.call_args.args[1:4], (1, 3, 14))
                app.input("left")
                self.assertEqual((app.page, app.selected), ("recordings", 3))
                app.input("left")
                self.assertEqual(app.page, "menu")
                self.assertEqual(app.choices()[app.selected], "Recordings")

    def test_gallery_scroll_arrows_follow_the_visible_rows(self):
        image = Image.new("RGB", (320, 240))
        screen = Screen(image)
        cover = Image.new("L", (144, 90), 44)
        accent = ImageColor.getrgb(ACCENT)
        for first, up_visible, down_visible in ((0, False, True), (3, True, True), (6, True, False)):
            with self.subTest(first=first):
                cards = [("12/06 12:15:00", cover)] * min(9, 14 - first)
                screen.recording_gallery(cards, 0, first, 14, "")
                self.assertEqual(accent in image.crop((153, 16, 167, 25)).getdata(), up_visible)
                self.assertEqual(accent in image.crop((153, 198, 167, 209)).getdata(), down_visible)
                self.assertIn(accent, image.crop((3, 56, 18, 70)).getdata())

    def test_preview_uses_two_offsets_in_a_sparse_recording(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "recording"
            count = 2_000_000
            offset, pair_bytes = make_recording(folder, count=count, tail=True)
            with patch("recorder.recordings._left_thumbnail", wraps=_left_thumbnail) as thumbnail:
                preview = load_preview(folder)
            self.assertEqual([call.args[1] for call in thumbnail.call_args_list],
                             [offset, offset + (count - 1) * pair_bytes])
            self.assertEqual(preview.pairs, count)
            self.assertEqual(preview.size_bytes, sum(file.stat().st_size for file in folder.iterdir()))
            self.assertEqual([image.getpixel((0, 0)) for image in preview.images], [40, 190])
            self.assertIn("last complete pair", preview.message)

    def test_playback_advances_by_selected_step_and_loops(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "recording"
            make_recording(source, count=24, tail=True)
            playback = StereoPlayback(source)
            try:
                first = playback.advance(0, 1)
                self.assertEqual(first.index, 0)
                self.assertEqual([image.getpixel((0, 0)) for image in first.images], [40, 250])
                self.assertIs(playback.advance(0.001, 1), first)
                self.assertEqual(playback.advance(1, 1).index, 1)
                self.assertEqual(playback.advance(2, 4).index, 5)
                self.assertEqual(playback.advance(3, 100).index, 15)
                last = playback.advance(4, 10)
                self.assertEqual(last.index, 23)
                self.assertEqual(last.images[0].getpixel((0, 0)), 190)
                self.assertEqual(playback.advance(5, 10).index, 0)
            finally:
                playback.close()
            self.assertTrue(playback.handle.closed)

    def test_playback_interpolates_imu_at_each_stereo_timestamp_and_rewinds(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "synced"
            offset, stride = make_recording(folder, count=3)
            timestamp = 1_000_000_000
            with (folder / "stereo.bin").open("r+b") as handle:
                for index, elapsed in enumerate((20_000_000, 350_000_000, 700_000_000)):
                    handle.seek(offset + index * stride)
                    # Use the midpoint of the two sensor timestamps rather than the GPIO time.
                    handle.write(STEREO_TIMES.pack(timestamp, timestamp + elapsed - 1_000_000,
                                                   timestamp + elapsed + 1_000_000))
            (folder / "quaternion.csv").write_text(
                "timestamp_ns,w,x,y,z\n"
                "1000000000,1,0,0,0\n"
                "1020000000,nan,0,0,0\n"
                "1040000000,-0.70710678,0,0,-0.70710678\n"
                "1700000000,0,0,1,0\n"
            )
            playback = StereoPlayback(folder)
            imu_handle = playback.imu.handle
            try:
                frame = playback.advance(0, 1)
                np.testing.assert_allclose(frame.quaternion, (0.92387953, 0, 0, 0.38268343))
                self.assertIsNone(playback.advance(1, 1).quaternion)
                self.assertEqual(playback.advance(2, 1).quaternion, (0, 0, 1, 0))
                self.assertEqual(playback.frame_at(0).quaternion, frame.quaternion)
                self.assertEqual(playback.frame_at(2).quaternion, (0, 0, 1, 0))
                self.assertEqual(playback.advance(3, 1).quaternion, frame.quaternion)
            finally:
                playback.close()
            self.assertTrue(imu_handle.closed)

    def test_reversing_near_the_end_uses_a_nearby_imu_bookmark(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "session"
            offset, stride = make_recording(folder, count=2)
            older = 20_010_000_000
            newer = 20_020_000_000
            with (folder / "stereo.bin").open("r+b") as handle:
                for index, stamp in enumerate((older, newer)):
                    handle.seek(offset + index * stride)
                    handle.write(STEREO_TIMES.pack(stamp, stamp, stamp))
            rows = ["timestamp_ns,w,x,y,z"]
            for stamp in range(10_000_000, newer, 10_000_000):
                rows.append(f"{stamp},1,0,0,0")
            rows.append(f"{newer},0,1,0,0")
            (folder / "quaternion.csv").write_text("\n".join(rows) + "\n")
            playback = StereoPlayback(folder)
            try:
                self.assertEqual(playback.frame_at(1).quaternion, (0, 1, 0, 0))
                with patch.object(playback.imu, "read_sample", wraps=playback.imu.read_sample) as read:
                    self.assertEqual(playback.frame_at(0).quaternion, (1, 0, 0, 0))
                    self.assertLess(read.call_count, 10)
            finally:
                playback.close()

    def test_frame_mode_holds_its_position_and_steps_in_both_layouts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "chosen"
            make_recording(source, count=6)
            app = RecorderApp({"stereo": SimpleNamespace(exposure_us=2500)}, root)
            try:
                app.select_menu("Recordings")
                app.input("press")
                with patch("recorder.app.time.monotonic", return_value=1.0) as clock:
                    first = app.playback_frame()
                    self.assertEqual(first.index, 0)
                    for _ in range(3):
                        app.input("up")
                    clock.return_value = 2
                    current = app.playback_frame()
                    self.assertEqual(current.index, 4)
                    for _ in range(3):
                        app.input("right")
                    self.assertEqual(app.choices()[app.selected], "Frames")
                    app.input("press")
                    self.assertEqual(app.choices()[app.selected], "Play")
                    clock.return_value = 4
                    self.assertIs(app.playback_frame(), current)
                    app.input("down")
                    self.assertEqual(app.playback_frame().index, 3)
                    for _ in range(5):
                        app.input("down")
                    self.assertEqual(app.playback_frame().index, 0)
                    for _ in range(7):
                        app.input("up")
                    self.assertEqual(app.playback_frame().index, 5)

                    app.input("left")
                    app.input("press")
                    self.assertEqual(app.camera_layout, CameraLayout.VERTICAL)
                    app.input("left")
                    self.assertEqual(app.playback_frame().index, 4)
                    screen = Mock()
                    app.draw(screen, "USB")
                    self.assertTrue(screen.recording_detail.call_args.kwargs["manual"])
                    app.input("down")
                    app.input("press")
                    self.assertEqual(app.choices()[app.selected], "Frames")
                    self.assertEqual(app.playback_step, 4)
                    self.assertEqual(app.playback_frame().index, 4)
                    clock.return_value = 5
                    self.assertEqual(app.playback_frame().index, 5)
            finally:
                app.close()

    def test_playback_frames_are_unobstructed_in_both_layouts(self):
        buffer = Image.new("RGB", (320, 240))
        screen = Screen(buffer)
        photos = (Image.new("L", (144, 90), 55), Image.new("L", (144, 90), 180))
        frame = PlaybackFrame(0, photos, (1, 0, 0, 0))
        axis = ImageColor.getrgb(AXES[2][2])
        layouts = {
            CameraLayout.HORIZONTAL: ((0, 34, 160, 134), (160, 34, 320, 134), (204, 134, 320, 201)),
            CameraLayout.VERTICAL: ((0, 0, 192, 120), (0, 120, 192, 240), (192, 32, 320, 100)),
        }
        for layout, (left, right, pose) in layouts.items():
            with self.subTest(layout=layout):
                screen.recording_detail("Playback", RecordingPreview(1, 100), ("Export", "Delete", "Layout", "Back"),
                                        0, "", frame=frame, layout=layout)
                self.assertEqual(buffer.crop(left).getextrema(), ((55, 55),) * 3)
                self.assertEqual(buffer.crop(right).getextrema(), ((180, 180),) * 3)
                badge = buffer.crop(pose)
                self.assertIn(ImageColor.getrgb(PANEL), badge.getdata())
                self.assertLess(np.abs(np.asarray(badge, dtype=np.int16) - axis).sum(axis=2).min(), 20)

    def test_legacy_recording_can_be_previewed_and_exported_without_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "November_18_2026_at_05_16_45_PM"
            make_recording(source, legacy=True)
            preview = load_preview(source)
            self.assertEqual(preview.pairs, 2)
            self.assertEqual([image.getpixel((0, 0)) for image in preview.images], [40, 190])
            self.assertEqual(completed_recordings(root), [source])
            usb = root / "usb"
            usb.mkdir()
            mount = UsbMount(usb, "/dev/test", usb.stat().st_dev, "ext4")
            with patch("recorder.export.usb_mounts", return_value=[mount]):
                destination = Path(export_recording(source, mount))
            self.assertEqual(destination.name, "2026-11-18_17-16-45.000")
            self.assertEqual({p.name for p in destination.iterdir()}, {"stereo.bin", "quaternion.csv"})

    def test_raw_imu_recording_plays_exports_and_deletes_with_acceleration_csv(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "2026-12-06_12-15-00.000"
            make_recording(source)
            (source / "quaternion.csv").unlink()
            (source / RAW_IMU_FILE).write_text("timestamp_ns,ax_m_s2,w,x,y,z\n2,0,1,0,0,0\n")
            self.assertEqual(completed_recordings(root), [source])
            self.assertEqual(load_preview(source).pairs, 2)
            playback = StereoPlayback(source)
            try:
                self.assertEqual(playback.advance(0, 1).quaternion, (1, 0, 0, 0))
            finally:
                playback.close()
            usb = root / "usb"
            usb.mkdir()
            mount = UsbMount(usb, "/dev/test", usb.stat().st_dev, "ext4")
            with patch("recorder.export.usb_mounts", return_value=[mount]):
                exported = Path(export_recording(source, mount))
            self.assertEqual((exported / RAW_IMU_FILE).read_bytes(), (source / RAW_IMU_FILE).read_bytes())
            delete_recording(root, source)
            self.assertFalse(source.exists())

    def test_export_announces_sync_before_waiting_for_the_drive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "2026-12-06_12-15-00.000"
            make_recording(source)
            usb = root / "usb"
            usb.mkdir()
            mount = UsbMount(usb, "/dev/test", usb.stat().st_dev, "ext4")
            events = []

            def record_sync(handle):
                events.append(("flush", Path(handle.name).name))
                sync_file(handle)

            with patch("recorder.export.usb_mounts", return_value=[mount]), patch(
                    "recorder.export.sync_file", side_effect=record_sync):
                export_recording(source, mount, report_sync=lambda done, total: events.append((done, total)))

            total = sum(p.stat().st_size for p in source.iterdir())
            self.assertEqual(events[:2], [((source / "stereo.bin").stat().st_size, total), ("flush", "stereo.bin")])
            self.assertEqual(events[-2:], [(total, total), ("flush", "session.json")])

    def test_export_indicator_pulses_while_byte_progress_is_stalled(self):
        with TemporaryDirectory() as directory:
            app = RecorderApp({"stereo": SimpleNamespace(exposure_us=2500)}, Path(directory))
            app.open("copy")
            app.export_label = "2026-12-06_12-15-00.000"
            app.copy_job = (None, None, CONTEXT.Array("Q", (1024, 2048, 1)))
            image = Image.new("RGB", (320, 240))
            panel = SimpleNamespace(buffer=image, update=Mock())
            screen = Screen(image)
            with patch("recorder.app.time.monotonic", return_value=0):
                app.render(screen, panel, "/dev/ttyUSB0", None)
            still_bar = image.crop((12, 120, 308, 140)).tobytes()
            first_pulse = image.crop((265, 73, 307, 115)).tobytes()
            with patch("recorder.app.time.monotonic", return_value=0.7):
                app.render(screen, panel, "/dev/ttyUSB0", None)
            self.assertEqual(image.crop((12, 120, 308, 140)).tobytes(), still_bar)
            self.assertNotEqual(image.crop((265, 73, 307, 115)).tobytes(), first_pulse)
            self.assertEqual(panel.update.call_count, 2)

    def test_delete_blocks_links_and_keeps_unrelated_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "recording"
            make_recording(source)
            note = source / "notes.txt"
            note.write_text("keep this")
            shortcut = root / "linked"
            shortcut.symlink_to(source, target_is_directory=True)
            self.assertEqual(completed_recordings(root), [source])
            with self.assertRaises(ValueError):
                delete_recording(root, shortcut)
            self.assertTrue((source / "stereo.bin").exists())
            delete_recording(root, source)
            self.assertEqual(note.read_text(), "keep this")
            self.assertEqual(completed_recordings(root), [])

    def test_menu_browses_then_confirms_delete_or_exports_selected_session(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "chosen"
            make_recording(source)
            app = RecorderApp({"stereo": SimpleNamespace(exposure_us=2500)}, root)
            self.assertIn("Recordings", app.choices())
            app.select_menu("Recordings")
            self.assertEqual(app.records, [source])
            app.input("press")
            self.assertEqual(app.page, "recording_detail")

            image = Image.new("RGB", (320, 240))
            app.draw(Screen(image), "/dev/ttyUSB0")
            self.assertEqual(image.getpixel((84, 100)), (40, 40, 40))
            self.assertEqual(image.getpixel((236, 100)), (250, 250, 250))
            self.assertEqual(app.playback_step, 1)
            for _ in range(15):
                app.input("up")
            self.assertEqual(app.playback_step, 10)
            for _ in range(15):
                app.input("down")
            self.assertEqual(app.playback_step, 1)
            handle = app.playback.handle
            app.input("right")
            app.input("right")
            app.input("press")
            self.assertEqual(app.camera_layout, CameraLayout.VERTICAL)
            self.assertIs(app.playback.handle, handle)
            app.input("right")
            self.assertEqual(app.playback_step, 2)
            app.input("press")
            self.assertEqual(app.camera_layout, CameraLayout.HORIZONTAL)
            app.input("left")
            app.input("left")

            drive = UsbMount(root / "usb", "/dev/sda1", 1, "ext4")
            with patch("recorder.app.usb_mounts", return_value=[drive]), patch(
                    "recorder.app.mount_external_drives", return_value=[]), patch.object(app, "start_export") as export:
                app.input("press")
                self.assertEqual(app.page, "drives")
                self.assertTrue(handle.closed)
                app.input("press")
                export.assert_called_once_with(drive)
                self.assertEqual(app.source, source)
                app.input("down")
                app.input("down")
                app.input("press")
            self.assertEqual(app.page, "recording_detail")

            app.input("right")
            app.input("press")
            self.assertEqual(app.page, "confirm_delete")
            app.input("press")
            self.assertTrue(source.is_dir())
            app.input("press")
            app.input("down")
            app.input("press")
            self.assertFalse(source.exists())
            self.assertEqual(app.page, "recordings")
            self.assertEqual(app.message, "Recording deleted")
