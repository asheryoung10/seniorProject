import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import logging
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time

from .calibration_files import CalibrationEntry, calibration_entries, calibration_export_name, fitted_calibrations
from .camera_calibration import CameraCalibration
from .camera_layout import CameraLayout
from .config import (PREVIEW_STREAM_SIZE, PROJECT, STEREO_BASELINE_M, THUMBNAIL,
                     imu_args, imu_config, stereo_args, stereo_config)
from .display import GALLERY_COLUMNS, GALLERY_PAGE_SIZE, GALLERY_ROWS, NAV_FOOTER, Screen, open_panel
from .depth import DepthMode
from .exposure import (EXPOSURE_STEP_US, MAX_EXPOSURE_US, MAX_PREVIEW_ZOOM, MIN_EXPOSURE_US,
                       ExposureControl, ExposureSettings)
from .export import export_worker, mount_external_drives, usb_mounts
from .gpio import gpio_workdir
from .imu_calibration import ImuCalibration
from .joystick import Joystick
from .local_slam import LocalSlam, SlamCalibration
from .recording_names import export_name
from .recordings import (MAX_FRAME_STEP, MIN_FRAME_STEP, StereoPlayback, completed_recordings,
                         delete_recording, load_cover, load_preview)
from .session import CONTEXT, Session
from .timing import RateWindow

VIEWFINDER_TOGGLES = ("Left camera", "Right camera", "IMU", "Manual trigger")

POWER_ACTIONS = {
    "Power off Pi": ("poweroff", "Powering off"),
    "Restart Pi": ("reboot", "Restarting"),
}
RECORDINGS_LABEL = "Recordings"
RECORD_LABEL = "Record"
EXPOSURE_LABEL = "Manual exposure"
INTRINSICS_LABEL = "Camera intrinsics"
DEPTH_LABEL = "Depth mode"
LIVE_RECORD_ACTIONS = ("Stop recording", "Layout")
SYSTEMCTL = "/usr/bin/systemctl"


def system_power(action):
    if action not in ("poweroff", "reboot"):
        raise ValueError(f"Unsupported power action: {action}")
    command = [SYSTEMCTL, "--no-ask-password", action]
    result = subprocess.run(command, capture_output=True, text=True, timeout=5)
    if result.returncode == 0:
        return
    if os.geteuid() != 0:
        # The existing Capture sudo rule matches the verb without any extra arguments.
        result = subprocess.run(["/usr/bin/sudo", "-n", SYSTEMCTL, action],
                                capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            return
        logging.error("systemctl %s: %s", action, result.stderr.strip())
        raise RuntimeError("Power authorization failed. Run python/install-service.sh.")
    raise RuntimeError(result.stderr.strip() or f"systemctl {action} failed")


class RecorderApp:
    def __init__(self, configurations, root, slam_calibration=None, *, calibration_root=None):
        self.configurations = configurations
        self.root = root
        self.camera_calibration = CameraCalibration(CONTEXT, calibration_root or root.parent / "calibrations")
        self.slam = LocalSlam(CONTEXT, slam_calibration or SlamCalibration(), self.stereo_fits)
        self.depth = DepthMode(CONTEXT, self.stereo_fits)
        self.calibration_entries = []
        self.calibration_source = None
        self.storage = None
        self.storage_due = 0.0
        self.settings_path = root / ".exposure.json"
        self.settings = ExposureSettings.load(self.settings_path, configurations["stereo"].exposure_us)
        self.calibration_path = root / ".imu-calibration.json"
        imu_config = configurations.get("imu")
        self.imu_calibration = ImuCalibration.load(self.calibration_path, imu_config) if imu_config else None
        self.recording_live = True
        self.recording_action = 0
        self.recording_preview_due = 0.0
        self.session = None
        self.copy_job = None
        self.export_source = None
        self.export_label = None
        self.exit = False
        self.power_choice = None
        self.message = ""
        self.last_pixels = None
        self.page = "menu"
        self.selected = 0
        self.viewfinder_enabled = dict.fromkeys(VIEWFINDER_TOGGLES, True)
        self.viewfinder_enabled["Manual trigger"] = False
        self.records = []
        self.gallery = {}
        self.gallery_first_row = 0
        self.drives = []
        self.source = None
        self.recording_index = 0
        self.recording_preview = None
        self.playback = None
        self.playback_step = MIN_FRAME_STEP
        self.manual_frame = None
        self.playback_message = ""
        self.previews = {}
        self.slider_value = self.settings.exposure_us
        self.exposure_zoom = 1
        self.camera_layout = CameraLayout.HORIZONTAL
        self.exposure_dragging = False
        self.exposure_repeat = None
        self.joystick_counts = Counter()
        self.joystick_hold_at = None
        self.display_updates = 0
        self.display_rate = None

    def open(self, page, selected=0):
        if page != "recording_detail":
            self.close_playback()
        self.page, self.selected = page, selected
        self.display_rate = None
        self.previews.clear()
        if page == "recording_detail" and self.playback is None and self.recording_preview and self.recording_preview.images:
            try:
                self.playback = StereoPlayback(self.source)
            except (OSError, ValueError) as error:
                logging.warning("Opening recording playback: %s", error)
                self.playback_message = "Playback unavailable"
            else:
                self.playback_message = ""

    def return_to_menu(self, label):
        self.open("menu")
        self.selected = self.choices().index(label)

    def return_to_extras(self, label):
        self.open("extras")
        self.selected = self.choices().index(label)

    @property
    def recording(self):
        return self.session is not None and self.session.folder is not None

    @property
    def calibration_label(self):
        state = "calibrated" if self.imu_calibration is not None else "not calibrated"
        return f"Calibrate IMU  |  {state}"

    @property
    def recording_manual(self):
        return self.settings.manual if self.settings.recording_manual is None else self.settings.recording_manual

    def exposure_value(self, manual):
        return f"Manual {self.settings.exposure_us:,} us" if manual else "Auto"

    def choices(self):
        if self.page == "menu":
            record = "Stop recording" if self.recording else RECORD_LABEL
            return ["Viewfinder", record, RECORDINGS_LABEL, EXPOSURE_LABEL, "Extras"]
        if self.page == "viewfinder":
            toggles = [f"[{'x' if enabled else ' '}] {label}"
                       for label, enabled in self.viewfinder_enabled.items()]
            return ["Start", *toggles, f"Exposure  |  {self.exposure_value(self.settings.manual)}", "Back"]
        if self.page == "viewfinder_live":
            return [*(["Trigger"] if self.viewfinder_manual_trigger else []),
                    *(["Reset pose"] if self.viewfinder_imu else []),
                    *(["Layout"] if self.viewfinder_sides else []), "Back"]
        if self.page == "raw_imu_live":
            return ["Reset pose", "Back"]
        if self.page == "record_setup":
            check = "x" if self.recording_live else " "
            return ["Start recording", f"Exposure  |  {self.exposure_value(self.recording_manual)}",
                    f"[{check}] Live viewfinder", "Back"]
        if self.page == "imu_calibration":
            return ["Cancel"] if self.session else ["Start calibration", "Back"]
        if self.page == "extras":
            return ["Local SLAM", "Raw IMU preview", self.calibration_label, "Joystick test",
                    INTRINSICS_LABEL, DEPTH_LABEL, *POWER_ACTIONS, "Back"]
        if self.page == "calibrations":
            return ["New calibration", *(f"{entry.label}  |  {entry.count} pairs"
                                         for entry in self.calibration_entries), "Back"]
        if self.page == "calibration_detail":
            action = "Open rectified viewfinder" if self.calibration_source.fitted else "Resume calibration"
            return (action, "Export to drive", "Back")
        if self.page == "recording_detail":
            mode = "Frames" if self.manual_frame is None else "Play"
            return ("Export", "Delete", "Layout", mode, "Back")
        if self.page == "confirm_delete":
            return ("Cancel", "Delete permanently")
        if self.page == "drives":
            return [*(f"{drive.path.name}  ({drive.device})" for drive in self.drives), "Refresh", "Back"]
        if self.page == "power":
            return ["Cancel", self.power_choice]
        return []

    def capture_configs(self, names, *, single_shot=False, manual=None):
        configs = {name: self.configurations[name] for name in names if name != "raw_imu"}
        if "raw_imu" in names:
            configs["raw_imu"] = replace(self.configurations["imu"], calibration=self.imu_calibration)
        if "stereo" in configs:
            manual = self.settings.manual if manual is None else manual
            configs["stereo"] = replace(configs["stereo"], exposure_us=self.settings.exposure_us,
                                        auto_exposure=not manual, single_shot=single_shot)
        return configs

    @property
    def viewfinder_sides(self):
        return tuple(side for side, label in enumerate(VIEWFINDER_TOGGLES[:2]) if self.viewfinder_enabled[label])

    @property
    def viewfinder_manual_trigger(self):
        return bool(self.viewfinder_sides) and self.viewfinder_enabled["Manual trigger"]

    @property
    def viewfinder_imu(self):
        return "imu" if self.viewfinder_enabled["IMU"] else None

    def select_viewfinder_setting(self):
        self.message = ""
        if self.selected == 0:
            names = ["stereo"] if self.viewfinder_sides else []
            if self.viewfinder_imu:
                names.append(self.viewfinder_imu)
            if names:
                self.start_preview(names, "viewfinder_live", single_shot=self.viewfinder_manual_trigger)
            else:
                self.message = "Enable a camera or the IMU"
        elif self.selected <= len(VIEWFINDER_TOGGLES):
            label = VIEWFINDER_TOGGLES[self.selected - 1]
            self.viewfinder_enabled[label] = not self.viewfinder_enabled[label]
        elif self.selected == len(VIEWFINDER_TOGGLES) + 1:
            self.save_settings(replace(self.settings, manual=not self.settings.manual,
                                       recording_manual=self.recording_manual))
        else:
            self.return_to_menu("Viewfinder")

    def start_preview(self, names, page, *, single_shot=False, manual=None):
        if self.session is not None:
            self.message = "Stop recording first" if self.recording else "Waiting for preview to stop"
            return
        preview_size = PREVIEW_STREAM_SIZE if page == "exposure" else THUMBNAIL
        self.session = Session(self.capture_configs(names, single_shot=single_shot, manual=manual),
                               preview_size=preview_size)
        self.message = ""
        self.session.show(names)
        self.open(page)

    def leave_preview(self):
        page = self.page
        if self.session:
            if self.session.folder is None:
                self.session.stop()
            self.session.show(())
        if page == "viewfinder_live":
            self.open("viewfinder")
        elif page == "exposure":
            self.return_to_menu(EXPOSURE_LABEL)
        elif page == "raw_imu_live":
            self.return_to_extras("Raw IMU preview")

    def adjust_shutter(self, action):
        step = EXPOSURE_STEP_US if action in ("right", "up") else -EXPOSURE_STEP_US
        new_value = max(MIN_EXPOSURE_US, min(MAX_EXPOSURE_US, self.slider_value + step))
        if self.session and new_value != self.slider_value:
            self.slider_value = new_value
            self.session.set_exposure(new_value)

    def toggle_camera_layout(self):
        self.camera_layout = self.camera_layout.toggle()

    def input_exposure(self, action):
        vertical = self.camera_layout == CameraLayout.VERTICAL
        if self.exposure_dragging:
            if action == "press":
                self.exposure_dragging = False
                self.exposure_repeat = None
            elif action in (("up", "down") if vertical else ("left", "right")):
                self.adjust_shutter(action)
                self.exposure_repeat = (action, time.monotonic() + 0.35)
            return

        if action != "press":
            toward_buttons, toward_shutter = ("right", "left") if vertical else ("down", "up")
            if self.selected == ExposureControl.SHUTTER:
                if action == toward_buttons:
                    self.selected = ExposureControl.ZOOM_OUT
            elif action == toward_shutter:
                self.selected = ExposureControl.SHUTTER
            elif action in (("up", "down") if vertical else ("left", "right")):
                step = -1 if action in ("up", "left") else 1
                self.selected = max(ExposureControl.ZOOM_OUT, min(ExposureControl.SAVE, self.selected + step))
            return

        if self.selected == ExposureControl.SHUTTER:
            self.exposure_dragging = True
        elif self.selected == ExposureControl.ZOOM_DEFAULT:
            self.exposure_zoom = 1
        elif self.selected in (ExposureControl.ZOOM_OUT, ExposureControl.ZOOM_IN):
            step = 1 if self.selected == ExposureControl.ZOOM_IN else -1
            self.exposure_zoom = max(1, min(MAX_PREVIEW_ZOOM, self.exposure_zoom + step))
        elif self.selected == ExposureControl.LAYOUT:
            self.toggle_camera_layout()
        elif self.selected == ExposureControl.SAVE:
            self.save_settings(replace(self.settings, exposure_us=self.slider_value))
            self.leave_preview()

    def update_joystick(self, reading):
        now = time.monotonic()
        if self.page == "exposure" and self.exposure_dragging and self.exposure_repeat is not None:
            action, repeat_at = self.exposure_repeat
            if reading is None or reading.pressed:
                self.exposure_repeat = None
            else:
                axis = reading.x if action in ("left", "right") else reading.y
                held = axis <= 400 if action in ("left", "up") else axis >= 624
                if not held:
                    self.exposure_repeat = None
                elif now >= repeat_at:
                    self.adjust_shutter(action)
                    self.exposure_repeat = (action, now + 0.15)
        if self.page == "joystick":
            if reading and reading.pressed:
                if self.joystick_hold_at is None:
                    self.joystick_hold_at = now
                elif now - self.joystick_hold_at >= 1:
                    self.return_to_extras("Joystick test")
            else:
                self.joystick_hold_at = None

    def input(self, action):
        if self.recording:
            if self.session.live_preview and self.session.capture_released:
                self.recording_action = self.camera_layout.move(self.recording_action, action, len(LIVE_RECORD_ACTIONS))
                if action == "press":
                    if LIVE_RECORD_ACTIONS[self.recording_action] == "Layout":
                        self.toggle_camera_layout()
                    else:
                        self.session.stop()
            elif action == "press":
                self.session.stop()
            return
        if self.page == "slam":
            can_start = self.session is None and not self.camera_calibration.active and not self.depth.active
            if self.slam.input(action, lambda: self.capture_configs(("stereo", "imu")), can_start,
                               self.camera_layout, self.toggle_camera_layout):
                self.return_to_extras("Local SLAM")
            return
        if self.page == "depth":
            can_start = self.session is None and not self.slam.active and not self.camera_calibration.active
            if self.depth.input(action, lambda: self.capture_configs(("stereo",))["stereo"], can_start,
                                self.camera_layout, self.toggle_camera_layout):
                self.return_to_extras(DEPTH_LABEL)
            return
        if self.page == "intrinsics":
            if self.camera_calibration.input(action, self.camera_layout, self.toggle_camera_layout):
                self.browse_calibrations(self.camera_calibration.source)
            return
        if self.page == "joystick":
            self.joystick_counts[action] += 1
            return
        if self.page == "exposure":
            self.input_exposure(action)
            return
        if self.page in ("viewfinder_live", "raw_imu_live"):
            options = self.choices()
            layout = self.camera_layout if self.page == "viewfinder_live" and self.viewfinder_sides else CameraLayout.HORIZONTAL
            self.selected = layout.move(self.selected, action, len(options))
            if action == "press":
                selected = options[self.selected]
                if selected == "Trigger":
                    self.session.fire_trigger()
                elif selected == "Reset pose":
                    self.session.reset_pose()
                elif selected == "Layout":
                    self.toggle_camera_layout()
                else:
                    self.leave_preview()
            return
        if self.page == "menu":
            if action == "press":
                self.select_menu(self.choices()[self.selected])
            elif action == "up" and self.selected >= 2:
                self.selected -= 2
            elif action == "down":
                self.selected = min(4, self.selected + 2)
            elif action == "right" and self.selected in (0, 2):
                self.selected += 1
            elif action == "left" and self.selected in (1, 3):
                self.selected -= 1
            return
        if self.page == "recording_detail":
            self.input_playback(action)
            return
        options = self.choices()
        if self.page == "recordings":
            self.navigate_gallery(action)
            return
        if self.page == "extras" and action in ("left", "right") and self.selected >= len(options) - 3:
            self.selected = max(len(options) - 3, min(len(options) - 1,
                                                     self.selected + (1 if action == "right" else -1)))
            return
        if action in ("up", "down") and options:
            self.selected = min(len(options) - 1, max(0, self.selected + (-1 if action == "up" else 1)))
        if action != "press":
            return
        if self.page == "viewfinder":
            self.select_viewfinder_setting()
        elif self.page == "record_setup":
            self.select_recording_setting()
        elif self.page == "imu_calibration":
            if self.session:
                self.session.stop()
            elif self.selected == 0:
                self.session = Session({"imu_calibration": self.configurations["imu"]})
                self.message = ""
            else:
                self.message = ""
                self.return_to_extras(self.calibration_label)
        elif self.page == "extras":
            self.select_extra(options[self.selected])
        elif self.page == "calibrations":
            self.select_calibration()
        elif self.page == "calibration_detail":
            if self.selected == 0:
                self.start_calibration(self.calibration_source)
            elif self.selected == 1:
                self.choose_export_drive(self.calibration_source)
            else:
                self.browse_calibrations(self.calibration_source)
        elif self.page == "confirm_delete":
            if self.selected == 0:
                self.message = ""
                self.open("recording_detail", 1)
            else:
                self.remove_recording()
        elif self.page == "drives":
            if self.selected < len(self.drives):
                self.start_export(self.drives[self.selected])
            elif self.selected == len(self.drives):
                self.refresh_drives()
            else:
                self.return_from_export()
        elif self.page == "power":
            if self.selected == 1:
                self.open("power_wait")
                if self.session:
                    self.session.stop()
            else:
                self.cancel_power_action()

    def save_settings(self, settings):
        settings.save(self.settings_path)
        self.settings = settings

    def input_playback(self, action):
        options = self.choices()
        self.selected = self.camera_layout.move(self.selected, action, len(options))
        step_axes = self.camera_layout.toggle().navigation
        if action in step_axes:
            increase = "right" if self.camera_layout == CameraLayout.VERTICAL else "up"
            change = 1 if action == increase else -1
            if self.manual_frame is not None and self.playback is not None:
                self.manual_frame = min(self.playback.index.pairs - 1, max(0, self.manual_frame + change))
            elif self.manual_frame is None:
                self.playback_step = min(MAX_FRAME_STEP, max(MIN_FRAME_STEP, self.playback_step + change))
        elif action == "press":
            selected = options[self.selected]
            if selected == "Export":
                self.choose_export_drive(self.source)
            elif selected == "Delete":
                self.message = f"Delete {self.source.name}?"
                self.open("confirm_delete")
            elif selected == "Layout":
                self.toggle_camera_layout()
            elif selected == "Frames":
                if self.playback is not None:
                    current = self.playback.current
                    self.manual_frame = current.index if current is not None else 0
            elif selected == "Play":
                self.manual_frame = None
                if self.playback is not None:
                    self.playback.next_due = time.monotonic() + self.playback.interval
            else:
                self.browse_recordings(self.recording_index)

    def select_recording_setting(self):
        self.message = ""
        if self.selected == 0:
            if self.session is not None or self.slam.active:
                self.message = "Waiting for preview to stop"
            else:
                names = ("stereo", "imu")
                configs = self.capture_configs(names, manual=self.recording_manual)
                self.session = Session(configs, self.root, await_display=True, live_preview=self.recording_live)
                if self.recording_live:
                    self.session.show(names)
                self.recording_preview_due = 0.0
                self.recording_action = 0
                self.return_to_menu("Stop recording")
        elif self.selected == 1:
            self.save_settings(replace(self.settings, recording_manual=not self.recording_manual))
        elif self.selected == 2:
            self.recording_live = not self.recording_live
        else:
            self.return_to_menu(RECORD_LABEL)

    def cancel_power_action(self):
        label = self.power_choice
        self.power_choice = None
        self.return_to_extras(label)

    def finish_power_action(self):
        if self.page != "power_wait" or self.session is not None:
            return
        action, _ = POWER_ACTIONS[self.power_choice]
        try:
            system_power(action)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            logging.error("%s", error)
            self.cancel_power_action()
            self.message = str(error)
        else:
            self.exit = True

    def select_menu(self, name):
        if self.recording:
            if name == "Stop recording":
                self.session.stop()
            return
        self.message = ""
        if name in ("Viewfinder", "Extras"):
            self.open(name.lower())
        elif name == RECORD_LABEL:
            self.open("record_setup")
        elif name == EXPOSURE_LABEL:
            self.slider_value = self.settings.exposure_us
            self.exposure_zoom = 1
            self.exposure_dragging = False
            self.exposure_repeat = None
            self.start_preview(("stereo",), "exposure", manual=True)
        elif name == RECORDINGS_LABEL:
            self.browse_recordings()

    def select_extra(self, name):
        self.message = ""
        if name == "Local SLAM":
            self.slam.selected = 0
            self.open("slam")
        elif name == DEPTH_LABEL:
            self.depth.selected = 0
            self.depth.message = ""
            self.open("depth")
        elif name == INTRINSICS_LABEL:
            self.browse_calibrations()
        elif name == "Raw IMU preview":
            if self.imu_calibration is None:
                self.message = "Calibrate IMU before starting raw preview"
            else:
                self.start_preview(("raw_imu",), "raw_imu_live")
        elif name == self.calibration_label:
            if self.session is not None:
                self.message = "Waiting for preview to stop"
            else:
                self.open("imu_calibration")
        elif name == "Joystick test":
            self.joystick_counts.clear()
            self.joystick_hold_at = None
            self.open("joystick")
        elif name in POWER_ACTIONS:
            self.power_choice = name
            self.open("power")
        else:
            self.return_to_menu("Extras")

    def stereo_fits(self):
        return fitted_calibrations(self.camera_calibration.root, self.root,
                                   self.configurations["stereo"].camera_indices)

    def browse_calibrations(self, source=None):
        self.calibration_entries = calibration_entries(self.camera_calibration.root, self.root)
        selected = next((i for i, entry in enumerate(self.calibration_entries, 1)
                         if source is not None and entry.path == source.path), 0)
        self.message = ""
        self.open("calibrations", selected)

    def select_calibration(self):
        if self.selected == len(self.calibration_entries) + 1:
            self.message = ""
            self.return_to_extras(INTRINSICS_LABEL)
        elif self.selected == 0:
            self.start_calibration()
        else:
            self.calibration_source = self.calibration_entries[self.selected - 1]
            self.message = ""
            self.open("calibration_detail")

    def start_calibration(self, source=None):
        if self.session is not None or self.slam.active or self.depth.active:
            self.message = "Waiting for capture to stop"
        else:
            self.camera_calibration.start(self.capture_configs(("stereo",))["stereo"], source)
            self.open("intrinsics")

    def browse_recordings(self, index=None):
        self.records = completed_recordings(self.root)
        if index is None:
            index = 0
            self.gallery.clear()
            self.gallery_first_row = 0
        self.source = None
        self.recording_preview = None
        self.message = "" if self.records else "No recordings"
        self.open("recordings", min(index, max(0, len(self.records) - 1)))
        self.keep_gallery_selection_visible()

    def navigate_gallery(self, action):
        row, column = divmod(self.selected, GALLERY_COLUMNS)
        if (action == "left" and column == 0) or (action == "press" and not self.records):
            self.message = ""
            self.return_to_menu(RECORDINGS_LABEL)
        elif action == "press":
            self.open_recording()
        elif action == "left":
            self.selected -= 1
        elif action == "right" and column < GALLERY_COLUMNS - 1 and self.selected + 1 < len(self.records):
            self.selected += 1
        elif action == "up" and row > 0:
            self.selected -= GALLERY_COLUMNS
            self.keep_gallery_selection_visible()
        elif action == "down" and (row + 1) * GALLERY_COLUMNS < len(self.records):
            self.selected = min(self.selected + GALLERY_COLUMNS, len(self.records) - 1)
            self.keep_gallery_selection_visible()

    def keep_gallery_selection_visible(self):
        row = self.selected // GALLERY_COLUMNS
        total_rows = (len(self.records) + GALLERY_COLUMNS - 1) // GALLERY_COLUMNS
        # Keep the viewport still until the selection crosses its top or bottom row.
        last_first = max(0, total_rows - GALLERY_ROWS)
        first = min(self.gallery_first_row, last_first)
        self.gallery_first_row = min(row, max(first, row - GALLERY_ROWS + 1))

    def open_recording(self):
        self.recording_index = self.selected
        self.source = self.records[self.selected]
        self.recording_preview = None
        self.playback_step = MIN_FRAME_STEP
        self.manual_frame = None
        self.playback_message = ""
        self.message = ""
        try:
            self.recording_preview = load_preview(self.source)
        except (OSError, ValueError) as error:
            logging.error("Reading recording %s: %s", self.source, error)
            self.message = "Recording preview unavailable"
        self.open("recording_detail")

    def close_playback(self):
        if self.playback is not None:
            self.playback.close()
            self.playback = None

    def playback_frame(self):
        if self.playback is None:
            return None
        try:
            if self.manual_frame is not None:
                return self.playback.frame_at(self.manual_frame)
            return self.playback.advance(time.monotonic(), self.playback_step)
        except (OSError, ValueError) as error:
            logging.warning("Reading recording playback: %s", error)
            self.close_playback()
            self.playback_message = "Playback unavailable"
            return None

    def remove_recording(self):
        try:
            delete_recording(self.root, self.source)
        except (OSError, ValueError) as error:
            logging.error("Deleting recording %s: %s", self.source, error)
            status = "Could not delete recording"
        else:
            self.storage_due = 0
            status = "Recording deleted"
        self.browse_recordings(self.recording_index)
        self.message = status

    def choose_export_drive(self, source):
        self.export_source = source
        self.refresh_drives()

    def refresh_drives(self):
        mount_errors = mount_external_drives()
        self.drives = usb_mounts()
        self.message = "" if self.drives else (mount_errors[-1] if mount_errors else
                                                "Mount a writable external drive, then refresh")
        self.open("drives")

    def start_export(self, drive):
        source = self.export_source
        self.export_label = calibration_export_name(source) if isinstance(source, CalibrationEntry) else export_name(source)
        read, write = CONTEXT.Pipe(duplex=False)
        progress = CONTEXT.Array("Q", 3)
        process = CONTEXT.Process(target=export_worker, args=(source, drive, write, progress), name="drive-export")
        try:
            process.start()
        except BaseException:
            read.close()
            raise
        finally:
            write.close()
        self.copy_job = (process, read, progress)
        self.open("copy")

    def return_from_export(self, message=""):
        if isinstance(self.export_source, CalibrationEntry):
            self.open("calibration_detail", 1)
        else:
            self.open("recording_detail")
        self.export_source = None
        self.message = message

    def poll(self):
        self.slam.poll()
        self.depth.poll()
        if self.camera_calibration.poll() and self.page == "intrinsics":
            self.browse_calibrations(self.camera_calibration.source)
        if self.session:
            self.session.poll()
            if self.session.finished:
                finished = self.session
                self.session = None
                self.storage_due = 0
                if finished.error:
                    self.message = finished.error
                    logging.error("%s", self.message)
                    if self.page == "power_wait":
                        self.cancel_power_action()
                elif finished.saved:
                    fps = finished.average_fps
                    rate = f"{fps:.1f} FPS" if fps is not None else "FPS unavailable"
                    self.message = f"Recording saved  |  {rate}"
                    self.return_to_menu(RECORD_LABEL)
                elif self.page == "imu_calibration":
                    result = finished.workers["imu_calibration"].result or {}
                    if "calibration" in result:
                        try:
                            calibration = ImuCalibration.from_data(result["calibration"])
                            calibration.save(self.calibration_path, self.configurations["imu"])
                        except (OSError, ValueError) as error:
                            self.message = f"Saving IMU calibration: {error}"
                        else:
                            self.imu_calibration = calibration
                            self.message = "IMU calibration saved"
                            self.return_to_extras(self.calibration_label)
                    else:
                        self.return_to_extras(self.calibration_label)
                if self.page in ("viewfinder_live", "exposure", "raw_imu_live"):
                    self.leave_preview()
        if self.copy_job:
            process, read, _ = self.copy_job
            if not process.is_alive():
                process.join()
                try:
                    success, detail = read.recv()
                except EOFError:
                    success, detail = False, "USB export worker exited early"
                read.close()
                process.close()
                self.copy_job = None
                self.return_from_export("Export complete" if success else detail)
                logging.info("Export result: %s", detail)

    def status(self):
        if self.message:
            return self.message
        if self.session:
            if self.session.stop_deadline is not None:
                return "Stopping capture..."
            if self.recording and self.session.ready_for_display:
                if self.session.camera_status is not None:
                    _, shutter, gain = self.session.camera_status
                    mode = "Manual"
                    if self.session.configurations["stereo"].auto_exposure:
                        mode = "Auto" if self.session.live_preview else "Auto start"
                    return f"Recording  |  {mode}  {shutter:,} us  {gain:g}x"
                return "Recording"
            if not self.session.started:
                return "Starting recording..." if self.recording else "Starting capture..."
        return ""

    def preview_snapshot(self, name):
        snapshot = self.session.snapshot(name)
        if snapshot is not None:
            self.previews[name] = snapshot
        return self.previews.get(name)

    def preview_rates(self, imu):
        display = self.display_rate.value if self.display_rate is not None else None
        return (display, self.session.rates.get("stereo"), self.session.rates.get(imu))

    def draw_viewfinder(self, screen):
        sides = self.viewfinder_sides
        imu = self.viewfinder_imu
        manual_trigger = self.viewfinder_manual_trigger
        pulse = self.session.trigger_result if manual_trigger else None
        frames = self.preview_snapshot("stereo") if sides and (not manual_trigger or pulse) else None
        pose = self.preview_snapshot(imu) if imu else None
        status = self.status()
        if manual_trigger and self.session.trigger_pending:
            status = "Waiting for triggered frames..."
        elif sides and self.session.camera_status is not None:
            config = self.session.configurations["stereo"]
            mode = "Auto" if config.auto_exposure else "Manual"
            shutter = self.session.camera_status[1]
            if pulse:
                status = f"Shot {pulse[0]} | Skew {pulse[1] / 1e6:.3f} ms | {shutter:,} us"
            else:
                status = f"{mode} exposure  |  {shutter:,} us"
                if manual_trigger:
                    status += "  |  Ready"
        screen.preview("Viewfinder", frames, pose, status, sides=sides,
                       actions=self.choices(), selected=self.selected, rates=self.preview_rates(imu),
                       layout=self.camera_layout)

    def draw_gallery(self, screen):
        first = self.gallery_first_row * GALLERY_COLUMNS
        paths = self.records[first:first + GALLERY_PAGE_SIZE]
        if tuple(self.gallery) != tuple(paths):
            visible = {}
            for path in paths:
                if path in self.gallery:
                    visible[path] = self.gallery[path]
                    continue
                try:
                    name = export_name(path)
                    label = f"{name[5:10].replace('-', '/')} {name[11:19].replace('-', ':')}"
                    cover = load_cover(path)
                except (OSError, ValueError) as error:
                    logging.warning("Reading recording cover %s: %s", path.name, error)
                    label, cover = path.name, None
                visible[path] = (label, cover)
            self.gallery = visible
        screen.recording_gallery(tuple(self.gallery.values()), self.selected - first, first,
                                 len(self.records), self.message)

    def draw(self, screen, device, reading=None):
        if self.page == "slam":
            self.slam.draw(screen, self.camera_layout)
        elif self.page == "depth":
            self.depth.draw(screen, self.camera_layout)
        elif self.page == "intrinsics":
            self.camera_calibration.draw(screen, self.camera_layout)
        elif self.recording and self.session.live_preview and (
                self.session.ready_for_display or self.session.capture_released):
            screen.preview("Recording", self.preview_snapshot("stereo"), self.preview_snapshot("imu"), self.status(),
                           actions=LIVE_RECORD_ACTIONS, selected=self.recording_action, recording=True,
                           rates=self.preview_rates("imu"), layout=self.camera_layout)
        elif self.page == "menu":
            screen.home(self.choices(), self.selected, self.status(), self.storage, self.settings.exposure_us,
                        viewfinder_manual=self.settings.manual, live_preview=self.recording_live,
                        locked=self.recording, recording=self.recording and self.session.ready_for_display,
                        connected=bool(device))
        elif self.page == "record_setup":
            screen.record_setup(self.selected, self.status(), exposure=self.exposure_value(self.recording_manual),
                                live_preview=self.recording_live)
        elif self.page == "viewfinder":
            screen.setup("Viewfinder setup", self.choices(), self.selected, self.status())
        elif self.page == "extras":
            screen.extras(self.choices(), self.selected, self.status(), connected=bool(device))
        elif self.page == "calibrations":
            choices = self.choices()
            status = self.status()
            if not status and 0 < self.selected < len(choices) - 1:
                entry = self.calibration_entries[self.selected - 1]
                status = "Fit saved" if entry.fitted else "Fit pending"
            screen.menu("Camera intrinsics", choices, self.selected, status,
                        NAV_FOOTER if device else "WAITING FOR USB JOYSTICK")
        elif self.page == "calibration_detail":
            source = self.calibration_source
            status = self.status() or f"{source.count} pairs  |  {'Fit saved' if source.fitted else 'Fit pending'}"
            screen.menu(source.label, self.choices(), self.selected, status,
                        NAV_FOOTER if device else "WAITING FOR USB JOYSTICK")
        elif self.page == "viewfinder_live":
            self.draw_viewfinder(screen)
        elif self.page == "raw_imu_live":
            pose = self.preview_snapshot("raw_imu")
            screen.preview("Raw IMU preview", None, pose[:4] if pose else None, self.status(), sides=(),
                           actions=self.choices(), selected=self.selected, position=pose[4:] if pose else None,
                           rates=self.preview_rates("raw_imu"))
        elif self.page == "exposure":
            screen.exposure(self.preview_snapshot("stereo"), self.slider_value,
                            self.session.camera_status, self.status(), zoom=self.exposure_zoom,
                            layout=self.camera_layout, selected=self.selected, dragging=self.exposure_dragging)
        elif self.page == "joystick":
            screen.joystick(reading, device, self.joystick_counts, footer="HOLD BUTTON TO RETURN")
        elif self.page == "recording_detail":
            frame = self.playback_frame()
            screen.recording_detail(self.source.name, self.recording_preview, self.choices(),
                                    self.selected, self.message or self.playback_message,
                                    frame=frame, frame_step=self.playback_step, layout=self.camera_layout,
                                    manual=self.manual_frame is not None)
        elif self.page == "recordings":
            self.draw_gallery(screen)
        elif self.page == "copy":
            _, _, progress = self.copy_job
            if progress.get_lock().acquire(False):
                try:
                    self.previews["progress"] = tuple(progress.get_obj()[:])
                finally:
                    progress.get_lock().release()
            # Drive the animation from the GUI clock even while the export worker is blocked.
            pulse_step = int(time.monotonic() * 10) % 14
            screen.export_progress(self.export_label, *self.previews.get("progress", (0, 0, False)),
                                   pulse_step=pulse_step)
        else:
            titles = {"imu_calibration": "Calibrate IMU", "confirm_delete": "Confirm delete",
                      "drives": "Choose external drive", "power": "Confirm power action"}
            title = POWER_ACTIONS[self.power_choice][1] if self.page == "power_wait" else titles[self.page]
            footer = NAV_FOOTER if device else "WAITING FOR USB JOYSTICK"
            status = self.status()
            if self.page == "imu_calibration":
                if self.session and self.session.stop_deadline is None:
                    status = self.session.calibration_status or "Hold the rig upright and still..."
                elif not status:
                    status = "Place the rig upright on a level table."
            screen.menu(title, self.choices(), self.selected, status, footer)

    def update_storage(self):
        now = time.monotonic()
        if self.page != "menu" or now < self.storage_due:
            return
        self.storage_due = now + 2
        location = self.root
        while not location.exists() and location != location.parent:
            location = location.parent
        try:
            usage = shutil.disk_usage(location)
        except OSError:
            self.storage = None
        else:
            self.storage = (usage.free, usage.total)

    def render(self, screen, panel, device, reading):
        recording = self.recording
        now = time.monotonic()
        if recording and self.session.capture_released:
            if not self.session.live_preview:
                return
            if now < self.recording_preview_due:
                return
            self.recording_preview_due = now + 0.1
        else:
            self.update_storage()
        live = self.page in ("viewfinder_live", "raw_imu_live") or (recording and self.session.live_preview)
        if live:
            if self.display_rate is None:
                self.display_rate = RateWindow(now)
                self.display_updates = 0
            self.display_rate.sample(now, self.display_updates)
        self.draw(screen, device, reading)
        pixels = panel.buffer.tobytes()
        if pixels != self.last_pixels:
            panel.update()
            if live:
                self.display_updates += 1
            self.last_pixels = pixels
        if recording and not self.exit and not self.session.capture_released:
            # Flush the recording indicator before releasing either capture worker.
            self.session.release_capture()

    def close(self):
        self.close_playback()
        self.slam.close()
        self.depth.close()
        self.camera_calibration.close()
        if self.session:
            self.session.close()
        if self.copy_job:
            process, read, _ = self.copy_job
            process.join()
            process.close()
            read.close()


def main():
    parser = argparse.ArgumentParser(description="Joystick-controlled stereo and IMU recorder")
    stereo_args(parser)
    imu_args(parser)
    parser.add_argument("--port", help="USB joystick serial port")
    parser.add_argument("--output", type=Path, default=PROJECT / "recordings")
    parser.add_argument("--calibration-output", type=Path, default=PROJECT / "calibrations")
    parser.add_argument("--slam-baseline-mm", type=float, default=STEREO_BASELINE_M * 1000,
                        help="baseline for Local SLAM when using approximate stereo geometry")
    parser.add_argument("--slam-hfov", type=float, default=72, metavar="DEGREES",
                        help="horizontal field of view when using approximate stereo geometry")
    args = parser.parse_args()
    if not 1 <= args.slam_baseline_mm <= 1000 or not 30 <= args.slam_hfov <= 140:
        parser.error("Use a SLAM baseline of 1-1000 mm and a horizontal field of view of 30-140 degrees")
    try:
        configs = {"stereo": stereo_config(args), "imu": imu_config(args)}
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    calibration = SlamCalibration(args.slam_baseline_mm / 1000, args.slam_hfov)
    app = RecorderApp(configs, args.output.expanduser().resolve(), calibration,
                      calibration_root=args.calibration_output.expanduser().resolve())
    port = str(Path(args.port).expanduser().resolve()) if args.port else None
    if override := os.environ.get("LIBCAMERA_RPI_CONFIG_FILE"):
        os.environ["LIBCAMERA_RPI_CONFIG_FILE"] = str(Path(override).expanduser().resolve())

    def request_exit(signum, frame):
        app.exit = True

    signal.signal(signal.SIGTERM, request_exit)
    signal.signal(signal.SIGINT, request_exit)
    with gpio_workdir(), ExitStack() as resources:
        try:
            panel = open_panel(resources)
        except (ImportError, OSError, RuntimeError) as error:
            parser.exit(1, f"Cannot open SPI display: {error}\n")
        screen = Screen(panel.buffer)
        joystick = resources.enter_context(Joystick(port))
        resources.callback(app.close)
        while not app.exit:
            app.poll()
            for action in joystick.actions():
                try:
                    app.input(action)
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    logging.error("%s", error)
                    app.message = str(error)
            app.update_joystick(joystick.reading)
            app.render(screen, panel, joystick.device, joystick.reading)
            app.finish_power_action()
            time.sleep(0.02 if app.playback is not None else 0.04)


if __name__ == "__main__":
    main()
