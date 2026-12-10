from math import cos, tau

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .camera_layout import CameraLayout
from .config import PREVIEW_STREAM_SIZE, THUMBNAIL
from .exposure import EXPOSURE_BUTTONS, MAX_EXPOSURE_US, MIN_EXPOSURE_US, ExposureControl
from .imu_model import draw_orientation
from .recording_names import DATED_NAME
from .recordings import MAX_FRAME_STEP, MIN_FRAME_STEP

WIDTH, HEIGHT = 320, 240
GALLERY_COLUMNS = 3
GALLERY_ROWS = 3
GALLERY_PAGE_SIZE = GALLERY_COLUMNS * GALLERY_ROWS
BACKGROUND = "#101922"
PANEL = "#1c2c39"
TEXT = "#f0f5f5"
MUTED = "#adc0c8"
ACCENT = "#79e1cd"
FOCUS = "#24463f"
DRAG_COLOR = "#ffac62"
DISABLED_PANEL = "#242a30"
DISABLED_TEXT = "#859097"
RECORD_RED = "#ff4b55"
NAV_FOOTER = "UP / DOWN  |  PRESS TO SELECT"
HORIZONTAL_FOOTER = "LEFT / RIGHT  |  PRESS TO SELECT"


class Screen:
    def __init__(self, image):
        self.image = image
        self.draw = ImageDraw.Draw(image)
        self.large = ImageFont.load_default(size=19)
        self.normal = ImageFont.load_default(size=15)
        self.small = ImageFont.load_default(size=13)
        self.gallery_font = ImageFont.load_default(size=11)

    def text(self, xy, text, color=TEXT, font=None, width=None):
        font = font or self.normal
        if width is not None and font.getlength(text) > width:
            tail = "..."
            while text and font.getlength(text + tail) > width:
                text = text[:-1]
            text += tail
        self.draw.text(xy, text, fill=color, font=font)

    def page(self, title, footer):
        self.image.paste(BACKGROUND, (0, 0, WIDTH, HEIGHT))
        self.text((12, 6), title, ACCENT, self.large, 296)
        self.draw.line((12, 35, 308, 35), fill=PANEL, width=2)
        self.draw.line((12, 214, 308, 214), fill=PANEL, width=2)
        self.text((12, 222), footer, MUTED, self.small, 296)

    def home(self, labels, selected, status, storage, shutter, *, viewfinder_manual, live_preview,
             locked, recording, connected):
        footer = "ARROWS MOVE  |  PRESS SELECT" if connected else "WAITING FOR USB JOYSTICK"
        self.page("Stereo recorder", "PRESS TO STOP RECORDING" if locked else footer)
        if storage is not None:
            self.storage_bar(*storage)
        details = ("Manual shutter" if viewfinder_manual else "Auto exposure",
                   "Live preview on" if live_preview else "Live preview off",
                   "", f"{shutter:,} us")
        for index, (label, detail) in enumerate(zip(labels, details)):
            x, y = 12 + 152 * (index % 2), 45 + 61 * (index // 2)
            focused = selected == index
            inactive = locked and not focused
            fill = FOCUS if focused else DISABLED_PANEL if inactive else PANEL
            shade = DISABLED_TEXT if inactive else MUTED
            self.draw.rounded_rectangle((x, y, x + 143, y + 54), 7, fill=fill,
                                        outline=ACCENT if focused else None, width=2)
            self.text((x + 10, y + (8 if detail else 17)), label, shade if inactive else TEXT,
                      self.normal, 124)
            self.home_icon(index, x + 116, y + 33, shade if not focused else ACCENT)
            if detail:
                self.text((x + 10, y + 32), detail, shade, self.small, 98)
        focused = selected == 4
        fill = DISABLED_PANEL if locked else FOCUS if focused else PANEL
        self.draw.rounded_rectangle((12, 167, 307, 187), 5, fill=fill,
                                    outline=ACCENT if focused else None, width=2)
        self.text((22, 169), labels[4], DISABLED_TEXT if locked else TEXT, self.small)
        self.draw.line((288, 174, 292, 178, 288, 182), fill=DISABLED_TEXT if locked else ACCENT)
        if recording:
            self.draw.ellipse((12, 197, 22, 207), fill=RECORD_RED)
            self.text((29, 193), status, TEXT, self.small, 279)
        elif status:
            self.text((12, 193), status, ACCENT, self.small, 296)

    def home_icon(self, index, x, y, color):
        if index == 0:
            self.draw.rounded_rectangle((x, y, x + 17, y + 12), 2, outline=color)
            self.draw.ellipse((x + 5, y + 3, x + 11, y + 9), outline=color)
        elif index == 1:
            self.draw.ellipse((x + 2, y - 1, x + 15, y + 12), outline=color)
            self.draw.ellipse((x + 6, y + 3, x + 11, y + 8), fill=color)
        elif index == 2:
            self.draw.rounded_rectangle((x - 1, y - 3, x + 13, y + 8), 2, outline=color)
            self.draw.rounded_rectangle((x + 3, y + 1, x + 17, y + 12), 2, fill=BACKGROUND, outline=color)
            self.draw.line((x + 5, y + 9, x + 9, y + 5, x + 13, y + 9), fill=color)
        else:
            for dy, knob_x in ((0, 5), (6, 12), (12, 7)):
                self.draw.line((x, y + dy, x + 17, y + dy), fill=color)
                self.draw.rectangle((x + knob_x, y + dy - 1, x + knob_x + 2, y + dy + 1), fill=color)

    def setup(self, title, options, selected, status):
        self.page(title, NAV_FOOTER)
        self.draw.rounded_rectangle((12, 43, 307, 69), 6, fill=ACCENT if selected == 0 else FOCUS)
        self.text((22, 47), options[0], BACKGROUND if selected == 0 else TEXT)
        fields = options[1:-1]
        self.draw.rounded_rectangle((12, 77, 307, 78 + 20 * len(fields)), 6, fill=PANEL)
        for index, option in enumerate(fields, 1):
            y = 78 + 20 * (index - 1)
            active = selected == index
            if active:
                self.draw.rounded_rectangle((12, y, 307, y + 19), 5, fill=FOCUS, outline=ACCENT)
            if option.startswith(("[x] ", "[ ] ")):
                label, value = option[4:], "On" if option[1] == "x" else "Off"
            else:
                label, _, value = option.partition("  |  ")
            self.text((22, y + 2), label, TEXT, self.small, 145)
            self.text((184, y + 2), value, ACCENT if active or value == "On" else MUTED, self.small, 112)
        back = selected == len(options) - 1
        self.draw.rounded_rectangle((12, 185, 72, 207), 5, fill=FOCUS if back else PANEL,
                                    outline=ACCENT if back else None)
        self.text((22, 188), options[-1], TEXT, self.small)
        if status:
            self.text((83, 188), status, ACCENT, self.small, 225)

    def extras(self, options, selected, status, *, connected):
        self.page("Extras", NAV_FOOTER if connected else "WAITING FOR USB JOYSTICK")
        hints = ("Room tracking", "Motion preview", "", "USB input", "Stereo checkerboard", "Distance view")
        for index, (option, hint) in enumerate(zip(options, hints)):
            label, _, state = option.partition("  |  ")
            y = 41 + index * 21
            active = index == selected
            self.draw.rounded_rectangle((12, y, 307, y + 18), 5, fill=FOCUS if active else PANEL,
                                        outline=ACCENT if active else None)
            if index == 4:
                for row in range(3):
                    for col in range(4):
                        if (row + col) % 2 == 0:
                            x, top = 23 + col * 4, y + 5 + row * 4
                            self.draw.rectangle((x, top, x + 3, top + 3), fill=ACCENT)
            else:
                self.draw.ellipse((25, y + 7, 32, y + 14), outline=ACCENT if active else MUTED)
            self.text((48, y + 2), label, TEXT, self.small, 145)
            detail = state or hint
            self.text((294 - round(self.gallery_font.getlength(detail)), y + 4), detail, MUTED, self.gallery_font)
        for index, label in enumerate(options[-3:]):
            x = 12 + 100 * index
            active = len(options) - 3 + index == selected
            self.draw.rounded_rectangle((x, 170, x + 95, 191), 5, fill=FOCUS if active else PANEL,
                                        outline=ACCENT if active else None)
            self.text((x + 9, 172), label, TEXT, self.small, 77)
        if status:
            self.text((12, 195), status, ACCENT, self.small, 296)

    def record_setup(self, selected, status, *, exposure, live_preview):
        self.page("Record setup", NAV_FOOTER)
        start = selected == 0
        self.draw.rounded_rectangle((12, 42, 307, 83), 8, fill=ACCENT if start else FOCUS,
                                    outline=None if start else ACCENT)
        self.draw.ellipse((26, 52, 46, 72), outline=BACKGROUND if start else ACCENT, width=2)
        self.draw.ellipse((31, 57, 41, 67), fill=BACKGROUND if start else RECORD_RED)
        self.text((60, 48), "Start recording", BACKGROUND if start else TEXT, self.large)

        live = "On" if live_preview else "Off"
        for index, (label, value) in enumerate((("Exposure", exposure), ("Live viewfinder", live)), 1):
            y = 90 + 49 * (index - 1)
            focused = selected == index
            self.draw.rounded_rectangle((12, y, 307, y + 43), 8, fill=FOCUS if focused else PANEL,
                                        outline=ACCENT if focused else None, width=2)
            self.draw.rounded_rectangle((22, y + 5, 56, y + 38), 7, fill=BACKGROUND)
            if index == 1:
                for offset, knob in ((12, 33), (21, 43), (30, 37)):
                    self.draw.line((28, y + offset, 50, y + offset), fill=ACCENT)
                    self.draw.ellipse((knob - 3, y + offset - 3, knob + 3, y + offset + 3), fill=ACCENT)
            else:
                self.draw.rounded_rectangle((27, y + 12, 51, y + 29), 3, outline=ACCENT, width=2)
                self.draw.ellipse((36, y + 17, 42, y + 23), fill=ACCENT if live_preview else MUTED)
            self.text((65, y + 10), label, TEXT, self.normal)
            chip_x = 287 - round(self.normal.getlength(value))
            self.draw.rounded_rectangle((chip_x - 8, y + 9, 295, y + 34), 5, fill=BACKGROUND)
            self.text((chip_x, y + 11), value, ACCENT if index == 1 or live_preview else MUTED, self.normal)

        back = selected == 3
        self.draw.rounded_rectangle((12, 189, 76, 209), 5, fill=FOCUS if back else PANEL,
                                    outline=ACCENT if back else None)
        self.text((22, 191), "Back", TEXT, self.small)
        if status:
            self.text((86, 191), status, ACCENT, self.small, 221)

    def recording_gallery(self, cards, selected, first, total, status):
        footer = "PRESS OPEN | LEFT EDGE BACK" if total else "PRESS OR LEFT TO RETURN"
        self.page("Recordings", footer)
        self.text((235, 9), f"{total:,} saved", MUTED, self.small, 73)
        if first > 0:
            self.draw.line((155, 23, 160, 18, 165, 23), fill=ACCENT, width=2)
        if first + GALLERY_PAGE_SIZE < total:
            self.draw.line((155, 201, 160, 206, 165, 201), fill=ACCENT, width=2)
        row_y = 64 + 52 * (selected // GALLERY_COLUMNS)
        back_color = ACCENT if selected % GALLERY_COLUMNS == 0 else MUTED
        self.draw.line((15, row_y - 6, 15, row_y, 5, row_y), fill=back_color, width=2)
        self.draw.line((9, row_y - 4, 5, row_y, 9, row_y + 4), fill=back_color, width=2)
        if total:
            self.text((230, 198), f"{first + 1}-{first + len(cards)} / {total}", MUTED, self.small, 78)
        for index, (label, image) in enumerate(cards):
            row, column = divmod(index, GALLERY_COLUMNS)
            x, y = 21 + 97 * column, 40 + 52 * row
            active = index == selected
            self.draw.rounded_rectangle((x, y, x + 91, y + 48), 5, fill=FOCUS if active else PANEL,
                                        outline=ACCENT if active else None, width=2)
            image_size = (86, 32)
            if image is not None:
                cover = ImageOps.fit(image, image_size, Image.Resampling.BILINEAR)
                self.image.paste(cover, (x + 3, y + 3))
            else:
                self.draw.rectangle((x + 3, y + 3, x + 88, y + 34), fill=BACKGROUND)
                self.text((x + 8, y + 13), "No thumbnail", MUTED, self.gallery_font, 78)
            self.text((x + 5, y + 35), label, TEXT if active else MUTED, self.gallery_font, 83)
        if status:
            self.text((21, 198), status, ACCENT, self.small, 128)

    def menu(self, title, options, selected, status="", footer=NAV_FOOTER):
        self.page(title, footer)
        rows = len(options) if len(options) in (8, 9) else 7
        pitch = {7: 21, 8: 18, 9: 17}[rows]
        start = max(0, selected - rows + 1)
        for i, label in enumerate(options[start:start + rows], start):
            y = 41 + (i - start) * pitch
            active = selected == i
            if active:
                fill, text_color = ACCENT, BACKGROUND
            else:
                fill, text_color = PANEL, TEXT
            self.draw.rounded_rectangle((12, y, 307, y + pitch - 2), 4, fill=fill)
            self.text((21, y + (1 if rows > 7 else 2)), label, text_color, self.small if rows > 7 else None, 277)
        if status:
            self.text((12, 193), status, ACCENT, self.small, 296)

    def storage_bar(self, free, total):
        x, width = 200, 108
        self.text((x, 5), f"{free / 1024**3:.1f} GiB free", MUTED, self.small, width)
        self.draw.rounded_rectangle((x, 24, x + width, 29), 3, fill=PANEL)
        remaining = round(width * min(1, max(0, free / total))) if total else 0
        if remaining:
            self.draw.rounded_rectangle((x, 24, x + remaining, 29), 3, fill=ACCENT)

    def camera_planes(self, data, sides, size):
        if not data:
            return (None,) * len(sides)
        length = size[0] * size[1]
        return tuple(Image.frombytes("L", size, data[side * length:(side + 1) * length]) for side in sides)

    def camera_surface(self, title, frames, layout, labels, *, zoom=1, recording=False):
        self.image.paste(BACKGROUND, (0, 0, WIDTH, HEIGHT))
        vertical = layout == CameraLayout.VERTICAL
        if vertical:
            self.text((199, 5), title, ACCENT, self.small, 115)
            self.text((199, 21), " / ".join(labels), MUTED, self.gallery_font, 115)
            width, height = 192, 120
            positions = ((0, 60),) if len(frames) == 1 else ((0, 0), (0, 120))
        else:
            self.text((10, 1), title, ACCENT, self.large, 300)
            if len(frames) == 1:
                width, height = 240, 150
                positions = ((0, 34),)
            else:
                width, height = 160, 100
                positions = ((0, 34), (160, 34))
            for label, (x, _) in zip(labels, positions):
                self.text((x + 9, 20), label, MUTED, self.gallery_font, width - 18)
        if recording:
            right = 305 if vertical else 114
            self.draw.ellipse((right, 11, right + 7, 18), fill=RECORD_RED)
        for frame, (x, y) in zip(frames, positions):
            if frame is None:
                self.draw.rectangle((x, y, x + width - 1, y + height - 1), fill=PANEL)
                continue
            factor = min(width / frame.width, height / frame.height)
            size = (max(1, round(frame.width * factor)), max(1, round(frame.height * factor)))
            if frame.size != size or zoom != 1:
                cx, cy = frame.width / 2, frame.height / 2
                dx, dy = cx / zoom, cy / zoom
                frame = frame.resize(size, Image.Resampling.BILINEAR, box=(cx - dx, cy - dy, cx + dx, cy + dy))
            self.image.paste(frame, (x + (width - size[0]) // 2, y + (height - size[1]) // 2))

    def camera_actions(self, actions, selected, layout, footer=None, *, toggled=None):
        vertical = layout == CameraLayout.VERTICAL
        dense = len(actions) >= 7
        gap = 3 if dense else 6
        width = (300 - gap * (len(actions) - 1)) // len(actions)
        for index, label in enumerate(actions):
            if vertical:
                x, y, button_width = 199, 237 - 20 * (len(actions) - index), 114
            else:
                x, y, button_width = 10 + index * (width + gap), 201, width
            active = index == selected
            self.draw.rounded_rectangle((x, y, x + button_width - 1, y + 18), 4,
                                        fill=ACCENT if active else FOCUS if label == toggled else PANEL,
                                        outline=ACCENT if label == toggled else None)
            padding = 6 if vertical or len(actions) <= 5 else 2 if dense else 4
            room = button_width - 2 * padding
            font = self.small if self.small.getlength(label) <= room else self.gallery_font
            self.text((x + padding, y + (1 if font == self.small else 3)), label,
                      BACKGROUND if active else TEXT, font, room)
        if footer and not vertical:
            self.text((10, 223), footer, MUTED, self.small, 300)

    def camera_status(self, status, layout, x, y, *, lines=2, color=ACCENT):
        if layout == CameraLayout.HORIZONTAL:
            self.text((x, y), status, color, self.small, WIDTH - x - 10)
            return
        wrapped = [""]
        for word in status.replace(" | ", " ").split():
            candidate = f"{wrapped[-1]} {word}".strip()
            if wrapped[-1] and self.gallery_font.getlength(candidate) > 113:
                wrapped.append(word)
            else:
                wrapped[-1] = candidate
        for index, line in enumerate(wrapped[:lines]):
            if index == lines - 1 and len(wrapped) > lines:
                line += "..."
            self.text((x, y + 12 * index), line, color, self.gallery_font, 113)

    def calibration_preview(self, title, frames, layout, actions, selected, details, *, message, light, dragging,
                            auto_enabled=False):
        self.camera_surface(title, frames, layout, ("Left", "Right"))
        vertical = layout == CameraLayout.VERTICAL
        if vertical:
            first_action = 237 - 20 * len(actions)
            y = 36
            note = "UP/DOWN  PRESS SET" if dragging else message
            note_rows = (2 if self.gallery_font.getlength(note) > 113 else 1) if note else 0
            note_y = first_action - 4 - 12 * note_rows
            light_y = note_y - 13 if light is not None else note_y
            for index, detail in enumerate(details):
                rows = 2 if self.gallery_font.getlength(detail) > 113 else 1
                if y + 12 * rows > light_y:
                    break
                self.camera_status(detail, layout, 199, y, color=TEXT if index == 0 else MUTED, lines=rows)
                y += 12 * rows + 2
            if light is not None:
                self.text((199, light_y), f"{light:,} us", DRAG_COLOR if dragging else TEXT,
                          self.gallery_font, 114)
            if note:
                self.camera_status(note, layout, 199, note_y, lines=note_rows,
                                   color=DRAG_COLOR if dragging else ACCENT)
        else:
            for index, detail in enumerate(details):
                self.text((10, 137 + index * 15), detail, TEXT if index == 0 else MUTED, self.small, 300)
            if light is not None:
                self.text((237, 137), f"{light:,} us", DRAG_COLOR if dragging else TEXT, self.small, 73)
            if message:
                self.text((10, 183), message, ACCENT, self.small, 300)
        footer = "LEFT / RIGHT ADJUST  |  PRESS SET" if dragging else HORIZONTAL_FOOTER
        self.camera_actions(actions, selected, layout, footer, toggled="Auto" if auto_enabled else None)

    def calibration_tile_size(self, digits, selected, message):
        self.page("3. Checkerboard tile size", "LEFT / RIGHT MOVE  |  UP / DOWN EDIT")
        self.text((12, 47), "Measure one square edge in centimeters.", TEXT, self.normal, 296)
        for index, (digit, x) in enumerate(zip(digits, (52, 95, 156, 199))):
            active = index == selected
            self.draw.rounded_rectangle((x, 84, x + 36, 129), 6, fill=ACCENT if active else PANEL)
            self.text((x + 12, 94), str(digit), BACKGROUND if active else TEXT, self.large)
        self.draw.ellipse((142, 116, 146, 120), fill=TEXT)
        self.text((248, 98), "cm", MUTED, self.normal)
        for x, width, label, index in ((52, 67, "Solve", 4), (126, 92, "More poses", 5), (225, 57, "Back", 6)):
            active = selected == index
            self.draw.rounded_rectangle((x, 145, x + width, 171), 6, fill=ACCENT if active else PANEL)
            self.text((x + 10, 150), label, BACKGROUND if active else TEXT, self.small)
        self.text((12, 186), message or "PRESS TO SOLVE", ACCENT, self.small, 296)

    def preview(self, title, cameras, quaternion, status, *, sides=(0, 1), actions=("Back",), selected=0,
                position=None, recording=False, rates=(None, None, None), layout=CameraLayout.HORIZONTAL):
        if not sides:
            layout = CameraLayout.HORIZONTAL
            self.page(title, "")
        else:
            labels = tuple(("Left", "Right")[side] for side in sides)
            self.camera_surface(title, self.camera_planes(cameras, sides, THUMBNAIL), layout, labels,
                                recording=recording)
        vertical = layout == CameraLayout.VERTICAL
        solo = len(sides) == 1 and not vertical
        for index, (label, unit, rate) in enumerate(zip(("LCD", "Stereo", "IMU"), ("FPS", "Hz", "Hz"), rates)):
            if vertical:
                x, y, width = 199, 37 + 19 * index, 114
            elif solo:
                x, y, width = 241, 37 + 19 * index, 79
            else:
                x, y, width = 10 + 100 * index, 137 if sides else 40, 96
            self.draw.rounded_rectangle((x, y, x + width - 1, y + 17), 4, fill=PANEL)
            value = "--" if rate is None else f"{rate:.1f}" if rate < 100 else f"{rate:.0f}"
            self.text((x + 4, y + (2 if solo else 1)), f"{label} {value} {unit}", MUTED if rate is None else ACCENT,
                      self.gallery_font if solo else self.small, width - 6)
        status_y = 96
        if quaternion:
            if vertical:
                top = 93
                first_action = 237 - 20 * len(actions)
                diameter = min(72, first_action - top - (25 if status else 4))
                center = (256, top + diameter // 2)
                status_y = top + diameter + 1
            elif solo:
                center, diameter = (280, 132), 58
            else:
                if position is not None:
                    px, py, pz = position
                    self.text((12, 62), f"X {px:+.2f}  Y {py:+.2f}  Z {pz:+.2f} m", MUTED, self.small, 296)
                center, diameter = ((264, 177), 44) if sides else ((160, 130), 104)
            draw_orientation(self.image, quaternion, center, diameter, background=PANEL, position=position)
        if status:
            if vertical:
                self.camera_status(status, layout, 199, status_y)
            else:
                width = 221 if quaternion and len(sides) == 2 else 300
                self.text((10, 186 if solo else 183), status, ACCENT, self.small, width)
        self.camera_actions(actions, selected, layout, HORIZONTAL_FOOTER)

    def slider(self, x, y, length, value, low, high, *, vertical=False, color=ACCENT):
        offset = round(length * (value - low) / (high - low))
        if vertical:
            track = (x - 3, y - length, x + 3, y)
            knob_x, knob_y = x, y - offset
        else:
            track = (x, y - 3, x + length, y + 3)
            knob_x, knob_y = x + offset, y
        self.draw.rounded_rectangle(track, 3, fill=PANEL)
        self.draw.line((x, y, knob_x, knob_y), fill=color, width=4)
        self.draw.ellipse((knob_x - 5, knob_y - 5, knob_x + 5, knob_y + 5), fill=color)

    def exposure(self, cameras, requested, status, message, *, zoom, layout, selected, dragging):
        frames = self.camera_planes(cameras, (0, 1), PREVIEW_STREAM_SIZE)
        self.camera_surface("Manual exposure", frames, layout, ("Left", "Right"), zoom=zoom)
        applied = status[1] if status is not None and status[0] == requested else None
        if layout == CameraLayout.VERTICAL:
            self.exposure_vertical(requested, applied, message, zoom, selected, dragging)
        else:
            self.exposure_horizontal(requested, applied, message, zoom, selected, dragging)

    def exposure_button(self, box, label, active):
        left, top, right, _ = box
        self.draw.rounded_rectangle(box, 5, fill=ACCENT if active else PANEL)
        x = round((left + right - self.small.getlength(label)) / 2)
        self.text((x, top + 3), label, BACKGROUND if active else TEXT, self.small)

    def exposure_vertical(self, requested, applied, message, zoom, selected, dragging):
        self.text((198, 34), f"{requested:,} us", TEXT, self.large, 115)
        state = f"Both {applied:,} us" if applied is not None else message or "Applying..."
        self.text((198, 52), state, MUTED, self.small, 115)
        focused = selected == ExposureControl.SHUTTER
        color = DRAG_COLOR if dragging else ACCENT
        self.draw.rounded_rectangle((197, 66, 227, 195), 5, fill=FOCUS if focused else BACKGROUND,
                                    outline=color if focused else PANEL)
        self.slider(212, 186, 111, requested, MIN_EXPOSURE_US, MAX_EXPOSURE_US, vertical=True, color=color)
        for index, label in enumerate(EXPOSURE_BUTTONS, ExposureControl.ZOOM_OUT):
            y = 66 + (index - 1) * 27
            self.exposure_button((232, y, 313, y + 21), label, selected == index)
        self.text((198, 198), f"Vertical | {zoom:g}x", MUTED, self.small, 115)
        if dragging:
            hint = "UP/DOWN ADJUST"
            instruction = "PRESS TO SET"
        elif focused:
            hint = "PRESS TO DRAG"
            instruction = "RIGHT BUTTONS"
        else:
            hint = "LEFT TO SHUTTER"
            instruction = "PRESS TO SELECT"
        self.text((198, 212), hint, color, self.small, 115)
        self.text((198, 225), instruction, MUTED, self.small, 115)

    def exposure_horizontal(self, requested, applied, message, zoom, selected, dragging):
        readout_y, track_y, button_y, hint_y = (143, 181, 201, 224)
        self.text((14, readout_y), f"Shutter {requested:,} us", ACCENT, self.normal, 133)
        state = f"Both {applied:,} us" if applied is not None else message or "Applying to both..."
        self.text((151, readout_y + 2), state, MUTED, self.small, 156)
        focused = selected == ExposureControl.SHUTTER
        color = DRAG_COLOR if dragging else ACCENT
        half_height = 11
        self.text((14, 158), f"Horizontal | {zoom:g}x", MUTED, self.gallery_font)
        self.draw.rounded_rectangle((10, track_y - half_height, 309, track_y + half_height), 5,
                                    fill=FOCUS if focused else BACKGROUND,
                                    outline=color if focused else PANEL)
        self.slider(20, track_y, 280, requested, MIN_EXPOSURE_US, MAX_EXPOSURE_US, color=color)
        x = 10
        for index, (label, width) in enumerate(zip(EXPOSURE_BUTTONS, (58, 40, 58, 58, 62)), ExposureControl.ZOOM_OUT):
            self.exposure_button((x, button_y, x + width - 1, button_y + 21), label, selected == index)
            x += width + 6
        if dragging:
            hint = "LEFT/RIGHT ADJUST | PRESS TO SET"
        elif focused:
            hint = "PRESS TO DRAG | DOWN FOR BUTTONS"
        else:
            hint = "LEFT/RIGHT MOVE | PRESS SELECT | UP SHUTTER"
        self.text((12, hint_y), hint, color if dragging else MUTED, self.small, 296)

    def recording_detail(self, title, preview, options, selected, status, *, frame=None, frame_step=MIN_FRAME_STEP,
                         layout=CameraLayout.HORIZONTAL, manual=False):
        playing = frame is not None
        labels = ("Left", "Right") if playing else ("First", "Last")
        images = frame.images if playing else preview.images if preview and preview.images else (None, None)
        vertical = layout == CameraLayout.VERTICAL
        if vertical:
            heading = "Recording preview"
            if playing:
                heading = "Frame by frame" if manual else "Playback"
            self.camera_surface(heading, images, layout, labels)
            stamp = f"{title[5:10]} {title[11:19].replace('-', ':')}" if DATED_NAME.fullmatch(title) else title
            self.text((199, 35), stamp, TEXT, self.gallery_font, 115)
        else:
            self.camera_surface(title, images, layout, labels)
        message = status or (preview.message if preview else "")
        if playing and frame.quaternion is not None:
            center, diameter = ((256, 71), 48) if vertical else ((258, 167), 54)
            draw_orientation(self.image, frame.quaternion, center, diameter, background=PANEL)
        if preview:
            pairs = f"{preview.pairs:,} stereo pairs" if preview.pairs is not None else "Pair count unavailable"
            if playing:
                pairs = f"Pair {frame.index + 1:,} / {preview.pairs:,}"
            size_bytes = preview.size_bytes
            if size_bytes >= 1024**3:
                size = f"{size_bytes / 1024**3:.2f} GiB"
            elif size_bytes >= 1024**2:
                size = f"{size_bytes / 1024**2:.1f} MiB"
            else:
                size = f"{size_bytes / 1024:.1f} KiB"
            if vertical:
                self.text((199, 96), pairs, MUTED, self.gallery_font, 115)
                if not message:
                    self.text((199, 107), size, MUTED, self.gallery_font, 115)
            else:
                self.text((10, 142), f"{pairs}  |  {size}", MUTED, self.small, 206)
        if playing:
            x, y = (199, 120) if vertical else (10, 161)
            if manual:
                self.text((x, y), "L PREV | R NEXT" if vertical else "Frame by frame", ACCENT, self.gallery_font)
            else:
                self.text((x, y), f"Step {frame_step}", TEXT, self.gallery_font)
                self.slider(x + 54, y + 7, 49 if vertical else 122, frame_step, MIN_FRAME_STEP, MAX_FRAME_STEP)
        if message:
            self.camera_status(message, layout, *((199, 107) if vertical else (10, 181)), lines=1)
        footer = HORIZONTAL_FOOTER
        if playing:
            footer = "UP NEXT | DOWN PREV | L/R ACTION" if manual else "UP/DOWN STEP | L/R ACTION | PRESS"
        self.camera_actions(options, selected, layout, footer)

    def slam_preview(self, frames, status, actions, selected, layout, *, calibrated):
        self.camera_surface("Local SLAM", frames, layout, ("Left", "Right"))
        x, y = (199, 40) if layout == CameraLayout.VERTICAL else (10, 143)
        self.camera_status(status, layout, x, y)
        geometry = "Calibrated stereo" if calibrated else "Approximate stereo"
        self.camera_status(geometry, layout, x, y + 28, color=MUTED)
        self.camera_actions(actions, selected, layout, HORIZONTAL_FOOTER)

    def depth_preview(self, frames, metrics, bounds, colors, actions, selected, layout):
        self.camera_surface("Depth mode", frames, layout, ("Left rectified", "Depth"))
        center_mm, coverage, rate = metrics
        vertical = layout == CameraLayout.VERTICAL
        x, y, width = (199, 39, 113) if vertical else (10, 138, 300)
        center = f"Center {center_mm / 1000:.2f} m" if center_mm >= 0 else "Center -- m"
        self.camera_status(center, layout, x, y, lines=1)
        rate = f"{rate / 10:.1f} Hz" if rate else "-- Hz"
        self.camera_status(f"{coverage}% valid  |  {rate}", layout, x, y + 16, lines=1, color=MUTED)
        scale = y + 33
        for i in range(width):
            color_index = i * (len(colors) - 1) / (width - 1)
            first = min(int(color_index), len(colors) - 2)
            fraction = color_index - first
            color = tuple(round(a + (b - a) * fraction) for a, b in zip(colors[first], colors[first + 1]))
            self.draw.line((x + i, scale, x + i, scale + 6), fill=color)
        near, far = (f"{bound:g} m" for bound in bounds)
        self.text((x, scale + 9), near, MUTED, self.gallery_font)
        self.text((x + width - round(self.gallery_font.getlength(far)), scale + 9), far, MUTED, self.gallery_font)
        self.camera_actions(actions, selected, layout, HORIZONTAL_FOOTER)

    def export_progress(self, folder, copied, total, syncing=False, *, pulse_step=0):
        self.page("Saving to drive", "KEEP THE EXTERNAL DRIVE CONNECTED")
        self.text((12, 50), folder, width=296)
        percent = min(100, int(100 * copied / total)) if total else 0
        self.text((12, 89), f"{percent}%", ACCENT, self.large)
        pulse = (1 - cos(tau * pulse_step / 14)) / 2
        halo = round(10 + 9 * pulse)
        orb = round(6 + 3 * pulse)
        cx, cy = 286, 94
        self.draw.ellipse((cx - halo, cy - halo, cx + halo, cy + halo), outline="#376b68", width=2)
        self.draw.ellipse((cx - orb, cy - orb, cx + orb, cy + orb), fill=ACCENT)
        self.draw.ellipse((cx - 4, cy - 5, cx + 1, cy), fill="#ddfff5")
        self.draw.rounded_rectangle((12, 120, 307, 139), 5, fill=PANEL)
        if percent:
            self.draw.rounded_rectangle((12, 120, 12 + round(295 * percent / 100), 139), 5, fill=ACCENT)
        if not total:
            state = "Preparing files..."
        elif syncing or copied >= total:
            state = "Syncing files to drive..."
        else:
            state = "Copying files..."
        self.text((12, 153), state, TEXT)
        if total:
            self.text((12, 176), f"{copied / 1024**2:,.1f} / {total / 1024**2:,.1f} MiB copied",
                      MUTED, self.small)

    def joystick(self, reading, device, counts, footer="CTRL+C TO EXIT"):
        self.page("Joystick test", footer)
        self.text((12, 42), device or "Waiting for USB joystick", width=296)
        if reading:
            self.text((12, 66), f"X {reading.x:4d}    Y {reading.y:4d}    " +
                      ("Pressed" if reading.pressed else "Released"))
            cx, cy = 160, 139
            self.draw.ellipse((cx - 43, cy - 43, cx + 43, cy + 43), outline=MUTED)
            self.draw.line((cx - 43, cy, cx + 43, cy), fill=MUTED)
            self.draw.line((cx, cy - 43, cx, cy + 43), fill=MUTED)
            x, y = cx + (reading.x - 512) / 13, cy + (reading.y - 512) / 13
            self.draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=ACCENT)
        self.text((12, 190), f"Up {counts['up']}   Down {counts['down']}   "
                  f"Left {counts['left']}   Right {counts['right']}   Press {counts['press']}",
                  ACCENT, self.small, 296)


def open_panel(resources):
    import lgpio
    from st7789v import BufferedDisplay
    from st7789v.interface import RaspberryPi

    try:
        pi = resources.enter_context(RaspberryPi(spi_bus=0, pin_cs=5, pin_dc=25, pin_rst=27, pin_bl=18))
        return BufferedDisplay(pi, rotation=90)
    except lgpio.error as error:
        raise RuntimeError(f"Could not open GPIO for the ST7789V display ({error})") from error
