"""Shared layout and joystick axes for screens with camera feeds."""

from enum import Enum


class CameraLayout(Enum):
    HORIZONTAL = "Horizontal"
    VERTICAL = "Vertical"

    @property
    def navigation(self):
        return ("up", "down") if self == CameraLayout.VERTICAL else ("left", "right")

    def toggle(self):
        return CameraLayout.VERTICAL if self == CameraLayout.HORIZONTAL else CameraLayout.HORIZONTAL

    def move(self, selected, action, count):
        if action in self.navigation:
            direction = -1 if action == self.navigation[0] else 1
            return max(0, min(count - 1, selected + direction))
        return selected
