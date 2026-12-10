"""Image display helpers."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy


def to_qimage(img: np.ndarray) -> QImage:
    """uint8 grey (H, W) or BGR (H, W, 3) -> QImage (copied)."""
    img = np.ascontiguousarray(img)
    if img.ndim == 2:
        return QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format_Grayscale8).copy()
    rgb = np.ascontiguousarray(img[:, :, ::-1])
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()


class ImageView(QLabel):
    """Shows a numpy image scaled to fit, keeping its aspect ratio. `clicked` gives image pixel coordinates."""
    clicked = Signal(float, float)

    def __init__(self, placeholder: str = '', min_size=(140, 90)):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(*min_size)
        self.setStyleSheet('background:#111317; color:#778; border-radius:6px')
        self.image: np.ndarray | None = None
        self._scale, self._offset = 1.0, (0, 0)

    def set_image(self, img: np.ndarray | None):
        self.image = img
        if img is None:
            self.clear()
        self._draw()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._draw()

    def _draw(self):
        if self.image is None:
            return
        h, w = self.image.shape[:2]
        s = min((self.width() - 4) / w, (self.height() - 4) / h)
        if s <= 0:
            return
        self._scale = s
        self._offset = ((self.width() - w * s) / 2, (self.height() - h * s) / 2)
        pm = QPixmap.fromImage(to_qimage(self.image)).scaled(int(w * s), int(h * s), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(pm)

    def mousePressEvent(self, e):
        if self.image is not None:
            x = (e.position().x() - self._offset[0]) / self._scale
            y = (e.position().y() - self._offset[1]) / self._scale
            self.clicked.emit(x, y)
        super().mousePressEvent(e)
