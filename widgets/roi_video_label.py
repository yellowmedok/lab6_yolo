"""
Інтерактивний віджет відеоплеєра ROIVideoLabel(QLabel) для Вікна 3.
Підтримує малювання прямокутника ROI лівою кнопкою миші безпосередньо
поверх кадру відео (як на паузі, так і під час відтворення) з точним
перерахунком координат з урахуванням KeepAspectRatio та letterboxing.
"""

from typing import Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QMouseEvent, QPixmap
from PyQt6.QtWidgets import QLabel, QSizePolicy


class ROIVideoLabel(QLabel):
    """Віджет відображення кадру відео з підтримкою виділення прямокутної зони ROI мишею."""

    roi_changed = pyqtSignal(tuple)  # (rx1, ry1, rx2, ry2) у пікселях оригінального кадру

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 440)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(
            "border: 2px solid #475569; background-color: #0f172a; color: #cbd5e1; font-size: 13px;"
        )
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._frame_size: Optional[Tuple[int, int]] = None  # (frame_w, frame_h)
        self._last_pixmap: Optional[QPixmap] = None
        self._drawing: bool = False
        self._start_pt: Optional[Tuple[int, int]] = None
        self._current_pt: Optional[Tuple[int, int]] = None

    def set_frame_bgr(self, frame_bgr: np.ndarray) -> None:
        """Конвертує BGR-масив OpenCV у QPixmap та відображає його зі збереженням пропорцій."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        self._frame_size = (w, h)
        q_img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self._last_pixmap = QPixmap.fromImage(q_img)
        self._update_scaled_pixmap()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._last_pixmap is not None:
            self._update_scaled_pixmap()

    def _update_scaled_pixmap(self) -> None:
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(
            self.width(),
            self.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)

    def widget_to_frame_coords(self, pos: QPoint) -> Optional[Tuple[int, int]]:
        """
        Математичне перетворення координат курсора миші у QLabel
        в реальні піксельні координати кадру відео (frame_w, frame_h)
        із урахуванням масштабування KeepAspectRatio та полів letterboxing.
        """
        if self._frame_size is None:
            return None

        frame_w, frame_h = self._frame_size
        lbl_w, lbl_h = self.width(), self.height()
        if frame_w <= 0 or frame_h <= 0 or lbl_w <= 0 or lbl_h <= 0:
            return None

        scale = min(lbl_w / float(frame_w), lbl_h / float(frame_h))
        disp_w = frame_w * scale
        disp_h = frame_h * scale
        offset_x = (lbl_w - disp_w) / 2.0
        offset_y = (lbl_h - disp_h) / 2.0

        # Обмежуємо точку межами фактично відображеного кадру всередині QLabel
        clamped_x = max(offset_x, min(offset_x + disp_w, float(pos.x())))
        clamped_y = max(offset_y, min(offset_y + disp_h, float(pos.y())))

        fx = int(round((clamped_x - offset_x) / scale))
        fy = int(round((clamped_y - offset_y) / scale))

        fx = max(0, min(frame_w - 1, fx))
        fy = max(0, min(frame_h - 1, fy))
        return fx, fy

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._frame_size is not None:
            pt = self.widget_to_frame_coords(event.position().toPoint())
            if pt is not None:
                self._drawing = True
                self._start_pt = pt
                self._current_pt = pt
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drawing and self._start_pt is not None:
            pt = self.widget_to_frame_coords(event.position().toPoint())
            if pt is not None:
                self._current_pt = pt
                x1, y1 = self._start_pt
                x2, y2 = self._current_pt
                if abs(x2 - x1) >= 5 and abs(y2 - y1) >= 5:
                    self.roi_changed.emit((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drawing:
            self._drawing = False
            pt = self.widget_to_frame_coords(event.position().toPoint())
            if pt is not None and self._start_pt is not None:
                x1, y1 = self._start_pt
                x2, y2 = pt
                if abs(x2 - x1) >= 5 and abs(y2 - y1) >= 5:
                    self.roi_changed.emit((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
            self._start_pt = None
            self._current_pt = None
        super().mouseReleaseEvent(event)
