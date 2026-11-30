"""
Фонові потоки (QThread) для неблокуючого виконання інференсу YOLO11s та відео-трекінгу YOLO11x.
"""

import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from ultralytics import YOLO

from core.io_utils import xyxy_to_norm
from core.model_loader import load_validated_yolo11
from core.roi_tracker import GalleryDwellAnalyzer
from core.vision_processors import (
    analyze_3296w_brass_screw,
    analyze_trimmer_slot,
    draw_3296w_overlay,
    draw_trimmer_overlay,
)


class ModelLoadWorker(QThread):
    """Фонове завантаження та валідація файлу ваг .pt (YOLO11s / YOLO11x)."""

    loaded = pyqtSignal(object, str, str)  # model, model_info, weights_path
    failed = pyqtSignal(str)

    def __init__(self, weights_path: str, expected_scale: str, parent=None):
        super().__init__(parent)
        self.weights_path = weights_path
        self.expected_scale = expected_scale

    def run(self):
        try:
            model, info = load_validated_yolo11(self.weights_path, self.expected_scale)
            self.loaded.emit(model, info, self.weights_path)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ImageDetectionWorker(QThread):
    """
    Фоновий потік для інференсу YOLO11s на реальному зображенні (Вікна 1 та 2)
    та подальшого OpenCV-аналізу всередині знайдених Bounding Boxes.
    """

    finished_detection = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        model: YOLO,
        image_bgr: np.ndarray,
        task_mode: str,  # "trimmer" | "potentiometer_3296w"
        conf_thresh: float,
        iou_thresh: float,
        device: str,
        hsv_params: Optional[Dict[str, int]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.model = model
        self.image_bgr = image_bgr
        self.task_mode = task_mode
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.device = device
        self.hsv_params = hsv_params or {"h_min": 15, "h_max": 38, "s_min": 70, "v_min": 70}

    def run(self):
        try:
            img_h, img_w = self.image_bgr.shape[:2]
            t0 = time.perf_counter()
            results = self.model.predict(
                source=self.image_bgr,
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                device=self.device,
                verbose=False,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0

            res = results[0]
            annotated = self.image_bgr.copy()
            detections_rows: List[Dict[str, object]] = []
            raw_boxes: List[Tuple[int, str, float, Tuple[int, int, int, int]]] = []

            # Визначаємо, чи модель багатокласова (2 класи), щоб відфільтрувати цільовий клас
            names_map = self.model.names if isinstance(self.model.names, dict) else dict(enumerate(self.model.names))
            num_classes = len(names_map)

            det_idx = 0
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                cls_name = str(names_map.get(cls_id, f"class_{cls_id}"))

                # Фільтрація цільового класу, якщо модель навчена на обидва класи разом
                if num_classes > 1:
                    lname = cls_name.lower()
                    if self.task_mode == "trimmer" and (
                        "3296" in lname or ("potentiometer" in lname and "trimmer" not in lname)
                    ):
                        continue
                    if self.task_mode == "potentiometer_3296w" and (
                        ("trimmer" in lname or "resistor" in lname) and "3296" not in lname
                    ):
                        continue

                det_idx += 1
                xc, yc, wn, hn = xyxy_to_norm(x1, y1, x2, y2, img_w, img_h)
                raw_boxes.append((det_idx, cls_name, conf, (x1, y1, x2, y2)))

                if self.task_mode == "trimmer":
                    slot_info = analyze_trimmer_slot(self.image_bgr, (x1, y1, x2, y2))
                    draw_trimmer_overlay(annotated, (x1, y1, x2, y2), cls_name, conf, slot_info)
                    detections_rows.append(
                        {
                            "ID": det_idx,
                            "Class": cls_name,
                            "Confidence": round(conf, 4),
                            "X1_px": x1,
                            "Y1_px": y1,
                            "X2_px": x2,
                            "Y2_px": y2,
                            "Center_X_norm": xc,
                            "Center_Y_norm": yc,
                            "Width_norm": wn,
                            "Height_norm": hn,
                            "Slot_Global_X": slot_info["slot_x"],
                            "Slot_Global_Y": slot_info["slot_y"],
                            "Slot_Local_dX": slot_info["slot_dx"],
                            "Slot_Local_dY": slot_info["slot_dy"],
                            "Angle_deg": slot_info["angle_deg"],
                            "Slot_Found": bool(slot_info["found"]),
                        }
                    )
                else:
                    screw_info = analyze_3296w_brass_screw(
                        self.image_bgr,
                        (x1, y1, x2, y2),
                        h_min=self.hsv_params["h_min"],
                        h_max=self.hsv_params["h_max"],
                        s_min=self.hsv_params["s_min"],
                        v_min=self.hsv_params.get("v_min", 70),
                    )
                    draw_3296w_overlay(annotated, (x1, y1, x2, y2), cls_name, conf, screw_info)
                    detections_rows.append(
                        {
                            "ID": det_idx,
                            "Class": cls_name,
                            "Confidence": round(conf, 4),
                            "X1_px": x1,
                            "Y1_px": y1,
                            "X2_px": x2,
                            "Y2_px": y2,
                            "Center_X_norm": xc,
                            "Center_Y_norm": yc,
                            "Width_norm": wn,
                            "Height_norm": hn,
                            "Screw_Global_X": screw_info["screw_x"],
                            "Screw_Global_Y": screw_info["screw_y"],
                            "Screw_Local_dX": screw_info["screw_dx"],
                            "Screw_Local_dY": screw_info["screw_dy"],
                            "Radius_px": screw_info["radius_px"],
                            "Screw_Found": bool(screw_info["found"]),
                        }
                    )

            self.finished_detection.emit(
                {
                    "annotated_bgr": annotated,
                    "rows": detections_rows,
                    "raw_boxes": raw_boxes,
                    "latency_ms": round(latency_ms, 2),
                    "fps": round(fps, 1),
                }
            )
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class VideoTrackingWorker(QThread):
    """
    Фоновий потік для покадрової обробки відео моделлю YOLO11x + ByteTrack (Вікно 3)
    та розрахунку середнього часу затримки відвідувачів у зоні інтересу (ROI).
    """

    frame_processed = pyqtSignal(dict)
    video_ended = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(
        self,
        model: YOLO,
        video_path: str,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.50,
        device: str = "cpu",
        parent=None,
    ):
        super().__init__(parent)
        self.model = model
        self.video_path = video_path
        self._lock = threading.Lock()
        self._conf = conf_thresh
        self._iou = iou_thresh
        self._device = device
        self._paused = False
        self._running = True
        self._last_frame: Optional[np.ndarray] = None
        self._last_tracked_items: List[Tuple[int, float, int, int, int, int, bool, float]] = []
        self.analyzer = GalleryDwellAnalyzer(video_fps=25.0)

    def update_params(
        self,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        device: Optional[str] = None,
        ref_mode: Optional[str] = None,
    ) -> None:
        with self._lock:
            if conf is not None:
                self._conf = conf
            if iou is not None:
                self._iou = iou
            if device is not None:
                self._device = device
            if ref_mode is not None:
                self.analyzer.reference_mode = ref_mode

    def set_roi(self, rect: Optional[Tuple[int, int, int, int]]) -> None:
        with self._lock:
            self.analyzer.set_roi(rect)
            if self._paused and self._last_frame is not None:
                self._emit_paused_overlay()

    def clear_roi(self) -> None:
        with self._lock:
            self.analyzer.clear_roi()
            if self._paused and self._last_frame is not None:
                self._emit_paused_overlay()

    def reset_statistics(self) -> None:
        with self._lock:
            self.analyzer.reset_statistics()
            if self._paused and self._last_frame is not None:
                self._emit_paused_overlay()

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def stop_worker(self) -> None:
        with self._lock:
            self._running = False
        self.wait(3000)

    def _render_frame(
        self,
        frame_bgr: np.ndarray,
        tracked_items: List[Tuple[int, float, int, int, int, int, bool, float]],
    ) -> np.ndarray:
        canvas = frame_bgr.copy()

        # Напівпрозорий прямокутник ROI
        if self.analyzer.roi_rect is not None:
            rx1, ry1, rx2, ry2 = self.analyzer.roi_rect
            overlay = canvas.copy()
            cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (0, 220, 255), -1)
            cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (0, 220, 255), 2)
            cv2.putText(
                canvas,
                "ROI (Exhibition Zone)",
                (rx1 + 6, max(22, ry1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )

        # Рамки людей: зелена — всередині ROI, синя — поза ROI
        for tid, conf, x1, y1, x2, y2, inside, dwell_sec in tracked_items:
            color = (0, 215, 0) if inside else (235, 130, 30)  # BGR: зелений або синій
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            # Опорна точка ніг або центру
            px = (x1 + x2) // 2
            py = y2 if self.analyzer.reference_mode == "feet" else (y1 + y2) // 2
            cv2.circle(canvas, (px, py), 4, color, -1)

            label = f"ID #{tid} | {dwell_sec:.1f}s"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.rectangle(canvas, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, max(15, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return canvas

    def _emit_paused_overlay(self) -> None:
        if self._last_frame is None:
            return
        # Перераховуємо прапорець inside для останнього кадру при перемалюванні ROI на паузі
        recomputed = []
        for tid, conf, x1, y1, x2, y2, _, dwell_sec in self._last_tracked_items:
            inside = self.analyzer.is_box_in_roi(x1, y1, x2, y2)
            recomputed.append((tid, conf, x1, y1, x2, y2, inside, dwell_sec))
        rendered = self._render_frame(self._last_frame, recomputed)
        summary = self.analyzer.get_summary_metrics()
        rows = self.analyzer.get_visitor_rows()
        self.frame_processed.emit(
            {
                "annotated_bgr": rendered,
                "summary": summary,
                "rows": rows,
                "latency_ms": 0.0,
                "fps": 0.0,
                "frame_idx": self.analyzer.total_frames,
            }
        )

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.failed.emit(f"Не вдалося відкрити відеофайл: {self.video_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1.0 or fps > 240.0:
            fps = 25.0
        with self._lock:
            self.analyzer.set_fps(fps)

        frame_delay_ms = max(10, int(1000.0 / fps))

        try:
            while True:
                with self._lock:
                    if not self._running:
                        break
                    paused = self._paused
                    conf = self._conf
                    iou = self._iou
                    device = self._device

                if paused:
                    self.msleep(40)
                    continue

                ret, frame = cap.read()
                if not ret:
                    self.video_ended.emit()
                    break

                t0 = time.perf_counter()
                results = self.model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],  # тільки клас person (COCO ID 0)
                    conf=conf,
                    iou=iou,
                    device=device,
                    verbose=False,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                proc_fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0

                res = results[0]
                frame_h, frame_w = frame.shape[:2]
                detections: List[Tuple[int, str, float, int, int, int, int]] = []

                if res.boxes is not None and len(res.boxes) > 0:
                    if res.boxes.id is not None:
                        track_ids = res.boxes.id.int().cpu().tolist()
                    else:
                        track_ids = list(range(1, len(res.boxes) + 1))

                    for tid, box in zip(track_ids, res.boxes):
                        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                        det_conf = float(box.conf[0].cpu().numpy())
                        detections.append((int(tid), "person", det_conf, x1, y1, x2, y2))

                with self._lock:
                    tracked_items = self.analyzer.update_frame(frame_w, frame_h, detections)
                    self._last_frame = frame.copy()
                    self._last_tracked_items = tracked_items
                    rendered = self._render_frame(frame, tracked_items)
                    summary = self.analyzer.get_summary_metrics()
                    rows = self.analyzer.get_visitor_rows()
                    frame_idx = self.analyzer.total_frames

                self.frame_processed.emit(
                    {
                        "annotated_bgr": rendered,
                        "summary": summary,
                        "rows": rows,
                        "latency_ms": round(latency_ms, 2),
                        "fps": round(proc_fps, 1),
                        "frame_idx": frame_idx,
                    }
                )

                # Плавне вирівнювання темпу відтворення, якщо інференс швидший за FPS відео
                elapsed_ms = int((time.perf_counter() - t0) * 1000.0)
                if elapsed_ms < frame_delay_ms:
                    self.msleep(frame_delay_ms - elapsed_ms)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            cap.release()
