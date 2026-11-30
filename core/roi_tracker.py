"""
Модуль обчислення часу затримки (Dwell Time) відвідувачів у зоні інтересу (ROI)
на основі послідовних кадрів відео та унікальних ідентифікаторів ByteTrack (YOLO11x).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from core.io_utils import xyxy_to_norm


@dataclass
class VisitorRecord:
    track_id: int
    class_name: str = "person"
    last_conf: float = 0.0
    last_xyxy: Tuple[int, int, int, int] = (0, 0, 0, 0)
    last_xywhn: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    frames_in_roi: int = 0
    currently_inside: bool = False


class GalleryDwellAnalyzer:
    """
    Накопичує статистику перебування кожного унікального відвідувача (Track ID)
    у прямокутній зоні інтересу ROI = (rx1, ry1, rx2, ry2) у пікселях кадру.
    """

    def __init__(self, video_fps: float = 25.0):
        self.video_fps: float = video_fps if video_fps > 0 else 25.0
        self.roi_rect: Optional[Tuple[int, int, int, int]] = None
        self.reference_mode: str = "feet"  # "feet" -> ((x1+x2)/2, y2) | "center" -> ((x1+x2)/2, (y1+y2)/2)
        self.visitors: Dict[int, VisitorRecord] = {}
        self.total_frames: int = 0

    def set_fps(self, fps: float) -> None:
        self.video_fps = fps if fps > 0 else 25.0

    def set_roi(self, rect: Optional[Tuple[int, int, int, int]]) -> None:
        if rect is None:
            self.roi_rect = None
            return
        x1, y1, x2, y2 = rect
        nx1, nx2 = min(x1, x2), max(x1, x2)
        ny1, ny2 = min(y1, y2), max(y1, y2)
        if (nx2 - nx1) >= 5 and (ny2 - ny1) >= 5:
            self.roi_rect = (int(nx1), int(ny1), int(nx2), int(ny2))
        else:
            self.roi_rect = None

    def clear_roi(self) -> None:
        self.roi_rect = None
        for rec in self.visitors.values():
            rec.currently_inside = False

    def reset_statistics(self) -> None:
        self.visitors.clear()
        self.total_frames = 0

    def is_box_in_roi(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        """Перевіряє потрапляння опорної точки людини всередину активної ROI."""
        if self.roi_rect is None:
            return False
        rx1, ry1, rx2, ry2 = self.roi_rect
        px = (x1 + x2) / 2.0
        py = float(y2) if self.reference_mode == "feet" else (y1 + y2) / 2.0
        return (rx1 <= px <= rx2) and (ry1 <= py <= ry2)

    def update_frame(
        self,
        frame_w: int,
        frame_h: int,
        detections: List[Tuple[int, str, float, int, int, int, int]],
    ) -> List[Tuple[int, float, int, int, int, int, bool, float]]:
        """
        Оновлює стан треків за поточний кадр.
        detections: список (track_id, class_name, conf, x1, y1, x2, y2).
        Повертає список для рендерингу:
          (track_id, conf, x1, y1, x2, y2, is_inside_roi, dwell_time_sec).
        """
        self.total_frames += 1

        for rec in self.visitors.values():
            rec.currently_inside = False

        annotated_items = []
        for tid, cls_name, conf, x1, y1, x2, y2 in detections:
            inside = self.is_box_in_roi(x1, y1, x2, y2)
            norm_coords = xyxy_to_norm(x1, y1, x2, y2, frame_w, frame_h)

            if inside:
                rec = self.visitors.get(tid)
                if rec is None:
                    rec = VisitorRecord(track_id=tid, class_name=cls_name)
                    self.visitors[tid] = rec
                rec.frames_in_roi += 1
                rec.currently_inside = True
                rec.last_conf = conf
                rec.last_xyxy = (x1, y1, x2, y2)
                rec.last_xywhn = norm_coords
                dwell_sec = rec.frames_in_roi / self.video_fps
            else:
                rec = self.visitors.get(tid)
                if rec is not None:
                    rec.last_conf = conf
                    rec.last_xyxy = (x1, y1, x2, y2)
                    rec.last_xywhn = norm_coords
                    dwell_sec = rec.frames_in_roi / self.video_fps
                else:
                    dwell_sec = 0.0

            annotated_items.append((tid, conf, x1, y1, x2, y2, inside, dwell_sec))

        return annotated_items

    def get_summary_metrics(self) -> Dict[str, float]:
        """Повертає поточну кількість людей у ROI, всього унікальних відвідувачів та середній час."""
        current_inside = sum(1 for r in self.visitors.values() if r.currently_inside)
        unique_total = len(self.visitors)
        if unique_total > 0:
            avg_dwell = sum(r.frames_in_roi / self.video_fps for r in self.visitors.values()) / unique_total
        else:
            avg_dwell = 0.0

        return {
            "current_in_roi": current_inside,
            "unique_visitors_roi": unique_total,
            "avg_dwell_sec": round(avg_dwell, 2),
        }

    def get_visitor_rows(self) -> List[Dict[str, object]]:
        """Формує рядки для таблиці та CSV-експорту по всіх унікальних відвідувачах ROI."""
        rows = []
        for tid in sorted(self.visitors.keys()):
            rec = self.visitors[tid]
            dwell_sec = round(rec.frames_in_roi / self.video_fps, 2)
            rows.append(
                {
                    "Track_ID": rec.track_id,
                    "Class": rec.class_name,
                    "Confidence": round(rec.last_conf, 4),
                    "X1_px": rec.last_xyxy[0],
                    "Y1_px": rec.last_xyxy[1],
                    "X2_px": rec.last_xyxy[2],
                    "Y2_px": rec.last_xyxy[3],
                    "Center_X_norm": rec.last_xywhn[0],
                    "Center_Y_norm": rec.last_xywhn[1],
                    "Width_norm": rec.last_xywhn[2],
                    "Height_norm": rec.last_xywhn[3],
                    "Frames_in_ROI": rec.frames_in_roi,
                    "Dwell_Time_sec": dwell_sec,
                    "Status": "У зоні ROI" if rec.currently_inside else "Вийшов із ROI",
                }
            )
        return rows
