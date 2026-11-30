"""
Утиліти безпечного зчитування та запису зображень із підтримкою кириличних шляхів,
а також перетворення координат Bounding Box (абсолютні <-> нормовані).
"""

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def imread_unicode(file_path: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """Зчитує зображення через буфер NumPy, коректно обробляючи кирилицю в шляху."""
    try:
        raw_bytes = np.fromfile(file_path, dtype=np.uint8)
        if raw_bytes.size == 0:
            return None
        return cv2.imdecode(raw_bytes, flags)
    except Exception:
        return None


def imwrite_unicode(file_path: str, image: np.ndarray) -> bool:
    """Зберігає зображення у файл із підтримкою кириличних символів у шляху."""
    try:
        path_obj = Path(file_path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        ext = path_obj.suffix if path_obj.suffix else ".jpg"
        success, buffer = cv2.imencode(ext, image)
        if not success:
            return False
        buffer.tofile(str(path_obj))
        return True
    except Exception:
        return False


def xyxy_to_norm(
    x1: float, y1: float, x2: float, y2: float, frame_w: int, frame_h: int
) -> Tuple[float, float, float, float]:
    """
    Перетворює абсолютні піксельні координати [x1, y1, x2, y2]
    у нормовані координати центру та габаритів (xc, yc, w, h) згідно з формулою (2).
    """
    if frame_w <= 0 or frame_h <= 0:
        return 0.0, 0.0, 0.0, 0.0
    xc = (x1 + x2) / (2.0 * frame_w)
    yc = (y1 + y2) / (2.0 * frame_h)
    w = (x2 - x1) / float(frame_w)
    h = (y2 - y1) / float(frame_h)
    return round(xc, 4), round(yc, 4), round(w, 4), round(h, 4)
