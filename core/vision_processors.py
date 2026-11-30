"""
Модуль інженерної обробки областей інтересу (ROI) за допомогою OpenCV:
  1. Вікно 1: Локалізація регулювального шліца підстроювального резистора всередині Bbox.
  2. Вікно 2: Локалізація латунного регулювального гвинта потенціометра 3296W у просторі HSV.
"""

import math
from typing import Dict, Tuple

import cv2
import numpy as np


def analyze_trimmer_slot(
    image_bgr: np.ndarray, bbox: Tuple[int, int, int, int]
) -> Dict[str, object]:
    """
    Алгоритм локалізації регулювального шліца всередині Bbox підстроювального резистора:
      1. Вирізання ROI за координатами [x1, y1, x2, y2].
      2. Переведення у відтінки сірого, вирівнювання контрасту CLAHE та гаусове розмиття.
      3. Виділення центральної зони ротора (відсікання 18% периметра корпусу),
         комбінована бінаризація Оцу / адаптивний поріг та морфологічне закриття.
      4. Визначення контуру шліца (minAreaRect + моменти) або ліній (HoughLinesP),
         розрахунок локальних (slot_dx, slot_dy), глобальних (slot_x, slot_y) координат
         та кута орієнтації шліца в градусах.
    """
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img_w, int(x2)), min(img_h, int(y2))

    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    roi = image_bgr[y1:y2, x1:x2]

    if roi.size == 0 or box_w < 12 or box_h < 12:
        dx, dy = box_w // 2, box_h // 2
        return {
            "found": False,
            "slot_x": x1 + dx,
            "slot_y": y1 + dy,
            "slot_dx": dx,
            "slot_dy": dy,
            "angle_deg": 0.0,
            "axis_line": None,
        }

    # Крок 2: Відтінки сірого + CLAHE + гаусове розмиття проти відблисків
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    k_blur = 5 if min(box_w, box_h) >= 45 else 3
    blurred = cv2.GaussianBlur(enhanced, (k_blur, k_blur), 0)

    # Крок 3: Фокус на центральній області ротора (відсікаємо 18% периметра корпусу)
    margin_x = int(round(box_w * 0.18))
    margin_y = int(round(box_h * 0.18))
    inner = blurred[
        margin_y : max(margin_y + 4, box_h - margin_y),
        margin_x : max(margin_x + 4, box_w - margin_x),
    ]
    ih, iw = inner.shape[:2]

    # Комбінація глобального порогу Оцу та локального адаптивного порогу для темного паза
    _, mask_otsu = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    block_sz = max(11, (min(iw, ih) // 3) | 1)
    mask_adapt = cv2.adaptiveThreshold(
        inner,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_sz,
        6,
    )
    slot_mask = cv2.bitwise_and(mask_otsu, mask_adapt)
    if cv2.countNonZero(slot_mask) < 10:
        slot_mask = mask_otsu

    # Морфологічне закриття для об'єднання фрагментів хрестоподібного або прямого шліца
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    slot_mask = cv2.morphologyEx(slot_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    slot_mask = cv2.morphologyEx(slot_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Крок 4: Пошук контуру шліца та розрахунок центру й кута орієнтації
    contours, _ = cv2.findContours(slot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    icx, icy = iw / 2.0, ih / 2.0
    max_allowed_area = iw * ih * 0.75

    best_cnt = None
    best_score = -1.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 10 or area > max_allowed_area:
            continue
        moments = cv2.moments(cnt)
        if moments["m00"] <= 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        dist_center = math.hypot(cx - icx, cy - icy) + 1.0
        # Пріоритет контурам з достатньою площею, розташованим близько до центру ротора
        score = area / (dist_center ** 1.35)
        if score > best_score:
            best_score = score
            best_cnt = cnt

    if best_cnt is None:
        dx, dy = box_w // 2, box_h // 2
        return {
            "found": False,
            "slot_x": x1 + dx,
            "slot_y": y1 + dy,
            "slot_dx": dx,
            "slot_dy": dy,
            "angle_deg": 0.0,
            "axis_line": None,
        }

    moments = cv2.moments(best_cnt)
    slot_dx = int(round(moments["m10"] / moments["m00"])) + margin_x
    slot_dy = int(round(moments["m01"] / moments["m00"])) + margin_y
    slot_dx = max(0, min(box_w - 1, slot_dx))
    slot_dy = max(0, min(box_h - 1, slot_dy))

    # Визначення кута нахилу шліца через HoughLinesP або minAreaRect
    angle_deg = None
    lines = cv2.HoughLinesP(
        slot_mask,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(8, min(iw, ih) // 4),
        minLineLength=max(8, int(min(iw, ih) * 0.30)),
        maxLineGap=4,
    )
    if lines is not None and len(lines) > 0:
        longest = max(
            lines[:, 0, :],
            key=lambda ln: math.hypot(ln[2] - ln[0], ln[3] - ln[1]),
        )
        lx1, ly1, lx2, ly2 = longest
        angle_deg = math.degrees(math.atan2(ly2 - ly1, lx2 - lx1)) % 180.0
    else:
        (_, _), (rw_rect, rh_rect), rect_angle = cv2.minAreaRect(best_cnt)
        if rw_rect < rh_rect:
            rect_angle += 90.0
        angle_deg = rect_angle % 180.0

    # Обчислення кінцевих точок осі шліца для візуалізації
    rad = math.radians(angle_deg)
    half_axis = max(8, int(min(box_w, box_h) * 0.24))
    gx, gy = x1 + slot_dx, y1 + slot_dy
    ax1 = int(round(gx - math.cos(rad) * half_axis))
    ay1 = int(round(gy - math.sin(rad) * half_axis))
    ax2 = int(round(gx + math.cos(rad) * half_axis))
    ay2 = int(round(gy + math.sin(rad) * half_axis))

    return {
        "found": True,
        "slot_x": gx,
        "slot_y": gy,
        "slot_dx": slot_dx,
        "slot_dy": slot_dy,
        "angle_deg": round(float(angle_deg), 1),
        "axis_line": (ax1, ay1, ax2, ay2),
    }


def draw_trimmer_overlay(
    canvas: np.ndarray,
    bbox: Tuple[int, int, int, int],
    class_name: str,
    confidence: float,
    slot_info: Dict[str, object],
) -> None:
    """Візуалізація Bbox резистора, перехрестя в центрі шліца, осі та підпису координат."""
    x1, y1, x2, y2 = bbox
    box_color = (0, 220, 0)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)

    header = f"{class_name}: {confidence:.2f}"
    (tw, th), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(canvas, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), box_color, -1)
    cv2.putText(
        canvas,
        header,
        (x1 + 3, max(14, y1 - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    sx, sy = int(slot_info["slot_x"]), int(slot_info["slot_y"])
    if slot_info["found"] and slot_info["axis_line"] is not None:
        ax1, ay1, ax2, ay2 = slot_info["axis_line"]
        cv2.line(canvas, (ax1, ay1), (ax2, ay2), (0, 255, 255), 2, cv2.LINE_AA)

    # Перехрестя в центрі шліца
    cv2.drawMarker(
        canvas,
        (sx, sy),
        (0, 0, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=16,
        thickness=2,
        line_type=cv2.LINE_AA,
    )
    coord_label = f"Slot({sx},{sy}) {slot_info['angle_deg']:.0f}deg"
    cv2.putText(
        canvas,
        coord_label,
        (sx + 8, sy - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )


def analyze_3296w_brass_screw(
    image_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    h_min: int = 15,
    h_max: int = 38,
    s_min: int = 70,
    v_min: int = 70,
) -> Dict[str, object]:
    """
    Алгоритм локалізації латунного регулювального гвинта потенціометра 3296W:
      1. Вирізання ROI за координатами [x1, y1, x2, y2].
      2. Конвертація у HSV та сегментація жовто-золотистого відтінку латуні
         за заданими межами H_min..H_max, S_min..255, V_min..255.
      3. Морфологічне відкриття/закриття для очищення маски, фільтрація контурів
         за відносною площею та округлістю (circularity + minEnclosingCircle).
      4. Обчислення глобальних (screw_x, screw_y), локальних (screw_dx, screw_dy)
         координат центру гвинта та його радіуса у пікселях.
    """
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img_w, int(x2)), min(img_h, int(y2))

    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    bbox_area = float(box_w * box_h)
    roi = image_bgr[y1:y2, x1:x2]

    if roi.size == 0 or box_w < 12 or box_h < 12:
        dx, dy = box_w // 2, box_h // 2
        return {
            "found": False,
            "screw_x": x1 + dx,
            "screw_y": y1 + dy,
            "screw_dx": dx,
            "screw_dy": dy,
            "radius_px": 0,
            "circularity": 0.0,
        }

    # Крок 2: Сегментація латуні у просторі HSV
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    low_h = min(int(h_min), int(h_max))
    high_h = max(int(h_min), int(h_max))
    lower_brass = np.array([low_h, int(s_min), int(v_min)], dtype=np.uint8)
    upper_brass = np.array([high_h, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_brass, upper_brass)

    # Крок 3: Морфологічне очищення маски
    k_size = 5 if min(box_w, box_h) >= 80 else 3
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(12.0, bbox_area * 0.004)
    max_area = bbox_area * 0.35

    best_candidate = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        perimeter = cv2.arcLength(cnt, True)
        if perimeter <= 0:
            continue
        circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
        if circularity < 0.35:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        circle_area = math.pi * (radius ** 2)
        fill_ratio = area / circle_area if circle_area > 0 else 0.0

        # Комбінований критерій: округлість + заповнення описаного кола + масштаб
        score = circularity * 0.6 + fill_ratio * 0.4
        if score > best_score:
            best_score = score
            best_candidate = (cx, cy, radius, circularity)

    if best_candidate is None:
        dx, dy = box_w // 2, box_h // 2
        return {
            "found": False,
            "screw_x": x1 + dx,
            "screw_y": y1 + dy,
            "screw_dx": dx,
            "screw_dy": dy,
            "radius_px": 0,
            "circularity": 0.0,
        }

    cx, cy, radius, circularity = best_candidate
    screw_dx = max(0, min(box_w - 1, int(round(cx))))
    screw_dy = max(0, min(box_h - 1, int(round(cy))))
    rad_px = max(2, int(round(radius)))

    return {
        "found": True,
        "screw_x": x1 + screw_dx,
        "screw_y": y1 + screw_dy,
        "screw_dx": screw_dx,
        "screw_dy": screw_dy,
        "radius_px": rad_px,
        "circularity": round(float(circularity), 3),
    }


def draw_3296w_overlay(
    canvas: np.ndarray,
    bbox: Tuple[int, int, int, int],
    class_name: str,
    confidence: float,
    screw_info: Dict[str, object],
) -> None:
    """Візуалізація Bbox потенціометра 3296W, кола латунного гвинта, центру та координат."""
    x1, y1, x2, y2 = bbox
    box_color = (255, 165, 0)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)

    header = f"{class_name}: {confidence:.2f}"
    (tw, th), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(canvas, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), box_color, -1)
    cv2.putText(
        canvas,
        header,
        (x1 + 3, max(14, y1 - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    gx, gy = int(screw_info["screw_x"]), int(screw_info["screw_y"])
    rad = int(screw_info["radius_px"])
    if screw_info["found"] and rad > 0:
        cv2.circle(canvas, (gx, gy), rad, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(
            canvas,
            (gx, gy),
            (0, 0, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=12,
            thickness=2,
            line_type=cv2.LINE_AA,
        )
        lbl = f"Screw({gx},{gy}) r={rad}px"
        cv2.putText(
            canvas,
            lbl,
            (gx + rad + 4, gy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            canvas,
            "Screw: not found",
            (x1 + 4, y2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
