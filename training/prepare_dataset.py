"""
Локальний графічний інструмент розмітки зображень у форматі YOLOv11 (PyQt6)
без використання сторонніх сервісів.

Автоматично зчитує фотографії з:
  - get_dataset/raw_dataset/trimmer_resistor  -> клас 0 (trimmer_resistor)
  - get_dataset/raw_dataset/pot_3296w         -> клас 1 (potentiometer_3296w)
  - get_dataset/raw_dataset/background_pcb    -> негативні приклади фону (порожні .txt)

Після розмітки формує готовий датасет:
  - pcb_dataset/train/{images,labels} (80%)
  - pcb_dataset/valid/{images,labels} (20%)
  - pcb_dataset/data.yaml

Запуск із кореня проєкту:
  python training/prepare_dataset.py
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QKeySequence, QMouseEvent, QPainter, QPen, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_NAMES = {
    0: "trimmer_resistor",
    1: "potentiometer_3296w",
}

CLASS_COLORS_BGR = {
    0: (0, 220, 0),      # зелений для підстроювальних резисторів
    1: (255, 165, 0),    # помаранчево-синій для потенціометрів 3296W
}


def imread_unicode(path: Path) -> Optional[np.ndarray]:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix if path.suffix else ".jpg"
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False


class BBoxCanvasLabel(QLabel):
    """Віджет відображення фото з інтерактивним малюванням рамок Bounding Box мишею."""

    box_added = pyqtSignal(tuple)  # (x1, y1, x2, y2) у пікселях оригінального зображення

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(760, 540)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(
            "border: 2px solid #475569; background-color: #0f172a; color: #cbd5e1;"
        )
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._base_bgr: Optional[np.ndarray] = None
        self._boxes: List[dict] = []  # [{"class_id": int, "xyxy": [x1, y1, x2, y2]}, ...]
        self._active_class_id: int = 0

        self._drawing = False
        self._start_pt: Optional[Tuple[int, int]] = None
        self._curr_pt: Optional[Tuple[int, int]] = None

    def set_active_class(self, class_id: int) -> None:
        self._active_class_id = class_id

    def set_image_and_boxes(self, image_bgr: np.ndarray, boxes: List[dict]) -> None:
        self._base_bgr = image_bgr
        self._boxes = boxes
        self._drawing = False
        self._start_pt = None
        self._curr_pt = None
        self.redraw()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._base_bgr is not None:
            self.redraw()

    def _widget_to_img(self, pos: QPoint) -> Optional[Tuple[int, int]]:
        if self._base_bgr is None:
            return None
        img_h, img_w = self._base_bgr.shape[:2]
        lbl_w, lbl_h = self.width(), self.height()
        if img_w <= 0 or img_h <= 0 or lbl_w <= 0 or lbl_h <= 0:
            return None

        scale = min(lbl_w / float(img_w), lbl_h / float(img_h))
        disp_w = img_w * scale
        disp_h = img_h * scale
        off_x = (lbl_w - disp_w) / 2.0
        off_y = (lbl_h - disp_h) / 2.0

        cx = max(off_x, min(off_x + disp_w, float(pos.x())))
        cy = max(off_y, min(off_y + disp_h, float(pos.y())))

        ix = int(round((cx - off_x) / scale))
        iy = int(round((cy - off_y) / scale))
        return max(0, min(img_w - 1, ix)), max(0, min(img_h - 1, iy))

    def redraw(self) -> None:
        if self._base_bgr is None:
            return
        canvas = self._base_bgr.copy()
        h, w = canvas.shape[:2]
        thickness = max(2, int(round(max(w, h) / 360.0)))
        font_scale = max(0.5, max(w, h) / 1100.0)

        for idx, b in enumerate(self._boxes, start=1):
            cid = int(b["class_id"])
            x1, y1, x2, y2 = map(int, b["xyxy"])
            color = CLASS_COLORS_BGR.get(cid, (0, 255, 255))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            lbl = f"#{idx} {CLASS_NAMES.get(cid, str(cid))}"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.rectangle(canvas, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                canvas,
                lbl,
                (x1 + 3, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        # Поточна рамка в процесі перетягування мишею
        if self._drawing and self._start_pt is not None and self._curr_pt is not None:
            x1, y1 = self._start_pt
            x2, y2 = self._curr_pt
            color = CLASS_COLORS_BGR.get(self._active_class_id, (0, 255, 255))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        q_img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        scaled = QPixmap.fromImage(q_img).scaled(
            self.width(),
            self.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._base_bgr is not None:
            pt = self._widget_to_img(event.position().toPoint())
            if pt is not None:
                self._drawing = True
                self._start_pt = pt
                self._curr_pt = pt
                self.redraw()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drawing and self._start_pt is not None:
            pt = self._widget_to_img(event.position().toPoint())
            if pt is not None:
                self._curr_pt = pt
                self.redraw()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drawing:
            self._drawing = False
            pt = self._widget_to_img(event.position().toPoint())
            if pt is not None and self._start_pt is not None:
                x1, y1 = self._start_pt
                x2, y2 = pt
                nx1, nx2 = min(x1, x2), max(x1, x2)
                ny1, ny2 = min(y1, y2), max(y1, y2)
                if (nx2 - nx1) >= 8 and (ny2 - ny1) >= 8:
                    self.box_added.emit((nx1, ny1, nx2, ny2))
            self._start_pt = None
            self._curr_pt = None
            self.redraw()
        super().mouseReleaseEvent(event)


class LocalAnnotatorWindow(QMainWindow):
    def __init__(self, project_root: Path, raw_dir: Path, out_dir: Path):
        super().__init__()
        self.project_root = project_root
        self.raw_dir = raw_dir
        self.out_dir = out_dir
        self.cache_file = self.raw_dir.parent / "annotations_cache.json"

        self.setWindowTitle("Локальна розмітка датасету YOLOv11 — Варіант 21 (НУ «ЛП»)")
        self.resize(1280, 820)

        self.items: List[dict] = []
        self.bg_images: List[Path] = []
        self.annotations: Dict[str, dict] = {}
        self.current_idx: int = 0

        self._load_cache()
        self._scan_raw_dataset()
        self.init_ui()

        if self.items:
            self.load_item(0)

    def _load_cache(self) -> None:
        if self.cache_file.is_file():
            try:
                self.annotations = json.loads(self.cache_file.read_text(encoding="utf-8"))
            except Exception:
                self.annotations = {}

    def _save_cache(self) -> None:
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(
                json.dumps(self.annotations, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _scan_raw_dataset(self) -> None:
        folder_map = [
            ("trimmer_resistor", 0),
            ("pot_3296w", 1),
        ]
        for folder_name, default_cls in folder_map:
            folder_path = self.raw_dir / folder_name
            if not folder_path.is_dir():
                continue
            for p in sorted(folder_path.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    rel_key = p.relative_to(self.raw_dir).as_posix()
                    self.items.append(
                        {
                            "key": rel_key,
                            "path": p,
                            "folder": folder_name,
                            "default_cls": default_cls,
                        }
                    )

        bg_dir = self.raw_dir / "background_pcb"
        if bg_dir.is_dir():
            for p in sorted(bg_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    self.bg_images.append(p)

    def init_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # Ліва панель: полотно розмітки
        left_col = QVBoxLayout()
        self.lbl_header = QLabel("Завантаження списку зображень...")
        self.lbl_header.setStyleSheet("font-size: 14px; font-weight: bold; padding: 4px;")
        left_col.addWidget(self.lbl_header)

        self.canvas = BBoxCanvasLabel(self)
        self.canvas.box_added.connect(self.on_box_added)
        left_col.addWidget(self.canvas, stretch=1)

        main_layout.addLayout(left_col, stretch=4)

        # Права панель: керування класами, навігація та експорт
        right_col = QVBoxLayout()

        # 1. Вибір класу
        cls_group = QGroupBox("1. Активний клас для малювання (клавіші 1 / 2)")
        cls_layout = QVBoxLayout(cls_group)
        self.radio_cls0 = QRadioButton("0: trimmer_resistor (Підстроювальний резистор)")
        self.radio_cls1 = QRadioButton("1: potentiometer_3296w (Потенціометр 3296W)")
        self.radio_cls0.setChecked(True)

        self.cls_btn_group = QButtonGroup(self)
        self.cls_btn_group.addButton(self.radio_cls0, 0)
        self.cls_btn_group.addButton(self.radio_cls1, 1)
        self.cls_btn_group.idClicked.connect(self.on_class_selected)

        cls_layout.addWidget(self.radio_cls0)
        cls_layout.addWidget(self.radio_cls1)
        right_col.addWidget(cls_group)

        # 2. Дії з поточним фото
        edit_group = QGroupBox("2. Редагування рамок поточного кадру")
        edit_layout = QVBoxLayout(edit_group)

        self.btn_undo = QPushButton("Скасувати останню рамку (Z)")
        self.btn_undo.clicked.connect(self.undo_last_box)

        self.btn_clear = QPushButton("Очистити всі рамки на кадрі (C)")
        self.btn_clear.clicked.connect(self.clear_current_boxes)

        self.btn_skip = QPushButton("Пропустити браковане фото (S)")
        self.btn_skip.clicked.connect(self.toggle_skip_current)

        edit_layout.addWidget(self.btn_undo)
        edit_layout.addWidget(self.btn_clear)
        edit_layout.addWidget(self.btn_skip)
        right_col.addWidget(edit_group)

        # 3. Навігація
        nav_group = QGroupBox("3. Навігація по фотографіях")
        nav_layout = QVBoxLayout(nav_group)
        nav_btns = QHBoxLayout()

        self.btn_prev = QPushButton("← Попереднє (A)")
        self.btn_prev.clicked.connect(self.prev_item)

        self.btn_next = QPushButton("Наступне (D / Space) →")
        self.btn_next.clicked.connect(self.next_item)

        nav_btns.addWidget(self.btn_prev)
        nav_btns.addWidget(self.btn_next)
        nav_layout.addLayout(nav_btns)
        right_col.addWidget(nav_group)

        # 4. Статистика прогресу
        stats_group = QGroupBox("4. Прогрес підготовки датасету")
        stats_layout = QVBoxLayout(stats_group)
        self.lbl_stats = QLabel("")
        self.lbl_stats.setWordWrap(True)
        self.lbl_stats.setStyleSheet("font-size: 12.5px; line-height: 1.4;")
        stats_layout.addWidget(self.lbl_stats)
        right_col.addWidget(stats_group)

        right_col.addStretch(1)

        # 5. Кнопка фінальної збірки датасету
        self.btn_export = QPushButton("Зібрати датасет YOLOv11\n(pcb_dataset/data.yaml)")
        self.btn_export.setStyleSheet(
            "background-color: #16a34a; color: white; font-size: 14px; "
            "font-weight: bold; padding: 14px; border-radius: 6px;"
        )
        self.btn_export.clicked.connect(self.build_yolo_dataset)
        right_col.addWidget(self.btn_export)

        main_layout.addLayout(right_col, stretch=2)

        # Гарячі клавіші
        QShortcut(QKeySequence("1"), self).activated.connect(lambda: self.select_class_id(0))
        QShortcut(QKeySequence("2"), self).activated.connect(lambda: self.select_class_id(1))
        QShortcut(QKeySequence("Z"), self).activated.connect(self.undo_last_box)
        QShortcut(QKeySequence("Ctrl+Z"), self).activated.connect(self.undo_last_box)
        QShortcut(QKeySequence("C"), self).activated.connect(self.clear_current_boxes)
        QShortcut(QKeySequence("S"), self).activated.connect(self.toggle_skip_current)
        QShortcut(QKeySequence("A"), self).activated.connect(self.prev_item)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self).activated.connect(self.prev_item)
        QShortcut(QKeySequence("D"), self).activated.connect(self.next_item)
        QShortcut(QKeySequence(Qt.Key.Key_Right), self).activated.connect(self.next_item)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self).activated.connect(self.next_item)

    def select_class_id(self, cid: int) -> None:
        if cid == 0:
            self.radio_cls0.setChecked(True)
        else:
            self.radio_cls1.setChecked(True)
        self.canvas.set_active_class(cid)

    def on_class_selected(self, cid: int) -> None:
        self.canvas.set_active_class(cid)

    def _get_record(self, key: str) -> dict:
        if key not in self.annotations:
            self.annotations[key] = {"boxes": [], "skipped": False}
        return self.annotations[key]

    def load_item(self, index: int) -> None:
        if not self.items:
            return
        self.current_idx = max(0, min(len(self.items) - 1, index))
        item = self.items[self.current_idx]
        rec = self._get_record(item["key"])

        # Автоматично підставляємо клас відповідно до папки (trimmer_resistor -> 0, pot_3296w -> 1)
        self.select_class_id(item["default_cls"])

        img = imread_unicode(item["path"])
        if img is None:
            self.lbl_header.setText(f"[ПОМИЛКА ЧИТАННЯ] {item['key']}")
            return

        status_suffix = " [ПРОПУЩЕНО]" if rec.get("skipped") else f" (рамок: {len(rec['boxes'])})"
        self.lbl_header.setText(
            f"Кадр {self.current_idx + 1} / {len(self.items)} — {item['key']}{status_suffix}"
        )
        self.canvas.set_image_and_boxes(img, rec["boxes"])
        self.update_stats_label()

    def on_box_added(self, xyxy: tuple) -> None:
        if not self.items:
            return
        item = self.items[self.current_idx]
        rec = self._get_record(item["key"])
        rec["skipped"] = False
        cid = self.cls_btn_group.checkedId()
        rec["boxes"].append({"class_id": cid, "xyxy": list(xyxy)})
        self._save_cache()
        self.load_item(self.current_idx)

    def undo_last_box(self) -> None:
        if not self.items:
            return
        item = self.items[self.current_idx]
        rec = self._get_record(item["key"])
        if rec["boxes"]:
            rec["boxes"].pop()
            self._save_cache()
            self.load_item(self.current_idx)

    def clear_current_boxes(self) -> None:
        if not self.items:
            return
        item = self.items[self.current_idx]
        rec = self._get_record(item["key"])
        rec["boxes"] = []
        self._save_cache()
        self.load_item(self.current_idx)

    def toggle_skip_current(self) -> None:
        if not self.items:
            return
        item = self.items[self.current_idx]
        rec = self._get_record(item["key"])
        rec["skipped"] = not rec.get("skipped", False)
        self._save_cache()
        if rec["skipped"] and self.current_idx + 1 < len(self.items):
            self.load_item(self.current_idx + 1)
        else:
            self.load_item(self.current_idx)

    def prev_item(self) -> None:
        if self.current_idx > 0:
            self.load_item(self.current_idx - 1)

    def next_item(self) -> None:
        if self.current_idx + 1 < len(self.items):
            self.load_item(self.current_idx + 1)
        else:
            QMessageBox.information(
                self,
                "Кінець списку",
                "Ви дійшли до останнього фото! Натисніть зелену кнопку «Зібрати датасет YOLOv11».",
            )

    def update_stats_label(self) -> None:
        annotated_imgs = 0
        skipped_imgs = 0
        boxes_cls0 = 0
        boxes_cls1 = 0

        for item in self.items:
            rec = self.annotations.get(item["key"], {"boxes": [], "skipped": False})
            if rec.get("skipped"):
                skipped_imgs += 1
            elif rec["boxes"]:
                annotated_imgs += 1
                for b in rec["boxes"]:
                    if int(b["class_id"]) == 0:
                        boxes_cls0 += 1
                    else:
                        boxes_cls1 += 1

        self.lbl_stats.setText(
            f"• Усього фото деталей: {len(self.items)}\n"
            f"• Розмічено фото: {annotated_imgs} (пропущено: {skipped_imgs})\n"
            f"• Рамок trimmer_resistor (0): {boxes_cls0}\n"
            f"• Рамок potentiometer_3296w (1): {boxes_cls1}\n"
            f"• Фонових плат (background_pcb): {len(self.bg_images)} (додадуться автоматично)"
        )

    def build_yolo_dataset(self) -> None:
        # Збираємо всі розмічені кадри по категоріях
        grouped: Dict[str, List[Tuple[Path, List[dict]]]] = {
            "trimmer_resistor": [],
            "pot_3296w": [],
            "background_pcb": [(p, []) for p in self.bg_images],
        }

        for item in self.items:
            rec = self.annotations.get(item["key"], {"boxes": [], "skipped": False})
            if rec.get("skipped") or not rec["boxes"]:
                continue
            grouped[item["folder"]].append((item["path"], rec["boxes"]))

        total_positive = len(grouped["trimmer_resistor"]) + len(grouped["pot_3296w"])
        if total_positive == 0:
            QMessageBox.warning(
                self,
                "Немає розмічених кадрів",
                "Ви ще не обвели жодної деталі! Намалюйте рамки мишею хоча б на кількох фото.",
            )
            return

        # Очищаємо та створюємо структуру pcb_dataset/{train,valid}/{images,labels}
        if self.out_dir.exists():
            shutil.rmtree(self.out_dir)

        for split in ("train", "valid"):
            (self.out_dir / split / "images").mkdir(parents=True, exist_ok=True)
            (self.out_dir / split / "labels").mkdir(parents=True, exist_ok=True)

        rng = random.Random(21)
        counts = {"train": 0, "valid": 0}

        for category, samples in grouped.items():
            if not samples:
                continue
            samples_copy = list(samples)
            rng.shuffle(samples_copy)

            # 80% train / 20% valid (мінімум 1 у valid, якщо зразків >= 2)
            if len(samples_copy) >= 2:
                n_val = max(1, int(round(len(samples_copy) * 0.20)))
            else:
                n_val = 0

            val_set = samples_copy[:n_val]
            train_set = samples_copy[n_val:]

            for split_name, split_samples in (("train", train_set), ("valid", val_set)):
                for idx, (img_path, boxes) in enumerate(split_samples):
                    img = imread_unicode(img_path)
                    if img is None:
                        continue
                    h, w = img.shape[:2]
                    stem = f"{category}_{split_name}_{idx:03d}"
                    out_img = self.out_dir / split_name / "images" / f"{stem}.jpg"
                    out_lbl = self.out_dir / split_name / "labels" / f"{stem}.txt"

                    imwrite_unicode(out_img, img)
                    lines = []
                    for b in boxes:
                        cid = int(b["class_id"])
                        x1, y1, x2, y2 = map(float, b["xyxy"])
                        xc = max(0.0, min(1.0, (x1 + x2) / (2.0 * w)))
                        yc = max(0.0, min(1.0, (y1 + y2) / (2.0 * h)))
                        wn = max(0.0, min(1.0, (x2 - x1) / float(w)))
                        hn = max(0.0, min(1.0, (y2 - y1) / float(h)))
                        lines.append(f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

                    out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                    counts[split_name] += 1

        data_yaml_path = self.out_dir / "data.yaml"
        yaml_content = (
            f"path: {self.out_dir.resolve().as_posix()}\n"
            "train: train/images\n"
            "val: valid/images\n\n"
            "nc: 2\n"
            "names:\n"
            "  0: trimmer_resistor\n"
            "  1: potentiometer_3296w\n"
        )
        data_yaml_path.write_text(yaml_content, encoding="utf-8")

        QMessageBox.information(
            self,
            "Датасет YOLOv11 готовий!",
            f"Датасет успішно сформовано у:\n{self.out_dir}\n\n"
            f"• Train зображень: {counts['train']}\n"
            f"• Valid зображень: {counts['valid']}\n"
            f"• Конфігурація: {data_yaml_path.name}\n\n"
            "Тепер закрийте це вікно та запустіть навчання:\n"
            "python training/train_yolo11s.py --data pcb_dataset/data.yaml --device cpu --name yolo11s_pcb_v21",
        )


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Локальний інструмент розмітки YOLOv11")
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=str(project_root / "get_dataset" / "raw_dataset"),
        help="Шлях до папки raw_dataset із підпапками класів",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(project_root / "pcb_dataset"),
        help="Вихідна папка сформованого датасету YOLOv11",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Не знайдено директорію з сирими фото: {raw_dir}")

    app = QApplication(sys.argv)
    win = LocalAnnotatorWindow(project_root=project_root, raw_dir=raw_dir, out_dir=out_dir)
    if not win.items:
        QMessageBox.critical(
            None,
            "Фото не знайдено",
            f"У папках {raw_dir}/trimmer_resistor та {raw_dir}/pot_3296w не знайдено зображень.",
        )
        sys.exit(1)

    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
