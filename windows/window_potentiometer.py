"""
Вікно 2: «Потенціометри 3296W — локалізація латунного гвинта (YOLO11s)»
- Модель: донавчена YOLO11s (Conf=0.35, NMS IoU=0.45)
- Інженерне завдання: сегментація латунного гвинта у просторі HSV із регулюванням
  параметрів H_min, H_max, S_min, обчислення глобальних та локальних координат і радіуса.
"""

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.device_utils import get_available_devices, resolve_device
from core.io_utils import imread_unicode
from core.workers import ImageDetectionWorker, ModelLoadWorker
from widgets.mpl_canvas import AnalyticsChartCanvas


class Potentiometer3296WWindow(QMainWindow):
    def __init__(self, default_device: str = "cpu", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Вікно 2: Потенціометри 3296W — локалізація латунного гвинта (YOLO11s)")
        self.resize(1460, 880)

        self.root_dir = Path(__file__).resolve().parent.parent
        self.device = resolve_device(default_device)
        self.conf_threshold = 0.35
        self.iou_threshold = 0.45

        # Діапазон HSV для латунного гвинта за замовчуванням
        self.h_min = 15
        self.h_max = 38
        self.s_min = 70
        self.v_min = 70

        self.model = None
        self.model_name_str = "Не завантажено"
        self.current_image: Optional[np.ndarray] = None
        self.last_rows: List[Dict[str, object]] = []

        self._load_worker: Optional[ModelLoadWorker] = None
        self._det_worker: Optional[ImageDetectionWorker] = None
        self._pending_rerun = False

        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.timeout.connect(self.trigger_detection)

        self.init_ui()

    def init_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # --- ЛІВА ПАНЕЛЬ ---
        left_panel = QVBoxLayout()

        files_group = QGroupBox("1. Модель YOLO11s та вхідне зображення")
        files_layout = QVBoxLayout(files_group)

        model_row = QHBoxLayout()
        self.btn_load_weights = QPushButton("Обрати ваги YOLO11s (.pt)")
        self.btn_load_weights.clicked.connect(self.select_weights_file)
        self.lbl_model_status = QLabel(
            "Модель: не завантажено (оберіть донавчений файл YOLO11s .pt)"
        )
        self.lbl_model_status.setStyleSheet("color: #f59e0b; font-weight: bold;")
        model_row.addWidget(self.btn_load_weights)
        model_row.addWidget(self.lbl_model_status, stretch=1)

        img_row = QHBoxLayout()
        self.btn_load_image = QPushButton("Завантажити реальне фото")
        self.btn_load_image.clicked.connect(self.select_image_file)
        img_row.addWidget(self.btn_load_image)

        img_row.addWidget(QLabel("Пристрій:"))
        self.combo_device = QComboBox()
        self.combo_device.addItems(get_available_devices())
        self.combo_device.setCurrentText(self.device)
        self.combo_device.currentTextChanged.connect(self.on_device_changed)
        img_row.addWidget(self.combo_device)

        files_layout.addLayout(model_row)
        files_layout.addLayout(img_row)
        left_panel.addWidget(files_group)

        self.lbl_canvas = QLabel(
            "1. Натисніть «Обрати ваги YOLO11s (.pt)» та завантажте донавчену модель.\n"
            "2. Натисніть «Завантажити реальне фото» потенціометрів 3296W."
        )
        self.lbl_canvas.setMinimumSize(640, 420)
        self.lbl_canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_canvas.setStyleSheet(
            "border: 2px solid #475569; background-color: #0f172a; color: #cbd5e1; font-size: 13px;"
        )
        left_panel.addWidget(self.lbl_canvas, stretch=1)

        # Пороги YOLO + Налаштування HSV для латуні
        ctrl_group = QGroupBox("2. Пороги YOLO11s та HSV-сегментація латунного гвинта")
        ctrl_layout = QVBoxLayout(ctrl_group)

        yolo_sliders = QHBoxLayout()
        col_conf = QVBoxLayout()
        self.lbl_conf = QLabel(f"Confidence: {self.conf_threshold:.2f}")
        self.slider_conf = QSlider(Qt.Orientation.Horizontal)
        self.slider_conf.setRange(5, 95)
        self.slider_conf.setValue(int(self.conf_threshold * 100))
        self.slider_conf.valueChanged.connect(self.on_conf_changed)
        col_conf.addWidget(self.lbl_conf)
        col_conf.addWidget(self.slider_conf)

        col_iou = QVBoxLayout()
        self.lbl_iou = QLabel(f"NMS IoU: {self.iou_threshold:.2f}")
        self.slider_iou = QSlider(Qt.Orientation.Horizontal)
        self.slider_iou.setRange(10, 90)
        self.slider_iou.setValue(int(self.iou_threshold * 100))
        self.slider_iou.valueChanged.connect(self.on_iou_changed)
        col_iou.addWidget(self.lbl_iou)
        col_iou.addWidget(self.slider_iou)

        yolo_sliders.addLayout(col_conf)
        yolo_sliders.addLayout(col_iou)
        ctrl_layout.addLayout(yolo_sliders)

        # Слайдери H_min, H_max, S_min
        hsv_row = QHBoxLayout()

        col_hmin = QVBoxLayout()
        self.lbl_hmin = QLabel(f"H_min (латунь): {self.h_min}")
        self.slider_hmin = QSlider(Qt.Orientation.Horizontal)
        self.slider_hmin.setRange(0, 60)
        self.slider_hmin.setValue(self.h_min)
        self.slider_hmin.valueChanged.connect(self.on_hsv_changed)
        col_hmin.addWidget(self.lbl_hmin)
        col_hmin.addWidget(self.slider_hmin)

        col_hmax = QVBoxLayout()
        self.lbl_hmax = QLabel(f"H_max (латунь): {self.h_max}")
        self.slider_hmax = QSlider(Qt.Orientation.Horizontal)
        self.slider_hmax.setRange(10, 80)
        self.slider_hmax.setValue(self.h_max)
        self.slider_hmax.valueChanged.connect(self.on_hsv_changed)
        col_hmax.addWidget(self.lbl_hmax)
        col_hmax.addWidget(self.slider_hmax)

        col_smin = QVBoxLayout()
        self.lbl_smin = QLabel(f"S_min (насиченість): {self.s_min}")
        self.slider_smin = QSlider(Qt.Orientation.Horizontal)
        self.slider_smin.setRange(15, 220)
        self.slider_smin.setValue(self.s_min)
        self.slider_smin.valueChanged.connect(self.on_hsv_changed)
        col_smin.addWidget(self.lbl_smin)
        col_smin.addWidget(self.slider_smin)

        hsv_row.addLayout(col_hmin)
        hsv_row.addLayout(col_hmax)
        hsv_row.addLayout(col_smin)
        ctrl_layout.addLayout(hsv_row)

        self.lbl_telemetry = QLabel("Телеметрія: очікування моделі та зображення...")
        self.lbl_telemetry.setStyleSheet(
            "background-color: #1e293b; color: #38bdf8; font-weight: bold; padding: 6px; border-radius: 4px;"
        )
        self.btn_export_csv = QPushButton("Експортувати результати у CSV")
        self.btn_export_csv.clicked.connect(self.export_to_csv)

        ctrl_layout.addWidget(self.lbl_telemetry)
        ctrl_layout.addWidget(self.btn_export_csv)
        left_panel.addWidget(ctrl_group)

        main_layout.addLayout(left_panel, stretch=3)

        # --- ПРАВА ПАНЕЛЬ ---
        right_panel = QVBoxLayout()
        right_panel.addWidget(QLabel("<b>Таблиця потенціометрів 3296W та координат латунного гвинта</b>"))

        self.table = QTableWidget()
        self.table.setColumnCount(8)
        self.table.setHorizontalHeaderLabels(
            [
                "ID",
                "Клас",
                "Confidence",
                "Абсолютні [x1, y1, x2, y2]",
                "Нормовані (xc, yc, w, h)",
                "Screw_Global (x, y)",
                "Screw_Local (dx, dy)",
                "Радіус (px)",
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        self.chart = AnalyticsChartCanvas(self, width=5.2, height=3.2)
        self.chart.clear_placeholder("Графік впевненості та статусу виявлення гвинта")

        right_panel.addWidget(self.table, stretch=3)
        right_panel.addWidget(self.chart, stretch=2)
        main_layout.addLayout(right_panel, stretch=3)

    def select_weights_file(self) -> None:
        start_dir = str(self.root_dir / "models") if (self.root_dir / "models").exists() else str(self.root_dir)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Вибір файлу ваг YOLO11s (.pt)",
            start_dir,
            "PyTorch Weights (*.pt)",
        )
        if not path:
            return

        self.btn_load_weights.setEnabled(False)
        self.lbl_model_status.setText("Завантаження та перевірка архітектури YOLO11s...")
        self.lbl_model_status.setStyleSheet("color: #38bdf8; font-weight: bold;")

        self._load_worker = ModelLoadWorker(path, expected_scale="s", parent=self)
        self._load_worker.loaded.connect(self.on_model_loaded)
        self._load_worker.failed.connect(self.on_model_load_failed)
        self._load_worker.start()

    def on_model_loaded(self, model, model_info: str, weights_path: str) -> None:
        self.btn_load_weights.setEnabled(True)
        self.model = model
        file_name = Path(weights_path).name
        self.model_name_str = f"{file_name} [{model_info}]"
        self.lbl_model_status.setText(f"Завантажено: {self.model_name_str}")
        self.lbl_model_status.setStyleSheet("color: #22c55e; font-weight: bold;")

        if self.current_image is not None:
            self.trigger_detection()

    def on_model_load_failed(self, error_msg: str) -> None:
        self.btn_load_weights.setEnabled(True)
        self.lbl_model_status.setText("Помилка перевірки моделі! Оберіть коректний файл YOLO11s (.pt)")
        self.lbl_model_status.setStyleSheet("color: #ef4444; font-weight: bold;")
        QMessageBox.critical(self, "Невідповідна модель", error_msg)

    def select_image_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Вибір реального зображення потенціометрів 3296W",
            str(self.root_dir),
            "Images (*.jpg *.png *.jpeg *.bmp)",
        )
        if not path:
            return

        img = imread_unicode(path)
        if img is None:
            QMessageBox.critical(self, "Помилка файлу", f"Не вдалося прочитати зображення:\n{path}")
            return

        self.current_image = img
        self.display_bgr_image(img)

        if self.model is None:
            QMessageBox.information(
                self,
                "Модель не вибрано",
                "Зображення завантажено.\n"
                "Тепер натисніть «Обрати ваги YOLO11s (.pt)» та виберіть донавчений файл ваг "
                "для локалізації потенціометрів 3296W та латунного гвинта.",
            )
            return

        self.trigger_detection()

    def on_device_changed(self, new_device: str) -> None:
        self.device = resolve_device(new_device)
        if self.model is not None and self.current_image is not None:
            self.trigger_detection()

    def on_conf_changed(self, value: int) -> None:
        self.conf_threshold = value / 100.0
        self.lbl_conf.setText(f"Confidence: {self.conf_threshold:.2f}")
        if self.model is not None and self.current_image is not None:
            self._debounce_timer.start(60)

    def on_iou_changed(self, value: int) -> None:
        self.iou_threshold = value / 100.0
        self.lbl_iou.setText(f"NMS IoU: {self.iou_threshold:.2f}")
        if self.model is not None and self.current_image is not None:
            self._debounce_timer.start(60)

    def on_hsv_changed(self) -> None:
        self.h_min = self.slider_hmin.value()
        self.h_max = self.slider_hmax.value()
        self.s_min = self.slider_smin.value()
        self.lbl_hmin.setText(f"H_min (латунь): {self.h_min}")
        self.lbl_hmax.setText(f"H_max (латунь): {self.h_max}")
        self.lbl_smin.setText(f"S_min (насиченість): {self.s_min}")
        if self.model is not None and self.current_image is not None:
            self._debounce_timer.start(60)

    def trigger_detection(self) -> None:
        if self.model is None or self.current_image is None:
            return

        if self._det_worker is not None and self._det_worker.isRunning():
            self._pending_rerun = True
            return

        self._pending_rerun = False
        self.lbl_telemetry.setText(f"Виконання інференсу YOLO11s на {self.device.upper()}...")

        self._det_worker = ImageDetectionWorker(
            model=self.model,
            image_bgr=self.current_image,
            task_mode="potentiometer_3296w",
            conf_thresh=self.conf_threshold,
            iou_thresh=self.iou_threshold,
            device=self.device,
            hsv_params={
                "h_min": self.h_min,
                "h_max": self.h_max,
                "s_min": self.s_min,
                "v_min": self.v_min,
            },
            parent=self,
        )
        self._det_worker.finished_detection.connect(self.on_detection_finished)
        self._det_worker.failed.connect(self.on_detection_failed)
        self._det_worker.start()

    def on_detection_finished(self, payload: dict) -> None:
        self.display_bgr_image(payload["annotated_bgr"])
        rows = payload["rows"]
        self.last_rows = rows

        self.table.setRowCount(len(rows))
        labels = []
        confs = []
        colors = []
        statuses = []

        for idx, row in enumerate(rows):
            abs_str = f"[{row['X1_px']}, {row['Y1_px']}, {row['X2_px']}, {row['Y2_px']}]"
            norm_str = (
                f"({row['Center_X_norm']:.4f}, {row['Center_Y_norm']:.4f}, "
                f"{row['Width_norm']:.4f}, {row['Height_norm']:.4f})"
            )
            found = bool(row["Screw_Found"])
            screw_glob = f"({row['Screw_Global_X']}, {row['Screw_Global_Y']})" if found else "Не знайдено"
            screw_loc = f"({row['Screw_Local_dX']}, {row['Screw_Local_dY']})" if found else "-"
            rad_str = f"{row['Radius_px']} px" if found else "0 px"

            cells = [
                str(row["ID"]),
                str(row["Class"]),
                f"{row['Confidence']:.4f}",
                abs_str,
                norm_str,
                screw_glob,
                screw_loc,
                rad_str,
            ]
            for col_idx, text_val in enumerate(cells):
                self.table.setItem(idx, col_idx, QTableWidgetItem(text_val))

            labels.append(f"#{row['ID']}")
            confs.append(float(row["Confidence"]))
            colors.append("#16a34a" if found else "#dc2626")
            statuses.append("Гвинт OK" if found else "Немає")

        self.chart.plot_confidence_bars(
            labels=labels,
            confidences=confs,
            title="Впевненість YOLO11s та статус виявлення гвинта",
            bar_colors=colors,
            status_tags=statuses,
        )

        found_cnt = sum(1 for r in rows if r["Screw_Found"])
        self.lbl_telemetry.setText(
            f"Модель: {self.model_name_str} | Пристрій: {self.device.upper()} | "
            f"3296W: {len(rows)} (гвинтів: {found_cnt}) | "
            f"Latency: {payload['latency_ms']:.1f} ms | FPS: {payload['fps']:.1f}"
        )

        if self._pending_rerun:
            self.trigger_detection()

    def on_detection_failed(self, error_msg: str) -> None:
        self.lbl_telemetry.setText("Помилка інференсу!")
        QMessageBox.critical(self, "Помилка детектування", error_msg)

    def display_bgr_image(self, image_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        q_img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img).scaled(
            self.lbl_canvas.width(),
            self.lbl_canvas.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl_canvas.setPixmap(pixmap)

    def export_to_csv(self) -> None:
        if not self.last_rows:
            QMessageBox.information(self, "Експорт CSV", "Немає даних для збереження.")
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Зберегти CSV-звіт (Потенціометри 3296W)",
            str(self.root_dir / "report_potentiometer_3296w_v21.csv"),
            "CSV Files (*.csv)",
        )
        if out_path:
            df = pd.DataFrame(self.last_rows)
            df.to_csv(out_path, index=False, encoding="utf-8-sig")
            QMessageBox.information(self, "Успіх", f"Звіт успішно збережено:\n{out_path}")
