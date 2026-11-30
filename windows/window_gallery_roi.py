"""
Вікно 3: «Потік відвідувачів та ROI — середній час затримки (YOLO11x)»
- Модель: YOLO11x (yolo11x.pt, pretrained COCO classes=[0], Conf=0.35, NMS IoU=0.50)
- Інтерактивне малювання прямокутника ROI курсором миші (ROIVideoLabel)
- Багатооб'єктний трекінг ByteTrack у фоновому QThread та обчислення
  середнього часу затримки (Average Dwell Time) відвідувачів у зоні інтересу.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PyQt6.QtCore import Qt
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
from core.workers import ModelLoadWorker, VideoTrackingWorker
from widgets.mpl_canvas import AnalyticsChartCanvas
from widgets.roi_video_label import ROIVideoLabel


class GalleryVisitorROIWindow(QMainWindow):
    def __init__(self, default_device: str = "cpu", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Вікно 3: Потік відвідувачів та ROI — середній час затримки (YOLO11x)")
        self.resize(1500, 900)

        self.root_dir = Path(__file__).resolve().parent.parent
        self.device = resolve_device(default_device)
        self.conf_threshold = 0.35
        self.iou_threshold = 0.50

        self.model = None
        self.model_name_str = "Не завантажено"
        self.video_path: Optional[str] = None
        self.current_roi_rect: Optional[Tuple[int, int, int, int]] = None
        self.last_rows: List[Dict[str, object]] = []

        self._load_worker: Optional[ModelLoadWorker] = None
        self._video_worker: Optional[VideoTrackingWorker] = None

        self.init_ui()

    def init_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # --- ЛІВА ПАНЕЛЬ (відеоплеєр + ROI + пороги) ---
        left_panel = QVBoxLayout()

        top_group = QGroupBox("1. Модель YOLO11x та керування відеопотоком")
        top_layout = QVBoxLayout(top_group)

        model_row = QHBoxLayout()
        self.btn_load_weights = QPushButton("Обрати ваги YOLO11x (.pt)")
        self.btn_load_weights.clicked.connect(self.select_weights_file)
        self.btn_load_default_x = QPushButton("Завантажити стандартну yolo11x.pt")
        self.btn_load_default_x.clicked.connect(self.load_default_yolo11x)
        self.lbl_model_status = QLabel("Модель: не завантажено (YOLO11x)")
        self.lbl_model_status.setStyleSheet("color: #f59e0b; font-weight: bold;")
        model_row.addWidget(self.btn_load_weights)
        model_row.addWidget(self.btn_load_default_x)
        model_row.addWidget(self.lbl_model_status, stretch=1)

        vid_row = QHBoxLayout()
        self.btn_open_video = QPushButton("Відкрити відео")
        self.btn_open_video.clicked.connect(self.select_video_file)

        self.btn_play_pause = QPushButton("Старт / Пауза")
        self.btn_play_pause.clicked.connect(self.toggle_play_pause)

        self.btn_clear_roi = QPushButton("Очистити ROI")
        self.btn_clear_roi.clicked.connect(self.clear_roi)

        self.btn_reset_stats = QPushButton("Скинути статистику")
        self.btn_reset_stats.clicked.connect(self.reset_statistics)

        vid_row.addWidget(self.btn_open_video)
        vid_row.addWidget(self.btn_play_pause)
        vid_row.addWidget(self.btn_clear_roi)
        vid_row.addWidget(self.btn_reset_stats)

        top_layout.addLayout(model_row)
        top_layout.addLayout(vid_row)
        left_panel.addWidget(top_group)

        # Інтерактивний віджет відеоплеєра з малюванням ROI мишею
        self.video_label = ROIVideoLabel(self)
        self.video_label.setText(
            "1. Завантажте модель YOLO11x (yolo11x.pt).\n"
            "2. Натисніть «Відкрити відео» та виділіть прямокутник ROI лівою кнопкою миші поверх кадру."
        )
        self.video_label.roi_changed.connect(self.on_roi_drawn)
        left_panel.addWidget(self.video_label, stretch=1)

        # Панель параметрів трекінгу, критерію ROI та телеметрії
        ctrl_group = QGroupBox("2. Параметри YOLO11x, критерій ROI та статистика в реальному часі")
        ctrl_layout = QVBoxLayout(ctrl_group)

        sliders_row = QHBoxLayout()
        col_conf = QVBoxLayout()
        self.lbl_conf = QLabel(f"Confidence Threshold: {self.conf_threshold:.2f}")
        self.slider_conf = QSlider(Qt.Orientation.Horizontal)
        self.slider_conf.setRange(5, 95)
        self.slider_conf.setValue(int(self.conf_threshold * 100))
        self.slider_conf.valueChanged.connect(self.on_conf_changed)
        col_conf.addWidget(self.lbl_conf)
        col_conf.addWidget(self.slider_conf)

        col_iou = QVBoxLayout()
        self.lbl_iou = QLabel(f"NMS IoU Threshold: {self.iou_threshold:.2f}")
        self.slider_iou = QSlider(Qt.Orientation.Horizontal)
        self.slider_iou.setRange(10, 90)
        self.slider_iou.setValue(int(self.iou_threshold * 100))
        self.slider_iou.valueChanged.connect(self.on_iou_changed)
        col_iou.addWidget(self.lbl_iou)
        col_iou.addWidget(self.slider_iou)

        sliders_row.addLayout(col_conf)
        sliders_row.addLayout(col_iou)
        ctrl_layout.addLayout(sliders_row)

        opts_row = QHBoxLayout()
        opts_row.addWidget(QLabel("Опорна точка в ROI:"))
        self.combo_ref_point = QComboBox()
        self.combo_ref_point.addItems(
            [
                "Нижній центр Bbox — ноги ((x1+x2)/2, y2)",
                "Геометричний центр Bbox ((x1+x2)/2, (y1+y2)/2)",
            ]
        )
        self.combo_ref_point.currentIndexChanged.connect(self.on_ref_point_changed)
        opts_row.addWidget(self.combo_ref_point, stretch=1)

        opts_row.addWidget(QLabel("Пристрій:"))
        self.combo_device = QComboBox()
        self.combo_device.addItems(get_available_devices())
        self.combo_device.setCurrentText(self.device)
        self.combo_device.currentTextChanged.connect(self.on_device_changed)
        opts_row.addWidget(self.combo_device)
        ctrl_layout.addLayout(opts_row)

        # Панель реального часу для метрик ROI
        self.lbl_roi_metrics = QLabel(
            "Зараз у ROI: 0 | Унікальних відвідувачів ROI: 0 | Середній час затримки в ROI: 0.00 с"
        )
        self.lbl_roi_metrics.setStyleSheet(
            "background-color: #14532d; color: #bbf7d0; font-weight: bold; "
            "font-size: 13px; padding: 7px; border-radius: 4px;"
        )

        self.lbl_telemetry = QLabel("Телеметрія: очікування моделі YOLO11x та відео...")
        self.lbl_telemetry.setStyleSheet(
            "background-color: #1e293b; color: #38bdf8; font-weight: bold; padding: 6px; border-radius: 4px;"
        )

        self.btn_export_csv = QPushButton("Експортувати статистику відвідувачів ROI у CSV")
        self.btn_export_csv.clicked.connect(self.export_to_csv)

        ctrl_layout.addWidget(self.lbl_roi_metrics)
        ctrl_layout.addWidget(self.lbl_telemetry)
        ctrl_layout.addWidget(self.btn_export_csv)
        left_panel.addWidget(ctrl_group)

        main_layout.addLayout(left_panel, stretch=3)

        # --- ПРАВА ПАНЕЛЬ (таблиця Track ID та гістограма часу затримки) ---
        right_panel = QVBoxLayout()
        right_panel.addWidget(
            QLabel("<b>Таблиця унікальних відвідувачів зони інтересу (Track ID)</b>")
        )

        self.table = QTableWidget()
        self.table.setColumnCount(8)
        self.table.setHorizontalHeaderLabels(
            [
                "Track ID",
                "Клас",
                "Confidence",
                "Абсолютні [x1, y1, x2, y2]",
                "Нормовані (xc, yc, w, h)",
                "Кадрів у ROI",
                "Час затримки (с)",
                "Статус",
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        self.chart = AnalyticsChartCanvas(self, width=5.2, height=3.2)
        self.chart.clear_placeholder("Виділіть ROI мишею на кадрі відео для підрахунку часу")

        right_panel.addWidget(self.table, stretch=3)
        right_panel.addWidget(self.chart, stretch=2)
        main_layout.addLayout(right_panel, stretch=3)

    def load_default_yolo11x(self) -> None:
        local_x = self.root_dir / "models" / "yolo11x.pt"
        target = str(local_x) if local_x.is_file() else "yolo11x.pt"
        self._start_model_load(target)

    def select_weights_file(self) -> None:
        start_dir = str(self.root_dir / "models") if (self.root_dir / "models").exists() else str(self.root_dir)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Вибір файлу ваг YOLO11x (.pt)",
            start_dir,
            "PyTorch Weights (*.pt)",
        )
        if path:
            self._start_model_load(path)

    def _start_model_load(self, weights_path: str) -> None:
        self.btn_load_weights.setEnabled(False)
        self.btn_load_default_x.setEnabled(False)
        self.lbl_model_status.setText("Завантаження та перевірка YOLO11x...")
        self.lbl_model_status.setStyleSheet("color: #38bdf8; font-weight: bold;")

        self._load_worker = ModelLoadWorker(weights_path, expected_scale="x", parent=self)
        self._load_worker.loaded.connect(self.on_model_loaded)
        self._load_worker.failed.connect(self.on_model_load_failed)
        self._load_worker.start()

    def on_model_loaded(self, model, model_info: str, weights_path: str) -> None:
        self.btn_load_weights.setEnabled(True)
        self.btn_load_default_x.setEnabled(True)
        self.model = model
        file_name = Path(weights_path).name
        self.model_name_str = f"{file_name} [{model_info}]"
        self.lbl_model_status.setText(f"Завантажено: {self.model_name_str}")
        self.lbl_model_status.setStyleSheet("color: #22c55e; font-weight: bold;")

        if self.video_path is not None:
            self.start_video_tracking()

    def on_model_load_failed(self, error_msg: str) -> None:
        self.btn_load_weights.setEnabled(True)
        self.btn_load_default_x.setEnabled(True)
        self.lbl_model_status.setText("Помилка перевірки моделі! Потрібна YOLO11x (.pt)")
        self.lbl_model_status.setStyleSheet("color: #ef4444; font-weight: bold;")
        QMessageBox.critical(self, "Невідповідна модель", error_msg)

    def select_video_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Вибір реального відеофайлу (галерея / виставковий стенд)",
            str(self.root_dir),
            "Videos (*.mp4 *.avi *.mov *.mkv)",
        )
        if not path:
            return

        self.video_path = path
        if self.model is None:
            QMessageBox.information(
                self,
                "Модель YOLO11x не вибрано",
                "Відеофайл обрано.\n"
                "Натисніть «Завантажити стандартну yolo11x.pt» або «Обрати ваги YOLO11x (.pt)».",
            )
            return

        self.start_video_tracking()

    def start_video_tracking(self) -> None:
        if self.model is None or self.video_path is None:
            return

        self.stop_video_worker()

        self._video_worker = VideoTrackingWorker(
            model=self.model,
            video_path=self.video_path,
            conf_thresh=self.conf_threshold,
            iou_thresh=self.iou_threshold,
            device=self.device,
            parent=self,
        )
        ref_mode = "feet" if self.combo_ref_point.currentIndex() == 0 else "center"
        self._video_worker.update_params(ref_mode=ref_mode)
        if self.current_roi_rect is not None:
            self._video_worker.set_roi(self.current_roi_rect)

        self._video_worker.frame_processed.connect(self.on_frame_processed)
        self._video_worker.video_ended.connect(self.on_video_ended)
        self._video_worker.failed.connect(self.on_video_failed)
        self._video_worker.start()

    def stop_video_worker(self) -> None:
        if self._video_worker is not None:
            self._video_worker.stop_worker()
            self._video_worker = None

    def toggle_play_pause(self) -> None:
        if self._video_worker is None:
            if self.video_path is not None and self.model is not None:
                self.start_video_tracking()
            else:
                self.select_video_file()
            return

        new_paused = not self._video_worker.is_paused()
        self._video_worker.set_paused(new_paused)

    def on_roi_drawn(self, rect: tuple) -> None:
        self.current_roi_rect = rect
        if self._video_worker is not None:
            self._video_worker.set_roi(rect)

    def clear_roi(self) -> None:
        self.current_roi_rect = None
        if self._video_worker is not None:
            self._video_worker.clear_roi()

    def reset_statistics(self) -> None:
        self.last_rows = []
        self.table.setRowCount(0)
        self.lbl_roi_metrics.setText(
            "Зараз у ROI: 0 | Унікальних відвідувачів ROI: 0 | Середній час затримки в ROI: 0.00 с"
        )
        self.chart.clear_placeholder("Статистику скинуто")
        if self._video_worker is not None:
            self._video_worker.reset_statistics()

    def on_conf_changed(self, value: int) -> None:
        self.conf_threshold = value / 100.0
        self.lbl_conf.setText(f"Confidence Threshold: {self.conf_threshold:.2f}")
        if self._video_worker is not None:
            self._video_worker.update_params(conf=self.conf_threshold)

    def on_iou_changed(self, value: int) -> None:
        self.iou_threshold = value / 100.0
        self.lbl_iou.setText(f"NMS IoU Threshold: {self.iou_threshold:.2f}")
        if self._video_worker is not None:
            self._video_worker.update_params(iou=self.iou_threshold)

    def on_ref_point_changed(self, idx: int) -> None:
        ref_mode = "feet" if idx == 0 else "center"
        if self._video_worker is not None:
            self._video_worker.update_params(ref_mode=ref_mode)

    def on_device_changed(self, new_device: str) -> None:
        self.device = resolve_device(new_device)
        if self._video_worker is not None:
            self._video_worker.update_params(device=self.device)

    def on_frame_processed(self, payload: dict) -> None:
        self.video_label.set_frame_bgr(payload["annotated_bgr"])
        summary = payload["summary"]
        rows = payload["rows"]
        self.last_rows = rows

        avg_dwell = float(summary["avg_dwell_sec"])
        self.lbl_roi_metrics.setText(
            f"Зараз у ROI: {summary['current_in_roi']} | "
            f"Унікальних відвідувачів ROI: {summary['unique_visitors_roi']} | "
            f"Середній час затримки в ROI: {avg_dwell:.2f} с"
        )

        if payload["latency_ms"] > 0:
            self.lbl_telemetry.setText(
                f"Модель: {self.model_name_str} | Пристрій: {self.device.upper()} | "
                f"Кадр #{payload['frame_idx']} | Latency: {payload['latency_ms']:.1f} ms | FPS: {payload['fps']:.1f}"
            )

        self.table.setRowCount(len(rows))
        dwell_chart_map: Dict[int, float] = {}
        for idx, row in enumerate(rows):
            abs_str = f"[{row['X1_px']}, {row['Y1_px']}, {row['X2_px']}, {row['Y2_px']}]"
            norm_str = (
                f"({row['Center_X_norm']:.4f}, {row['Center_Y_norm']:.4f}, "
                f"{row['Width_norm']:.4f}, {row['Height_norm']:.4f})"
            )
            cells = [
                str(row["Track_ID"]),
                str(row["Class"]),
                f"{row['Confidence']:.4f}",
                abs_str,
                norm_str,
                str(row["Frames_in_ROI"]),
                f"{row['Dwell_Time_sec']:.2f}",
                str(row["Status"]),
            ]
            for col_idx, text_val in enumerate(cells):
                self.table.setItem(idx, col_idx, QTableWidgetItem(text_val))

            dwell_chart_map[int(row["Track_ID"])] = float(row["Dwell_Time_sec"])

        # Оновлюємо графік кожні 5 кадрів або при паузі, щоб не перевантажувати відмальовку
        if payload["frame_idx"] % 5 == 0 or payload["latency_ms"] == 0.0:
            self.chart.plot_dwell_times(dwell_chart_map, avg_dwell)

    def on_video_ended(self) -> None:
        self.lbl_telemetry.setText(
            self.lbl_telemetry.text() + " | Відтворення відео завершено"
        )

    def on_video_failed(self, error_msg: str) -> None:
        QMessageBox.critical(self, "Помилка обробки відео", error_msg)

    def export_to_csv(self) -> None:
        if not self.last_rows:
            QMessageBox.information(
                self,
                "Експорт CSV",
                "Немає зафіксованих відвідувачів у ROI. Спочатку виділіть ROI на відео.",
            )
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Зберегти CSV-звіт (Відвідувачі та час затримки в ROI)",
            str(self.root_dir / "report_gallery_roi_dwell_v21.csv"),
            "CSV Files (*.csv)",
        )
        if out_path:
            df = pd.DataFrame(self.last_rows)
            df.to_csv(out_path, index=False, encoding="utf-8-sig")
            QMessageBox.information(self, "Успіх", f"Звіт успішно збережено:\n{out_path}")

    def closeEvent(self, event) -> None:
        self.stop_video_worker()
        super().closeEvent(event)
