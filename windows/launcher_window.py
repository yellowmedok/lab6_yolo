"""
Головне вікно-лаунчер застосунку PyQt6 (MainWindow).
Містить перемикач обчислювального пристрою та три кнопки запуску
незалежних робочих вікон для кожного з підваріантів варіанта 21.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.device_utils import get_available_devices, resolve_device
from windows.window_gallery_roi import GalleryVisitorROIWindow
from windows.window_potentiometer import Potentiometer3296WWindow
from windows.window_trimmer import TrimmerResistorWindow


class LauncherMainWindow(QMainWindow):
    def __init__(self, default_device: str = "cpu"):
        super().__init__()
        self.setWindowTitle(
            "ЛР № 06: Детектування об'єктів за допомогою YOLO — Варіант 21 (НУ «ЛП»)"
        )
        self.resize(760, 480)

        self.current_device = resolve_device(default_device)
        self.win_trimmer = None
        self.win_potentiometer = None
        self.win_gallery = None

        self.init_ui()

    def init_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(14)

        title = QLabel(
            "Лабораторна робота № 06\n«Детектування об'єктів за допомогою YOLO (Ultralytics YOLO11)»"
        )
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 17px; font-weight: bold; padding: 8px;")
        layout.addWidget(title)

        subtitle = QLabel(
            "Варіант 21 — оберіть модуль інженерного дослідження (кожен відкривається в окремому вікні):"
        )
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet("font-size: 13px; color: #94a3b8;")
        layout.addWidget(subtitle)

        # Вибір пристрою за замовчуванням для нових вікон
        dev_row = QHBoxLayout()
        dev_row.addStretch(1)
        dev_row.addWidget(QLabel("<b>Пристрій обчислень за замовчуванням:</b>"))
        self.combo_device = QComboBox()
        self.combo_device.addItems(get_available_devices())
        self.combo_device.setCurrentText(self.current_device)
        self.combo_device.currentTextChanged.connect(self.on_device_changed)
        dev_row.addWidget(self.combo_device)
        dev_row.addStretch(1)
        layout.addLayout(dev_row)

        # Блок кнопок трьох підваріантів
        group = QGroupBox("Робочі модулі (Варіант 21)")
        btn_layout = QVBoxLayout(group)
        btn_layout.setSpacing(12)

        btn_style = (
            "QPushButton { font-size: 14px; font-weight: bold; padding: 14px; text-align: left; }"
        )

        self.btn_win1 = QPushButton(
            "1. Підстроювальні резистори — пошук шліца (YOLO11s | Conf=0.35, IoU=0.45)"
        )
        self.btn_win1.setStyleSheet(btn_style)
        self.btn_win1.clicked.connect(self.open_window_1)

        self.btn_win2 = QPushButton(
            "2. Потенціометри 3296W — локалізація латунного гвинта (YOLO11s | Conf=0.35, IoU=0.45)"
        )
        self.btn_win2.setStyleSheet(btn_style)
        self.btn_win2.clicked.connect(self.open_window_2)

        self.btn_win3 = QPushButton(
            "3. Потік відвідувачів та ROI — середній час затримки (YOLO11x | Conf=0.35, IoU=0.50)"
        )
        self.btn_win3.setStyleSheet(btn_style)
        self.btn_win3.clicked.connect(self.open_window_3)

        btn_layout.addWidget(self.btn_win1)
        btn_layout.addWidget(self.btn_win2)
        btn_layout.addWidget(self.btn_win3)
        layout.addWidget(group)

        footer = QLabel(
            "Підказка: для вікон 1 і 2 попередньо донавчіть yolo11s.pt на реальному датасеті "
            "через скрипт training/train_yolo11s.py."
        )
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setWordWrap(True)
        footer.setStyleSheet("font-size: 12px; color: #64748b;")
        layout.addWidget(footer)

    def on_device_changed(self, device_name: str) -> None:
        self.current_device = resolve_device(device_name)

    def open_window_1(self) -> None:
        if self.win_trimmer is None:
            self.win_trimmer = TrimmerResistorWindow(default_device=self.current_device)
        self.win_trimmer.show()
        self.win_trimmer.raise_()
        self.win_trimmer.activateWindow()

    def open_window_2(self) -> None:
        if self.win_potentiometer is None:
            self.win_potentiometer = Potentiometer3296WWindow(default_device=self.current_device)
        self.win_potentiometer.show()
        self.win_potentiometer.raise_()
        self.win_potentiometer.activateWindow()

    def open_window_3(self) -> None:
        if self.win_gallery is None:
            self.win_gallery = GalleryVisitorROIWindow(default_device=self.current_device)
        self.win_gallery.show()
        self.win_gallery.raise_()
        self.win_gallery.activateWindow()
