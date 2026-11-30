"""
Точка входу в графічний застосунок PyQt6 для лабораторної роботи № 06
«Детектування об'єктів за допомогою YOLO» (Варіант 21).

Запуск:
  python main.py
  python main.py --device cpu
  python main.py --device cuda
"""

import argparse
import sys

from PyQt6.QtWidgets import QApplication

from core.device_utils import get_default_safe_device, resolve_device
from windows.launcher_window import LauncherMainWindow


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Лабораторна робота № 06 — YOLO11 Detection Studio (Варіант 21)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=get_default_safe_device(),
        help="Пристрій обчислень за замовчуванням: cpu | cuda | mps",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_cli_args()
    selected_device = resolve_device(args.device)

    app = QApplication(sys.argv)
    launcher = LauncherMainWindow(default_device=selected_device)
    launcher.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
