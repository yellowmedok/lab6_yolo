"""
Модуль донавчання (fine-tuning) базової моделі YOLO11s (yolo11s.pt)
на реальному датасеті у форматі YOLOv11:
  - Спільна модель на 2 класи: 0: trimmer_resistor, 1: potentiometer_3296w
  - Або окрема однокласова модель (налаштовується через файл data.yaml)

Приклади запуску:
  python training/train_yolo11s.py --data path/to/data.yaml --name yolo11s_pcb_v21
  python training/train_yolo11s.py --data path/to/trimmers/data.yaml --name yolo11s_trimmers --device cpu
"""

import argparse
import shutil
import sys
from pathlib import Path

# Додаємо корінь проєкту у sys.path для імпорту core.device_utils
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from core.device_utils import get_default_safe_device, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Донавчання YOLO11s на реальному датасеті електронних компонентів (Варіант 21)"
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Шлях до файлу конфігурації датасету data.yaml у форматі YOLOv11",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=45,
        help="Кількість епох навчання (за замовчуванням: 45)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Розмір батчу (за замовчуванням: 8)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Роздільна здатність вхідного зображення (за замовчуванням: 640)",
    )
    parser.add_argument(
        "--freeze",
        type=int,
        default=10,
        help="Кількість заморожених перших шарів backbone (за замовчуванням: 10)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=get_default_safe_device(),
        help="Пристрій обчислень: cpu | cuda | mps (за замовчуванням безпечний cpu на macOS)",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="yolo11s_v21",
        help="Назва експерименту та вихідного файлу ваг у папці models/",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data).expanduser().resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Файл конфігурації датасету не знайдено: {data_yaml}")

    device = resolve_device(args.device)
    print("=== Параметри донавчання YOLO11s ===")
    print(f"  Датасет:          {data_yaml}")
    print(f"  Епохи / Patience: {args.epochs} / 15")
    print(f"  Batch / Imgsz:    {args.batch} / {args.imgsz}")
    print(f"  Freeze layers:    {args.freeze}")
    print(f"  Device:           {device}")
    print(f"  Run name:         {args.name}\n")

    # Завантажуємо виключно базову архітектуру YOLO11s
    model = YOLO("yolo11s.pt")

    runs_project = PROJECT_ROOT / "runs" / "train"
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=15,
        imgsz=args.imgsz,
        batch=args.batch,
        freeze=args.freeze,
        device=device,
        workers=0,
        project=str(runs_project),
        name=args.name,
        exist_ok=True,
        verbose=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_weights = models_dir / f"{args.name}_best.pt"

    if not best_weights.is_file():
        raise FileNotFoundError(f"Навчання завершилося, але файл {best_weights} не знайдено.")

    shutil.copy2(best_weights, target_weights)
    print(f"\n[УСПІХ] Найкращі ваги збережено у: {target_weights}")

    # Валідація навченої моделі та виведення метрик
    best_model = YOLO(str(target_weights))
    metrics = best_model.val(data=str(data_yaml), imgsz=args.imgsz, device=device, verbose=False)

    print("\n=== Підсумкові метрики валідації YOLO11s ===")
    print(f"  Precision (P):      {metrics.box.mp:.4f}")
    print(f"  Recall (R):         {metrics.box.mr:.4f}")
    print(f"  mAP@0.5:            {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95:       {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
