"""
Модуль завантаження та суворої валідації моделей YOLO11s та YOLO11x.
Забороняє використання YOLOv8, YOLO-World, SAM або невідповідного масштабу моделі.
"""

from pathlib import Path
from typing import Tuple

from ultralytics import YOLO


class ModelValidationError(ValueError):
    """Виняток при спробі завантажити модель невідповідної архітектури чи масштабу."""


def validate_yolo11_architecture(model: YOLO, expected_scale: str) -> Tuple[bool, str]:
    """
    Перевіряє, що завантажена модель належить до сімейства YOLO11
    та відповідає очікуваному масштабу ('s' для YOLO11s або 'x' для YOLO11x).
    """
    expected = expected_scale.strip().lower()
    if expected not in ("s", "x"):
        raise ValueError(f"Непідтримуваний еталонний масштаб: {expected_scale}")

    nn_model = getattr(model, "model", None)
    if nn_model is None:
        return False, "Не вдалося прочитати структуру нейронної мережі з файлу ваг."

    # 1. Перевірка належності до архітектури YOLO11 (блоки C3k2 та C2PSA характерні саме для YOLO11)
    module_types = {m.__class__.__name__ for m in nn_model.modules()}
    if "C2PSA" not in module_types or "C3k2" not in module_types:
        return (
            False,
            "Завантажена модель НЕ є архітектурою YOLO11 (відсутні блоки C3k2 / C2PSA). "
            "Використання YOLOv8 або інших архітектур заборонено.",
        )

    # 2. Перевірка масштабу ('s' vs 'x') за метаданими YAML або кількістю параметрів
    yaml_cfg = getattr(nn_model, "yaml", {}) or {}
    scale = str(yaml_cfg.get("scale", "")).strip().lower()
    yaml_file = str(yaml_cfg.get("yaml_file", "")).lower()

    total_params = sum(p.numel() for p in nn_model.parameters())

    if scale:
        if scale != expected:
            return (
                False,
                f"Невідповідний масштаб моделі: очікується YOLO11{expected}, "
                f"а завантажено YOLO11{scale} ({total_params:,} параметрів).",
            )
    elif f"yolo11{expected}" not in yaml_file:
        # Резервна перевірка за кількістю параметрів (YOLO11s ~9.4M, YOLO11x ~56.9M)
        if expected == "s" and not (7_500_000 <= total_params <= 12_500_000):
            return (
                False,
                f"Кількість параметрів ({total_params:,}) не відповідає YOLO11s (~9.4M).",
            )
        if expected == "x" and not (48_000_000 <= total_params <= 65_000_000):
            return (
                False,
                f"Кількість параметрів ({total_params:,}) не відповідає YOLO11x (~56.9M).",
            )

    return True, f"YOLO11{expected} ({total_params:,} параметрів)"


def load_validated_yolo11(weights_path: str, expected_scale: str) -> Tuple[YOLO, str]:
    """
    Завантажує ваги .pt та перевіряє відповідність архітектурі YOLO11s або YOLO11x.
    Повертає (екземпляр YOLO, текстовий опис моделі).
    """
    path_str = str(weights_path).strip()
    if not path_str:
        raise FileNotFoundError("Не вказано шлях до файлу ваг (.pt).")

    # Якщо передано стандартне ім'я 'yolo11x.pt', Ultralytics завантажить офіційні ваги
    p = Path(path_str)
    if p.suffix.lower() != ".pt":
        raise ModelValidationError("Файл моделі повинен мати розширення .pt")

    model = YOLO(path_str)
    is_valid, info = validate_yolo11_architecture(model, expected_scale)
    if not is_valid:
        raise ModelValidationError(info)

    return model, info
