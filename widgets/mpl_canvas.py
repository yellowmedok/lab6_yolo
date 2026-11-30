"""
Віджет Matplotlib (FigureCanvasQTAgg) для побудови діаграм у всіх трьох вікнах.
"""

from typing import Dict, List, Optional

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class AnalyticsChartCanvas(FigureCanvas):
    """Універсальний графік Matplotlib для відображення метрик детектування та трекінгу."""

    def __init__(self, parent=None, width: float = 5.0, height: float = 3.0, dpi: int = 100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)

    def clear_placeholder(self, text: str = "Немає даних для побудови графіка") -> None:
        self.ax.clear()
        self.ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=10, color="#555")
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.fig.tight_layout()
        self.draw()

    def plot_confidence_bars(
        self,
        labels: List[str],
        confidences: List[float],
        title: str,
        bar_colors: Optional[List[str]] = None,
        status_tags: Optional[List[str]] = None,
    ) -> None:
        """Стовпчикова діаграма впевненості (Confidence) по виявлених об'єктах."""
        self.ax.clear()
        if not labels:
            self.clear_placeholder()
            return

        colors = bar_colors if bar_colors else ["#2563eb"] * len(labels)
        bars = self.ax.bar(labels, confidences, color=colors, edgecolor="#1e293b", width=0.55)
        self.ax.set_ylim(0.0, 1.12)
        self.ax.set_ylabel("Confidence")
        self.ax.set_title(title, fontsize=10, fontweight="bold")
        self.ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        self.ax.tick_params(axis="x", labelsize=8)

        for idx, bar in enumerate(bars):
            yval = bar.get_height()
            tag = f"\n[{status_tags[idx]}]" if status_tags and idx < len(status_tags) else ""
            self.ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                yval + 0.02,
                f"{yval:.2f}{tag}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        self.fig.tight_layout()
        self.draw()

    def plot_dwell_times(
        self,
        visitor_dwell_map: Dict[int, float],
        avg_dwell_sec: float,
    ) -> None:
        """
        Стовпчикова діаграма часу затримки відвідувачів у ROI
        із горизонтальною пунктирною лінією середнього значення.
        """
        self.ax.clear()
        if not visitor_dwell_map:
            self.clear_placeholder("Виділіть ROI мишею на кадрі відео для підрахунку часу")
            return

        labels = [f"ID #{tid}" for tid in visitor_dwell_map.keys()]
        values = list(visitor_dwell_map.values())

        bars = self.ax.bar(labels, values, color="#16a34a", edgecolor="#14532d", width=0.55)
        self.ax.axhline(
            y=avg_dwell_sec,
            color="#dc2626",
            linestyle="--",
            linewidth=1.8,
            label=f"Середній час: {avg_dwell_sec:.2f} с",
        )

        max_val = max(values + [avg_dwell_sec, 1.0])
        self.ax.set_ylim(0.0, max_val * 1.22)
        self.ax.set_ylabel("Час у ROI (с)")
        self.ax.set_title("Час затримки відвідувачів у зоні інтересу (ROI)", fontsize=10, fontweight="bold")
        self.ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        self.ax.tick_params(axis="x", labelsize=8)
        self.ax.legend(loc="upper right", fontsize=8.5)

        for bar in bars:
            yval = bar.get_height()
            self.ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                yval + max_val * 0.02,
                f"{yval:.1f}с",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        self.fig.tight_layout()
        self.draw()
