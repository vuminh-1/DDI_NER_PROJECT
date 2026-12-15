import os
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from src.config import FIGURE_DIR


def plot_learning_curve(
    metric_values,
    metric_name: str = "Loss",
    title: str = None,
    save_filename: str = None,
    show: bool = True,
):
    """
    Vẽ biểu đồ đường (Learning Curve) theo từng epoch.
    - metric_values: list/array các giá trị theo epoch (ví dụ val_f1_macro)
                     HOẶC dict chứa nhiều chuỗi (ví dụ {"Train Loss": [...], "Val Loss": [...]}).
    - metric_name: Tên trục Y (ví dụ: "Loss" hoặc "F1-Macro").
    """
    if isinstance(metric_values, dict):
        series_dict = metric_values
    else:
        series_dict = {metric_name: list(metric_values)}

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#2b5c8f", "#e63946", "#2a9d8f", "#f4a261"]

    for idx, (label, values) in enumerate(series_dict.items()):
        epochs = list(range(1, len(values) + 1))
        color = colors[idx % len(colors)]

        ax.plot(
            epochs,
            values,
            marker="o",
            linewidth=2.2,
            markersize=6,
            color=color,
            label=label,
        )

        # Hiển thị giá trị số ngay trên từng điểm epoch
        for ep, val in zip(epochs, values):
            ax.annotate(
                f"{val:.4f}",
                (ep, val),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=9,
                color=color,
                fontweight="bold",
            )

    ax.set_title(
        title if title else f"Learning Curve - {metric_name} qua từng Epoch",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel(metric_name, fontsize=11)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, linestyle="--", alpha=0.45)

    if len(series_dict) > 1:
        ax.legend(fontsize=10.5)

    plt.tight_layout()

    if save_filename:
        os.makedirs(FIGURE_DIR, exist_ok=True)
        save_path = os.path.join(FIGURE_DIR, save_filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Đã lưu biểu đồ learning curve tại: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)
