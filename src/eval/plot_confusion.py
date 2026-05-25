"""
Vẽ và đọc confusion matrix từ metrics.json — dùng chung train + scripts/plot_confusion_matrices.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from class_config import ClassConfig, resolve_class_config


def load_metrics(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def extract_confusion_matrix(data: dict[str, Any] | None) -> list[list[int]] | None:
    """Lấy CM từ metrics.json (flat hoặc nested test.*)."""
    if not data:
        return None
    test = data.get("test")
    if isinstance(test, dict) and "confusion_matrix" in test:
        return test["confusion_matrix"]
    cm = data.get("confusion_matrix")
    return cm if cm is not None else None


def normalize_rows(cm: np.ndarray) -> np.ndarray:
    """Chuẩn hóa theo hàng (true label) → tỷ lệ recall từng lớp."""
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(row_sums > 0, cm / row_sums, 0.0)
    return out


def diagonal_accuracy(cm: np.ndarray) -> float:
    cm = np.asarray(cm, dtype=float)
    total = cm.sum()
    if total <= 0:
        return 0.0
    return float(np.trace(cm) / total)


def plot_confusion_on_ax(
    ax,
    cm: list | np.ndarray,
    class_labels: list[str],
    *,
    title: str,
    normalize: bool = False,
    annotate: bool = True,
    cmap: str = "Blues",
) -> None:
    import matplotlib.pyplot as plt

    arr = np.asarray(cm, dtype=float)
    if normalize:
        display = normalize_rows(arr)
        fmt = ".0%" if arr.max() > 1 else ".2f"
        vmax = 1.0
    else:
        display = arr
        fmt = "d"
        vmax = None

    im = ax.imshow(display, interpolation="nearest", cmap=cmap, vmin=0, vmax=vmax)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    n = len(class_labels)
    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=class_labels,
        yticklabels=class_labels,
        ylabel="Nhãn thật",
        xlabel="Nhãn dự đoán",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=50, ha="right", rotation_mode="anchor", fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)

    if annotate and n <= 16:
        thresh = display.max() / 2.0 if display.max() > 0 else 0.5
        for i in range(n):
            for j in range(n):
                val = display[i, j]
                if normalize:
                    text = f"{val * 100:.0f}%" if arr[i].sum() > 0 else ""
                else:
                    text = f"{int(val)}" if val > 0 else ""
                if not text:
                    continue
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "black",
                    fontsize=6 if n > 10 else 7,
                )


def plot_confusion_matrix(
    cm: list | np.ndarray,
    out_path: Path,
    class_labels: list[str],
    *,
    title: str,
    normalize: bool = False,
    figsize: tuple[float, float] = (14, 11),
    dpi: int = 160,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    plot_confusion_on_ax(
        ax,
        cm,
        class_labels,
        title=title,
        normalize=normalize,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_grid(
    panels: list[tuple[str, list | np.ndarray]],
    class_labels: list[str],
    out_path: Path,
    *,
    suptitle: str,
    normalize: bool = False,
    ncol: int = 3,
    dpi: int = 160,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_panels = len(panels)
    if n_panels == 0:
        raise ValueError("panels is empty")

    n_cls = len(class_labels)
    fig_w = max(18, ncol * max(5.5, n_cls * 0.55))
    fig_h = max(6.5, n_cls * 0.48)
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, fig_h), squeeze=False)
    axes_flat = axes.flatten()

    for ax, (title, cm) in zip(axes_flat, panels):
        plot_confusion_on_ax(
            ax,
            cm,
            class_labels,
            title=title,
            normalize=normalize,
        )

    for ax in axes_flat[n_panels:]:
        ax.axis("off")

    mode = "chuẩn hóa theo hàng (%)" if normalize else "số mẫu"
    fig.suptitle(f"{suptitle} — {mode}", fontsize=13, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def resolve_labels(cfg: ClassConfig, metadata_dir: Path) -> list[str]:
    return cfg.class_names()


def save_branch_confusion_png(
    cm: list | np.ndarray,
    out_dir: Path,
    cfg: ClassConfig,
    branch_title: str,
) -> Path:
    """Lưu confusion_matrix.png và confusion_matrix_normalized.png trong out_dir."""
    labels = resolve_labels(cfg, Path())
    counts_path = out_dir / "confusion_matrix.png"
    norm_path = out_dir / "confusion_matrix_normalized.png"
    plot_confusion_matrix(
        cm,
        counts_path,
        labels,
        title=f"{branch_title} — ma trận nhầm lẫn (test)",
        normalize=False,
    )
    plot_confusion_matrix(
        cm,
        norm_path,
        labels,
        title=f"{branch_title} — ma trận nhầm lẫn (test, % theo hàng)",
        normalize=True,
    )
    return counts_path
