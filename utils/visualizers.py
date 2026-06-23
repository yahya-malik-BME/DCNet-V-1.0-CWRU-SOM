"""
Minimal visualization utilities for the student release.

Design goals:
- Keep only intuitive, low-dependency visualizations for understanding structure.
- Avoid heavy or optional dependencies (e.g., seaborn).
- Avoid research/probing utilities that imply "statistical conclusions" by default.

What this file includes:
- visualize_mnist: show an MNIST tensor [1,1,28,28]
- visualize_flattened_data: show a flattened vector [1,N] as an image
- visualize_tensor_1d: bar plot for a vector (with non-zero ratio)
- visualize_tensor2d: heatmap for a matrix (e.g., correlation/potential)
- visualize_weights: grid of receptive-field-like weight vectors
- plot_line_chart: simple line plot
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt


def visualize_mnist(x: torch.Tensor, title: str = "MNIST Image", save_path: Optional[str] = None) -> None:
    """
    Visualize an MNIST sample.

    Args:
        x: Tensor of shape [1, 1, 28, 28] (or [1,28,28] / [28,28] tolerated)
        title: Figure title
        save_path: If provided, save figure instead of showing.
    """
    x = x.detach().cpu()

    if x.dim() == 4:
        # [B, C, H, W]
        if x.shape[0] != 1 or x.shape[1] != 1 or x.shape[2:] != (28, 28):
            raise ValueError(f"Expected [1,1,28,28], got {tuple(x.shape)}")
        img = x[0, 0]
    elif x.dim() == 3:
        # [C, H, W] or [1,H,W]
        if x.shape[-2:] != (28, 28):
            raise ValueError(f"Expected last two dims (28,28), got {tuple(x.shape)}")
        img = x.squeeze(0)
    elif x.dim() == 2:
        if x.shape != (28, 28):
            raise ValueError(f"Expected (28,28), got {tuple(x.shape)}")
        img = x
    else:
        raise ValueError(f"Unsupported shape: {tuple(x.shape)}")

    plt.figure()
    plt.imshow(img.numpy(), cmap="gray")
    plt.title(title)
    plt.axis("off")

    _save_or_show(save_path)


def visualize_flattened_data(
    data: torch.Tensor,
    reshape_size: Tuple[int, int] = (28, 28),
    title: str = "Flattened Data Visualization",
    save_path: Optional[str] = None,
) -> None:
    """
    Visualize a flattened vector as a 2D image.

    Args:
        data: Tensor of shape [1, N] or [N]
        reshape_size: (H, W) for reshaping
        title: Figure title
        save_path: If provided, save figure instead of showing.
    """
    data = data.detach().cpu()

    if data.dim() == 2 and data.size(0) == 1:
        vec = data.squeeze(0)
    elif data.dim() == 1:
        vec = data
    else:
        raise ValueError(f"Expected [1,N] or [N], got {tuple(data.shape)}")

    H, W = reshape_size
    if vec.numel() != H * W:
        raise ValueError(f"Cannot reshape {vec.numel()} elements into {reshape_size}")

    img = vec.view(H, W).numpy()

    plt.figure()
    plt.imshow(img, cmap="gray", aspect="auto")
    plt.colorbar(label="Value")
    plt.title(title)

    _save_or_show(save_path)


def visualize_tensor_1d(
    tensor: torch.Tensor,
    title: str = "1D Tensor",
    save_path: Optional[str] = None,
    show_nonzero_ratio: bool = True,
) -> None:
    """
    Bar plot for a 1D tensor.

    Args:
        tensor: [N] or [1,N]
        title: Figure title
        save_path: If provided, save figure instead of showing.
        show_nonzero_ratio: Print nonzero ratio.
    """
    t = tensor.detach().cpu()
    if t.dim() == 2 and t.size(0) == 1:
        t = t.squeeze(0)
    elif t.dim() != 1:
        raise ValueError(f"Expected [N] or [1,N], got {tuple(t.shape)}")

    arr = t.numpy()

    plt.figure(figsize=(10, 4))
    plt.bar(np.arange(arr.shape[0]), arr)
    plt.title(title)
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.grid(True, alpha=0.3)

    _save_or_show(save_path)

    if show_nonzero_ratio:
        non_zero = int((t != 0).sum().item())
        total = t.numel()
        ratio = non_zero / max(total, 1)
        print(f"[visualize_tensor_1d] nonzero ratio: {ratio:.3f} ({non_zero}/{total})")


def visualize_tensor2d(
    mat: torch.Tensor,
    title: str = "2D Heatmap",
    save_path: Optional[str] = None,
    zero_diagonal: bool = False,
    clamp_percentile: Optional[float] = None,
) -> None:
    """
    Heatmap for a 2D tensor.

    Args:
        mat: [H, W]
        title: Figure title
        save_path: If provided, save figure instead of showing.
        zero_diagonal: If True and mat is square, sets diagonal to 0 for display.
        clamp_percentile: Optional (e.g. 99.0). If set, clamp vmin/vmax by percentile to reduce outlier domination.
    """
    x = mat.detach().cpu().float().numpy()

    if x.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {x.shape}")

    if zero_diagonal and x.shape[0] == x.shape[1]:
        np.fill_diagonal(x, 0.0)

    # robust color scaling if requested
    if clamp_percentile is not None:
        p = float(clamp_percentile)
        if not (0.0 < p <= 100.0):
            raise ValueError("clamp_percentile must be in (0, 100].")
        vmax = np.percentile(x, p)
        vmin = np.percentile(x, 100.0 - p)
    else:
        vmin = float(np.min(x))
        vmax = float(np.max(x))
        # avoid vmin == vmax
        if abs(vmax - vmin) < 1e-12:
            vmax = vmin + 1e-12

    plt.figure(figsize=(8, 6))
    plt.imshow(x, cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax, interpolation="none")
    plt.colorbar(label="Value")
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")

    _save_or_show(save_path)


def visualize_weights(
    weights: torch.Tensor,
    img_shape: Tuple[int, int] = (28, 28),
    cols: int = 25,
    save_path: Optional[str] = None,
    title: str = "Weights Visualization",
) -> None:
    """
    Visualize weight columns as images in a grid (receptive-field style).

    Args:
        weights: [in_dim, neuron_num]
        img_shape: (H, W) used to reshape each column
        cols: columns in grid
        save_path: If provided, save figure instead of showing.
        title: Figure title
    """
    W = weights.detach().cpu()

    if W.dim() != 2:
        raise ValueError(f"Expected [in_dim, neuron_num], got {tuple(W.shape)}")

    in_dim, neuron_num = W.shape
    H, Wimg = img_shape
    if in_dim != H * Wimg:
        raise ValueError(f"in_dim={in_dim} does not match img_shape={img_shape} (H*W={H*Wimg})")

    cols = max(1, int(cols))
    rows = (neuron_num + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols, rows))
    if isinstance(axes, np.ndarray):
        axes = axes.flatten()
    else:
        axes = [axes]

    for i in range(rows * cols):
        ax = axes[i]
        ax.axis("off")
        if i < neuron_num:
            img = W[:, i].view(H, Wimg).numpy()
            ax.imshow(img, cmap="gray")

    fig.suptitle(title)
    plt.tight_layout()

    _save_or_show(save_path)


def plot_line_chart(
    data_list,
    title: str = "Line Chart",
    xlabel: str = "X",
    ylabel: str = "Y",
    save_path: Optional[str] = None,
) -> None:
    """
    Simple line plot for a list/1D array.

    Args:
        data_list: list/np array/torch 1D
        title/xlabel/ylabel: labels
        save_path: If provided, save figure instead of showing.
    """
    if isinstance(data_list, torch.Tensor):
        y = data_list.detach().cpu().view(-1).numpy()
    else:
        y = np.asarray(data_list).reshape(-1)

    plt.figure(figsize=(10, 6))
    plt.plot(np.arange(len(y)), y, marker="o", linestyle="-")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)

    _save_or_show(save_path)


def _save_or_show(save_path: Optional[str]) -> None:
    """Internal helper to save or show a matplotlib figure safely."""
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
        plt.close()



