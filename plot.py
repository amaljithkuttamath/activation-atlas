"""Publication-quality visualizations of layer activations."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from project import project_umap, project_pca, pca_explained_variance

CLASS_NAMES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

COLORS = plt.cm.tab10(np.linspace(0, 1, 10))


def _setup_style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
    })


def plot_layer_progression(
    activations: dict[str, np.ndarray],
    labels: np.ndarray,
    output_path: str = "results/layer_progression.png",
    use_umap: bool = True,
):
    """Grid of 2D projections showing how representations evolve across layers."""
    _setup_style()
    layer_names = list(activations.keys())
    n = len(layer_names)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    if rows * cols == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    project_fn = project_umap if use_umap else project_pca
    method = "UMAP" if use_umap else "PCA"

    for idx, name in enumerate(layer_names):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        coords = project_fn(activations[name])

        for cls_idx in range(10):
            mask = labels == cls_idx
            ax.scatter(
                coords[mask, 0], coords[mask, 1],
                c=[COLORS[cls_idx]], label=CLASS_NAMES[cls_idx],
                s=4, alpha=0.5, edgecolors="none", rasterized=True,
            )

        ax.set_title(f"{name}", fontsize=12, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{method} 1", fontsize=8)
        ax.set_ylabel(f"{method} 2", fontsize=8)

    # Hide unused axes
    for idx in range(n, rows * cols):
        r, c = divmod(idx, cols)
        axes[r, c].set_visible(False)

    # Single legend for the figure
    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, lbls, loc="lower center", ncol=5,
        fontsize=9, markerscale=3, frameon=True,
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.suptitle(
        "How Representations Evolve Across Layers",
        fontsize=15, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_class_separation(
    activations: np.ndarray,
    labels: np.ndarray,
    layer_name: str,
    output_path: str = "results/class_separation.png",
):
    """UMAP of the final layer with annotated class centroids."""
    _setup_style()
    coords = project_umap(activations)

    fig, ax = plt.subplots(figsize=(8, 7))
    for cls_idx in range(10):
        mask = labels == cls_idx
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=[COLORS[cls_idx]], label=CLASS_NAMES[cls_idx],
            s=10, alpha=0.5, edgecolors="none", rasterized=True,
        )
        centroid = coords[mask].mean(axis=0)
        ax.annotate(
            CLASS_NAMES[cls_idx], centroid,
            fontsize=9, fontweight="bold", ha="center", va="center",
            path_effects=[pe.withStroke(linewidth=3, foreground="white")],
        )

    ax.set_title(f"Class Separation at {layer_name}", fontsize=14, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="best", fontsize=8, markerscale=2)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_pca_variance(
    activations: dict[str, np.ndarray],
    output_path: str = "results/pca_variance.png",
):
    """Bar chart of PCA explained variance for each layer."""
    _setup_style()
    layer_names = list(activations.keys())
    n = len(layer_names)

    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, name in zip(axes, layer_names):
        var = pca_explained_variance(activations[name], n_components=10)
        bars = ax.bar(range(len(var)), var, color=plt.cm.viridis(np.linspace(0.3, 0.9, len(var))))
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Component")
        ax.set_ylim(0, 1)
        # Annotate the first bar
        ax.text(0, var[0] + 0.02, f"{var[0]:.2f}", ha="center", fontsize=7)

    axes[0].set_ylabel("Explained Variance Ratio")
    fig.suptitle(
        "PCA Variance by Layer: Later Layers Are More Compact",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_activation_norms(
    activations: dict[str, np.ndarray],
    labels: np.ndarray,
    output_path: str = "results/activation_norms.png",
):
    """Box plot of L2 activation norms per layer, grouped by class."""
    _setup_style()
    layer_names = list(activations.keys())
    n = len(layer_names)

    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, name in zip(axes, layer_names):
        norms = np.linalg.norm(activations[name], axis=1)
        data_by_class = [norms[labels == c] for c in range(10)]
        bp = ax.boxplot(
            data_by_class, patch_artist=True, showfliers=False,
            medianprops=dict(color="black", linewidth=1.5),
        )
        for patch, color in zip(bp["boxes"], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xticklabels([c[:3] for c in CLASS_NAMES], fontsize=6, rotation=45)

    fig.suptitle(
        "Activation Norms by Class Across Layers",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")
