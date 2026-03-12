"""Dimensionality reduction for activation vectors."""

import numpy as np
from sklearn.decomposition import PCA


def project_pca(activations: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Project activations to lower dimensions using PCA."""
    return PCA(n_components=n_components).fit_transform(activations)


def pca_explained_variance(activations: np.ndarray, n_components: int = 10) -> np.ndarray:
    """Return explained variance ratios for the top PCA components."""
    n_components = min(n_components, min(activations.shape))
    pca = PCA(n_components=n_components)
    pca.fit(activations)
    return pca.explained_variance_ratio_


def project_umap(activations: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Project activations to lower dimensions using UMAP.

    UMAP preserves local neighborhood structure better than PCA,
    producing tighter clusters that reveal class separation.
    """
    import umap
    return umap.UMAP(
        n_components=n_components, n_neighbors=15, min_dist=0.1, random_state=42
    ).fit_transform(activations)
