# How Neural Networks Learn to See

Visualizing activations layer by layer to understand how a CNN builds internal representations.

## The idea

Different layers of a neural network develop different internal representations. Early layers detect low-level features like edges and textures. Later layers detect high-level concepts like object parts and categories. Projecting these activations to 2D reveals how the model organizes its internal world, making abstract representation learning concrete and visual.

This is directly relevant to mechanistic interpretability: understanding *what* a model has learned, not just *how well* it performs.

## What it does

1. Trains a small CNN on FashionMNIST (10 clothing categories)
2. Extracts activations from every layer using forward hooks
3. Projects high-dimensional activations to 2D with UMAP or PCA
4. Generates four publication-quality visualizations

## Visualizations

**Layer Progression** (`results/layer_progression.png`): The star of the show. A grid showing UMAP projections for each layer, colored by class. Watch representations go from a diffuse cloud (conv1) to tight, separated clusters (fc2). This is representation learning made visible.

**Class Separation** (`results/class_separation.png`): UMAP of the final layer with annotated class centroids. Reveals which categories the model finds similar (shirts and coats cluster together, bags stand alone).

**PCA Variance** (`results/pca_variance.png`): Explained variance per PCA component at each layer. Early layers spread information across many dimensions. Later layers compress it into fewer, more informative components.

**Activation Norms** (`results/activation_norms.png`): Distribution of activation magnitudes per class at each layer. Shows which categories produce stronger responses at different stages of processing.

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full run (train + extract + visualize)
python run.py

# Faster: fewer samples, skip UMAP on large sets
python run.py --n-samples 2000

# Use GPU if available
python run.py --device cuda

# Skip training if you already have a model
python run.py --skip-train --model-path results/model.pt
```

## FashionMNIST classes

| Label | Class |
|-------|-------|
| 0 | T-shirt |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## Tests

```bash
pip install pytest
pytest tests/ -v
```
