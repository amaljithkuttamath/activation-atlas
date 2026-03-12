"""Single entry point: train, extract, project, visualize."""
import argparse
import os
import torch
from torch.utils.data import DataLoader, Subset

from model import SmallCNN
from train import train, get_dataloaders
from extract import extract_activations
from project import pca_explained_variance
from plot import plot_layer_progression, plot_class_separation, plot_pca_variance, plot_activation_norms


def main():
    parser = argparse.ArgumentParser(description="Activation Atlas: visualize layer representations")
    parser.add_argument("--n-samples", type=int, default=5000, help="Number of test samples to use")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu, cuda, mps)")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--skip-train", action="store_true", help="Load existing model instead of training")
    parser.add_argument("--model-path", type=str, default="results/model.pt", help="Path to save/load model")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    device = args.device

    # --- Train ---
    if args.skip_train and os.path.exists(args.model_path):
        print(f"Loading model from {args.model_path}")
        model = SmallCNN()
        model.load_state_dict(torch.load(args.model_path, map_location=device, weights_only=True))
        model.to(device)
    else:
        print("Training SmallCNN on FashionMNIST...")
        model = train(device=device, epochs=args.epochs)
        torch.save(model.state_dict(), args.model_path)
        print(f"Model saved to {args.model_path}")

    # --- Extract ---
    print(f"\nExtracting activations from {args.n_samples} samples...")
    _, test_loader = get_dataloaders(batch_size=256)
    test_ds = test_loader.dataset
    if args.n_samples < len(test_ds):
        subset = Subset(test_ds, range(args.n_samples))
        test_loader = DataLoader(subset, batch_size=256, shuffle=False)

    activations, labels = extract_activations(model, test_loader, device=device)

    # --- Summary ---
    print(f"\n{'Layer':<12} {'Shape':>16}  {'PCA top-2 var':>14}")
    print("-" * 46)
    for name, act in activations.items():
        var = pca_explained_variance(act, n_components=2)
        top2 = f"{var[0]:.3f}, {var[1]:.3f}"
        print(f"{name:<12} {str(act.shape):>16}  {top2:>14}")

    # --- Visualize ---
    print("\nGenerating visualizations...")
    plot_layer_progression(activations, labels, "results/layer_progression.png")

    # Use the last layer for class separation
    last_layer = list(activations.keys())[-1]
    plot_class_separation(activations[last_layer], labels, last_layer, "results/class_separation.png")

    plot_pca_variance(activations, "results/pca_variance.png")
    plot_activation_norms(activations, labels, "results/activation_norms.png")

    print("\nDone. Check results/ for all plots.")


if __name__ == "__main__":
    main()
