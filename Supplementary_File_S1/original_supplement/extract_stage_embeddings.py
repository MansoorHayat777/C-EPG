"""Extract joint t-SNE coordinates from completed stage checkpoints.

The same deterministic, class-balanced test pixels are embedded at Warm-up,
after CPST, and after refinement.  t-SNE is fit jointly per dataset, avoiding
the misleading visual comparison caused by separately fitted projections.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from sklearn.manifold import TSNE

from S2Enet import S2ENet
from config_epg import DATASET_CONFIG
from dataset_epg import load_data
from epg_module import normalize_with_stats


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_figure_inputs" / "stage_embeddings.csv"
CONFIG = {
    "MUUFL": {
        "patch": 9, "split": 31415,
        "protocol": "MUUFL-Inductive-v1-confirmation",
        "experiment": "muufl_inductive_v1_confirmation_competitive_epg_split31415",
    },
    "Trento": {
        "patch": 7, "split": 42,
        "protocol": "Trento-Inductive-v1",
        "experiment": "trento_inductive_v1_competitive_epg_split42",
    },
}
STAGES = (("Warm-up", "epg_warmup"), ("CPST", "epg_active"), ("Refinement", "epg_final"))


def patches(hsi: np.ndarray, lidar: np.ndarray, coords: np.ndarray, patch_size: int, batch_size: int, device: torch.device):
    pad = patch_size // 2
    hsi_pad = np.pad(hsi, ((pad, pad), (pad, pad), (0, 0)), mode="constant")
    if lidar.ndim == 2:
        lidar = lidar[..., None]
    lidar_pad = np.pad(lidar, ((pad, pad), (pad, pad), (0, 0)), mode="constant")
    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start:start + batch_size]
        hsi_batch = np.stack([np.moveaxis(hsi_pad[r:r + patch_size, c:c + patch_size], -1, 0) for r, c in batch_coords])
        lidar_batch = np.stack([np.moveaxis(lidar_pad[r:r + patch_size, c:c + patch_size], -1, 0) for r, c in batch_coords])
        yield torch.from_numpy(hsi_batch.astype(np.float32)).to(device), torch.from_numpy(lidar_batch.astype(np.float32)).to(device)


def selected_test_pixels(dataset: str, gt: np.ndarray, maximum: int) -> tuple[np.ndarray, np.ndarray]:
    config = CONFIG[dataset]
    mask_path = ROOT / "protocols" / config["protocol"] / f"split_{config['split']}" / "test_mask.mat"
    mask = sio.loadmat(mask_path)["test_mask"].astype(bool)
    coordinates, labels = [], []
    for class_id in range(1, DATASET_CONFIG[dataset]["n_classes"] + 1):
        class_coords = np.argwhere(mask & (gt == class_id))
        # argwhere ordering is deterministic; this is sampling, not selection by outcome.
        class_coords = class_coords[:maximum]
        coordinates.append(class_coords)
        labels.append(np.full(len(class_coords), class_id, dtype=int))
    return np.concatenate(coordinates), np.concatenate(labels)


def model_path(dataset: str, checkpoint: str) -> Path:
    experiment = CONFIG[dataset]["experiment"]
    return ROOT / "models" / "experiments" / experiment / dataset / f"{dataset}_{checkpoint}.pt"


def extract(dataset: str, maximum: int, device: torch.device) -> list[dict[str, str]]:
    hsi, lidar, _, _, gt = load_data(dataset)
    gt = np.asarray(gt, dtype=int)
    gt[gt < 0] = 0
    experiment = CONFIG[dataset]["experiment"]
    stats = ROOT / "results" / "experiments" / experiment / dataset / "normalization_stats.json"
    hsi, lidar = normalize_with_stats(np.asarray(hsi, dtype=np.float32), np.asarray(lidar, dtype=np.float32), str(stats))
    coordinates, labels = selected_test_pixels(dataset, gt, maximum)
    dataset_config = DATASET_CONFIG[dataset]
    stage_features = []
    for stage, checkpoint in STAGES:
        checkpoint_path = model_path(dataset, checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
        model = S2ENet(dataset_config["input_channels_hsi"], dataset_config["input_channels_lidar"],
                       dataset_config["n_classes"], CONFIG[dataset]["patch"], dropout_rate=0.1).to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        model.eval()
        batches = []
        with torch.no_grad():
            for hsi_batch, lidar_batch in patches(hsi, lidar, coordinates, CONFIG[dataset]["patch"], 256, device):
                _, embedding = model(hsi_batch, lidar_batch, return_embedding=True)
                batches.append(embedding.cpu().numpy())
        stage_features.append((stage, np.concatenate(batches, axis=0)))
    stacked = np.concatenate([features for _, features in stage_features], axis=0)
    perplexity = min(30, max(5, (len(stacked) - 1) // 3))
    projection = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=2026).fit_transform(stacked)
    output, offset = [], 0
    for stage, features in stage_features:
        stage_projection = projection[offset:offset + len(features)]
        offset += len(features)
        for (x, y), class_id in zip(stage_projection, labels):
            output.append({"dataset": dataset, "stage": stage, "x": f"{x:.8f}", "y": f"{y:.8f}",
                           "class_id": str(class_id), "class_name": DATASET_CONFIG[dataset]["class_names"][class_id - 1]})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract data-faithful stage embeddings from saved checkpoints.")
    parser.add_argument("--dataset", choices=("MUUFL", "Trento", "both"), default="both")
    parser.add_argument("--max-per-class", type=int, default=250)
    args = parser.parse_args()
    if args.max_per_class < 10:
        raise ValueError("--max-per-class must be at least 10")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = tuple(CONFIG) if args.dataset == "both" else (args.dataset,)
    rows = []
    for dataset in datasets:
        print(f"Extracting {dataset} on {device}...")
        rows.extend(extract(dataset, args.max_per_class, device))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("dataset", "stage", "x", "y", "class_id", "class_name"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote stage embeddings: {OUT}")


if __name__ == "__main__":
    main()
