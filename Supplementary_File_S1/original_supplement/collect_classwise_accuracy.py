"""Collect mean class-wise test accuracy from completed matched PGPL/C-EPG runs."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.io as sio


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_figure_inputs" / "classwise_accuracy.csv"
CLASS_NAMES = {
    "MUUFL": ("Trees", "Mostly grass", "Mixed ground surface", "Dirt and sand", "Road", "Water", "Building shadow", "Building", "Sidewalk", "Yellow curb", "Cloth panels"),
    "Trento": ("Apple trees", "Buildings", "Ground", "Wood", "Vineyard", "Roads"),
}
CONFIGS = {
    "MUUFL": [
        ("confirmation_pgpl_baseline", "confirmation_competitive_epg", (31415, 27182, 16180, 57721, 86753)),
        ("confirmation_pgpl_seed1337", "confirmation_competitive_epg_seed1337", (31415, 27182, 16180, 57721, 86753)),
        ("confirmation_pgpl_seed3407", "confirmation_competitive_epg_seed3407", (31415, 27182, 16180, 57721, 86753)),
    ],
    "Trento": [("pgpl_baseline", "competitive_epg", (42, 123, 2021, 3407, 9999))],
}


def ground_truth(dataset: str) -> np.ndarray:
    filename = "gt.mat"
    key = "gt"
    gt = sio.loadmat(ROOT / "data" / dataset / filename)[key].astype(int)
    gt[gt < 0] = 0
    return gt


def result_dir(dataset: str, name: str, split: int) -> Path:
    return ROOT / "results" / "experiments" / f"{dataset.lower()}_inductive_v1_{name}_split{split}" / dataset


def test_mask(dataset: str, split: int) -> np.ndarray:
    protocol = "MUUFL-Inductive-v1-confirmation" if dataset == "MUUFL" else "Trento-Inductive-v1"
    return sio.loadmat(ROOT / "protocols" / protocol / f"split_{split}" / "test_mask.mat")["test_mask"].astype(bool)


def main() -> None:
    values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for dataset, groups in CONFIGS.items():
        gt = ground_truth(dataset)
        for baseline, cepg, splits in groups:
            for split in splits:
                mask = test_mask(dataset, split)
                for method, name in (("PGPL", baseline), ("C-EPG", cepg)):
                    prediction_path = result_dir(dataset, name, split) / "full_inference_map.npy"
                    if not prediction_path.is_file():
                        raise FileNotFoundError(f"Missing completed prediction map: {prediction_path}")
                    prediction = np.load(prediction_path).astype(int)
                    if prediction.shape != gt.shape:
                        raise ValueError(f"Shape mismatch in {prediction_path}")
                    for class_id, class_name in enumerate(CLASS_NAMES[dataset], start=1):
                        class_mask = mask & (gt == class_id)
                        if not class_mask.any():
                            continue
                        values[(dataset, class_name, method)].append(float((prediction[class_mask] == class_id).mean()))
    rows = []
    for (dataset, class_name, method), scores in sorted(values.items()):
        rows.append({"dataset": dataset, "class_name": class_name, "method": method,
                     "accuracy": f"{np.mean(scores):.12f}", "n_splits": len(scores)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("dataset", "class_name", "method", "accuracy", "n_splits"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote class-wise Figure 11 data: {OUT}")


if __name__ == "__main__":
    main()
