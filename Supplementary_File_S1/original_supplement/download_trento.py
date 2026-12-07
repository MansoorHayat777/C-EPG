"""Download the Trento data and store it in PGPL's expected file layout."""

from __future__ import annotations

import os

import numpy as np
import scipy.io as sio
from rs_fusion_datasets import fetch_trento


def _dense(array: object) -> np.ndarray:
    return np.asarray(array.toarray() if hasattr(array, "toarray") else array)


def main() -> None:
    print("Downloading Trento (this can take several minutes)...")
    hsi, dsm, gt, _ = fetch_trento()
    hsi, dsm, gt = _dense(hsi), _dense(dsm), _dense(gt)

    # The fetcher uses channels-first image tensors; PGPL uses H x W x channels.
    if hsi.ndim == 3 and hsi.shape[0] == 63:
        hsi = np.moveaxis(hsi, 0, -1)
    # The source contains DSM and intensity. PGPL uses the DSM only.
    if dsm.ndim == 3 and dsm.shape[0] in (1, 2):
        dsm = dsm[0]
    dsm = np.squeeze(dsm)

    # Create the customary 50-samples-per-class training split reproducibly.
    train = np.zeros_like(gt)
    rng = np.random.default_rng(0)
    for class_id in range(1, 7):
        coords = np.argwhere(gt == class_id)
        if len(coords) < 50:
            raise ValueError(f"Class {class_id} contains only {len(coords)} labeled pixels.")
        selected = coords[rng.choice(len(coords), size=50, replace=False)]
        train[selected[:, 0], selected[:, 1]] = class_id
    test = gt.copy()
    test[train > 0] = 0

    data_root = os.environ.get("PGPL_DATA_ROOT", os.path.join(os.path.dirname(__file__), "data"))
    output_dir = os.path.join(data_root, "Trento")
    os.makedirs(output_dir, exist_ok=True)
    sio.savemat(os.path.join(output_dir, "HSI.mat"), {"HSI": hsi})
    sio.savemat(os.path.join(output_dir, "LiDAR.mat"), {"LiDAR": dsm})
    sio.savemat(os.path.join(output_dir, "TRLabel.mat"), {"TRLabel": train})
    sio.savemat(os.path.join(output_dir, "TSLabel.mat"), {"TSLabel": test})
    sio.savemat(os.path.join(output_dir, "gt.mat"), {"gt": gt})
    print(f"Trento is ready at: {output_dir}")
    print(f"HSI shape: {hsi.shape}; LiDAR shape: {dsm.shape}")


if __name__ == "__main__":
    main()
