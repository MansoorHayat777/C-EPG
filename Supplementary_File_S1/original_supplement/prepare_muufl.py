"""Convert the downloaded official MUUFL archive to PGPL's expected layout."""

from __future__ import annotations

import os

import numpy as np
import scipy.io as sio


def main() -> None:
    data_root = os.environ.get("PGPL_DATA_ROOT", os.path.join(os.path.dirname(__file__), "data"))
    source = os.path.join(
        data_root,
        "MUUFL",
        "GatorSense-MUUFLGulfport-695222a",
        "MUUFLGulfportSceneLabels",
        "muufl_gulfport_campus_1_hsi_220_label.mat",
    )
    if not os.path.isfile(source):
        raise FileNotFoundError(f"Official MUUFL source file not found: {source}")

    print("Converting the official MUUFL archive...")
    scene = sio.loadmat(source)["hsi"][0, 0]
    hsi = np.asarray(scene["Data"], dtype=np.float32)
    # `z` holds the co-registered DEM and intensity rasters (H x W x 2).
    lidar = np.asarray(scene["Lidar"][0, 0]["z"][0, 0], dtype=np.float32)
    gt = np.asarray(scene["sceneLabels"][0, 0]["labels"], dtype=np.int16)
    gt[gt < 0] = 0

    train = np.zeros_like(gt)
    rng = np.random.default_rng(0)
    for class_id in range(1, 12):
        coords = np.argwhere(gt == class_id)
        if len(coords) < 150:
            raise ValueError(f"Class {class_id} contains only {len(coords)} labeled pixels.")
        selected = coords[rng.choice(len(coords), size=150, replace=False)]
        train[selected[:, 0], selected[:, 1]] = class_id
    test = gt.copy()
    test[train > 0] = 0

    output_dir = os.path.join(data_root, "MUUFL")
    sio.savemat(os.path.join(output_dir, "HSI.mat"), {"HSI": hsi})
    sio.savemat(os.path.join(output_dir, "LiDAR.mat"), {"LiDAR": lidar})
    sio.savemat(os.path.join(output_dir, "mask_train_150.mat"), {"mask_train": train})
    sio.savemat(os.path.join(output_dir, "mask_test_150.mat"), {"mask_test": test})
    sio.savemat(os.path.join(output_dir, "gt.mat"), {"gt": gt})
    print(f"MUUFL is ready at: {output_dir}")
    print(f"HSI shape: {hsi.shape}; LiDAR shape: {lidar.shape}; training samples: {np.count_nonzero(train)}")


if __name__ == "__main__":
    main()
