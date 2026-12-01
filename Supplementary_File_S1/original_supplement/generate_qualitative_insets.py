"""Generate reproducible, coordinate-faithful qualitative comparison assets.

Unlike the earlier display assets, this script writes every full map at the
native spatial array resolution.  The ROI coordinates are therefore used both
to crop the insets and to draw the overview boxes in the *same* pixel system.
The resulting boxes exactly delimit their companion insets.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from generate_paper_fig4_assets import (
    CONFIGS,
    PALETTES,
    ROOT,
    choose_rois,
    experiment_dir,
    load_source,
    read_oa,
)


OUT = ROOT / "paper_assets" / "qualitative_comparison"
CLASS_NAMES = {
    "MUUFL": [
        "Trees", "Mostly grass", "Mixed ground surface", "Dirt and sand",
        "Road", "Water", "Building shadow", "Building", "Sidewalk",
        "Yellow curb", "Cloth panels",
    ],
    "Trento": ["Apple trees", "Buildings", "Ground", "Wood", "Vineyard", "Roads"],
}


def median_pair(dataset: str) -> dict:
    """Select a run by median paired OA delta; never by visual appearance."""
    pairs = []
    for model_seed, baseline_name, method_name, splits in CONFIGS[dataset]:
        for split in splits:
            baseline_dir = experiment_dir(dataset, baseline_name, split)
            method_dir = experiment_dir(dataset, method_name, split)
            pairs.append({
                "model_seed": model_seed,
                "split": split,
                "baseline_dir": baseline_dir,
                "method_dir": method_dir,
                "oa_delta_cepg_minus_pgpl": read_oa(method_dir) - read_oa(baseline_dir),
            })
    return sorted(pairs, key=lambda item: item["oa_delta_cepg_minus_pgpl"])[len(pairs) // 2]


def label_image(labels: np.ndarray, palette: list[str]) -> Image.Image:
    """Render a label array one-for-one: output width/height equal input W/H."""
    from matplotlib.colors import to_rgb

    rgb = np.full((*labels.shape, 3), 255, dtype=np.uint8)
    for class_id, colour in enumerate(palette, start=1):
        rgb[labels == class_id] = np.round(np.asarray(to_rgb(colour)) * 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def outlined_overview(image: Image.Image, rois: list[tuple[int, int, int, int]]) -> Image.Image:
    """Draw contrast-safe boxes at raw-array coordinates, with no rescaling."""
    result = image.copy()
    draw = ImageDraw.Draw(result)
    line_width = max(1, min(image.width, image.height) // 180)
    font = ImageFont.load_default()
    for index, (top, left, height, width) in enumerate(rois, start=1):
        box = (left, top, left + width - 1, top + height - 1)
        # Black outer stroke + white inner stroke remains legible on any class.
        draw.rectangle(box, outline="black", width=line_width + 2)
        draw.rectangle(box, outline="white", width=line_width)
        label = f"R{index}"
        text_box = draw.textbbox((left, top), label, font=font)
        pad = 2
        draw.rectangle(
            (left, top, text_box[2] + pad * 2, text_box[3] + pad * 2), fill="black"
        )
        draw.text((left + pad, top + pad), label, fill="white", font=font)
    return result


def legend(dataset: str, target: Path) -> None:
    names, colours = CLASS_NAMES[dataset], PALETTES[dataset]
    box_width, box_height, columns = 142, 32, 4
    rows = int(np.ceil(len(names) / columns))
    canvas = Image.new("RGB", (columns * box_width, rows * box_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, (name, colour) in enumerate(zip(names, colours)):
        col, row = index % columns, index // columns
        x, y = col * box_width, row * box_height
        draw.rectangle((x + 1, y + 2, x + 22, y + 23), fill=colour, outline="black", width=1)
        draw.text((x + 27, y + 8), name, fill="black", font=font)
    canvas.save(target)


def write_dataset(dataset: str) -> None:
    selection = median_pair(dataset)
    _, _, gt = load_source(dataset)
    pgpl = np.load(selection["baseline_dir"] / "full_inference_map.npy").astype(int)
    cepg = np.load(selection["method_dir"] / "full_inference_map.npy").astype(int)
    if gt.shape != pgpl.shape or gt.shape != cepg.shape:
        raise ValueError(f"Spatial shape mismatch for {dataset}: {gt.shape}, {pgpl.shape}, {cepg.shape}")

    # ROI selection is data-driven: two separated windows with the strongest
    # local C-EPG-correct / PGPL-incorrect balance.  It is not hand-picked.
    rois = choose_rois(gt, pgpl, cepg)
    target = OUT / dataset.lower()
    full_dir, crop_dir = target / "full_maps", target / "insets"
    full_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    maps = {
        "ground_truth": label_image(gt, PALETTES[dataset]),
        "pgpl_prediction": label_image(pgpl, PALETTES[dataset]),
        "cepg_prediction": label_image(cepg, PALETTES[dataset]),
    }
    for name, image in maps.items():
        image.save(full_dir / f"{name}.png")
        outlined_overview(image, rois).save(full_dir / f"{name}_with_correct_boxes.png")

    for index, (top, left, height, width) in enumerate(rois, start=1):
        roi_dir = crop_dir / f"roi_{index}"
        roi_dir.mkdir(exist_ok=True)
        for name, image in maps.items():
            # Direct PIL crop on the native-resolution image uses the same
            # (left, top, width, height) coordinates as outlined_overview.
            image.crop((left, top, left + width, top + height)).save(roi_dir / f"{name}.png")

    legend(dataset, target / "class_legend.png")
    # Flat, numbered package for an external composition tool.  The order is
    # deliberately explicit so no crop can be paired with the wrong overview.
    upload_dir = target / "upload_dir"
    upload_dir.mkdir(exist_ok=True)
    package = [
        (full_dir / "ground_truth_with_correct_boxes.png", "01_ground_truth_with_correct_boxes.png"),
        (full_dir / "pgpl_prediction_with_correct_boxes.png", "02_pgpl_with_correct_boxes.png"),
        (full_dir / "cepg_prediction_with_correct_boxes.png", "03_cepg_with_correct_boxes.png"),
        (crop_dir / "roi_1" / "ground_truth.png", "04_roi1_ground_truth.png"),
        (crop_dir / "roi_1" / "pgpl_prediction.png", "05_roi1_pgpl.png"),
        (crop_dir / "roi_1" / "cepg_prediction.png", "06_roi1_cepg.png"),
        (crop_dir / "roi_2" / "ground_truth.png", "07_roi2_ground_truth.png"),
        (crop_dir / "roi_2" / "pgpl_prediction.png", "08_roi2_pgpl.png"),
        (crop_dir / "roi_2" / "cepg_prediction.png", "09_roi2_cepg.png"),
        (target / "class_legend.png", "10_verified_class_legend.png"),
    ]
    for source, filename in package:
        shutil.copy2(source, upload_dir / filename)
    manifest = {
        "dataset": dataset,
        "selection_rule": "median paired OA delta; ROIs are two non-overlapping windows maximizing local (C-EPG correct, PGPL incorrect) minus (PGPL correct, C-EPG incorrect)",
        "selected_model_seed": selection["model_seed"],
        "selected_split": selection["split"],
        "oa_delta_cepg_minus_pgpl": selection["oa_delta_cepg_minus_pgpl"],
        "roi_coordinate_system": "native full-map pixel coordinates: (top, left, height, width)",
        "rois": rois,
        "guarantee": "Each overview PNG and its inset PNGs were derived from the same native-resolution pixel array; box coordinates equal crop coordinates.",
        "class_names": CLASS_NAMES[dataset],
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    for dataset in ("MUUFL", "Trento"):
        write_dataset(dataset)
    print(f"Wrote coordinate-faithful qualitative assets to: {OUT}")


if __name__ == "__main__":
    main()
