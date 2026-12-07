"""Run reproducible EPG threshold sensitivity sweeps for manuscript Figure 5.

Each dataset uses one preregistered inductive split, one model seed, and its
default patch size. Results are written incrementally to the exact CSV schema
consumed by ``generate_figures_4_to_11.py threshold``.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG = {
    "MUUFL": {
        "patch": 9, "seed": 2026,
        "seeds": "protocols/MUUFL-Inductive-v1-confirmation/split_31415/seeds_muufl.json",
        "sam": (0.18, 0.24, 0.30), "height": (1.0, 2.0, 3.0),
    },
    "Trento": {
        "patch": 7, "seed": 2026,
        "seeds": "protocols/Trento-Inductive-v1/split_42/seeds_trento.json",
        "sam": (0.25, 0.35, 0.45), "height": (0.3, 0.6, 0.9),
    },
}


def output_path() -> Path:
    return ROOT / "paper_figure_inputs" / "threshold_sensitivity.csv"


def existing_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, values: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("dataset", "t_sam", "t_h", "oa", "aa", "kappa", "experiment")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EPG threshold sensitivity sweeps.")
    parser.add_argument("--dataset", choices=("MUUFL", "Trento", "both"), default="both")
    parser.add_argument("--prefix", default="paper_fig5_threshold")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    datasets = tuple(CONFIG) if args.dataset == "both" else (args.dataset,)
    target = output_path()
    results = existing_rows(target)
    done = {(row["dataset"], float(row["t_sam"]), float(row["t_h"])) for row in results}
    for dataset in datasets:
        config = CONFIG[dataset]
        for t_sam in config["sam"]:
            for t_h in config["height"]:
                key = (dataset, t_sam, t_h)
                if key in done:
                    print(f"Skipping completed {dataset} T_sam={t_sam} T_h={t_h}")
                    continue
                slug = f"{dataset.lower()}_sam{t_sam:.2f}_h{t_h:.2f}".replace(".", "p")
                experiment = f"{args.prefix}_{slug}"
                command = [
                    sys.executable, "main_epg.py", "--dataset", dataset,
                    "--patch-size", str(config["patch"]), "--strict-inductive",
                    "--seeds-path", config["seeds"], "--random-seed", str(config["seed"]),
                    "--epg-t-sam", str(t_sam), "--epg-t-h", str(t_h),
                    "--experiment", experiment, "--skip-visualization",
                ]
                print("\nRunning:", " ".join(command))
                if args.dry_run:
                    continue
                subprocess.run(command, cwd=ROOT, check=True)
                summary_path = ROOT / "results" / "experiments" / experiment / dataset / "summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                results.append({
                    "dataset": dataset, "t_sam": str(t_sam), "t_h": str(t_h),
                    "oa": str(summary["oa"]), "aa": str(summary["aa"]),
                    "kappa": str(summary["kappa"]), "experiment": experiment,
                })
                write_rows(target, results)
    if not args.dry_run:
        print(f"\nThreshold data written to: {target}")


if __name__ == "__main__":
    main()
