"""Run resumable patch-size and Top-K/quota sweeps for manuscript figures."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "paper_figure_inputs"
CONFIG = {
    "MUUFL": {"patches": (7, 9, 11), "default_patch": 9, "seed": 2026,
              "seeds": "protocols/MUUFL-Inductive-v1-confirmation/split_31415/seeds_muufl.json"},
    "Trento": {"patches": (5, 7, 9), "default_patch": 7, "seed": 2026,
               "seeds": "protocols/Trento-Inductive-v1/split_42/seeds_trento.json"},
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fields: tuple[str, ...], values: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)


def run(command: list[str], dataset: str, experiment: str, dry_run: bool) -> dict[str, str] | None:
    print("\nRunning:", " ".join(command))
    if dry_run:
        return None
    subprocess.run(command, cwd=ROOT, check=True)
    summary_path = ROOT / "results" / "experiments" / experiment / dataset / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {key: str(summary[key]) for key in ("oa", "aa", "kappa")}


def base_command(dataset: str, experiment: str, patch: int) -> list[str]:
    config = CONFIG[dataset]
    return [
        sys.executable, "main_epg.py", "--dataset", dataset, "--patch-size", str(patch),
        "--strict-inductive", "--seeds-path", config["seeds"], "--random-seed", str(config["seed"]),
        "--epg-competitive", "--experiment", experiment, "--skip-visualization",
    ]


def patch_sweep(datasets: tuple[str, ...], prefix: str, dry_run: bool) -> None:
    target = INPUTS / "patch_size_sensitivity.csv"
    output = read_csv(target)
    complete = {(item["dataset"], int(item["patch_size"])) for item in output}
    for dataset in datasets:
        for patch in CONFIG[dataset]["patches"]:
            if (dataset, patch) in complete:
                print(f"Skipping completed {dataset} patch={patch}")
                continue
            experiment = f"{prefix}_{dataset.lower()}_p{patch}"
            summary = run(base_command(dataset, experiment, patch), dataset, experiment, dry_run)
            if summary is not None:
                output.append({"dataset": dataset, "patch_size": str(patch), **summary, "experiment": experiment})
                write_csv(target, ("dataset", "patch_size", "oa", "aa", "kappa", "experiment"), output)
    if not dry_run:
        print(f"Patch-size data written to: {target}")


def curriculum_sweep(datasets: tuple[str, ...], prefix: str, dry_run: bool) -> None:
    target = INPUTS / "curriculum_sensitivity.csv"
    output = read_csv(target)
    complete = {(item["dataset"], float(item["top_k"]), int(item["quota"])) for item in output}
    for dataset in datasets:
        for top_k in (0.05, 0.10, 0.20):
            for quota in (25, 50, 100):
                if (dataset, top_k, quota) in complete:
                    print(f"Skipping completed {dataset} Top-K={top_k} quota={quota}")
                    continue
                experiment = f"{prefix}_{dataset.lower()}_k{top_k:.2f}_q{quota}".replace(".", "p")
                command = base_command(dataset, experiment, CONFIG[dataset]["default_patch"])
                command.extend(("--epg-topk", str(top_k), "--cou-quota", str(quota)))
                summary = run(command, dataset, experiment, dry_run)
                if summary is not None:
                    output.append({"dataset": dataset, "top_k": str(top_k), "quota": str(quota), **summary, "experiment": experiment})
                    write_csv(target, ("dataset", "top_k", "quota", "oa", "aa", "kappa", "experiment"), output)
    if not dry_run:
        print(f"Curriculum data written to: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable manuscript sensitivity sweeps.")
    parser.add_argument("suite", choices=("patch", "curriculum"))
    parser.add_argument("--dataset", choices=("MUUFL", "Trento", "both"), default="both")
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    datasets = tuple(CONFIG) if args.dataset == "both" else (args.dataset,)
    prefix = args.prefix or ("paper_fig6_patch" if args.suite == "patch" else "paper_fig7_curriculum")
    if args.suite == "patch":
        patch_sweep(datasets, prefix, args.dry_run)
    else:
        curriculum_sweep(datasets, prefix, args.dry_run)


if __name__ == "__main__":
    main()
