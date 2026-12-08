"""Run one re-implemented published method over every run of the protocol (or one run) and write one JSON per run.

Usage, from the repository root:
    python electronics_revision/sota_networks/run_baselines.py --method glt_net --dataset MUUFL
    python electronics_revision/sota_networks/run_baselines.py --method glt_net --dataset Trento --split 42 --seed 2026
    python electronics_revision/sota_networks/run_baselines.py --method glt_net --dataset MUUFL --smoke   (plumbing test)

Each adapter in adapters/<method>.py defines
    INFO = dict(name=..., paper=..., code_url=..., code_commit=..., notes=...)
    def train_predict(split: common.Split, seed: int, device: str, smoke: bool) -> (pred_labels_1_to_K, extra_dict)
Finished runs are skipped (resume). Smoke runs are written to results/sota/networks_smoke and never reported.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def code_sha(method: str) -> str:
    """Hash of the code that determines a run: common.py and every adapters/<family>*.py file, where the family is the
    method name up to its first underscore (pgs2net_aligned -> pgs2net*.py, so the base adapter and port are included)."""
    family = method.split('_')[0]
    files = [HERE / 'common.py'] + sorted((HERE / 'adapters').glob(f'{family}*.py'))
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode() + b'\0' + p.read_bytes())
    return h.hexdigest()


def is_current(out: Path, sha: str) -> bool:
    """A finished run counts only if it was produced by the current code; otherwise it is moved aside."""
    if not out.exists():
        return False
    try:
        ok = json.loads(out.read_text(encoding='utf-8')).get('code_sha256') == sha
    except (OSError, ValueError):
        ok = False
    if not ok:
        stale = out.parents[2] / (out.parents[1].name + '_stale') / out.parent.name
        stale.mkdir(parents=True, exist_ok=True)
        out.replace(stale / f'{out.stem}.{time.strftime("%Y%m%d-%H%M%S")}.json')
        print('code changed since this run; moved aside and re-running:', out.name, flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True)
    ap.add_argument('--dataset', required=True, choices=list(common.PROTOCOLS))
    ap.add_argument('--split', type=int)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()

    adapter = importlib.import_module(f'adapters.{a.method}')
    adapter_file = Path(adapter.__file__)
    sha = code_sha(a.method)
    out_root = common.RESULTS if not a.smoke else common.RESULTS.parent / 'networks_smoke'
    failures = 0
    for split_seed, split_dir, seed in common.protocol_runs(a.dataset):
        if (a.split is not None and split_seed != a.split) or (a.seed is not None and seed != a.seed):
            continue
        out = out_root / a.method / f'{a.dataset}_split{split_seed}_m{seed}.json'
        if not a.force and is_current(out, sha):
            print('done already:', out.name, flush=True)
            continue
        split = common.load_split(a.dataset, split_dir, split_seed)
        common.set_seed(seed)
        t0 = time.time()
        try:
            pred, extra = adapter.train_predict(split, seed, a.device, a.smoke)
        except Exception:  # keep the queue going; the failure is recorded and the run stays missing
            failures += 1
            traceback.print_exc()
            err = out.with_suffix('.error.txt')
            err.parent.mkdir(parents=True, exist_ok=True)
            err.write_text(traceback.format_exc(), encoding='utf-8')
            continue
        m = common.score(pred, split)
        rec = dict(method=a.method, info=adapter.INFO, dataset=a.dataset, split=split_seed, seed=seed,
                   smoke=a.smoke, n_seeds=int(len(split.seeds_y)), n_unlabeled=int(len(split.unl_rc)),
                   n_test=int(len(split.test_y)), support_sha256=split.support_sha256, test_sha256=split.test_sha256,
                   seconds=round(time.time() - t0, 1), code_sha256=sha, adapter_sha256=file_sha(adapter_file),
                   common_sha256=file_sha(HERE / 'common.py'), python=sys.version.split()[0],
                   platform=platform.platform(), extra=extra, **m)
        try:
            import torch
            rec.update(torch=torch.__version__, cuda=torch.version.cuda)
            rec['gpu'] = torch.cuda.get_device_name(0) if (a.device != 'cpu' and torch.cuda.is_available()) else None
        except Exception as e:  # never lose a finished run over a device-name lookup
            rec['gpu'] = f'unavailable ({type(e).__name__})' 
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1), encoding='utf-8')
        print(f'{a.method} {a.dataset} split {split_seed} seed {seed}: OA {m["OA"]:.2f} AA {m["AA"]:.2f} '
              f'kappa {m["kappa"]:.2f} ({rec["seconds"]} s)', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
