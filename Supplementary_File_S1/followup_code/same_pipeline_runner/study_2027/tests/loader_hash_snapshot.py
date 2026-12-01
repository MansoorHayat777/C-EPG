"""Snapshot (or compare) what dataset_epg.load_data and config_epg return for the
submitted datasets, so an additive change (e.g. a new dataset branch) can be
shown not to alter MUUFL, Trento or Houston.

  python study_2027/tests/loader_hash_snapshot.py record  <out.json>
  python study_2027/tests/loader_hash_snapshot.py compare <baseline.json>

Each dataset is loaded twice: with no protocol environment variable (default
masks) and with PGPL_<DS>_SPLIT_DIR = protocols/<DS>-Inductive-v1/split_42.
The hash covers dtype, shape and raw bytes of every returned array. CPU only.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ('MUUFL', 'Trento', 'Houston')
NAMES = ('HSI', 'LiDAR', 'Train', 'Test', 'GT')


def array_digest(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype.str).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return {'sha256': h.hexdigest(), 'dtype': a.dtype.str, 'shape': list(a.shape)}


def snapshot():
    sys.path.insert(0, str(ROOT))
    os.environ.pop('PGPL_DATA_ROOT', None)
    for ds in DATASETS:
        os.environ.pop(f'PGPL_{ds.upper()}_SPLIT_DIR', None)
    from dataset_epg import load_data
    import config_epg
    out = {}
    for ds in DATASETS:
        for mode in ('default', 'split_42'):
            key = f'PGPL_{ds.upper()}_SPLIT_DIR'
            if mode == 'split_42':
                os.environ[key] = str(ROOT / 'protocols' / f'{ds}-Inductive-v1' / 'split_42')
            else:
                os.environ.pop(key, None)
            arrays = load_data(ds)
            os.environ.pop(key, None)
            out[f'{ds}/{mode}'] = {n: array_digest(a) for n, a in zip(NAMES, arrays)}
        cfg = {'dataset': config_epg.get_dataset_config(ds), 'epg': config_epg.get_epg_config(ds),
               'training': config_epg.get_training_config(ds), 'output': config_epg.get_output_config(ds)}
        out[f'{ds}/config'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    return out


def main():
    mode, path = sys.argv[1], Path(sys.argv[2])
    now = snapshot()
    if mode == 'record':
        if path.exists():
            raise SystemExit(f'Refusing to overwrite baseline {path}')
        path.write_text(json.dumps(now, indent=2), encoding='utf-8')
        print(f'Recorded {len(now)} entries to {path}')
        return
    base = json.loads(path.read_text(encoding='utf-8'))
    bad = [k for k in sorted(set(base) | set(now)) if base.get(k) != now.get(k)]
    for k in sorted(now):
        print(('SAME ' if k not in bad else 'DIFF ') + k)
    if bad:
        raise SystemExit(f'{len(bad)} entries differ from baseline: {bad}')
    print(f'All {len(now)} entries identical to {path}')


if __name__ == '__main__':
    main()
