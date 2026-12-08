"""Run main_epg.main() as one of two comparison baselines, without editing any pipeline file.

ELEC_BASELINE=seeds_only     S2ENet trained on the labeled seeds only: the prototype-guided initial pool is
                             emptied and the expansion and refinement steps do nothing.
ELEC_BASELINE=self_training  Confidence-based self-training with the same network and schedule: the
                             prototype-guided initial pool is emptied (its instances go back to the
                             preparation pool), and progressive expansion and refinement run unchanged.
ELEC_BASELINE_LOG=<out.json> receives the pool size at initialization and at the end of training.
ELEC_SMOKE=1 shrinks the schedule for a plumbing test (never for reported runs).

Usage (normally via run_sota_queue.py), from the repository root:
    ELEC_BASELINE=seeds_only ELEC_BASELINE_LOG=out.json python baseline_launcher.py <main_epg.py arguments>
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if Path.cwd().resolve() != ROOT:
    raise SystemExit(f'Run from the repository root ({ROOT}); main_epg uses relative paths.')
sys.path.insert(0, str(ROOT))

import train_epg  # noqa: E402
import main_epg  # noqa: E402

MODE = os.environ.get('ELEC_BASELINE')
LOG_PATH = os.environ.get('ELEC_BASELINE_LOG')
if MODE not in ('seeds_only', 'self_training') or not LOG_PATH:
    raise SystemExit('Set ELEC_BASELINE to seeds_only or self_training and ELEC_BASELINE_LOG to an output .json')
SMOKE = os.environ.get('ELEC_SMOKE') == '1'
record = {'mode': MODE, 'argv': sys.argv[1:]}

_orig_select = main_epg.epg_sample_selection


def _select(*args, **kwargs):
    pool, prep = _orig_select(*args, **kwargs)
    status = np.asarray(pool['status'])
    keep = status == 'gold'
    removed = np.asarray(pool['coords']).reshape(-1, 2)[~keep]
    prep = prep.copy()
    if len(removed):
        prep[removed[:, 0], removed[:, 1]] = True  # admitted instances return to the unlabeled pool
    for key in ('coords', 'labels', 'confidences', 'status'):
        pool[key] = np.asarray(pool[key])[keep]
    record.update(init_pool=int(keep.sum()), removed_prototype_pseudo_labels=int((~keep).sum()),
                  preparation_size=int(prep.sum()))
    print(f'[baseline:{MODE}] initial pool reduced to {int(keep.sum())} labeled seeds '
          f'({int((~keep).sum())} prototype-guided pseudo-labels returned to the preparation pool)', flush=True)
    return pool, prep


main_epg.epg_sample_selection = _select

if MODE == 'seeds_only':
    # train_cpst looks these names up in train_epg's globals at call time.
    train_epg.cou_step = lambda *a, **k: 0
    train_epg.fiu_step = lambda *a, **k: 0

_orig_train_cpst = main_epg.train_cpst


def _train_cpst(*args, **kwargs):
    model, pool = _orig_train_cpst(*args, **kwargs)
    status = np.asarray(pool.training_pool['status'])
    record.update(final_pool=int(len(status)), final_status={str(s): int((status == s).sum()) for s in np.unique(status)})
    return model, pool


main_epg.train_cpst = _train_cpst

if SMOKE:
    _orig_cfg = main_epg.get_training_config

    def _smoke_cfg(name=None):
        cfg = _orig_cfg(name)
        cfg['warmup']['epochs'] = 1
        cfg['active_learning'].update(epochs=4, cou_interval=2, fiu_interval=2)
        cfg['refinement']['epochs'] = 1
        return cfg

    main_epg.get_training_config = _smoke_cfg

if __name__ == '__main__':
    sys.argv = ['main_epg.py'] + sys.argv[1:]
    try:
        main_epg.main()
    finally:
        out = Path(LOG_PATH)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=1), encoding='utf-8')
