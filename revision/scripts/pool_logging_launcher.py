"""Run main_epg.main() unchanged while recording the training pool after every CPST round.

Used for the MDPI Electronics revision runs G1/G2 (R1.2 class distribution after training,
R3.7 whether progressive expansion compensates for the classes that competition shrinks).

Usage (normally via run_gpu_queue.py):
    ELEC_POOL_LOG=<out.npz> python pool_logging_launcher.py <main_epg.py arguments>

What it does
  * imports main_epg as a module (its __main__ block does not run) and calls main_epg.main()
    with the given arguments; no repository file is modified;
  * wraps CPSTPool.__init__, train_epg.cou_step, train_epg.fiu_step and main_epg.train_cpst so
    that a snapshot (coords, labels, status, ground truth at coords) is taken after pool
    creation, after every expansion (COU) round, after every refinement (FIU) round and when
    CPST returns. Snapshots only read arrays (no RNG call, no in-place change), so the
    training stream is the same as an unwrapped run;
  * ground truth is read from pool.gt_map, which main_epg already passes to the pool for
    diagnostics; it is stored for purity analysis only and never fed back.

ELEC_SMOKE=1 shrinks the schedule (1 warm-up, 4 CPST epochs with rounds at 2, 1 refinement)
for an end-to-end plumbing test on CPU. Never use it for reported runs.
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

import epg_module  # noqa: E402
import train_epg  # noqa: E402
import main_epg  # noqa: E402

LOG_PATH = os.environ.get('ELEC_POOL_LOG')
if not LOG_PATH:
    raise SystemExit('ELEC_POOL_LOG must name the output .npz file')
SMOKE = os.environ.get('ELEC_SMOKE') == '1'
STATUS_CODES = {'gold': 0, 'epg': 1, 'cou': 2}

_snapshots = []
_state = {'round': 0}


def _snap(pool, event, **extra):
    tp = pool.training_pool
    coords = np.asarray(tp['coords'], dtype=np.int64).reshape(-1, 2)
    labels = np.asarray(tp['labels'], dtype=np.int64).reshape(-1)
    status = np.asarray(tp['status']).reshape(-1)
    codes = np.full(len(status), 3, dtype=np.int8)
    for name, code in STATUS_CODES.items():
        codes[status == name] = code
    gt = np.asarray(pool.gt_map)
    gt_at = gt[coords[:, 0], coords[:, 1]].astype(np.int64) if len(coords) else np.zeros(0, np.int64)
    _snapshots.append({'event': event, 'round': _state['round'],
                       'coords': coords.astype(np.int32).copy(), 'labels': labels.astype(np.int16).copy(),
                       'status': codes.copy(), 'gt': gt_at.astype(np.int16).copy(),
                       'preparation_size': int(pool.get_preparation_size()), **extra})


_orig_init = epg_module.CPSTPool.__init__


def _init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    _state['round'] = 0
    _snap(self, 'init')


epg_module.CPSTPool.__init__ = _init

_orig_cou = train_epg.cou_step
_orig_fiu = train_epg.fiu_step


def _pool_arg(args, kwargs):
    return kwargs['pool'] if 'pool' in kwargs else args[1]


def _cou(*args, **kwargs):
    _state['round'] += 1
    added = _orig_cou(*args, **kwargs)
    _snap(_pool_arg(args, kwargs), 'cou', added=int(added or 0),
          conf_threshold=float(kwargs.get('conf_threshold', float('nan'))))
    return added


def _fiu(*args, **kwargs):
    updated = _orig_fiu(*args, **kwargs)
    _snap(_pool_arg(args, kwargs), 'fiu', updated=int(updated or 0))
    return updated


# train_cpst looks these names up in train_epg's globals at call time.
train_epg.cou_step = _cou
train_epg.fiu_step = _fiu

_orig_train_cpst = main_epg.train_cpst


def _train_cpst(*args, **kwargs):
    model, pool = _orig_train_cpst(*args, **kwargs)
    _snap(pool, 'final')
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


def _save():
    out = Path(LOG_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    sizes = np.array([len(s['labels']) for s in _snapshots], dtype=np.int64)
    meta = [{k: v for k, v in s.items() if k not in ('coords', 'labels', 'status', 'gt')} for s in _snapshots]
    cat = lambda key, dt, shape: (np.concatenate([s[key] for s in _snapshots]) if _snapshots
                                  else np.zeros(shape, dt))
    tmp = out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, offsets=np.r_[0, np.cumsum(sizes)],
                        coords=cat('coords', np.int32, (0, 2)), labels=cat('labels', np.int16, 0),
                        status=cat('status', np.int8, 0), gt=cat('gt', np.int16, 0),
                        meta=np.array(json.dumps({'snapshots': meta, 'argv': sys.argv[1:],
                                                  'smoke': SMOKE, 'status_codes': STATUS_CODES})))
    os.replace(tmp, out)


if __name__ == '__main__':
    sys.argv = ['main_epg.py', *sys.argv[1:]]
    main_epg.main()
    if not _snapshots:
        raise SystemExit('No pool snapshot was recorded; CPST did not run')
    _save()
    print(f'Pool log: {len(_snapshots)} snapshots -> {LOG_PATH}')
