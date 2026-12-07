"""Sequential GPU queue for the MDPI Electronics revision runs G1 and G2.

  G1  pool dynamics: MUUFL and Trento development splits, rho=10%, independent vs competitive,
      archived candidate caches (lambda=0.04); model seeds 2026 (both datasets) and
      1337, 3407 (MUUFL). Every run records the training pool after each CPST round.
  G2  lambda sweep: lambda in {0.01, 0.25, 1.0} (caches from build_lambda_caches.py),
      same splits, rho=10%, seed 2026. The lambda=0.04 cell is the G1 seed-2026 run
      (identical command and cache bytes), so it is not trained twice.

Every run is main_epg.py with the archived follow-up-runner arguments, launched through
pool_logging_launcher.py, writing to results/experiments/elec_<...>/<Dataset>/.
Resumable: re-running skips VALIDATED jobs; a crashed job's partial output folder is renamed
(never deleted) and the job is re-run. Validation: summary.json metrics, the admitted pool
equals the expected selection exactly, and the pool log's initial snapshot equals seeds +
that selection.

Examples (repository root, base conda):
  python electronics_revision/scripts/run_gpu_queue.py --job g1 --seeds 2026 --dry-run
  python electronics_revision/scripts/run_gpu_queue.py --job g1 --seeds 2026
  python electronics_revision/scripts/run_gpu_queue.py --job g2
  python electronics_revision/scripts/run_gpu_queue.py --job g1 --seeds 1337,3407 --datasets MUUFL
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ELEC = ROOT / 'electronics_revision'
GPU = ELEC / 'results' / 'gpu'
LAUNCHER = ELEC / 'scripts' / 'pool_logging_launcher.py'
PATCH = {'MUUFL': 9, 'Trento': 7}
SPLITS = (42, 123, 2021, 3407, 9999)
METHODS = ('independent', 'pre_admission_competitive')
RHO = 0.10
SOURCE_FILES = ('main_epg.py', 'epg_module.py', 'dataset_epg.py', 'train_epg.py', 'S2Enet.py',
                'config_epg.py', 'test.py', 'seed_utils.py', 'generate_seeds.py', 'module.py',
                'mpsc_loss.py', 'study_2027/selectors/__init__.py',
                'study_2027/selectors/common.py',
                'electronics_revision/scripts/pool_logging_launcher.py')
# Not part of config_hash (so adding files keeps earlier VALIDATED manifests valid); recorded per
# run and checked for changes during a queue (see source_snapshot / main).


def source_snapshot():
    return {n: sha256(ROOT / n) for n in SOURCE_FILES if (ROOT / n).exists()}


def live_queue_jobs():
    """Non-smoke jobs whose manifest says RUNNING and whose stdout log changed in the last 10 min."""
    live = []
    for m in (GPU / 'manifests').glob('elec_*.json'):
        try:
            man = json.loads(m.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if man.get('status') != 'RUNNING' or man.get('smoke'):
            continue
        log = GPU / 'logs' / f'{m.stem}.stdout.log'
        if log.exists() and time.time() - log.stat().st_mtime < 600:
            live.append(m.stem)
    return live


def acquire_lock():
    """OS-level lock released automatically when this process exits (also on crash/Ctrl+C)."""
    import msvcrt
    GPU.mkdir(parents=True, exist_ok=True)
    handle = open(GPU / 'queue.lock', 'a+')
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        sys.exit('Another run_gpu_queue.py is running (queue.lock is held). Run only one queue at a time.')
    return handle


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def lam_tag(lam):
    return f'{lam:g}'.replace('.', 'p')


def archived_dir(dataset, split):
    return ROOT / 'study_2027' / 'results' / 'selector_only' / dataset / f'split_{split}' / f'rho_{RHO:.3f}'


def lambda_dir(dataset, split, lam):
    return ELEC / 'caches' / dataset / f'split_{split}' / f'rho_{RHO:.3f}' / f'lam_{lam_tag(lam)}'


def archived_oa(dataset, split, method, seed):
    """OA of the archived follow-up-runner run with the same command (seed 2026 also for indep)."""
    tag = f'{dataset.lower()}_s{split}_r100_{method}' + ('' if seed == 2026 else f'_m{seed}')
    path = ROOT / 'study_2027' / 'results' / 'experiments' / tag / dataset / 'summary.json'
    if path.exists():
        return 100 * float(json.loads(path.read_text(encoding='utf-8'))['oa'])
    return None


def g1_jobs(datasets, seeds, splits):
    out = []
    for ds in datasets:
        for seed in seeds:
            for sp in splits:
                for m in METHODS:
                    d = archived_dir(ds, sp)
                    out.append(dict(group='g1', dataset=ds, split=sp, method=m, seed=seed, lam=0.04,
                                    cache=d / 'candidate_scores.npz', expected=d / f'{m}_selection.npz',
                                    tag=f'elec_g1_{ds.lower()}_s{sp}_r100_{m}_m{seed}'))
    return out


def g2_jobs(datasets, lambdas, splits):
    out = []
    for ds in datasets:
        for lam in lambdas:
            for sp in splits:
                for m in METHODS:
                    d = lambda_dir(ds, sp, lam)
                    out.append(dict(group='g2', dataset=ds, split=sp, method=m, seed=2026, lam=lam,
                                    cache=d / 'candidate_scores.npz', expected=d / f'{m}_selection.npz',
                                    tag=f'elec_g2_{ds.lower()}_s{sp}_r100_lam{lam_tag(lam)}_{m}_m2026'))
    return out


def jobs(job, datasets, seeds, lambdas, splits):
    if job == 'g1':
        return g1_jobs(datasets, seeds, splits)
    if job == 'g2':
        return g2_jobs(datasets, lambdas, splits)
    # 'all' in the planned order: G1 seed 2026 first (doubles as the reproduction check),
    # then the lambda sweep, then the extra MUUFL model seeds.
    extra = [s for s in seeds if s != 2026]
    return (g1_jobs(datasets, [2026], splits) + g2_jobs(datasets, lambdas, splits)
            + (g1_jobs([d for d in datasets if d == 'MUUFL'], extra, splits) if extra else []))


def paths(j):
    out_dir = ROOT / 'results' / 'experiments' / j['tag'] / j['dataset']
    return dict(out_dir=out_dir, model_dir=ROOT / 'models' / 'experiments' / j['tag'] / j['dataset'],
                pool_log=GPU / 'pool_logs' / f'{j["tag"]}.npz', manifest=GPU / 'manifests' / f'{j["tag"]}.json',
                stdout=GPU / 'logs' / f'{j["tag"]}.stdout.log', stderr=GPU / 'logs' / f'{j["tag"]}.stderr.log')


def command(j):
    split_dir = ROOT / 'protocols' / f'{j["dataset"]}-Inductive-v1' / f'split_{j["split"]}'
    return [sys.executable, '-u', str(LAUNCHER), '--dataset', j['dataset'],
            '--patch-size', str(PATCH[j['dataset']]), '--strict-inductive',
            '--seeds-path', str(split_dir / f'seeds_{j["dataset"].lower()}.json'),
            '--random-seed', str(j['seed']), '--experiment', j['tag'],
            '--epg-selector', j['method'], '--epg-topk', str(RHO),
            '--epg-candidate-cache-in', str(j['cache']), '--skip-visualization'], split_dir


def validate(j, p):
    try:
        summary = json.loads((p['out_dir'] / 'summary.json').read_text(encoding='utf-8'))
        for k, lo in (('oa', 0), ('aa', 0), ('kappa', -1)):
            if not lo <= float(summary[k]) <= 1:
                return False, f'invalid {k}', None
        exp = np.load(j['expected'])
        mask = np.load(p['out_dir'] / 'epg_selection_mask.npy')
        labels = np.load(p['out_dir'] / 'epg_labels.npy').ravel()
        ids = np.flatnonzero(mask.ravel())
        if not np.array_equal(ids, exp['selected_ids']):
            return False, 'admitted IDs differ from the expected selection', None
        if not np.array_equal(labels[ids], exp['selected_labels']):
            return False, 'admitted labels differ from the expected selection', None
        log = np.load(p['pool_log'])
        meta = json.loads(str(log['meta']))
        snaps = meta['snapshots']
        if not snaps or snaps[0]['event'] != 'init' or snaps[-1]['event'] != 'final':
            return False, 'pool log lacks init/final snapshots', None
        o = log['offsets']
        st, co, lb = log['status'][o[0]:o[1]], log['coords'][o[0]:o[1]], log['labels'][o[0]:o[1]]
        W = mask.shape[1]
        init_ids = co[st == 1, 0].astype(np.int64) * W + co[st == 1, 1]
        order = np.argsort(init_ids)
        if not (np.array_equal(init_ids[order], exp['selected_ids'])
                and np.array_equal(lb[st == 1][order].astype(np.int64), exp['selected_labels'])):
            return False, 'pool-log initial pseudo-labels differ from the expected selection', None
        n_cou = sum(s['event'] == 'cou' for s in snaps)
        return True, f'validated ({len(snaps)} snapshots, {n_cou} expansion rounds)', 100 * float(summary['oa'])
    except (OSError, KeyError, ValueError) as exc:
        return False, f'{type(exc).__name__}: {exc}', None


def config_of(j, cmd, split_dir):
    return {'command': [str(c) for c in cmd[1:]],  # interpreter path excluded
            'cache_sha256': sha256(j['cache']), 'expected_sha256': sha256(j['expected']),
            'protocol_sha256': {n: sha256(split_dir / n) for n in
                                ('support_mask.mat', 'test_mask.mat', f'seeds_{j["dataset"].lower()}.json')}}


def run(j, smoke, dry):
    p = paths(j)
    cmd, split_dir = command(j)
    if not (j['cache'].exists() and j['expected'].exists()):
        raise FileNotFoundError(f'missing cache or expected selection for {j["tag"]}; '
                                'run build_lambda_caches.py (G2) first')
    if dry:
        print(' '.join(f'"{c}"' if ' ' in str(c) else str(c) for c in cmd))
        return 'dry', None
    cfg = config_of(j, cmd, split_dir)
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    man_path = p['manifest']
    if man_path.exists():
        old = json.loads(man_path.read_text(encoding='utf-8'))
        if old.get('status') == 'VALIDATED':
            if old['config_hash'] != cfg_hash:
                raise RuntimeError(f'{j["tag"]}: VALIDATED manifest has a different configuration; '
                                   f'inspect {man_path} before re-running')
            ok, reason, oa = validate(j, p)
            if ok:
                return 'skip', oa
            raise RuntimeError(f'{j["tag"]}: previously validated run fails revalidation: {reason}')
    for key in ('out_dir', 'model_dir'):
        d = p[key]
        if d.exists() and any(d.iterdir()):
            if not man_path.exists():
                raise RuntimeError(f'{d} exists without a manifest; move it away first')
            k = 1
            while d.with_name(f'{d.name}__incomplete{k}').exists():
                k += 1
            d.rename(d.with_name(f'{d.name}__incomplete{k}'))
            print(f'  renamed partial output {d} -> {d.name}__incomplete{k}', flush=True)
    if p['pool_log'].exists():
        p['pool_log'].unlink()
    for key in ('manifest', 'stdout', 'pool_log'):
        p[key].parent.mkdir(parents=True, exist_ok=True)
    import torch
    man = {**cfg, 'config_hash': cfg_hash, 'job': {k: (str(v) if isinstance(v, Path) else v) for k, v in j.items()},
           'smoke': smoke, 'status': 'RUNNING', 'started_utc': now(), 'finished_utc': None,
           'python': sys.executable,
           'source_sha256': source_snapshot(),
           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
           'environment': {'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
                           'cuda': torch.version.cuda},
           'output_dir': str(p['out_dir'].relative_to(ROOT)), 'pool_log': str(p['pool_log'].relative_to(ROOT))}
    man_path.write_text(json.dumps(man, indent=2), encoding='utf-8')
    env = os.environ.copy()
    env[f'PGPL_{j["dataset"].upper()}_SPLIT_DIR'] = str(split_dir)
    env['ELEC_POOL_LOG'] = str(p['pool_log'])
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    if smoke:
        env['ELEC_SMOKE'] = '1'
    else:
        env.pop('ELEC_SMOKE', None)
    t0 = time.time()
    with open(p['stdout'], 'w', encoding='utf-8') as so, open(p['stderr'], 'w', encoding='utf-8') as se:
        code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=so, stderr=se).returncode
    man.update(exit_code=code, finished_utc=now(), seconds=round(time.time() - t0, 1))
    ok, reason, oa = validate(j, p) if code == 0 else (False, f'exit code {code}; see {p["stderr"]}', None)
    man.update(status='VALIDATED' if ok else 'FAILED', validation=reason, OA=oa)
    man_path.write_text(json.dumps(man, indent=2), encoding='utf-8')
    if not ok:
        raise RuntimeError(f'{j["tag"]}: {reason}')
    return f'done in {man["seconds"] / 60:.1f} min', oa


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--job', choices=('g1', 'g2', 'all'), required=True)
    ap.add_argument('--datasets', default='MUUFL,Trento')
    ap.add_argument('--seeds', default='2026', help='G1 model seeds (G2 always uses 2026)')
    ap.add_argument('--lambdas', default='0.01,0.25,1.0', help='G2 lambdas (0.04 comes from G1)')
    ap.add_argument('--splits', default=','.join(map(str, SPLITS)))
    ap.add_argument('--dry-run', action='store_true', help='print the commands, run nothing')
    ap.add_argument('--smoke', action='store_true',
                    help='plumbing test with a tiny schedule (ELEC_SMOKE); outputs tagged _smoke, never reported')
    ap.add_argument('--limit', type=int, default=0, help='run at most N jobs (0 = all)')
    a = ap.parse_args()
    if Path.cwd().resolve() != ROOT:
        sys.exit(f'Run from the repository root: cd "{ROOT}"')
    datasets = a.datasets.split(',')
    seeds = [int(s) for s in a.seeds.split(',')]
    lambdas = [float(x) for x in a.lambdas.split(',')]
    if any(abs(l - 0.04) < 1e-12 for l in lambdas):
        sys.exit('lambda 0.04 is the G1 seed-2026 run; leave it out of --lambdas')
    splits = tuple(int(s) for s in a.splits.split(','))
    todo = jobs(a.job, datasets, seeds, lambdas, splits)
    if a.smoke:
        for j in todo:
            j['tag'] += '_smoke'
    if a.limit:
        todo = todo[:a.limit]
    lock = None
    if not a.dry_run:
        live = [] if a.smoke else live_queue_jobs()
        if live:
            sys.exit(f'A queue is still running ({live[0]} is RUNNING and its log changed in the last '
                     '10 minutes). Run only one queue at a time; wait for it or stop it with Ctrl+C first.')
        lock = acquire_lock()
    if not a.dry_run and not a.smoke:
        import torch
        if not torch.cuda.is_available():
            sys.exit('CUDA is not available in this Python; activate the GPU environment (base conda).')
        print(f'GPU: {torch.cuda.get_device_name(0)}; python: {sys.executable}', flush=True)
    est = sum(6.0 if j['dataset'] == 'MUUFL' else 3.2 for j in todo)
    print(f'{len(todo)} jobs; rough upper estimate {est / 60:.1f} h if none is already validated', flush=True)
    src0 = source_snapshot()
    failures = []
    for i, j in enumerate(todo, 1):
        if not a.dry_run and source_snapshot() != src0:
            changed = [n for n, h in source_snapshot().items() if src0.get(n) != h]
            print(f'STOPPED: pipeline source changed during the queue ({", ".join(changed)}); '
                  'runs before and after the change would not be comparable.', flush=True)
            sys.exit(2)
        print(f'[{datetime.now():%H:%M:%S}] ({i}/{len(todo)}) {j["tag"]}', flush=True)
        try:
            status, oa = run(j, a.smoke, a.dry_run)
        except (RuntimeError, FileNotFoundError, OSError) as exc:
            print(f'  FAILED: {exc}', flush=True)
            failures.append(j['tag'])
            continue
        if status == 'dry':
            continue
        ref = archived_oa(j['dataset'], j['split'], j['method'], j['seed']) if j['lam'] == 0.04 else None
        ref_txt = f'; archived runner OA {ref:.2f} (diff {oa - ref:+.2f} pp)' if (ref is not None and oa is not None) else ''
        print(f'  {status}: OA {oa:.2f}%{ref_txt}' if oa is not None else f'  {status}', flush=True)
    if failures:
        print(f'\n{len(failures)} job(s) failed: {", ".join(failures)}', flush=True)
        sys.exit(1)
    print('\nAll requested jobs validated.', flush=True)


if __name__ == '__main__':
    main()
