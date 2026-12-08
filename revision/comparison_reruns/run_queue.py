"""GPU queue for the re-run published methods: every method x dataset x split x model seed of the protocol.

Run from the repository root (the author starts this; it is resumable - finished runs are skipped):
    python electronics_revision/sota_networks/run_queue.py                 # all methods, fastest first
    python electronics_revision/sota_networks/run_queue.py --methods glt_net exvit
    python electronics_revision/sota_networks/run_queue.py --first         # timing pass: one run per method and dataset
    python electronics_revision/sota_networks/run_queue.py --status        # progress only
Everything the runs print is shown live in the terminal and also appended to
electronics_revision/results/sota/networks/logs/<method>_<dataset>.log. After every finished run a progress line
shows runs done / total, elapsed time and an estimate of the remaining time. Ctrl+C stops cleanly; the same
command resumes where it stopped.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import run_baselines as rb  # noqa: E402

# methods reported in Table 9, panel (a); see README.md
ORDER = ['glt_net', 'exvit', 'calc', 'uacl', 'pgs2net_aligned']
LOGS = common.RESULTS / 'logs'

try:
    sys.stdout.reconfigure(errors='replace', line_buffering=True)
except AttributeError:
    pass


def hms(sec: float) -> str:
    sec = int(max(sec, 0))
    return f'{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}'


def runs_of(ds: str, first: bool):
    runs = [(s, seed) for s, _, seed in common.protocol_runs(ds)]
    return runs[:1] if first else runs


def is_done(m: str, ds: str, split: int, seed: int, sha: str) -> bool:
    """Finished with the current adapter code (read-only check; run_baselines moves stale results aside)."""
    p = common.run_path(m, ds, split, seed)
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text(encoding='utf-8')).get('code_sha256') == sha
    except (OSError, ValueError):
        return False


def status(methods):
    total = {ds: len(runs_of(ds, False)) for ds in common.PROTOCOLS}
    print(f"{'method':16s} " + " ".join(f"{ds:>12s}" for ds in common.PROTOCOLS) + "   errors")
    for m in methods:
        if not (HERE / 'adapters' / f'{m}.py').exists():
            print(f'{m:16s} (no adapter)')
            continue
        sha = rb.code_sha(m)
        cells, errs = [], 0
        for ds in common.PROTOCOLS:
            done = sum(is_done(m, ds, s, seed, sha) for s, seed in runs_of(ds, False))
            errs += sum(common.run_path(m, ds, s, seed).with_suffix('.error.txt').exists() for s, seed in runs_of(ds, False))
            cells.append(f'{done:>5d}/{total[ds]:<6d}')
        print(f"{m:16s} " + " ".join(cells) + f"   {errs}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='*', default=ORDER)
    ap.add_argument('--datasets', nargs='*', default=list(common.PROTOCOLS))
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--first', action='store_true', help='timing pass: only the first run of each dataset')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--smoke', action='store_true', help='plumbing test only (results go to networks_smoke)')
    a = ap.parse_args()
    if a.status:
        status(a.methods)
        return 0
    LOGS.mkdir(parents=True, exist_ok=True)

    # plan
    plan, todo_total, done_total = [], 0, 0
    for m in a.methods:
        if not (HERE / 'adapters' / f'{m}.py').exists():
            print('no adapter for', m, '- skipped')
            continue
        sha = rb.code_sha(m)
        for ds in a.datasets:
            runs = runs_of(ds, a.first)
            done = 0 if a.smoke else sum(is_done(m, ds, s, seed, sha) for s, seed in runs)
            plan.append((m, ds, len(runs), done))
            todo_total += len(runs) - done
            done_total += done
    grand = todo_total + done_total
    print(f'Queue: {len(plan)} method/dataset blocks, {grand} runs, {done_total} already done, {todo_total} to run')
    for m, ds, n, d in plan:
        print(f'  {m:16s} {ds:6s} {d:>3d}/{n:<3d} done')
    print(flush=True)

    t_start = time.time()
    block_done = {(m, ds): d for m, ds, _, d in plan}
    durations: dict[str, list[float]] = {}
    finished_now = 0
    rc_all = 0
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    for bi, (m, ds, n, d) in enumerate(plan, 1):
        if d == n:
            continue
        log = LOGS / (f'{m}_{ds}.log' if not a.smoke else f'smoke_{m}_{ds}.log')
        cmd = [sys.executable, '-u', str(HERE / 'run_baselines.py'), '--method', m, '--dataset', ds, '--device', a.device]
        if a.smoke:
            cmd.append('--smoke')
        if a.first:
            s0, m0 = runs_of(ds, True)[0]
            cmd += ['--split', str(s0), '--seed', str(m0)]
        print(f'=== [{dt.datetime.now():%H:%M:%S}] block {bi}/{len(plan)}: {m} on {ds} '
              f'({n - d} run(s) to do; log {log.name})', flush=True)
        result_re = re.compile(rf'^{re.escape(m)} {ds} split (\d+) seed (\d+): OA')
        t_run = time.time()
        with open(log, 'a', encoding='utf-8') as fh:
            fh.write(f'\n===== {dt.datetime.now().isoformat()} {" ".join(cmd)}\n')
            fh.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding='utf-8', errors='replace', bufsize=1, env=env)
            try:
                for line in proc.stdout:
                    fh.write(line)
                    fh.flush()
                    print('    ' + line.rstrip('\n'), flush=True)
                    if result_re.match(line):
                        now = time.time()
                        durations.setdefault(m, []).append(now - t_run)
                        t_run = now
                        finished_now += 1
                        done_total += 1
                        block_done[(m, ds)] += 1
                        # remaining time: runs left per block x that method's mean duration in this session
                        # (methods not yet started use the overall mean, so the estimate is rough at first)
                        all_d = [x for v in durations.values() for x in v]
                        mean_all = sum(all_d) / len(all_d)
                        rem = sum(max(n2 - block_done[(m2, ds2)], 0)
                                  * (sum(durations[m2]) / len(durations[m2]) if m2 in durations else mean_all)
                                  for m2, ds2, n2, _ in plan)
                        pct = 100.0 * done_total / grand if grand else 100.0
                        print(f'>>> [{dt.datetime.now():%H:%M:%S}] progress {done_total}/{grand} runs ({pct:.0f}%) | '
                              f'{m} {ds} {block_done[(m, ds)]}/{n} | last run {hms(durations[m][-1])} | '
                              f'elapsed {hms(now - t_start)} | remaining ~{hms(rem)}', flush=True)
                proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                proc.wait()
                print('\nStopped. Finished runs are kept; run the same command again to resume.', flush=True)
                return 130
        rc = proc.returncode
        if rc:
            print(f'    !!! {m} {ds} exited with code {rc} (see {log.name} and any .error.txt files)', flush=True)
        rc_all = rc_all or rc
    print(f'\nQueue finished in {hms(time.time() - t_start)}; {finished_now} run(s) completed in this session.')
    status(a.methods)
    return rc_all


if __name__ == '__main__':
    raise SystemExit(main())
