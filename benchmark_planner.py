"""比较学习排序加物理复核的闭环结果，可选全量物理规划作为对照。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import os
import time

import gymnasium as gym

from evaluate import ENV_ID, bound_action, new_directory, write_json
from planner import PhysicsPlanner

HELD_OUT_SEEDS = tuple(range(1000, 1100))
_RANKER = None
_MAX_STEPS = 400


def init_worker(checkpoint, max_steps):
    global _RANKER, _MAX_STEPS
    _MAX_STEPS = max_steps
    if checkpoint is not None:
        import torch
        from train_ranker import load_ranker
        torch.set_num_threads(1)
        _RANKER, _ = load_ranker(checkpoint)


def run(seed):
    env = gym.make(ENV_ID, obs_type='state', max_episode_steps=_MAX_STEPS)
    controller = PhysicsPlanner(_RANKER)
    start = time.perf_counter()
    try:
        observation, info = env.reset(seed=seed)
        peak = 0.
        for step in range(1, _MAX_STEPS + 1):
            action = bound_action(env, controller(observation, info))
            observation, reward, terminated, truncated, info = env.step(action)
            peak = max(peak, float(reward))
            if terminated or truncated:
                break
        return {'seed': seed, 'steps': step, 'success': bool(info['is_success']),
                'terminated': bool(terminated), 'truncated': bool(truncated),
                'peak_reward': peak, 'final_reward': float(reward), 'coverage': float(info['coverage']),
                'planning_calls': controller.planning_calls, 'simulated_candidates': controller.simulated_candidates,
                'seconds': round(time.perf_counter() - start, 4)}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='省略时使用全量物理规划')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max-steps', type=int, default=400)
    parser.add_argument('--seeds', type=int, nargs='+', default=HELD_OUT_SEEDS)
    args = parser.parse_args()
    if min(args.workers, args.max_steps) <= 0 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error('workers 和 max-steps 必须为正，种子非负且不可重复')
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f'找不到 {args.checkpoint}')
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
    out_dir = new_directory(args.out_dir)
    with ProcessPoolExecutor(args.workers, initializer=init_worker,
                             initargs=(args.checkpoint, args.max_steps)) as executor:
        rows = list(executor.map(run, args.seeds))
    with (out_dir / 'summary.csv').open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    passed = [row for row in rows if row['success']]
    failed = [row['seed'] for row in rows if not row['success']]
    result = {'checkpoint': str(args.checkpoint.resolve()) if args.checkpoint else None,
              'max_steps': args.max_steps, 'seeds': list(args.seeds), 'successes': len(passed),
              'episodes': len(rows), 'failed_seeds': failed,
              'mean_success_steps': sum(row['steps'] for row in passed) / len(passed) if passed else None,
              'simulated_candidates': sum(row['simulated_candidates'] for row in rows),
              'planning_calls': sum(row['planning_calls'] for row in rows)}
    if args.checkpoint:
        import hashlib
        result['checkpoint_sha256'] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    write_json(out_dir / 'result.json', result)
    print(f"{len(passed)}/{len(rows)} success; failed seeds: {failed}; mean steps: {result['mean_success_steps']}")
    print(f"{result['simulated_candidates']} candidates simulated in {result['planning_calls']} searches")


if __name__ == '__main__':
    main()
