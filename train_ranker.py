"""用仿真教师标签训练推法排序网络。划分单位为完整回合。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from evaluate import ENV_ID, new_directory, write_json
from planner import PhysicsPlanner

FEATURES = 14
CHECKPOINT_KIND = 'pusht-push-ranker-v1'
MAX_STEPS = 400


class PushRanker(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(FEATURES, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                         nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))


def load_ranker(path, *, saved=None):
    if saved is None:
        saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('kind') != CHECKPOINT_KIND:
        raise ValueError(f'权重不是 PushT 推法排序模型：{path}')
    model = PushRanker()
    model.load_state_dict(saved['model'])
    model.eval()

    @torch.inference_mode()
    def rank(features):
        return model(torch.from_numpy(features)).squeeze(-1).numpy()

    return rank, {'epoch': saved['epoch'], 'val_mse': saved['val_mse']}


def collect(seed):
    env = gym.make(ENV_ID, obs_type='state', max_episode_steps=MAX_STEPS)
    planner = PhysicsPlanner()
    groups = []
    try:
        obs, info = env.reset(seed=seed)
        for _ in range(MAX_STEPS):
            needs_plan = planner.plan is None
            action = planner(obs, info)
            if needs_plan and planner.last_candidates is not None:
                features, scores = planner.last_candidates
                # 预测相对当前误差的改善量。缩放后远距离推块和收尾动作都可参与训练。
                error = features[:, -1] * 350
                targets = (scores - error) / (error + 15)
                groups.append((features, targets.astype(np.float32)))
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
    finally:
        env.close()
    return seed, groups, terminated


def dataset(executor, seeds, name, out_dir):
    inputs, targets, counts, episodes = [], [], [], []
    for seed, groups, success in executor.map(collect, seeds, chunksize=2):
        episodes.append({'seed': seed, 'success': bool(success), 'decisions': len(groups)})
        for x, y in groups:
            inputs.append(x)
            targets.append(y)
            counts.append(len(y))
    x, y = np.concatenate(inputs), np.concatenate(targets)
    counts = np.asarray(counts, dtype=np.int64)
    np.savez_compressed(out_dir / f'{name}.npz', features=x, targets=y, group_sizes=counts)
    write_json(out_dir / f'{name}_episodes.json', episodes)
    print(f'{name}: {len(seeds)} episodes, {len(counts)} decisions, {len(y)} labels', flush=True)
    return x, y, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=32)
    parser.add_argument('--train-count', type=int, default=256)
    parser.add_argument('--val-count', type=int, default=48)
    parser.add_argument('--data-dir', type=Path, help='读取此前训练脚本生成的数据目录')
    args = parser.parse_args()
    if min(args.workers, args.epochs, args.train_count, args.val_count) <= 0 or args.train_count > 500:
        parser.error('参数必须为正整数，train-count 不能超过 500')
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
    torch.manual_seed(42)
    torch.set_num_threads(2)
    out_dir = new_directory(args.out_dir)
    train_seeds = list(range(2000, 2000 + args.train_count))
    val_seeds = list(range(2500, 2500 + args.val_count))
    if args.data_dir:
        with np.load(args.data_dir / 'train.npz', allow_pickle=False) as data:
            tx, ty = data['features'], data['targets']
        with np.load(args.data_dir / 'validation.npz', allow_pickle=False) as data:
            vx, vy, counts = data['features'], data['targets'], data['group_sizes']
        train_seeds = [row['seed'] for row in json.loads((args.data_dir / 'train_episodes.json').read_text(encoding='utf-8'))]
        val_seeds = [row['seed'] for row in json.loads((args.data_dir / 'validation_episodes.json').read_text(encoding='utf-8'))]
    else:
        with ProcessPoolExecutor(args.workers) as executor:
            tx, ty, _ = dataset(executor, train_seeds, 'train', out_dir)
            vx, vy, counts = dataset(executor, val_seeds, 'validation', out_dir)
    if set(train_seeds) & set(val_seeds):
        raise ValueError('训练和验证的回合种子有交集')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    write_json(out_dir / 'config.json', {'train_seeds': train_seeds, 'val_seeds': val_seeds,
                                       'seed': 42, 'device': str(device), 'epochs': args.epochs,
                                       'train_labels': len(ty), 'val_labels': len(vy),
                                       'torch': str(torch.__version__),
                                       'data_dir': str(args.data_dir.resolve()) if args.data_dir else None})
    tx, ty, vx, vy = (torch.from_numpy(array).to(device) for array in (tx, ty, vx, vy))
    model = PushRanker().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    best = float('inf')
    with (out_dir / 'losses.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow(['epoch', 'train_mse', 'val_mse', 'val_top16_contains_best'])
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = torch.zeros((), device=device)
            for indices in torch.randperm(len(ty), device=device).split(2048):
                prediction = model(tx[indices]).squeeze(-1)
                loss = nn.functional.mse_loss(prediction, ty[indices])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach() * len(indices)
            lr.step()
            model.eval()
            with torch.inference_mode():
                validation = model(vx).squeeze(-1)
                val_mse = nn.functional.mse_loss(validation, vy).item()
                # 对每组候选检查教师最佳推法是否在模型前 16 项中。
                predicted_scores = np.split(validation.cpu().numpy(), np.cumsum(counts)[:-1])
                true_scores = np.split(np.asarray(vy.cpu()), np.cumsum(counts)[:-1])
                hit_rate = np.mean([np.argmin(label) in np.argsort(pred)[:16]
                                    for pred, label in zip(predicted_scores, true_scores, strict=True)])
            train_mse = loss_sum.item() / len(ty)
            writer.writerow([epoch, train_mse, val_mse, hit_rate])
            output.flush()
            if val_mse < best:
                best = val_mse
                torch.save({'kind': CHECKPOINT_KIND, 'model': model.state_dict(), 'epoch': epoch,
                            'val_mse': val_mse}, out_dir / 'best.pt.tmp')
                (out_dir / 'best.pt.tmp').replace(out_dir / 'best.pt')
            print(f'epoch={epoch:02d} train_mse={train_mse:.6f} val_mse={val_mse:.6f} top16={hit_rate:.1%}', flush=True)
    print((out_dir / 'best.pt').resolve())


if __name__ == '__main__':
    main()
