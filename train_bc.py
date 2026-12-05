"""训练一个小 CNN，并按验证回合的动作误差保存最佳权重。"""

import argparse
import csv
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from bc_model import PushTPolicy
from evaluate import new_directory, write_json
from inspect_data import DEFAULT_ROOT, prepare


def make_split(cache, seed):
    # 先抽回合 ID，再找这些回合的帧。相邻帧不会跨入验证组。
    episode_ids = np.load(cache / "episode_ids.npy")
    unique = np.random.default_rng(seed).permutation(np.unique(episode_ids))
    val_count = max(1, round(len(unique) * 0.2))
    val_ids, train_ids = np.sort(unique[:val_count]), np.sort(unique[val_count:])
    train_rows = np.flatnonzero(np.isin(episode_ids, train_ids))
    val_rows = np.flatnonzero(np.isin(episode_ids, val_ids))
    split = {"split_seed": seed, "train_episodes": train_ids.tolist(), "validation_episodes": val_ids.tolist(),
             "train_frames": len(train_rows), "validation_frames": len(val_rows)}
    return train_rows, val_rows, split


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用。请选择 --device cpu 或检查 PyTorch CUDA 安装。")
    return device


def train_epoch(model, rgb, state, action, indices, optimizer, batch_size):
    training = optimizer is not None
    model.train(training)
    # 按每批样本数加权，最后一批不足 batch_size 时仍然正确。
    totals = torch.zeros(2, device=state.device)
    with torch.set_grad_enabled(training):
        for batch in indices.split(batch_size):
            xy, target = state[batch], action[batch]
            prediction = model(rgb[batch], xy)
            loss = nn.functional.mse_loss(prediction, model.target(target, xy))
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            # 从标准化位移误差换算成仿真坐标单位，方便解释。
            position_error = (prediction.detach() - model.target(target, xy)) * model.delta_std
            squared_error = position_error.square().mean()
            totals += torch.stack((loss.detach(), squared_error)) * len(batch)
    mse, coordinate_mse = (totals / len(indices)).tolist()
    return mse, coordinate_mse ** 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--overfit-batch", action="store_true", help="反复训练同一小批次，检查损失能下降")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs、batch-size 和 lr 必须为正数")
    if args.split_seed < 0:
        parser.error("split-seed 必须非负")

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = resolve_device(args.device)
    cache = prepare(args.data_root)
    out_dir = new_directory(args.out_dir)
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    train_rows, val_rows, split = make_split(cache, args.split_seed)
    write_json(out_dir / "splits.json", split)
    config = {**vars(args), "data_root": str(args.data_root), "out_dir": str(out_dir),
              "dataset": manifest["dataset"], "revision": manifest["revision"],
              "device_used": str(device), "torch": str(torch.__version__),
              "python": sys.version, "cuda": torch.version.cuda, "optimizer": "AdamW",
              "hardware": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
              "command": subprocess.list2cmdline([sys.executable, *sys.argv]) if sys.platform == "win32"
                         else shlex.join([sys.executable, *sys.argv])}
    write_json(out_dir / "config.json", config)

    images = np.load(cache / "rgb.npy", mmap_mode="c")
    if args.overfit_batch:
        images = images[train_rows[:args.batch_size]]
    # 只存 uint8，取当前小批次后再转浮点。CUDA 运行时把约 680 MiB 缓存一次搬到 GPU。
    rgb = torch.from_numpy(images).to(device).permute(0, 3, 1, 2)
    state, action = [torch.from_numpy(np.load(cache / f"{key}.npy")).to(device)
                     for key in ("state", "action")]
    train = torch.as_tensor(train_rows, device=device)
    val = torch.as_tensor(val_rows, device=device)
    if args.overfit_batch:
        train = train[:args.batch_size]
        state, action = state[train], action[train]
        train = torch.arange(len(train), device=device)

    model = PushTPolicy().to(device=device, memory_format=torch.channels_last)
    model.fit_normalization(state[train], action[train])
    write_json(out_dir / "normalization.json", {name: value.tolist() for name, value in model.named_buffers()})
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    best, selected_epoch = float("inf"), None
    fields = ["epoch", "lr", "train_mse", "train_rmse_xy", "val_mse", "val_rmse_xy", "seconds"]
    with (out_dir / "losses.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        initial_train, initial_rmse = train_epoch(model, rgb, state, action, train, None, args.batch_size)
        initial_val, initial_val_rmse = (None, None) if args.overfit_batch else train_epoch(
            model, rgb, state, action, val, None, args.batch_size)
        writer.writerow([0, args.lr, initial_train, initial_rmse, initial_val, initial_val_rmse, 0])
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            order = train[torch.randperm(len(train), generator=generator, device=device)]
            train_mse, train_rmse = train_epoch(model, rgb, state, action, order, optimizer, args.batch_size)
            if args.overfit_batch:
                train_mse, train_rmse = train_epoch(model, rgb, state, action, train, None, args.batch_size)
                val_mse, val_rmse = None, None
            else:
                val_mse, val_rmse = train_epoch(model, rgb, state, action, val, None, args.batch_size)
                if val_mse < best:
                    best, selected_epoch = val_mse, epoch
                    temporary = out_dir / "best.tmp"
                    torch.save({"model": model.state_dict(), "epoch": epoch, "val_mse": val_mse,
                                "revision": manifest["revision"]}, temporary)
                    temporary.replace(out_dir / "best.pt")
            elapsed = time.perf_counter() - start
            writer.writerow([epoch, optimizer.param_groups[0]["lr"], train_mse, train_rmse,
                             val_mse, val_rmse, round(elapsed, 3)])
            output.flush()
            scheduler.step()
            validation = "" if val_mse is None else f" val_mse={val_mse:.5f} val_rmse_xy={val_rmse:.2f}"
            print(f"epoch={epoch:02d} train_mse={train_mse:.5f}{validation} ({elapsed:.1f}s)", flush=True)
    write_json(out_dir / "result.json", {"initial_train_mse": initial_train, "last_train_mse": train_mse,
                                         "initial_val_mse": initial_val, "best_val_mse": best if selected_epoch else None,
                                         "best_epoch": selected_epoch})
    print(out_dir.resolve())


if __name__ == "__main__":
    main()
