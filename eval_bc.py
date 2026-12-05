"""在相同种子和步数上限下闭环对比视觉策略与两条规则。"""

import argparse
import csv
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch

from bc_model import PushTPolicy
from evaluate import RULES, new_directory, print_episode, run_episode, write_json, write_summary
from inspect_data import sha256
from train_bc import resolve_device

TEST_SEEDS = tuple(range(100, 120))
TEST_MAX_STEPS = 300


def load_policy(checkpoint, device, *, saved=None):
    # 只加载张量和基本元数据。用同一个模型实现还原仿真目标坐标。
    if saved is None:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model = PushTPolicy().to(device)
    model.load_state_dict(saved["model"])
    model.eval()

    @torch.inference_mode()
    def policy(observation):
        rgb = torch.as_tensor(observation["pixels"], device=device).permute(2, 0, 1).unsqueeze(0)
        xy = torch.as_tensor(observation["agent_pos"], dtype=torch.float32, device=device).unsqueeze(0)
        return model.predict_action(rgb, xy)[0].cpu().numpy()

    return policy, {key: saved[key] for key in ("epoch", "val_mse", "revision")}


def save_replay(result, policy, out_dir, max_steps, label):
    seed = result["seed"]
    stem = f"{label}-bc-seed-{seed}"
    path = out_dir / f"{stem}.mp4"
    fps, size = 10, 512
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size + 48))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"无法写入回放 {path}")
    try:
        with (out_dir / f"{stem}-metrics.csv").open("w", encoding="utf-8", newline="") as output:
            metrics = csv.writer(output)
            metrics.writerow(["step", "coverage", "contact_points", "goal_x", "goal_y", "goal_angle_rad"])

            def record(frame, step, action, reward, info):
                # 回放采用独立画面。覆盖率和接触点只用于分析，不进入策略输入。
                metrics.writerow([step, info.get("coverage", ""), info["n_contacts"], *info["goal_pose"]])
                canvas = np.full((size + 48, size, 3), 255, dtype=np.uint8)
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                canvas[48:] = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_NEAREST)
                status = "reset" if action is None else (
                    f"reward {reward:.3f}   target ({action[0]:.0f}, {action[1]:.0f})")
                cv2.putText(canvas, f"BC   seed {seed}   step {step}   {status}",
                            (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (25, 25, 25), 1, cv2.LINE_AA)
                writer.write(canvas)

            replay = run_episode("bc", seed, out_dir / f"{stem}-trajectory.csv",
                                 max_steps=max_steps, policy=policy, record_frame=record)
    finally:
        writer.release()
    original_csv = out_dir / f"bc-seed-{seed}.csv"
    replay_csv = out_dir / f"{stem}-trajectory.csv"
    if replay != result or original_csv.read_bytes() != replay_csv.read_bytes():
        raise RuntimeError(f"种子 {seed} 的回放轨迹与原评测不一致")
    print(path.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=TEST_SEEDS)
    parser.add_argument("--max-steps", type=int, default=TEST_MAX_STEPS)
    args = parser.parse_args()
    if args.max_steps <= 0 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("max-steps 必须为正数，且 seeds 必须非负、互不相同")

    torch.set_num_threads(2)
    device = resolve_device(args.device)
    policy, metadata = load_policy(args.checkpoint, device)
    out_dir = new_directory(args.out_dir)
    write_json(out_dir / "config.json", {"seeds": list(args.seeds), "max_steps": args.max_steps,
                                       "device": str(device), "gym_pusht": version("gym-pusht"),
                                       "torch": str(torch.__version__), "checkpoint": str(args.checkpoint.resolve()),
                                       "checkpoint_sha256": sha256(args.checkpoint), **metadata})
    stats = []
    for seed in args.seeds:
        for rule in (*RULES, "bc"):
            result = run_episode(rule, seed, out_dir / f"{rule}-seed-{seed}.csv",
                                 max_steps=args.max_steps, policy=policy if rule == "bc" else None)
            stats.append(result)
            print(rule, end=" ")
            print_episode(result)
    write_summary(out_dir / "summary.csv", stats)

    aggregates = {}
    for rule in (*RULES, "bc"):
        rows = [row for row in stats if row["rule"] == rule]
        entries = {"successes": sum(row["success"] for row in rows), "episodes": len(rows),
                   "mean_peak_reward": float(np.mean([row["peak_reward"] for row in rows])),
                   "mean_final_reward": float(np.mean([row["final_reward"] for row in rows]))}
        aggregates[rule] = entries
        print(f"{rule}: {entries['successes']}/{entries['episodes']} success, "
              f"mean peak={entries['mean_peak_reward']:.4f}, mean final={entries['mean_final_reward']:.4f}")
    write_json(out_dir / "aggregate.json", aggregates)
    # 按种子顺序固定选例，且复跑后核对轨迹。存在成功或失败回合才生成相应视频。
    for success, label in ((False, "failure"), (True, "success")):
        example = next((row for row in stats if row["rule"] == "bc" and row["success"] == success), None)
        if example is not None:
            save_replay(example, policy, out_dir, args.max_steps, label)


if __name__ == "__main__":
    main()
