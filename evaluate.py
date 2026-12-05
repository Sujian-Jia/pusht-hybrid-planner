"""运行 PushT 规则基准，或复用同一回合循环评测学习策略。"""

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import gym_pusht  # 导入时向 Gymnasium 注册 PushT 环境。
import numpy as np

ENV_ID = "gym_pusht/PushT-v0"
RULES = ("random", "center")
TRAJECTORY_FIELDS = (
    "step", "target_x", "target_y", "pusher_x", "pusher_y", "block_x",
    "block_y", "block_angle_rad", "reward", "success", "terminated", "truncated",
)
SUMMARY_FIELDS = (
    "rule", "seed", "steps", "success", "terminated", "truncated",
    "peak_reward", "peak_step", "final_reward",
)


def new_directory(path):
    """批量实验用新目录，防止覆盖已有结果。"""
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export_reward(reward):
    return round(float(reward), 10)


def bound_action(env, action):
    """拒绝无效坐标，把越界目标裁剪到合法动作空间。"""
    action = np.asarray(action)
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError(f"无效的推杆目标坐标 {action}")
    return np.clip(action, env.action_space.low, env.action_space.high)


def select_action(env, rule, observation, info, policy=None):
    """批量评测和实时窗口共用动作逻辑，统一输出绝对目标坐标。"""
    if policy is not None:
        action = np.asarray(policy(observation), dtype=np.float32)
    elif rule == "random":
        action = env.action_space.sample()
    elif rule == "center":
        # 状态和像素模式的 T 块位置相同，像素模式从 info 取值。
        action = info["block_pose"][:2] if isinstance(observation, dict) else observation[2:4]
    else:
        raise ValueError(f"未知规则 {rule!r}")
    return bound_action(env, action)


def run_episode(rule, seed, out_path, *, max_steps=50, policy=None, record_frame=None):
    """每步用上一帧观测选动作，写入执行该动作后的状态。"""
    if max_steps <= 0:
        raise ValueError("max_steps 必须大于 0")
    if policy is None and rule not in RULES:
        raise ValueError(f"未知规则 {rule!r}")
    obs_type = "state" if policy is None else "pixels_agent_pos"
    env = gym.make(ENV_ID, obs_type=obs_type, max_episode_steps=max_steps)
    try:
        # 环境种子控制初始摆放。单独设动作空间的种子才能重放随机基准。
        observation, info = env.reset(seed=seed)
        env.action_space.seed(seed)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        peak_reward, peak_step = -float("inf"), 0
        with out_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(TRAJECTORY_FIELDS)

            def snapshot():
                if policy is None:
                    return observation
                # 像素策略只收到 observation。额外位姿只进 CSV，方便和规则对照。
                x, y, angle = info["block_pose"]
                return (*observation["agent_pos"], x, y, angle % (2 * np.pi))

            writer.writerow([0, "", "", *snapshot(), "", "", "", ""])
            if record_frame:
                record_frame(env.render(), 0, None, None, info)
            for step in range(1, max_steps + 1):
                action = select_action(env, rule, observation, info, policy)
                observation, reward, terminated, truncated, info = env.step(action)
                success = bool(info["is_success"])
                # 用原始奖励比较，精度处理留给 CSV。同分时保留最早一步。
                if reward > peak_reward:
                    peak_reward, peak_step = reward, step
                writer.writerow([
                    step, *action, *snapshot(), export_reward(reward),
                    success, terminated, truncated,
                ])
                if record_frame:
                    record_frame(env.render(), step, action, reward, info)
                if terminated or truncated:
                    break
        return dict(zip(SUMMARY_FIELDS, (
            rule, seed, step, success, bool(terminated), bool(truncated),
            export_reward(peak_reward), peak_step, export_reward(reward),
        )))
    finally:
        env.close()


def write_summary(path, stats):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(stats)


def print_episode(result):
    print(" ".join(f"{key}={result[key]}" for key in (
        "seed", "steps", "success", "terminated", "truncated",
    )))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1, help="兼容旧用法，运行单局")
    parser.add_argument("--rule", choices=RULES, default="center", help="单局的规则")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, help="单局 CSV 路径")
    output.add_argument("--out-dir", type=Path, help="批量评测种子 0、1、2 的两个规则")
    args = parser.parse_args()
    if args.out_dir is None:
        path = args.out or Path(f"runs/evaluate/seed-{args.seed}.csv")
        print_episode(run_episode(args.rule, args.seed, path))
        print(path.resolve())
        return

    out_dir = new_directory(args.out_dir)
    stats = []
    for seed in (0, 1, 2):
        for rule in RULES:
            result = run_episode(rule, seed, out_dir / f"{rule}-seed-{seed}.csv")
            stats.append(result)
            print(rule, end=" ")
            print_episode(result)
    write_summary(out_dir / "summary.csv", stats)
    print((out_dir / "summary.csv").resolve())


if __name__ == "__main__":
    main()
