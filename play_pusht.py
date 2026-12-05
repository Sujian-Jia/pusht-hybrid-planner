"""用 Windows 桌面窗口逐步观察 PushT 权重的闭环运行。"""

import argparse
from math import degrees
from pathlib import Path

import gymnasium as gym
import pygame
import torch

from eval_bc import load_policy
from evaluate import ENV_ID, bound_action, select_action
from planner import PhysicsPlanner
from train_ranker import CHECKPOINT_KIND, MAX_STEPS, load_ranker

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "weights/ranker-v1.pt"
BOARD = pygame.Rect(24, 102, 512, 512)
WINDOW_SIZE = (960, 674)
POLICY_NAMES = {"bc": "BC model", "random": "Random", "center": "Aim at T"}
KEY_ACTIONS = {pygame.K_SPACE: "run", pygame.K_n: "step", pygame.K_r: "reset",
               pygame.K_LEFT: "prev_seed", pygame.K_RIGHT: "next_seed", pygame.K_1: "bc",
               pygame.K_2: "random", pygame.K_3: "center"}


def rgb_surface(image):
    # NumPy 图像为 H×W×C，Pygame 的数组接口要求 W×H×C。
    return pygame.surfarray.make_surface(image.swapaxes(0, 1))


class LiveEpisode:
    """保存一局当前状态，支持暂停时只推进一次仿真。"""

    def __init__(self, policy, seed, max_steps, *, ranker=None):
        self.policy = policy
        self.ranker = ranker
        self.seed = seed
        self.max_steps = max_steps
        self.mode = "bc"
        self.env = None
        self.reset()

    def reset(self):
        if self.env is not None:
            self.env.close()
        # 创建全新的环境以同时清除可视化中的上一动作标记。
        self.env = gym.make(ENV_ID, obs_type="pixels_agent_pos", max_episode_steps=self.max_steps,
                            visualization_width=BOARD.width, visualization_height=BOARD.height)
        self.observation, self.info = self.env.reset(seed=self.seed)
        self.env.action_space.seed(self.seed)
        self.controller = PhysicsPlanner(self.ranker) if self.ranker is not None else None
        self.steps = 0
        self.running = self.terminated = self.truncated = False
        self.action = self.source = self.reward = self.peak = None
        self.refresh_view()

    @property
    def done(self):
        return self.terminated or self.truncated

    def refresh_view(self):
        # 大画面可带上一动作红十字。模型只读取 96×96 的原始观测。
        self.board_image = rgb_surface(self.env.render())
        self.observation_image = rgb_surface(self.observation["pixels"])

    @property
    def model_name(self):
        return "Planner" if self.controller else "BC model"

    def step(self, manual_target=None):
        if self.done:
            return
        if manual_target is None:
            if self.mode == "bc" and self.controller is not None:
                action = bound_action(self.env, self.controller(self.observation, self.info))
            else:
                policy = self.policy if self.mode == "bc" else None
                action = select_action(self.env, self.mode, self.observation, self.info, policy)
            self.source = self.model_name if self.mode == "bc" else POLICY_NAMES[self.mode]
        else:
            self.running = False
            action = bound_action(self.env, manual_target)
            self.source = "Mouse"
            if self.controller is not None:
                # 物块可能因手动输入移动，接手时重新计算接近路线。
                self.controller = PhysicsPlanner(self.ranker)

        # 下一步用实际更新后的观测和位姿，不沿用预测副本的状态。
        self.observation, self.reward, self.terminated, self.truncated, self.info = self.env.step(action)
        self.action = action
        self.steps += 1
        self.peak = float(self.reward) if self.peak is None else max(self.peak, self.reward)
        if self.done:
            self.running = False
        self.refresh_view()

    def control(self, control):
        if control == "run" and not self.done:
            self.running = not self.running
        elif control == "step" and not self.running:
            self.step()
        elif control == "reset":
            self.reset()
        elif control in {"prev_seed", "next_seed"}:
            self.seed = max(0, self.seed + (-1 if control == "prev_seed" else 1))
            self.reset()
        elif control in POLICY_NAMES:
            # 比较策略时从相同种子重开。鼠标动作可原地干预当前回合。
            self.mode = control
            self.reset()


def controls(episode):
    """返回共用的按钮几何，点击判定和绘制用同一组矩形。"""
    return (
        ("prev_seed", "<", pygame.Rect(411, 59, 33, 32)),
        ("next_seed", ">", pygame.Rect(503, 59, 33, 32)),
        ("bc", f"1  {episode.model_name}", pygame.Rect(574, 112, 105, 35)),
        ("random", "2  Random", pygame.Rect(690, 112, 105, 35)),
        ("center", "3  Aim at T", pygame.Rect(806, 112, 105, 35)),
        ("run", "Pause" if episode.running else "Run", pygame.Rect(574, 281, 105, 38)),
        ("step", "Step", pygame.Rect(690, 281, 105, 38)),
        ("reset", "Reset", pygame.Rect(806, 281, 105, 38)),
    )


def draw(window, episode, fonts, epoch):
    window.fill("#141a23")

    def text(message, x, y, font="body", color="#e7edf4"):
        window.blit(fonts[font].render(message, True, color), (x, y))

    text("PushT  /  Live policy test", 24, 22, "title")
    text("SIMULATION", 24, 67, "label", "#a7b9cc")
    text("SEED", 360, 67, "label", "#a7b9cc")
    seed_image = fonts["label"].render(str(episode.seed), True, "#e7edf4")
    window.blit(seed_image, seed_image.get_rect(center=(473, 75)))
    window.blit(episode.board_image, BOARD)
    if episode.mode == "bc" and episode.controller and not episode.done:
        plan = episode.controller.plan
        if plan is not None:
            # 路线叠加仅画在大画面上，紫色线是剩余接近路线，圆圈是推送目标。
            def screen_point(xy):
                return int(BOARD.x + xy[0]), int(BOARD.y + xy[1])

            window.set_clip(BOARD)
            route = [episode.info["pos_agent"], *plan.route[plan.waypoint:]]
            if len(route) > 1:
                pygame.draw.lines(window, "#6959b5", False, [screen_point(xy) for xy in route], 2)
            pygame.draw.circle(window, "#6959b5", screen_point(plan.target), 7, 2)
            window.set_clip(None)
    pygame.draw.rect(window, "#576a81", BOARD, 1)
    text("Blue: pusher    Gray: block    Green: goal    Red: last target", 24, 630, "label", "#a7b9cc")

    pygame.draw.rect(window, "#202a38", (552, 59, 384, 555), border_radius=12)
    text("POLICY", 574, 82, "label", "#a7b9cc")
    if episode.info["is_success"]:
        status = "Success"
    elif episode.done:
        status = "Step limit" if episode.truncated else "Terminated"
    else:
        status = "Running" if episode.running else "Paused"
    text(f"{status}   /   {episode.steps} of {episode.max_steps} steps", 574, 167, "body")
    reward = "--" if episode.reward is None else f"{episode.reward:.3f}"
    peak = "--" if episode.peak is None else f"{episode.peak:.3f}"
    raw_coverage = episode.info.get("coverage")
    coverage = "--" if raw_coverage is None else f"{raw_coverage:.1%}"
    text(f"Reward {reward}   Peak {peak}   Cover {coverage}", 574, 202, "label", "#c4d3e1")
    action = "--" if episode.action is None else (
        f"({episode.action[0]:.1f}, {episode.action[1]:.1f})  /  {episode.source}")
    text(f"Target {action}", 574, 230, "label", "#c4d3e1")
    text("Space: run/pause    N: step    R: reset", 574, 336, "label", "#a7b9cc")
    text("Paused? Click the board to send one", 574, 365, "label", "#a7b9cc")
    text("mouse target, then resume the policy.", 574, 383, "label", "#a7b9cc")
    pygame.draw.line(window, "#354459", (574, 405), (912, 405))
    title = "Pose feedback" if episode.controller else "96 x 96 RGB"
    text(title, 688, 435, "body")
    xy = episode.observation["agent_pos"]
    text(f"Pusher ({xy[0]:.1f}, {xy[1]:.1f})", 688, 470, "label", "#c4d3e1")
    if episode.controller is not None:
        angle = degrees(episode.info["block_pose"][2]) % 360
        text(f"T angle {angle:.1f} deg / goal 45.0", 688, 492, "label", "#c4d3e1")
    text(f"Checkpoint epoch {epoch}  /  CPU", 688, 517, "label", "#c4d3e1")
    window.blit(episode.observation_image, (574, 437))
    text("Left/Right: seed    Esc: close", 574, 562, "label", "#a7b9cc")

    mouse = pygame.mouse.get_pos()
    for key, label, rect in controls(episode):
        disabled = (key == "step" and episode.running) or (key in {"run", "step"} and episode.done)
        if disabled:
            background, foreground = "#25303e", "#8998a8"
        elif key == episode.mode or key == "run":
            background, foreground = "#a1e6d7", "#172931"
        else:
            background, foreground = ("#47596c" if rect.collidepoint(mouse) else "#36465c"), "#e7edf4"
        pygame.draw.rect(window, background, rect, border_radius=6)
        label_image = fonts["label"].render(label, True, foreground)
        window.blit(label_image, label_image.get_rect(center=rect.center))


def run_window(episode, epoch, fps):
    pygame.display.init()
    pygame.font.init()
    window = pygame.display.set_mode(WINDOW_SIZE)
    pygame.display.set_caption("PushT - Live policy test")
    fonts = {"title": pygame.font.SysFont("inter,segoeui", 28, bold=True),
             "body": pygame.font.SysFont("inter,segoeui", 20),
             "label": pygame.font.SysFont("ibmplexmono,consolas", 14)}
    clock = pygame.time.Clock()
    next_tick = 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return
            if event.type == pygame.KEYDOWN and event.key in KEY_ACTIONS:
                episode.control(KEY_ACTIONS[event.key])
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                control = next((key for key, _, rect in controls(episode) if rect.collidepoint(event.pos)), None)
                if control is not None:
                    episode.control(control)
                elif not episode.running and BOARD.collidepoint(event.pos):
                    # 画板为 512×512，一像素对应一个仿真坐标单位。
                    episode.step((event.pos[0] - BOARD.x, event.pos[1] - BOARD.y))
        now = pygame.time.get_ticks()
        if episode.running and now >= next_tick:
            episode.step()
            next_tick = now + 1000 / fps
        draw(window, episode, fonts, epoch)
        pygame.display.flip()
        clock.tick(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--fps", type=int, default=10, help="连续播放速度（每秒仿真步数）")
    args = parser.parse_args()
    if args.seed < 0 or args.max_steps <= 0 or not 1 <= args.fps <= 60:
        parser.error("seed 必须非负，max-steps 必须为正数，fps 必须在 1 到 60 之间")
    if not args.checkpoint.is_file():
        parser.error(f"找不到权重 {args.checkpoint.resolve()}")
    torch.set_num_threads(2)
    device = torch.device("cpu")
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if saved.get("kind") == CHECKPOINT_KIND:
        ranker, metadata = load_ranker(args.checkpoint, saved=saved)
        episode = LiveEpisode(None, args.seed, args.max_steps, ranker=ranker)
    else:
        policy, metadata = load_policy(args.checkpoint, device, saved=saved)
        episode = LiveEpisode(policy, args.seed, args.max_steps)
    try:
        run_window(episode, metadata["epoch"], args.fps)
    finally:
        episode.env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
