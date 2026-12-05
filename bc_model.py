"""视觉行为克隆模型和训练、推理共用的预处理。"""

import torch
from torch import nn


class PushTPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),  # 96 → 48
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # 48 → 24
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),  # 24 → 12
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ReLU(),  # 12 → 6
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 6 * 6 + 2, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2),
        )
        # 保存权重时一起保存归一化参数，推理时无需加载训练数据。
        self.register_buffer("state_mean", torch.zeros(2))
        self.register_buffer("state_std", torch.ones(2))
        self.register_buffer("delta_mean", torch.zeros(2))
        self.register_buffer("delta_std", torch.ones(2))

    @torch.no_grad()
    def fit_normalization(self, states, actions):
        # 调用方只传训练组。输出预测目标相对当前推杆位置的位移。
        delta = actions - states
        for values, mean, std in ((states, self.state_mean, self.state_std),
                                  (delta, self.delta_mean, self.delta_std)):
            mean.copy_(values.mean(dim=0))
            std.copy_(values.std(dim=0, correction=0).clamp_min(1e-6))

    def forward(self, rgb, state):
        # RGB 输入为 uint8 的 N×3×96×96。保留 6×6 网格位置供全连接层融合。
        visual = self.encoder((rgb.float() / 255.0 - 0.5) * 2.0)
        position = (state - self.state_mean) / self.state_std
        return self.head(torch.cat((visual, position), dim=1))

    def target(self, action, state):
        return (action - state - self.delta_mean) / self.delta_std

    def predict_action(self, rgb, state):
        return self(rgb, state) * self.delta_std + self.delta_mean + state
