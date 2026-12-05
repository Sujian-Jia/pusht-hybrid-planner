# PushT 学习排序与物理规划

默认实时窗口使用推法排序网络和物理规划。策略读取仿真的推杆位置、T 块位置和朝向。每次规划先在物块周围生成候选接触点和绕行路线，再由网络预测每种推法能减少多少位姿误差。物理仿真复核得分较好的候选，接近目标、改善不足或停滞时扩大搜索。策略用真实仿真中刚更新的位姿重规划。

## 闭环结果

环境使用 `gym-pusht==0.1.8`，每局最多 400 个控制步。`info["is_success"]` 为真时记成功，要求 T 块与目标区的重叠面积除以目标区面积后大于 0.95。

| 用途 | 种子 | 成功局数 | 成功局平均步数 |
| --- | --- | ---: | ---: |
| 开发 | `0–119` | 120/120 | 202.63 |
| 留出验收 | `1000–1099` | 100/100 | 200.78 |
| 额外压力测试 | `3000–3499` | 499/500 | 190.37 |

两组未参与训练、验证或调参的种子合计成功 `599/600`（`99.83%`）。种子 `3090` 在第 400 步触发截断，最高奖励 `0.984934`，结束覆盖率为 `93.07%`。种子 `100` 的默认实时窗口在第 `130` 步成功，覆盖率 `95.51%`。

[开发结果](results/planner/dev-v2-summary.csv) · [留出结果](results/planner/heldout-summary.csv) · [压力结果](results/planner/stress-summary.csv) · [窗口种子 100 轨迹](results/planner/seed-100-live.csv)

### 排序网络的作用

在留出集，同条件的全量物理规划也成功 `100/100`，平均 `188.00` 步，共复核 `85,166` 个候选。混合策略在这组种子复核 `70,929` 个候选，下降 `16.7%`，平均多用 `12.78` 个控制步。候选次数衡量物理搜索量，控制步数衡量回合长度。

[全量物理规划结果](results/planner/physics-heldout-result.json) · [混合策略结果](results/planner/heldout-result.json)

## 重训和测试

训练用种子 `2000–2255` 的 256 个回合，验证用 `2500–2547` 的 48 个回合。教师规划生成 `216,522` 个训练标签和 `40,292` 个验证标签。排序网络使用 RTX 3080 训练 32 轮，验证 MSE 从第 1 轮的 `0.037012` 降到第 32 轮的 `0.009682`。`best.pt` 保存第 32 轮权重。图像行为克隆权重按 [复现命令](README.zh-CN.md#复现实验) 生成后，可通过 `--checkpoint runs/bc-train-2026-12-04/best.pt` 单独测试。

[排序权重](weights/ranker-v1.pt) · [训练配置](results/planner/config.json) · [训练损失](results/planner/losses.csv)

```powershell
.\.venv-train\Scripts\python.exe .\play_pusht.py --seed 100
```

```powershell
.\.venv-train\Scripts\python.exe .\train_ranker.py --out-dir runs/learn-ranker
.\.venv-train\Scripts\python.exe .\benchmark_planner.py --checkpoint runs/learn-ranker/best.pt --out-dir runs/learn-ranker-test
.\.venv-train\Scripts\python.exe .\play_pusht.py --checkpoint runs/learn-ranker/best.pt --seed 100
```

从 [planner.py](planner.py) 的 `PhysicsPlanner.choose` 可追踪候选生成、排序、物理预测和择优。`PhysicsPlanner.__call__` 将选中的计划转成逐步的推杆目标。[train_ranker.py](train_ranker.py) 负责生成数据、训练和保存模型。[benchmark_planner.py](benchmark_planner.py) 负责正式闭环验收。
