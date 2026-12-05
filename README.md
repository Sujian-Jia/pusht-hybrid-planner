# PushT 混合规划器

[English](README.en.md)

![Python 3.10 和 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB) ![MIT 许可证](https://img.shields.io/badge/license-MIT-green) ![gym-pusht 0.1.8](https://img.shields.io/badge/gym--pusht-0.1.8-blue)

用学习排序和物理规划完成长程二维推块。在 `gym-pusht==0.1.8` 中，混合策略读取仿真特权状态，在每局最多 400 个控制步的条件下，完成了 **600 个未见种子中的 599 局（99.83%）**。

![种子 100 上混合策略的第一个控制步](assets/planner-step1.png)

蓝色推杆要将灰色 T 块推进绿色目标区并对齐朝向。紫线是剩余接近路线，紫圈是计划中的推送目标，红十字标记上一步实际发送的动作目标。种子 `100` 的窗口记录在第 `130` 步成功，目标覆盖率为 `95.51%`。[窗口轨迹](results/planner/seed-100-live.csv)

## 结果一览

| 策略或评测组 | 种子 | 步数上限 | 成功局数 | 成功局平均步数 |
| --- | --- | ---: | ---: | ---: |
| 随机／瞄准 T 块 | `0–2` | 50 | 各 `0/3` | — |
| 图像 BC／随机／瞄准 T 块 | `100–119` | 300 | 各 `0/20` | — |
| 混合策略开发集 | `0–119` | 400 | `120/120` | 202.63 |
| 混合策略留出集 | `1000–1099` | 400 | `100/100` | 200.78 |
| 混合策略压力测试 | `3000–3499` | 400 | `499/500` | 190.37 |
| 全量物理规划留出集 | `1000–1099` | 400 | `100/100` | 188.00 |

成功由 `gym-pusht==0.1.8` 的 `info["is_success"]` 判定。T 块与目标区的交集面积须超过目标区面积的 95%。**599/600** 来自留出集的 100 局和压力测试的 500 局。两组种子均独立于训练、验证和调参。[逐局数据与产物索引](results/README.md)

在同一留出集上，学习排序将物理仿真复核的候选数从 `85,166` 降到 `70,929`（**−16.7%**），同时成功局平均控制步数从 `188.00` 增至 `200.78`。候选数衡量搜索工作量，实际用时取决于运行环境。[同条件对照](PLANNER_RESULTS.md)

## 方法

1. 在 T 块周围生成候选接触点和推法。为推杆规划绕过当前物块、抵达可行接触点的路线。
2. 用 14 个归一化特征描述块位姿、相对位置、推送方向和距离、路线长度、推送持续步数与当前位姿误差。带 SiLU 的 `14 → 128 → 128 → 64 → 1` MLP 预测教师规划器的评分。常规情况下取预测分数最低的 40 个候选进入物理复核。
3. 用仿真末端位姿误差与路线长度惩罚选择推法。接近目标或位姿改善停滞时做全量搜索。短名单的最佳综合分数若大于 `0.75 × 当前位姿误差`，也仿真其余候选。
4. 每个控制步根据最新的推杆和块状态推进或取消当前路线和推送。当前计划完成或失效后，从最新位姿重规划。

混合策略直接读取仿真的位置、朝向和推杆速度。独立的图像行为克隆基线使用图像观测。[规划与排序](planner.py) · [教师标签和训练](train_ranker.py)

## 基线与负结果

在 50 步对照中，瞄准规则的平均最高奖励为 `0.263016`，随机规则为 `0.144710`，两者各 `0/3` 成功。图像行为克隆（BC）从 `96×96` RGB 和推杆位置预测目标位移，第 `7` 轮的验证 MSE 最低，为 `0.68170`，但在 300 步闭环里 `0/20` 成功。验证 MSE 衡量示范帧上的单步预测误差。种子 `100` 的闭环回放中，推杆逐渐远离物块，始终未接触。[基线报告](RESULTS.md) · [失败回放](results/bc/failure-bc-seed-100.mp4)

## 快速运行

克隆后在仓库根目录运行以下命令。复跑时换一个新的 `--out-dir`。

```bash
git clone https://github.com/Sujian-Jia/pusht-hybrid-planner.git
cd pusht-hybrid-planner
```

**Windows · PowerShell。** 基础实验使用 64 位 Python 3.10，规划使用 3.12。[Windows 安装指引](WINDOWS.md)

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe smoke.py --seed 0 --out runs/quick-smoke/seed-0.csv
.\.venv\Scripts\python.exe evaluate.py --out-dir runs/quick-rules

py -3.12 -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv-train\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv-train\Scripts\python.exe play_pusht.py --seed 100
```

**Linux · Bash。** 安装带虚拟环境支持的 Python 3.10 和 3.12。

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python smoke.py --seed 0 --out runs/quick-smoke/seed-0.csv
.venv/bin/python evaluate.py --out-dir runs/quick-rules

python3.12 -m venv .venv-train
.venv-train/bin/python -m pip install -r requirements-train.txt
.venv-train/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv-train/bin/python play_pusht.py --seed 100
```

基础检查应输出 `steps=50 success=False terminated=False truncated=True`。窗口默认暂停并加载 `weights/ranker-v1.pt`。窗口需要桌面会话，批量评测可以无窗口运行。若 NVIDIA 环境支持 CUDA 12.4，可用 `https://download.pytorch.org/whl/cu124` 替换 CPU 索引。[PyTorch 安装参考](https://pytorch.org/get-started/previous-versions/)

| 窗口操作 | 用途 |
| --- | --- |
| `Space`／`N`／`R` | 连续运行或暂停／执行一步／重置 |
| `←`／`→` | 切换种子并重置 |
| `1`／`2`／`3` | 切到已加载策略／随机／瞄准 T 块，并重置 |
| 暂停时点击画板 | 发送一次推杆目标，随后可以单步恢复策略 |
| `Esc` | 关闭窗口 |

## 复现实验

批量评测和窗口推理使用 CPU。以下命令使用 Python 3.12 虚拟环境。Linux 使用 `. ./.venv-train/bin/activate`，PowerShell 使用 `& .\.venv-train\Scripts\Activate.ps1`。也可用虚拟环境中解释器的完整路径替换 `python`。

```bash
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --max-steps 400 --out-dir runs/repro-heldout
python benchmark_planner.py --max-steps 400 --out-dir runs/repro-physics-heldout
```

规划评测的默认种子为 `1000–1099`。压力测试显式传入全部 500 个种子。

```bash
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --seeds $(seq 3000 3499) --max-steps 400 --out-dir runs/repro-stress
```

```powershell
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --seeds (3000..3499) --max-steps 400 --out-dir runs/repro-stress
```

下列命令重训图像 BC 与排序模型。`inspect_data.py` 下载并校验固定修订的 LeRobot 示范数据。BC 权重由训练命令生成。报告中的正式训练使用 CUDA。BC 的 `--device auto` 在 CUDA 不可用时会选 CPU，排序训练也会自动选择设备。训练的计算量高于评测，重训的指标可能波动。

```bash
python inspect_data.py --out-dir runs/repro-inspect
python train_bc.py --device auto --out-dir runs/repro-bc
python eval_bc.py --checkpoint runs/repro-bc/best.pt --out-dir runs/repro-bc-eval
python train_ranker.py --out-dir runs/repro-ranker
python benchmark_planner.py --checkpoint runs/repro-ranker/best.pt --max-steps 400 --out-dir runs/repro-ranker-heldout
```

## 实验划分

| 排序策略的数据划分 | 种子 | 用途 |
| --- | --- | --- |
| 训练 | `2000–2255` | 拟合全量物理教师的候选得分 |
| 验证 | `2500–2547` | 按验证 MSE 选择权重 |
| 开发 | `0–119` | 调整候选搜索和恢复规则 |
| 留出 | `1000–1099` | 比较闭环成功率和搜索工作量 |
| 压力测试 | `3000–3499` | 在更大的未见种子集合里查找失败 |

各组种子互不重叠，最终评测独立于教师数据与开发时的反馈。图像 BC 则按示范回合划分训练集和验证集。[配置与结果](results/README.md)

## 仓库结构

```text
smoke.py                 运行一局固定种子的随机策略
evaluate.py             共享闭环循环与配对规则评测
inspect_data.py         下载、校验并检查 LeRobot 示范
bc_model.py             图像 BC 网络与动作归一化
train_bc.py             按示范回合划分并训练图像 BC
eval_bc.py              闭环对比 BC 与规则并导出失败回放
planner.py              接触生成、绕行和物理规划
train_ranker.py         收集教师标签并训练候选排序网络
benchmark_planner.py    并行评测混合规划与全量物理规划
play_pusht.py           实时窗口、策略切换和手动推杆控制
requirements.txt        Python 3.10 基础依赖
requirements-train.txt  Python 3.12 规划与训练依赖
README.md               简体中文说明（默认）
README.en.md            英文说明
RESULTS.md              规则与图像 BC 实验报告
PLANNER_RESULTS.md      学习排序与物理规划报告
WINDOWS.md              PowerShell 安装与验证
LICENSE                 仓库代码的 MIT 许可证
assets/                 规划和行为克隆的窗口截图
results/                汇总统计与最小逐局证据
weights/                发布的排序网络权重
```

## 局限

混合策略的结果限于固定的二维仿真环境，并依赖仿真特权状态。实验范围未覆盖视觉泛化或从仿真迁移到真实系统。种子 `3090` 在第 400 步截断，峰值奖励 `0.984934`，结束时目标覆盖率 `93.07%`。接近 95% 阈值时，小幅位姿偏差就可能改变成功判定。CPU 搜索用时受接触几何和全量搜索触发次数影响。[压力测试逐局统计](results/planner/stress-summary.csv)

## 来源与许可证

- 仿真环境和成功判据来自 [Hugging Face gym-pusht（Apache-2.0）](https://github.com/huggingface/gym-pusht)。
- 示范来自 [LeRobot PushT（MIT）](https://huggingface.co/datasets/lerobot/pusht)，固定修订 `7628202a2180972f291ba1bc6723834921e72c19`。
- 仓库代码采用 [MIT 许可证](LICENSE)。

[规则与 BC 结果](RESULTS.md) · [规划结果](PLANNER_RESULTS.md) · [Windows 安装指引](WINDOWS.md)
