# PushT 混合规划器

[English](README.en.md)

![Python 3.10 和 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB) ![MIT 许可证](https://img.shields.io/badge/license-MIT-green) ![gym-pusht 0.1.8](https://img.shields.io/badge/gym--pusht-0.1.8-blue)

把灰块推进绿框，顺手把朝向摆正，一次接触只能挪一小段，所以每一步都得重新想往哪推。这里的做法是让物理引擎先试，再用一个小网络把明显不值得试的推法筛掉，最后按仿真结果挑一条。在 `gym-pusht==0.1.8` 里挑 600 个没进过训练、验证和调参的种子跑一遍，599 局成功，占 99.83%，每局最多给 400 个控制步。

![种子 100 上混合策略的第一个控制步](assets/planner-step1.png)

蓝推杆要把灰 T 块推进绿色目标区并对齐朝向。紫线是还没走完的接近路线，紫圈是计划中的推送点，红十字是上一步真正发出去的推杆目标。这一局是种子 `100`，第 `130` 步成功，覆盖率 `95.51%`。[窗口轨迹](results/planner/seed-100-live.csv)

## 结果

| 策略 | 种子 | 步数上限 | 成功局数 | 成功局平均步数 |
| --- | --- | ---: | ---: | ---: |
| 随机／瞄准 T 块 | `0–2` | 50 | 各 `0/3` | — |
| 图像 BC／随机／瞄准 T 块 | `100–119` | 300 | 各 `0/20` | — |
| 混合策略，开发集 | `0–119` | 400 | `120/120` | 202.63 |
| 混合策略，留出集 | `1000–1099` | 400 | `100/100` | 200.78 |
| 混合策略，压力测试 | `3000–3499` | 400 | `499/500` | 190.37 |
| 全量物理规划，留出集 | `1000–1099` | 400 | `100/100` | 188.00 |

成功按 `gym-pusht==0.1.8` 的 `info["is_success"]` 算，T 块与目标区的交集要超过目标区面积的 95%。599/600 就是把留出的 100 局和压力测试的 500 局加起来，这两组种子事先都没碰过。[逐局数据与产物索引](results/README.md)

学习排序图的就是少仿真：同一个留出集里，加上排序后候选从 `85,166` 降到 `70,929`，少了 16.7%；代价是成功局平均步数从 188.00 涨到 200.78。候选数只反映搜索量，实际快多少还得看机器。[同条件对照](PLANNER_RESULTS.md)

## 怎么做的

1. 在 T 块周围撒一批候选接触点和推法，每条推法配一条绕开当前物块的路线。
2. 每个候选压成 14 个归一化特征：块的位姿、推杆到接触点的相对位置、推的方向和距离、路线长度、推送持续步数、当前位姿误差。带 SiLU 的 `14 → 128 → 128 → 64 → 1` MLP 学教师规划器给的分数，通常取分最低的 40 个进仿真。
3. 仿真完，按最终位姿误差加路线长度罚分挑。接近目标，或者位姿改善停了，就把候选全搜一遍；短名单里最好那条的综合分如果比 `0.75 × 当前位姿误差` 还大，剩下的也补仿一遍。
4. 每个控制步读一次推杆和块的最新状态：路线还顺就继续，推歪了或者跑不通就作废重来。计划走完或失效时，从最新位姿重新规划。

混合策略直接读仿真的位置、朝向和推杆速度；图像只在单独的 BC 基线里用。[规划与排序](planner.py) · [教师标签和训练](train_ranker.py)

## 基线和没做成的

随机推和“对准 T 块推”都没成：50 步里各 `0/3`，最高奖励分别是 `0.263016` 和 `0.144710`。图像 BC 拿 `96×96` RGB 加推杆位置回归目标位移，第 `7` 轮验证 MSE 最低，`0.68170`，但 300 步闭环里还是 `0/20`。回放里推杆一路往远处漂，根本没碰到块——单步误差低，并不等于闭环能撑住。[基线报告](RESULTS.md) · [失败回放](results/bc/failure-bc-seed-100.mp4)

## 跑起来

得装两个环境：基础实验用 Python 3.10，规划和训练用 3.12。先把仓库拉下来。

```bash
git clone https://github.com/Sujian-Jia/pusht-hybrid-planner.git
cd pusht-hybrid-planner
```

**Windows · PowerShell。** 基础环境用 64 位 Python 3.10，规划用 3.12。装依赖出问题就看 [Windows 安装指引](WINDOWS.md)。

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

**Linux · Bash。** 装好带虚拟环境支持的 Python 3.10 和 3.12。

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

基础检查应该打印 `steps=50 success=False terminated=False truncated=True`。窗口默认暂停，加载 `weights/ranker-v1.pt`；它要桌面会话，批量评测不用窗口。手上有 NVIDIA 卡、想用 CUDA 12.4，就把 CPU 索引换成 `https://download.pytorch.org/whl/cu124`。[PyTorch 安装参考](https://pytorch.org/get-started/previous-versions/)

| 窗口操作 | 作用 |
| --- | --- |
| `Space`／`N`／`R` | 连续跑或暂停／单步／重置 |
| `←`／`→` | 换种子并重置 |
| `1`／`2`／`3` | 切到加载的策略／随机／瞄准 T 块，并重置 |
| 暂停时点画板 | 发一次推杆目标，之后单步让策略接手 |
| `Esc` | 关窗口 |

## 复现实验

批量评测和窗口推理都在 CPU 上跑。下面这些命令走 3.12 环境：Linux 用 `. ./.venv-train/bin/activate`，PowerShell 用 `& .\.venv-train\Scripts\Activate.ps1`；懒得激活，把 `python` 换成环境里解释器的完整路径也一样。

```bash
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --max-steps 400 --out-dir runs/repro-heldout
python benchmark_planner.py --max-steps 400 --out-dir runs/repro-physics-heldout
```

评测默认跑种子 `1000–1099`。压力测试得把 500 个种子全传进去。

```bash
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --seeds $(seq 3000 3499) --max-steps 400 --out-dir runs/repro-stress
```

```powershell
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --seeds (3000..3499) --max-steps 400 --out-dir runs/repro-stress
```

重训图像 BC 和排序网络用下面这些。`inspect_data.py` 会按固定修订下载并校验 LeRobot 示范数据，BC 权重由训练命令产出。报告里正式训练用的是 CUDA；`--device auto` 没卡时选 CPU，排序训练也会自己选设备。训练比评测费时，重训出的指标会有波动。

```bash
python inspect_data.py --out-dir runs/repro-inspect
python train_bc.py --device auto --out-dir runs/repro-bc
python eval_bc.py --checkpoint runs/repro-bc/best.pt --out-dir runs/repro-bc-eval
python train_ranker.py --out-dir runs/repro-ranker
python benchmark_planner.py --checkpoint runs/repro-ranker/best.pt --max-steps 400 --out-dir runs/repro-ranker-heldout
```

## 种子怎么分的

| 排序策略的数据划分 | 种子 | 用途 |
| --- | --- | --- |
| 训练 | `2000–2255` | 拟合全量物理教师给的候选分数 |
| 验证 | `2500–2547` | 按验证 MSE 选权重 |
| 开发 | `0–119` | 调候选搜索和恢复规则 |
| 留出 | `1000–1099` | 比闭环成功率和搜索量 |
| 压力测试 | `3000–3499` | 在更大的未见种子集合里翻失败 |

五组种子互不重叠，教师数据和开发时的反馈都进不了最终评测。图像 BC 换了个分法，按示范回合分训练集和验证集。[配置与结果](results/README.md)

## 目录

```text
smoke.py                 固定种子的随机策略跑一局
evaluate.py              共享闭环循环与配对规则评测
inspect_data.py          下载、校验并检查 LeRobot 示范
bc_model.py              图像 BC 网络与动作归一化
train_bc.py              按示范回合划分并训练图像 BC
eval_bc.py               闭环对比 BC 与规则，导出失败回放
planner.py               接触生成、绕行和物理规划
train_ranker.py          收集教师标签并训练候选排序网络
benchmark_planner.py     并行评测混合规划与全量物理规划
play_pusht.py            实时窗口、策略切换和手动推杆
requirements.txt         Python 3.10 基础依赖
requirements-train.txt   Python 3.12 规划与训练依赖
README.md                简体中文说明（默认）
README.en.md             英文说明
RESULTS.md               规则与图像 BC 实验报告
PLANNER_RESULTS.md       学习排序与物理规划报告
WINDOWS.md               PowerShell 安装与验证
LICENSE                  仓库代码的 MIT 许可证
assets/                  规划和行为克隆的窗口截图
results/                 汇总统计与最小逐局证据
weights/                 发布的排序网络权重
```

## 局限

结论只对固定的二维仿真成立，策略读的是仿真内部状态，不是图像，视觉泛化和真机迁移都没做。压力测试里唯一没成的是种子 `3090`：400 步打满，峰值奖励 `0.984934`，结束时覆盖率 `93.07%`。95% 这条线很硬，位姿差一点点就可能不过。CPU 上的搜索耗时受接触几何和全量搜索触发次数影响，没专门优化。[压力测试逐局统计](results/planner/stress-summary.csv)

## 来源和许可

- 仿真环境和成功判据来自 [Hugging Face gym-pusht（Apache-2.0）](https://github.com/huggingface/gym-pusht)。
- 示范数据来自 [LeRobot PushT（MIT）](https://huggingface.co/datasets/lerobot/pusht)，固定修订 `7628202a2180972f291ba1bc6723834921e72c19`。
- 仓库代码用 [MIT 许可证](LICENSE)。

[规则与 BC 结果](RESULTS.md) · [规划结果](PLANNER_RESULTS.md) · [Windows 安装指引](WINDOWS.md)
