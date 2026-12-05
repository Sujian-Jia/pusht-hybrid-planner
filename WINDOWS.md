# 在 Windows 上运行 PushT

在 PowerShell 中克隆仓库并进入根目录。安装所需版本的 64 位 Python 后，`python --version` 应显示对应版本。有多个版本时，可用 `py -3.10` 或 `py -3.12` 代替创建环境时的 `python`。所有实验从仓库根目录启动。

## 基础环境与规则对照

用 Python 3.10 创建基础环境。

```powershell
git clone https://github.com/Sujian-Jia/pusht-hybrid-planner.git
cd pusht-hybrid-planner
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe smoke.py --seed 0 --out runs/quick-smoke/seed-0.csv
.\.venv\Scripts\python.exe evaluate.py --out-dir runs/quick-rules
```

基础检查预期得到 `steps=50 success=False terminated=False truncated=True`。批量评测生成两种规则、三个种子的轨迹和 `summary.csv`。复跑时为 `--out-dir` 指定新目录。

## 排序规划与训练环境

用 Python 3.12 创建单独的环境。以下示例安装 CPU 版 PyTorch。NVIDIA CUDA 12.4 环境可将最后一个安装命令的索引替换为 `https://download.pytorch.org/whl/cu124`。

```powershell
python -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv-train\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv-train\Scripts\python.exe -m pip check
.\.venv-train\Scripts\python.exe play_pusht.py --seed 100
.\.venv-train\Scripts\python.exe benchmark_planner.py --checkpoint weights/ranker-v1.pt --seeds 1000 1001 1002 --max-steps 400 --out-dir runs/quick-planner
```

`play_pusht.py` 需要桌面会话。`benchmark_planner.py` 可无窗口运行。若单机进程数受限，可从 `--workers 1` 开始。完整窗口按键、示范检查、BC 和排序网络复现命令见 [中文 README](README.zh-CN.md)。
