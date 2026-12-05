# 实验产物索引

下面的命令从仓库根目录运行。`python` 指对应虚拟环境的解释器。基础规则用 Python 3.10，其余用 Python 3.12。`runs/` 中的名字标识原实验与生成目标，公开副本均在本目录内。

| 实验 | 公开产物 | 原始实验命令与范围 |
| --- | --- | --- |
| 规则对照 | [汇总](rules/summary.csv)、[报告](rules/report.md)、[种子 1 轨迹](rules/center-seed-1.csv) | `python evaluate.py --out-dir runs/rule-compare-2026-12-04`，种子 0–2，50 步 |
| LeRobot 示范核对 | [检查结果](bc/inspection.json) | `python inspect_data.py --out-dir runs/data-inspect-2026-12-04`，固定数据集修订 `7628202a2180972f291ba1bc6723834921e72c19` |
| BC 小批次 | [结果](bc/overfit-result.json) | `python train_bc.py --device cuda --epochs 120 --batch-size 64 --overfit-batch --out-dir runs/bc-overfit-120-2026-12-04` |
| BC 训练 | [配置](bc/config.json)、[划分](bc/splits.json)、[损失](bc/losses.csv)、[结果](bc/result.json)、[同配置重训结果](bc/retrain-result.json) | `python train_bc.py --device cuda --out-dir runs/bc-train-2026-12-04`，训练种子 42，划分种子 2026。重训仅换输出目录 |
| BC 闭环 | [评测配置](bc/eval-config.json)、[逐局汇总](bc/summary.csv)、[聚合](bc/aggregate.json)、[种子 100 轨迹](bc/bc-seed-100.csv)、[回放](bc/failure-bc-seed-100.mp4)、[接触与覆盖率](bc/failure-bc-seed-100-metrics.csv) | `python eval_bc.py --checkpoint runs/bc-train-2026-12-04/best.pt --out-dir runs/bc-test-bounded-2026-12-04`，种子 100–119，300 步。历史 BC 权重的 SHA-256 见评测配置，权重可重训生成 |
| 排序网络训练 | [配置](planner/config.json)、[损失](planner/losses.csv)、[公开权重](../weights/ranker-v1.pt) | `python train_ranker.py --out-dir runs/ranker-2026-12-05`，训练种子 2000–2255、验证种子 2500–2547 |
| 混合策略开发 | [逐局汇总](planner/dev-v2-summary.csv)、[结果](planner/dev-v2-result.json) | `python benchmark_planner.py --checkpoint weights/ranker-v1.pt --seeds 0 1 … 119 --out-dir runs/hybrid-dev-v2-2026-12-05`，传入 0–119 的完整整数列表，400 步 |
| 混合策略留出 | [逐局汇总](planner/heldout-summary.csv)、[结果](planner/heldout-result.json) | `python benchmark_planner.py --checkpoint weights/ranker-v1.pt --out-dir runs/hybrid-heldout-2026-12-05`，种子 1000–1099，400 步 |
| 混合策略压力 | [逐局汇总](planner/stress-summary.csv)、[结果](planner/stress-result.json) | `python benchmark_planner.py --checkpoint weights/ranker-v1.pt --seeds 3000 3001 … 3499 --out-dir runs/hybrid-stress-2026-12-05`，传入 3000–3499 的完整整数列表，400 步 |
| 全量物理规划留出 | [逐局汇总](planner/physics-heldout-summary.csv)、[结果](planner/physics-heldout-result.json) | `python benchmark_planner.py --out-dir runs/physics-heldout-2026-12-05`，种子 1000–1099，400 步 |
| 实时窗口 | [混合策略轨迹](planner/seed-100-live.csv)、[混合策略首步](../assets/planner-step1.png)、[BC 首步](../assets/bc-baseline.png) | `python play_pusht.py --seed 100`，BC 对照附加 `--checkpoint runs/bc-train-2026-12-04/best.pt` |

公开排序权重 SHA-256 为 `1a663c80c5be485c789750411abb596c5866438e493e9928065f03a89254234b`。三份混合规划结果 JSON 仅将 `checkpoint` 改为 `weights/ranker-v1.pt`。纯物理规划的 `checkpoint` 保留 `null`。BC 训练与闭环配置分别整理了 `command` 和 `checkpoint` 的路径写法，规则报告整理了环境说明。
