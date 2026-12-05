# PushT Hybrid Planner

[简体中文](README.md)

![Python 3.10 and 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB) ![MIT license](https://img.shields.io/badge/license-MIT-green) ![gym-pusht 0.1.8](https://img.shields.io/badge/gym--pusht-0.1.8-blue)

Learned push ranking with physics planning for long-horizon planar manipulation. The hybrid policy solved **599 of 600 unseen seeds (99.83%)** in `gym-pusht==0.1.8`, using privileged simulator state and a 400-control-step limit.

![Hybrid planner after the first control step on seed 100](assets/planner-step1.png)

The blue pusher moves the gray T-block into the green goal. The purple line shows the remaining approach route and the purple circle marks the planned push target. The red cross marks the target sent on the last control step. In the recorded viewer run, seed `100` succeeded at step `130` with `95.51%` goal coverage. [Viewer trace](results/planner/seed-100-live.csv)

## Results at a glance

| Policy or split | Seeds | Step limit | Successes | Mean steps on success |
| --- | --- | ---: | ---: | ---: |
| Random / aim at T-block | `0–2` | 50 | `0/3` each | — |
| Image BC / random / aim at T-block | `100–119` | 300 | `0/20` each | — |
| Hybrid development | `0–119` | 400 | `120/120` | 202.63 |
| Hybrid held-out | `1000–1099` | 400 | `100/100` | 200.78 |
| Hybrid stress test | `3000–3499` | 400 | `499/500` | 190.37 |
| Full physics planning, held-out | `1000–1099` | 400 | `100/100` | 188.00 |

Success follows `info["is_success"]` in `gym-pusht==0.1.8`. The intersection area of the block and goal must exceed 95% of the goal area. The **599/600** headline aggregates the held-out and stress tests. Both splits were reserved from training, validation, and tuning. [Per-episode logs and experiment commands](results/README.md)

On the same held-out seeds, ranking reduced the number of simulated candidates from `85,166` to `70,929` (**−16.7%**), while mean episode length increased from `188.00` to `200.78` steps. The candidate count measures search work. Wall-clock speedup depends on the runtime. [Matched comparison](PLANNER_RESULTS.md)

## How it works

1. Generate contacts and candidate pushes around the T-block. Route the pusher around the current block to each feasible contact.
2. Encode each candidate using 14 normalized values for the block pose, relative positions, push direction and distance, route length, push duration, and current pose error. A `14 → 128 → 128 → 64 → 1` MLP with SiLU predicts the teacher planner's score. Normal conditions send the lowest-scoring 40 candidates to the physics simulator.
3. Score simulated final poses with a route-length penalty. Search all candidates near the goal or when pose improvement stalls. Also simulate the rest if the shortlist's best score is greater than `0.75 × current pose error`.
4. At each control step, read the current pusher and block state to advance or invalidate the active route or push. Build a new plan from the latest pose when the current plan ends or is invalidated.

The hybrid policy reads simulator position, orientation, and pusher velocity. Image observations are used by the separate image BC baseline. [Planner and ranker](planner.py) · [Teacher labels and training](train_ranker.py)

## Baselines and negative results

The aim-at-block rule achieved higher mean peak reward than random (`0.263016` vs. `0.144710`) in the 50-step trials. Both finished all three episodes unsuccessfully. The image BC baseline takes a `96×96` RGB frame and pusher position to predict a target displacement. Its best validation MSE was `0.68170` at epoch `7`, but it completed `0/20` closed-loop episodes within 300 steps. Validation MSE measures one-step prediction on demonstration frames. In the seed `100` rollout, the pusher drifted away and never contacted the block. [Baseline report](RESULTS.md) · [Failure replay](results/bc/failure-bc-seed-100.mp4)

## Quick start

Clone the repository and run each block from its root. Use a fresh `--out-dir` on each repeat.

```bash
git clone https://github.com/Sujian-Jia/pusht-hybrid-planner.git
cd pusht-hybrid-planner
```

**Windows · PowerShell.** Use 64-bit Python 3.10 for the base environment and 3.12 for the planner. [Windows setup](WINDOWS.md)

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

**Linux · Bash.** Install Python 3.10 and 3.12 with virtual environment support.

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

The smoke check should print `steps=50 success=False terminated=False truncated=True`. The viewer opens paused and uses `weights/ranker-v1.pt` by default. A desktop session is required for the viewer. The benchmark runs headless. For CUDA 12.4 training, substitute `https://download.pytorch.org/whl/cu124` for the CPU index on a supported NVIDIA setup. [PyTorch installation reference](https://pytorch.org/get-started/previous-versions/)

| Viewer control | Action |
| --- | --- |
| `Space` / `N` / `R` | Run or pause / single step / reset |
| `←` / `→` | Change the seed and reset |
| `1` / `2` / `3` | Switch to the loaded policy / random / aim at T-block and reset |
| Click the board while paused | Send a single pusher target, then step again to resume the policy |
| `Esc` | Close the viewer |

## Reproduce

The benchmark and viewer use CPU. The training commands below use the Python 3.12 environment. Activate it with `. ./.venv-train/bin/activate` on Linux or `& .\.venv-train\Scripts\Activate.ps1` in PowerShell. The commands also work with the full environment interpreter path in place of `python`.

```bash
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --max-steps 400 --out-dir runs/repro-heldout
python benchmark_planner.py --max-steps 400 --out-dir runs/repro-physics-heldout
```

The default benchmark seeds are `1000–1099`. For the stress test, pass all 500 seeds explicitly.

```bash
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --seeds $(seq 3000 3499) --max-steps 400 --out-dir runs/repro-stress
```

```powershell
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --seeds (3000..3499) --max-steps 400 --out-dir runs/repro-stress
```

Rebuild the image BC baseline and ranking model. `inspect_data.py` downloads and verifies the fixed LeRobot dataset revision. The BC checkpoint is generated locally. The recorded full training runs used CUDA. `--device auto` selects CPU for BC when CUDA is unavailable, and ranker training selects its device automatically. Training is more compute-intensive than evaluation. Fresh weights can yield different metrics.

```bash
python inspect_data.py --out-dir runs/repro-inspect
python train_bc.py --device auto --out-dir runs/repro-bc
python eval_bc.py --checkpoint runs/repro-bc/best.pt --out-dir runs/repro-bc-eval
python train_ranker.py --out-dir runs/repro-ranker
python benchmark_planner.py --checkpoint runs/repro-ranker/best.pt --max-steps 400 --out-dir runs/repro-ranker-heldout
```

## Experiment protocol

| Ranker split | Seeds | Role |
| --- | --- | --- |
| Training | `2000–2255` | Fit ranking targets from the full physics teacher |
| Validation | `2500–2547` | Select the checkpoint by validation MSE |
| Development | `0–119` | Tune planner search and recovery rules |
| Held-out | `1000–1099` | Measure closed-loop success and compare search work |
| Stress test | `3000–3499` | Probe failures across a larger unseen split |

The disjoint seed ranges keep teacher data and development feedback out of the final evaluation. The image BC split is by demonstration episode. [Configurations and results](results/README.md)

## Repository layout

```text
smoke.py                 One seeded random rollout
evaluate.py             Shared episode runner and paired rule evaluation
inspect_data.py         Download, verify, and inspect LeRobot demonstrations
bc_model.py             CNN and action normalization for image BC
train_bc.py             Train image BC by demonstration episode
eval_bc.py              Compare BC and rules in closed loop and export a replay
planner.py              Contact generation, routing, and physics planning
train_ranker.py         Collect teacher labels and train the ranker
benchmark_planner.py    Parallel closed-loop benchmark for both planners
play_pusht.py           Interactive policy viewer and manual pusher control
requirements.txt        Python 3.10 base dependencies
requirements-train.txt  Python 3.12 training and planner dependencies
README.md               Default guide in Simplified Chinese
README.en.md            English guide
RESULTS.md              Rule and BC experiments
PLANNER_RESULTS.md      Ranking and planning experiments
WINDOWS.md              PowerShell setup and verification
LICENSE                 MIT terms for repository code
assets/                 Planner and BC screenshots
results/                Minimal aggregate and per-episode evidence
weights/                Released ranker checkpoint
```

## Limitations

The hybrid results cover a fixed 2D simulator and depend on privileged state. Visual generalization and sim-to-real transfer were outside the evaluation. Seed `3090` hit the 400-step cap with peak reward `0.984934` and final goal coverage `93.07%`. Small pose differences can change the binary outcome near the 95% coverage threshold. CPU search cost varies with contact geometry and full-search fallbacks. [Stress-test evidence](results/planner/stress-summary.csv)

## Provenance and license

- Environment and success metric from [Hugging Face gym-pusht (Apache-2.0)](https://github.com/huggingface/gym-pusht).
- Demonstrations from [LeRobot PushT (MIT)](https://huggingface.co/datasets/lerobot/pusht), pinned to `7628202a2180972f291ba1bc6723834921e72c19`.
- Repository code is licensed under [MIT](LICENSE).

[Rule and BC results](RESULTS.md) · [Planner results](PLANNER_RESULTS.md) · [Windows setup](WINDOWS.md)
