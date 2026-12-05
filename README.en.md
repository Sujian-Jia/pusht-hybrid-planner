# PushT Hybrid Planner

[简体中文](README.md)

![Python 3.10 and 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB) ![MIT license](https://img.shields.io/badge/license-MIT-green) ![gym-pusht 0.1.8](https://img.shields.io/badge/gym--pusht-0.1.8-blue)

Pushing the gray block into the green goal and squaring up its orientation is a long-horizon contact task: each touch only nudges the block, so every control step has to decide again where to push. Here the physics engine tries candidates first, a small learned network drops the ones not worth simulating, and the policy picks from what the simulator returns. On 600 seeds never used for training, validation, or tuning, it finished 599 episodes successfully (99.83%), capped at 400 control steps per episode.

![Hybrid planner after the first control step on seed 100](assets/planner-step1.png)

The blue pusher moves the gray T-block into the green goal and aligns its orientation. The purple line is the remaining approach route, the purple circle is the planned push point, and the red cross is the pusher target actually sent on the last control step. This run is seed `100`: success at step `130`, final coverage `95.51%`. [Viewer trace](results/planner/seed-100-live.csv)

## Results

| Policy | Seeds | Step limit | Successes | Mean steps to success |
| --- | --- | ---: | ---: | ---: |
| Random / aim at T-block | `0–2` | 50 | `0/3` each | — |
| Image BC / random / aim at T-block | `100–119` | 300 | `0/20` each | — |
| Hybrid, development | `0–119` | 400 | `120/120` | 202.63 |
| Hybrid, held-out | `1000–1099` | 400 | `100/100` | 200.78 |
| Hybrid, stress test | `3000–3499` | 400 | `499/500` | 190.37 |
| Full physics planning, held-out | `1000–1099` | 400 | `100/100` | 188.00 |

Success follows `info["is_success"]` in `gym-pusht==0.1.8`: the block and goal must overlap by more than 95% of the goal area. The 599/600 headline simply adds the 100 held-out episodes and the 500 stress-test episodes; neither split was touched beforehand. [Per-episode logs and artifact index](results/README.md)

Ranking exists to save simulation: on the same held-out seeds it brings the simulated-candidate count from `85,166` down to `70,929`, 16.7% fewer, and pays for that by raising mean steps to success from 188.00 to 200.78. Candidate count only measures search work; real speed depends on the machine. [Matched comparison](PLANNER_RESULTS.md)

## How it works

1. Scatter candidate contact points and pushes around the T-block, and give each push a route that takes the pusher around the block where it currently sits.
2. Flatten each candidate into 14 normalized features: block pose, pusher offset from the contact, push direction and distance, route length, how many control steps the push lasts, and the current pose error. An MLP with SiLU, `14 → 128 → 128 → 64 → 1`, learns the teacher planner's score; normally the lowest-scoring 40 go to the simulator.
3. Rank the simulated outcomes by final pose error plus a route-length penalty. Near the goal, or when pose improvement stalls, search every candidate; if the shortlist's best combined score is still larger than `0.75 × current pose error`, simulate the rest too.
4. Each control step reads the latest pusher and block state: keep the route while it still fits, drop it and start over once a push goes crooked or the route stops working. Replan from the current pose when the plan ends or dies.

The hybrid policy reads simulator position, orientation, and pusher velocity. Images are only used by the separate BC baseline. [Planner and ranker](planner.py) · [Teacher labels and training](train_ranker.py)

## Baselines and what did not work

Random pushing and “aim at the T-block” both fail the same way: `0/3` on the 50-step trials, peak rewards `0.263016` and `0.144710`. Image BC regresses a target displacement from a `96×96` RGB frame plus the pusher position, reached its best validation MSE of `0.68170` at epoch `7`, and still went `0/20` over 300-step closed-loop episodes. In the replay the pusher drifts away and never touches the block: low one-step error does not mean a closed loop will hold. [Baseline report](RESULTS.md) · [Failure replay](results/bc/failure-bc-seed-100.mp4)

## Running it

Two environments: Python 3.10 for the base experiments, 3.12 for planning and training. Clone first.

```bash
git clone https://github.com/Sujian-Jia/pusht-hybrid-planner.git
cd pusht-hybrid-planner
```

**Windows · PowerShell.** Use 64-bit Python 3.10 for the base environment and 3.12 for planning. [Windows setup](WINDOWS.md) covers dependency trouble.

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

The smoke check should print `steps=50 success=False terminated=False truncated=True`. The viewer opens paused and loads `weights/ranker-v1.pt`. It needs a desktop session; the benchmark runs headless. With an NVIDIA GPU and CUDA 12.4, swap the CPU index for `https://download.pytorch.org/whl/cu124`. [PyTorch installation reference](https://pytorch.org/get-started/previous-versions/)

| Viewer control | Action |
| --- | --- |
| `Space` / `N` / `R` | Run or pause / single step / reset |
| `←` / `→` | Change the seed and reset |
| `1` / `2` / `3` | Switch to the loaded policy / random / aim at T-block, and reset |
| Click the board while paused | Send one pusher target, then step to let the policy take over |
| `Esc` | Close the viewer |

## Reproducing

The benchmark and viewer both run on CPU. The commands below use the 3.12 environment: `. ./.venv-train/bin/activate` on Linux, `& .\.venv-train\Scripts\Activate.ps1` in PowerShell. Skipping activation is fine too; use the environment's interpreter path instead of `python`.

```bash
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --max-steps 400 --out-dir runs/repro-heldout
python benchmark_planner.py --max-steps 400 --out-dir runs/repro-physics-heldout
```

Benchmarks default to seeds `1000–1099`. The stress test needs all 500 seeds passed in.

```bash
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --seeds $(seq 3000 3499) --max-steps 400 --out-dir runs/repro-stress
```

```powershell
python benchmark_planner.py --checkpoint weights/ranker-v1.pt --seeds (3000..3499) --max-steps 400 --out-dir runs/repro-stress
```

Retraining image BC and the ranker takes the commands below. `inspect_data.py` downloads and verifies the pinned LeRobot demonstrations; the BC checkpoint comes out of training. The recorded full runs used CUDA. `--device auto` picks CPU for BC when there is no GPU, and ranker training selects its device on its own. Training costs far more than evaluation, so a retrain will not reproduce the exact numbers.

```bash
python inspect_data.py --out-dir runs/repro-inspect
python train_bc.py --device auto --out-dir runs/repro-bc
python eval_bc.py --checkpoint runs/repro-bc/best.pt --out-dir runs/repro-bc-eval
python train_ranker.py --out-dir runs/repro-ranker
python benchmark_planner.py --checkpoint runs/repro-ranker/best.pt --max-steps 400 --out-dir runs/repro-ranker-heldout
```

## Seed splits

| Ranker split | Seeds | Role |
| --- | --- | --- |
| Training | `2000–2255` | Fit candidate scores from the full physics teacher |
| Validation | `2500–2547` | Pick weights by validation MSE |
| Development | `0–119` | Tune candidate search and recovery rules |
| Held-out | `1000–1099` | Compare closed-loop success and search work |
| Stress test | `3000–3499` | Hunt for failures on a larger unseen split |

The five splits do not overlap, so teacher data and development feedback stay out of the final numbers. Image BC splits differently, by demonstration episode. [Configurations and results](results/README.md)

## Layout

```text
smoke.py                 One seeded random rollout
evaluate.py              Shared episode loop and paired rule evaluation
inspect_data.py          Download, verify, and inspect LeRobot demonstrations
bc_model.py              CNN and action normalization for image BC
train_bc.py              Train image BC, split by demonstration episode
eval_bc.py               Compare BC and rules in closed loop, export a replay
planner.py               Contact generation, routing, and physics planning
train_ranker.py          Collect teacher labels and train the ranker
benchmark_planner.py     Parallel benchmark for the hybrid and full planners
play_pusht.py            Viewer, policy switching, and manual pusher control
requirements.txt         Python 3.10 base dependencies
requirements-train.txt   Python 3.12 planner and training dependencies
README.md                Default guide in Simplified Chinese
README.en.md             English guide
RESULTS.md               Rule and image BC experiments
PLANNER_RESULTS.md       Ranking and planning experiments
WINDOWS.md               PowerShell setup and verification
LICENSE                  MIT terms for repository code
assets/                  Planner and BC screenshots
results/                 Aggregate stats and minimal per-episode evidence
weights/                 Released ranker checkpoint
```

## Limitations

These results hold for a fixed 2D simulator, and the policy reads simulator state rather than images; visual generalization and sim-to-real were not attempted. The one failure in the stress test is seed `3090`: it hit the 400-step cap with peak reward `0.984934` and finished at `93.07%` coverage. The 95% line is sharp: a small pose difference can be the difference between passing and failing. CPU search time depends on contact geometry and how often the full search fires, and it was never optimized. [Stress-test evidence](results/planner/stress-summary.csv)

## Provenance and license

- Environment and success metric from [Hugging Face gym-pusht (Apache-2.0)](https://github.com/huggingface/gym-pusht).
- Demonstrations from [LeRobot PushT (MIT)](https://huggingface.co/datasets/lerobot/pusht), pinned to `7628202a2180972f291ba1bc6723834921e72c19`.
- Repository code is licensed under [MIT](LICENSE).

[Rule and BC results](RESULTS.md) · [Planner results](PLANNER_RESULTS.md) · [Windows setup](WINDOWS.md)
