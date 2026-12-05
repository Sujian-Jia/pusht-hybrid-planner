"""从命令行运行一局随机动作，保存初始状态和逐步轨迹。"""

import argparse
from pathlib import Path

from evaluate import print_episode, run_episode


def main():
    # smoke 只做环境检查。回合细节与批量评测共用，参见 evaluate.run_episode。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out_path = args.out or Path(f"runs/smoke/seed-{args.seed}.csv")
    print_episode(run_episode("random", args.seed, out_path))
    print(out_path.resolve())


if __name__ == "__main__":
    main()
