from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pasur_solver.config import load_training_config
from pasur_solver.train import train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    config = load_training_config(args.config)
    result = train(config, output_dir=args.output_dir)
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
