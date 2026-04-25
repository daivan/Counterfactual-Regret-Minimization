from __future__ import annotations

import json
from pathlib import Path

from pasur_solver.solver import RoundStore


def export_strategy(round_store: RoundStore, output_path: str | Path) -> Path:
    output = Path(output_path)
    payload = {
        "infosets": round_store.export_infosets(),
        "metadata": {
            "rounds": round_store.game.config.rounds,
            "depths": round_store.game.max_depth,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output
