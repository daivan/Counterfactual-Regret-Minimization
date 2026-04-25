from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from pasur_solver.config import TrainingConfig
from pasur_solver.exporting import export_strategy
from pasur_solver.solver import EvaluationSummary, GameGraph, RoundStore, evaluate_expected_utility, solve_round


@dataclass
class TrainingResult:
    iteration_count: int
    final_ev: float
    strategy_path: str
    profiling_path: str
    evaluation: EvaluationSummary

    def to_dict(self) -> dict[str, object]:
        return {
            "iteration_count": self.iteration_count,
            "final_ev": self.final_ev,
            "strategy_path": self.strategy_path,
            "profiling_path": self.profiling_path,
            "evaluation": {
                "expected_utility": self.evaluation.expected_utility,
                "deterministic": self.evaluation.deterministic,
            },
        }


def train(config: TrainingConfig, output_dir: str | Path = "artifacts") -> TrainingResult:
    torch.manual_seed(config.solver.seed)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    game = GameGraph(config.pasur)
    round_store = RoundStore(game)
    profiling_rows: list[dict[str, object]] = []
    final_ev = 0.0

    for iteration in range(1, config.solver.iterations + 1):
        continuation = None
        for round_id in reversed(range(config.pasur.rounds)):
            round_result = solve_round(round_id, round_store, continuation, config.solver, iteration)
            continuation = round_result.root_values
            if round_id == 0:
                final_ev = round_result.expected_utility
            profiling_rows.append(
                {
                    "iteration": iteration,
                    "round_id": round_id,
                    "expected_utility": round_result.expected_utility,
                    "peak_vram_bytes": round_result.peak_vram_bytes,
                    "peak_host_bytes": round_result.peak_host_bytes,
                    "elapsed_seconds": round_result.elapsed_seconds,
                }
            )

    strategy_path = export_strategy(round_store, output_root / "strategy.json")
    evaluation = evaluate_expected_utility(strategy_path)
    profiling_path = output_root / "profiling.json"
    profiling_path.write_text(json.dumps(profiling_rows, indent=2), encoding="utf-8")
    return TrainingResult(
        iteration_count=config.solver.iterations,
        final_ev=final_ev,
        strategy_path=str(strategy_path),
        profiling_path=str(profiling_path),
        evaluation=evaluation,
    )
