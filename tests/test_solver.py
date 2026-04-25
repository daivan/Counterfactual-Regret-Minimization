from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from pasur_solver.config import PasurConfig, SolverConfig, TrainingConfig
from pasur_solver.solver import GameGraph, RoundStore, evaluate_expected_utility, solve_round, strategy_from_sum
from pasur_solver.train import train


def recursive_value(game: GameGraph, depth: int, state_index: int, strategy_by_depth: dict[int, torch.Tensor]) -> float:
    data = game.depths[depth]
    probs = strategy_by_depth[depth][state_index]
    total = 0.0
    for action_slot in range(probs.shape[0]):
        if not data.action_mask[state_index, action_slot]:
            continue
        prob = float(probs[action_slot].item())
        if data.transition.terminal_flags[state_index, action_slot]:
            total += prob * float(data.transition.terminal_rewards[state_index, action_slot].item())
        else:
            child = int(data.transition.next_state_index[state_index, action_slot].item())
            total += prob * recursive_value(game, depth + 1, child, strategy_by_depth)
    return total


def test_round_solve_matches_scalar_reference() -> None:
    game = GameGraph(PasurConfig())
    store = RoundStore(game)
    solver_config = SolverConfig(iterations=1, device="cpu")

    round1 = solve_round(1, store, None, solver_config, iteration=1)
    round0 = solve_round(0, store, round1.root_values, solver_config, iteration=1)

    strategy = strategy_from_sum(store.infosets.strategy_sum, store.infosets.legal_action_mask)
    by_depth = {
        depth: strategy[data.infoset_index.long()][:, : data.action_mask.shape[1]]
        for depth, data in enumerate(game.depths)
    }
    reference = 0.0
    for idx, probability in enumerate(game.depths[0].root_probability):
        reference += float(probability.item()) * recursive_value(game, 0, idx, by_depth)

    assert round0.expected_utility == pytest.approx(reference, abs=1e-5)


def test_exported_strategy_is_normalized_and_deterministic() -> None:
    tmp_path = Path(".test_artifacts")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    config = TrainingConfig(pasur=PasurConfig(), solver=SolverConfig(iterations=5, device="cpu"))
    result = train(config, output_dir=tmp_path)
    payload = json.loads((tmp_path / "strategy.json").read_text(encoding="utf-8"))

    for row in payload["infosets"]:
        probs = torch.tensor(row["action_probs"], dtype=torch.float32)
        mask = torch.tensor(row["legal_action_mask"], dtype=torch.bool)
        assert torch.isclose(probs[mask].sum(), torch.tensor(1.0), atol=1e-5)
        assert torch.all(probs[~mask] == 0)

    ev1 = evaluate_expected_utility(tmp_path / "strategy.json")
    ev2 = evaluate_expected_utility(tmp_path / "strategy.json")
    assert ev1.expected_utility == pytest.approx(ev2.expected_utility, abs=1e-8)
    assert result.evaluation.deterministic is True
    shutil.rmtree(tmp_path)
