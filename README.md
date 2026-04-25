# GPU-Oriented DCFR Solver for 2-Player Pasur

This repository contains a `Python + PyTorch` implementation of a simplified
`2-player Pasur` solver built around a `level-by-level matrix formulation` of
`Discounted CFR (DCFR)`.

The project intentionally avoids recursive traversal during training. The game
graph is precomputed once, then each training iteration solves the game
`round-by-round backward` using batched tensor passes.

## v1 ruleset

The first implementation targets a compact, explicit ruleset that validates the
architecture before scaling:

- 2 players
- 2 rounds, 4 plies total
- fixed 6-card deck with values `[1, 2, 2, 3, 3, 4]`
- 2 public table cards at the start
- 2 private hand cards per player
- on a turn, a played card captures any non-empty subset of table cards whose
  values sum to the played value
- if capture is possible, trailing the card is not legal
- clearing a non-empty table awards one sweep bonus
- terminal utility is:

```text
(captured_cards + 2 * sweeps)_player0 - (captured_cards + 2 * sweeps)_player1
```

This is a simplified Pasur variant intended to prove correctness of the matrix
DCFR architecture, CPU/GPU staging model, and strategy export/evaluation flow.

## Project layout

```text
configs/base.yaml
scripts/train.py
src/pasur_solver/
tests/
```

Main public entrypoints:

- `train(config) -> TrainingResult`
- `solve_round(round_id, round_store, continuation_values) -> RoundResult`
- `export_strategy(round_store) -> strategy artifact`
- `evaluate_expected_utility(strategy artifact) -> EV summary`

## Running

Install the package dependencies first. The solver expects `torch`; `PyYAML` is
optional because the config loader includes a small fallback parser for the
bundled config shape.

```bash
python -m pip install torch pytest pyyaml
python scripts/train.py --config configs/base.yaml
pytest
```
