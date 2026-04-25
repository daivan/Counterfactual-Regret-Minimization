from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from pasur_solver.config import PasurConfig
from pasur_solver.encoding import decode_state_batch, encode_states
from pasur_solver.game import PasurState, apply_action, legal_actions, score_utility


def test_legal_actions_generate_capture_and_trail_cases() -> None:
    state = PasurState(
        hands=((2, 4), (1, 3)),
        table=(1, 1, 3),
        captured=(0, 0),
        sweeps=(0, 0),
        turn=0,
        depth=0,
    )

    labels = {action.label for action in legal_actions(state)}
    assert "play_2_take_1-1" in labels
    assert "play_4_take_1-3" in labels

    no_capture_state = PasurState(
        hands=((4,), (1,)),
        table=(1, 2),
        captured=(0, 0),
        sweeps=(0, 0),
        turn=0,
        depth=0,
    )
    assert [action.label for action in legal_actions(no_capture_state)] == ["play_4_trail"]


def test_encoding_round_trip_preserves_visible_fields() -> None:
    state = PasurState(
        hands=((2, 3), (1, 4)),
        table=(1, 2),
        captured=(3, 1),
        sweeps=(1, 0),
        turn=0,
        depth=2,
    )

    batch = encode_states([state], max_hand_size=2, max_table_size=6)
    decoded = decode_state_batch(batch)[0]
    assert decoded["hand"] == (2, 3)
    assert decoded["table"] == (1, 2)
    assert decoded["captured"] == (3, 1)
    assert decoded["sweeps"] == (1, 0)
    assert decoded["round_index"] == 1


def test_terminal_utility_is_zero_sum_score_difference() -> None:
    config = PasurConfig(capture_card_weight=1, sweep_bonus=2)
    state = PasurState(
        hands=((), ()),
        table=(),
        captured=(5, 3),
        sweeps=(1, 2),
        turn=0,
        depth=4,
    )
    assert score_utility(state, config) == 0.0


def test_sweep_bonus_applied_when_table_is_cleared() -> None:
    state = PasurState(
        hands=((3,), (2,)),
        table=(1, 2),
        captured=(0, 0),
        sweeps=(0, 0),
        turn=0,
        depth=0,
    )
    action = next(action for action in legal_actions(state) if action.capture_values == (1, 2))
    next_state = apply_action(state, action)
    assert next_state.table == ()
    assert next_state.captured == (3, 0)
    assert next_state.sweeps == (1, 0)
