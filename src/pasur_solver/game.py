from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

from pasur_solver.config import PasurConfig


@dataclass(frozen=True)
class Action:
    play_value: int
    capture_values: tuple[int, ...]
    label: str


@dataclass(frozen=True)
class PasurState:
    hands: tuple[tuple[int, ...], tuple[int, ...]]
    table: tuple[int, ...]
    captured: tuple[int, int]
    sweeps: tuple[int, int]
    turn: int
    depth: int

    @property
    def terminal(self) -> bool:
        return not self.hands[0] and not self.hands[1]

    @property
    def round_id(self) -> int:
        return self.depth // 2


def score_utility(state: PasurState, config: PasurConfig) -> float:
    score0 = state.captured[0] * config.capture_card_weight + state.sweeps[0] * config.sweep_bonus
    score1 = state.captured[1] * config.capture_card_weight + state.sweeps[1] * config.sweep_bonus
    return float(score0 - score1)


def enumerate_capture_sets(table: tuple[int, ...], play_value: int) -> list[tuple[int, ...]]:
    unique: set[tuple[int, ...]] = set()
    for size in range(1, len(table) + 1):
        for idxs in combinations(range(len(table)), size):
            captured = tuple(sorted(table[idx] for idx in idxs))
            if sum(captured) == play_value:
                unique.add(captured)
    return sorted(unique)


def legal_actions(state: PasurState) -> list[Action]:
    hand = state.hands[state.turn]
    actions: list[Action] = []
    for card in sorted(set(hand)):
        captures = enumerate_capture_sets(state.table, card)
        if captures:
            for capture in captures:
                actions.append(Action(card, capture, f"play_{card}_take_{'-'.join(map(str, capture))}"))
        else:
            actions.append(Action(card, (), f"play_{card}_trail"))
    return actions


def apply_action(state: PasurState, action: Action) -> PasurState:
    turn = state.turn
    hand = list(state.hands[turn])
    hand.remove(action.play_value)
    hands = [list(state.hands[0]), list(state.hands[1])]
    hands[turn] = hand

    table = list(state.table)
    captured = list(state.captured)
    sweeps = list(state.sweeps)

    if action.capture_values:
        for value in action.capture_values:
            table.remove(value)
        captured[turn] += 1 + len(action.capture_values)
        if state.table and not table:
            sweeps[turn] += 1
    else:
        table.append(action.play_value)

    next_state = PasurState(
        hands=(tuple(sorted(hands[0])), tuple(sorted(hands[1]))),
        table=tuple(sorted(table)),
        captured=(captured[0], captured[1]),
        sweeps=(sweeps[0], sweeps[1]),
        turn=1 - turn,
        depth=state.depth + 1,
    )
    return next_state


def infoset_key(state: PasurState) -> tuple[int, int, tuple[int, ...], tuple[int, ...], int, int]:
    player = state.turn
    score_delta = state.captured[0] - state.captured[1]
    sweep_delta = state.sweeps[0] - state.sweeps[1]
    return (
        player,
        state.depth,
        state.hands[player],
        state.table,
        score_delta,
        sweep_delta,
    )


def initial_states(config: PasurConfig) -> list[tuple[PasurState, float]]:
    deck = list(config.deck_values)
    total = (
        comb(len(deck), config.table_cards)
        * comb(len(deck) - config.table_cards, config.hand_size)
        * comb(len(deck) - config.table_cards - config.hand_size, config.hand_size)
    )
    states: list[tuple[PasurState, float]] = []
    probability = 1.0 / float(total)

    for table_idxs in combinations(range(len(deck)), config.table_cards):
        table = tuple(sorted(deck[idx] for idx in table_idxs))
        remaining_after_table = [deck[idx] for idx in range(len(deck)) if idx not in table_idxs]
        for p0_idxs in combinations(range(len(remaining_after_table)), config.hand_size):
            p0 = tuple(sorted(remaining_after_table[idx] for idx in p0_idxs))
            remaining_after_p0 = [remaining_after_table[idx] for idx in range(len(remaining_after_table)) if idx not in p0_idxs]
            p1 = tuple(sorted(remaining_after_p0))
            state = PasurState(
                hands=(p0, p1),
                table=table,
                captured=(0, 0),
                sweeps=(0, 0),
                turn=0,
                depth=0,
            )
            states.append((state, probability))
    return states
