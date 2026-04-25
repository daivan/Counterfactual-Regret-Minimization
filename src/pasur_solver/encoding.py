from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from pasur_solver.game import PasurState


@dataclass
class PasurStateBatch:
    hand_values: torch.Tensor
    hand_mask: torch.Tensor
    table_values: torch.Tensor
    table_mask: torch.Tensor
    captured: torch.Tensor
    sweeps: torch.Tensor
    turn: torch.Tensor
    round_index: torch.Tensor
    terminal: torch.Tensor

    def to(self, device: torch.device | str, non_blocking: bool = False) -> "PasurStateBatch":
        return PasurStateBatch(
            hand_values=self.hand_values.to(device, non_blocking=non_blocking),
            hand_mask=self.hand_mask.to(device, non_blocking=non_blocking),
            table_values=self.table_values.to(device, non_blocking=non_blocking),
            table_mask=self.table_mask.to(device, non_blocking=non_blocking),
            captured=self.captured.to(device, non_blocking=non_blocking),
            sweeps=self.sweeps.to(device, non_blocking=non_blocking),
            turn=self.turn.to(device, non_blocking=non_blocking),
            round_index=self.round_index.to(device, non_blocking=non_blocking),
            terminal=self.terminal.to(device, non_blocking=non_blocking),
        )


def encode_states(states: list[PasurState], max_hand_size: int, max_table_size: int) -> PasurStateBatch:
    count = len(states)
    hand_values = torch.zeros((count, max_hand_size), dtype=torch.int8)
    hand_mask = torch.zeros((count, max_hand_size), dtype=torch.bool)
    table_values = torch.zeros((count, max_table_size), dtype=torch.int8)
    table_mask = torch.zeros((count, max_table_size), dtype=torch.bool)
    captured = torch.zeros((count, 2), dtype=torch.int16)
    sweeps = torch.zeros((count, 2), dtype=torch.int16)
    turn = torch.zeros(count, dtype=torch.int8)
    round_index = torch.zeros(count, dtype=torch.int8)
    terminal = torch.zeros(count, dtype=torch.bool)

    for idx, state in enumerate(states):
        hand = state.hands[state.turn]
        table = state.table
        hand_values[idx, : len(hand)] = torch.tensor(hand, dtype=torch.int8)
        hand_mask[idx, : len(hand)] = True
        table_values[idx, : len(table)] = torch.tensor(table, dtype=torch.int8)
        table_mask[idx, : len(table)] = True
        captured[idx] = torch.tensor(state.captured, dtype=torch.int16)
        sweeps[idx] = torch.tensor(state.sweeps, dtype=torch.int16)
        turn[idx] = state.turn
        round_index[idx] = state.round_id
        terminal[idx] = state.terminal

    return PasurStateBatch(
        hand_values=hand_values.contiguous(),
        hand_mask=hand_mask.contiguous(),
        table_values=table_values.contiguous(),
        table_mask=table_mask.contiguous(),
        captured=captured.contiguous(),
        sweeps=sweeps.contiguous(),
        turn=turn.contiguous(),
        round_index=round_index.contiguous(),
        terminal=terminal.contiguous(),
    )


def decode_state_batch(batch: PasurStateBatch) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for idx in range(batch.turn.shape[0]):
        hand = batch.hand_values[idx][batch.hand_mask[idx]].tolist()
        table = batch.table_values[idx][batch.table_mask[idx]].tolist()
        result.append(
            {
                "hand": tuple(hand),
                "table": tuple(table),
                "captured": tuple(int(x) for x in batch.captured[idx].tolist()),
                "sweeps": tuple(int(x) for x in batch.sweeps[idx].tolist()),
                "turn": int(batch.turn[idx].item()),
                "round_index": int(batch.round_index[idx].item()),
                "terminal": bool(batch.terminal[idx].item()),
            }
        )
    return result
