from __future__ import annotations

import json
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from pasur_solver.config import PasurConfig, SolverConfig
from pasur_solver.encoding import PasurStateBatch, encode_states
from pasur_solver.game import PasurState, apply_action, infoset_key, initial_states, legal_actions, score_utility


@dataclass
class TransitionBatch:
    next_state_index: torch.Tensor
    action_index: torch.Tensor
    terminal_flags: torch.Tensor
    terminal_rewards: torch.Tensor

    def to(self, device: torch.device | str, non_blocking: bool = False) -> "TransitionBatch":
        return TransitionBatch(
            next_state_index=self.next_state_index.to(device, non_blocking=non_blocking),
            action_index=self.action_index.to(device, non_blocking=non_blocking),
            terminal_flags=self.terminal_flags.to(device, non_blocking=non_blocking),
            terminal_rewards=self.terminal_rewards.to(device, non_blocking=non_blocking),
        )


@dataclass
class DepthData:
    states: list[PasurState]
    state_batch: PasurStateBatch
    infoset_index: torch.Tensor
    acting_player: torch.Tensor
    action_mask: torch.Tensor
    transition: TransitionBatch
    action_labels: list[list[str]]
    root_probability: torch.Tensor
    round_id: int


@dataclass
class InfosetTable:
    regrets_pos: torch.Tensor
    regrets_neg: torch.Tensor
    strategy_sum: torch.Tensor
    legal_action_mask: torch.Tensor
    round_ids: torch.Tensor
    depths: torch.Tensor
    action_arity: torch.Tensor
    keys: list[tuple[Any, ...]]


@dataclass
class RoundResult:
    round_id: int
    root_values: torch.Tensor
    expected_utility: float
    peak_vram_bytes: int
    peak_host_bytes: int
    elapsed_seconds: float


@dataclass
class EvaluationSummary:
    expected_utility: float
    deterministic: bool


class GameGraph:
    def __init__(self, config: PasurConfig) -> None:
        self.config = config
        self.max_depth = config.max_depth
        self.max_hand_size = config.hand_size
        self.max_table_size = len(config.deck_values)
        self.depths = self._build_depths()

    def _build_depths(self) -> list[DepthData]:
        levels: list[dict[PasurState, float]] = [dict(initial_states(self.config))]
        for depth in range(self.max_depth):
            next_level: dict[PasurState, float] = {}
            for state, probability in levels[depth].items():
                actions = legal_actions(state)
                for action in actions:
                    child = apply_action(state, action)
                    next_level[child] = next_level.get(child, 0.0) + probability / len(actions)
            levels.append(next_level)

        depth_data: list[DepthData] = []
        infoset_global: dict[tuple[Any, ...], int] = {}
        infoset_keys: list[tuple[Any, ...]] = []
        round_ids: list[int] = []
        depths: list[int] = []
        legal_masks: list[list[bool]] = []

        for depth in range(self.max_depth):
            states = list(levels[depth].keys())
            actions_for_depth = [legal_actions(state) for state in states]
            max_actions = max(len(actions) for actions in actions_for_depth)
            infosets: list[int] = []
            acting_player = torch.tensor([state.turn for state in states], dtype=torch.int8)
            action_mask = torch.zeros((len(states), max_actions), dtype=torch.bool)
            next_state_index = torch.full((len(states), max_actions), -1, dtype=torch.int32)
            action_index = torch.full((len(states), max_actions), -1, dtype=torch.int16)
            terminal_flags = torch.zeros((len(states), max_actions), dtype=torch.bool)
            terminal_rewards = torch.zeros((len(states), max_actions), dtype=torch.float32)
            action_labels: list[list[str]] = []

            child_lookup = {state: idx for idx, state in enumerate(levels[depth + 1].keys())}
            for state_idx, state in enumerate(states):
                key = infoset_key(state)
                if key not in infoset_global:
                    infoset_global[key] = len(infoset_keys)
                    infoset_keys.append(key)
                    round_ids.append(state.round_id)
                    depths.append(state.depth)
                    legal_masks.append([])
                infoset_id = infoset_global[key]
                infosets.append(infoset_id)

                actions = legal_actions(state)
                labels: list[str] = []
                mask = [False] * max_actions
                for action_slot, action in enumerate(actions):
                    mask[action_slot] = True
                    child = apply_action(state, action)
                    if child.terminal:
                        terminal_flags[state_idx, action_slot] = True
                        terminal_rewards[state_idx, action_slot] = score_utility(child, self.config)
                    else:
                        next_state_index[state_idx, action_slot] = child_lookup[child]
                    action_index[state_idx, action_slot] = action_slot
                    labels.append(action.label)
                action_mask[state_idx, : len(actions)] = True
                action_labels.append(labels)
                if not legal_masks[infoset_id]:
                    legal_masks[infoset_id] = mask

            state_batch = encode_states(states, self.max_hand_size, self.max_table_size)
            transition = TransitionBatch(
                next_state_index=next_state_index.contiguous(),
                action_index=action_index.contiguous(),
                terminal_flags=terminal_flags.contiguous(),
                terminal_rewards=terminal_rewards.contiguous(),
            )
            root_probability = torch.tensor([levels[depth][state] for state in states], dtype=torch.float32)
            depth_data.append(
                DepthData(
                    states=states,
                    state_batch=state_batch,
                    infoset_index=torch.tensor(infosets, dtype=torch.int32).contiguous(),
                    acting_player=acting_player.contiguous(),
                    action_mask=action_mask.contiguous(),
                    transition=transition,
                    action_labels=action_labels,
                    root_probability=root_probability.contiguous(),
                    round_id=depth // 2,
                )
            )

        self.infoset_table = InfosetTable(
            regrets_pos=torch.zeros((len(infoset_keys), max(len(mask) for mask in legal_masks)), dtype=torch.float32),
            regrets_neg=torch.zeros((len(infoset_keys), max(len(mask) for mask in legal_masks)), dtype=torch.float32),
            strategy_sum=torch.zeros((len(infoset_keys), max(len(mask) for mask in legal_masks)), dtype=torch.float32),
            legal_action_mask=torch.tensor(
                [mask + [False] * (max(len(m) for m in legal_masks) - len(mask)) for mask in legal_masks],
                dtype=torch.bool,
            ),
            round_ids=torch.tensor(round_ids, dtype=torch.int16),
            depths=torch.tensor(depths, dtype=torch.int16),
            action_arity=torch.tensor([sum(mask) for mask in legal_masks], dtype=torch.int16),
            keys=infoset_keys,
        )
        return depth_data


class RoundStore:
    def __init__(self, game: GameGraph) -> None:
        self.game = game
        self.infosets = game.infoset_table
        self.continuation_values: dict[int, torch.Tensor] = {}

    def export_infosets(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        probs = strategy_from_sum(self.infosets.strategy_sum, self.infosets.legal_action_mask)
        for idx, key in enumerate(self.infosets.keys):
            rows.append(
                {
                    "infoset_id": idx,
                    "key": list(key),
                    "round_id": int(self.infosets.round_ids[idx].item()),
                    "depth": int(self.infosets.depths[idx].item()),
                    "legal_action_mask": self.infosets.legal_action_mask[idx].tolist(),
                    "action_probs": probs[idx].tolist(),
                }
            )
        return rows


def strategy_from_regrets(regrets_pos: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    positive = regrets_pos.clamp_min(0.0) * legal_mask
    totals = positive.sum(dim=1, keepdim=True)
    fallback = legal_mask.float() / legal_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return torch.where(totals > 0, positive / totals.clamp_min(1e-12), fallback)


def strategy_from_sum(strategy_sum: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    masked = strategy_sum * legal_mask
    totals = masked.sum(dim=1, keepdim=True)
    fallback = legal_mask.float() / legal_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return torch.where(totals > 0, masked / totals.clamp_min(1e-12), fallback)


def _discount_factor(iteration: int, exponent: float) -> float:
    return (iteration**exponent) / ((iteration**exponent) + 1.0)


def solve_round(
    round_id: int,
    round_store: RoundStore,
    continuation_values: torch.Tensor | None,
    solver_config: SolverConfig,
    iteration: int,
) -> RoundResult:
    game = round_store.game
    device = torch.device(solver_config.device)
    round_depths = [depth for depth, data in enumerate(game.depths) if data.round_id == round_id]
    start_depth = round_depths[0]
    end_depth = round_depths[-1]

    if solver_config.profile:
        tracemalloc.start()
    start_time = time.perf_counter()

    regrets_pos = round_store.infosets.regrets_pos.to(device)
    regrets_neg = round_store.infosets.regrets_neg.to(device)
    strategy_sum = round_store.infosets.strategy_sum.to(device)
    legal_mask = round_store.infosets.legal_action_mask.to(device)
    strategy = strategy_from_regrets(regrets_pos, legal_mask)

    reach0: dict[int, torch.Tensor] = {}
    reach1: dict[int, torch.Tensor] = {}
    state_prob: dict[int, torch.Tensor] = {}
    action_values: dict[int, torch.Tensor] = {}
    state_values: dict[int, torch.Tensor] = {}

    root_level = game.depths[start_depth]
    base_prob = root_level.root_probability.to(device)
    reach0[start_depth] = base_prob.clone()
    reach1[start_depth] = base_prob.clone()
    state_prob[start_depth] = base_prob.clone()

    for depth in range(start_depth, end_depth + 1):
        data = game.depths[depth]
        infosets = data.infoset_index.to(device)
        action_mask_depth = data.action_mask.to(device)
        action_width = action_mask_depth.shape[1]
        acting = data.acting_player.to(device)
        local_strategy = strategy[infosets][:, :action_width] * action_mask_depth
        local_strategy = local_strategy / local_strategy.sum(dim=1, keepdim=True).clamp_min(1e-8)

        action_prob = state_prob[depth].unsqueeze(1) * local_strategy
        if depth < end_depth:
            next_depth = depth + 1
            next_size = len(game.depths[next_depth].states)
            next_reach0 = torch.zeros(next_size, dtype=torch.float32, device=device)
            next_reach1 = torch.zeros(next_size, dtype=torch.float32, device=device)
            next_state_prob = torch.zeros(next_size, dtype=torch.float32, device=device)
            next_index = data.transition.next_state_index.to(device)
            valid = next_index >= 0
            for action_slot in range(action_prob.shape[1]):
                slot_valid = valid[:, action_slot]
                if not torch.any(slot_valid):
                    continue
                destination = next_index[slot_valid, action_slot].long()
                action_mass = action_prob[slot_valid, action_slot]
                next_state_prob.index_add_(0, destination, action_mass)
                p0_states = slot_valid & (acting == 0)
                if torch.any(p0_states):
                    destination0 = next_index[p0_states, action_slot].long()
                    next_reach0.index_add_(0, destination0, reach0[depth][p0_states] * local_strategy[p0_states, action_slot])
                    next_reach1.index_add_(0, destination0, reach1[depth][p0_states])
                p1_states = slot_valid & (acting == 1)
                if torch.any(p1_states):
                    destination1 = next_index[p1_states, action_slot].long()
                    next_reach0.index_add_(0, destination1, reach0[depth][p1_states])
                    next_reach1.index_add_(0, destination1, reach1[depth][p1_states] * local_strategy[p1_states, action_slot])
            reach0[next_depth] = next_reach0
            reach1[next_depth] = next_reach1
            state_prob[next_depth] = next_state_prob

    round_end_values = continuation_values.to(device) if continuation_values is not None else None

    for depth in range(end_depth, start_depth - 1, -1):
        data = game.depths[depth]
        infosets = data.infoset_index.to(device)
        action_mask_depth = data.action_mask.to(device)
        action_width = action_mask_depth.shape[1]
        local_strategy = strategy[infosets][:, :action_width] * action_mask_depth
        local_strategy = local_strategy / local_strategy.sum(dim=1, keepdim=True).clamp_min(1e-8)
        values = torch.zeros_like(local_strategy, dtype=torch.float32, device=device)
        terminal_rewards = data.transition.terminal_rewards.to(device)
        terminal_flags = data.transition.terminal_flags.to(device)
        values = torch.where(terminal_flags, terminal_rewards, values)

        if depth < end_depth:
            next_index = data.transition.next_state_index.to(device)
            valid = next_index >= 0
            for action_slot in range(values.shape[1]):
                slot_valid = valid[:, action_slot]
                if torch.any(slot_valid):
                    values[slot_valid, action_slot] = state_values[depth + 1][next_index[slot_valid, action_slot].long()]
        elif round_end_values is not None:
            next_index = data.transition.next_state_index.to(device)
            valid = next_index >= 0
            for action_slot in range(values.shape[1]):
                slot_valid = valid[:, action_slot]
                if torch.any(slot_valid):
                    values[slot_valid, action_slot] = round_end_values[next_index[slot_valid, action_slot].long()]

        values = values * action_mask_depth
        state_value = (values * local_strategy).sum(dim=1)
        action_values[depth] = values
        state_values[depth] = state_value

        player_sign = torch.where(data.acting_player.to(device) == 0, 1.0, -1.0).unsqueeze(1)
        instantaneous = player_sign * (values - state_value.unsqueeze(1)) * action_mask_depth
        cf_reach = torch.where(data.acting_player.to(device) == 0, reach1[depth], reach0[depth]).unsqueeze(1)
        regret_delta = instantaneous * cf_reach

        alpha_discount = _discount_factor(iteration, solver_config.alpha)
        beta_discount = _discount_factor(iteration, solver_config.beta)
        gamma_discount = (iteration / (iteration + 1.0)) ** solver_config.gamma

        update = torch.zeros_like(regrets_pos)
        local_update = torch.zeros((update.shape[0], action_width), dtype=update.dtype, device=device)
        local_update.index_add_(0, infosets.long(), regret_delta)
        update[:, :action_width] = local_update

        strategy_update = torch.zeros_like(strategy_sum)
        local_strategy_update = torch.zeros((strategy_update.shape[0], action_width), dtype=strategy_update.dtype, device=device)
        local_strategy_update.index_add_(0, infosets.long(), state_prob[depth].unsqueeze(1) * local_strategy)
        strategy_update[:, :action_width] = local_strategy_update

        regrets_pos = regrets_pos * alpha_discount
        regrets_neg = regrets_neg * beta_discount
        strategy_sum = strategy_sum * gamma_discount

        positive_component = update.clamp_min(0.0)
        negative_component = (-update).clamp_min(0.0)
        regrets_pos = regrets_pos + positive_component
        regrets_neg = regrets_neg + negative_component
        strategy_sum = strategy_sum + strategy_update
        strategy = strategy_from_regrets(regrets_pos, legal_mask)

    round_store.infosets.regrets_pos.copy_(regrets_pos.to("cpu"))
    round_store.infosets.regrets_neg.copy_(regrets_neg.to("cpu"))
    round_store.infosets.strategy_sum.copy_(strategy_sum.to("cpu"))
    round_store.continuation_values[round_id] = state_values[start_depth].detach().cpu()

    elapsed = time.perf_counter() - start_time
    peak_host = tracemalloc.get_traced_memory()[1] if solver_config.profile else 0
    if solver_config.profile:
        tracemalloc.stop()
    peak_vram = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    expected_utility = float((state_values[start_depth].cpu() * root_level.root_probability).sum().item()) if start_depth == 0 else float(state_values[start_depth].mean().item())
    return RoundResult(
        round_id=round_id,
        root_values=state_values[start_depth].detach().cpu(),
        expected_utility=expected_utility,
        peak_vram_bytes=int(peak_vram),
        peak_host_bytes=int(peak_host),
        elapsed_seconds=elapsed,
    )


def evaluate_expected_utility(strategy_artifact: str | Path) -> EvaluationSummary:
    payload = json.loads(Path(strategy_artifact).read_text(encoding="utf-8"))
    infoset_probs = {row["infoset_id"]: torch.tensor(row["action_probs"], dtype=torch.float32) for row in payload["infosets"]}

    config = PasurConfig()
    game = GameGraph(config)
    root_prob = game.depths[0].root_probability
    state_prob = root_prob.clone()
    strategies_by_depth: dict[int, torch.Tensor] = {}

    for depth, data in enumerate(game.depths):
        probs = torch.stack([infoset_probs[int(idx)] for idx in data.infoset_index.tolist()])
        probs = probs[:, : data.action_mask.shape[1]] * data.action_mask.float()
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
        strategies_by_depth[depth] = probs

    state_prob_by_depth = {0: state_prob}
    for depth in range(game.max_depth - 1):
        data = game.depths[depth]
        next_prob = torch.zeros(len(game.depths[depth + 1].states), dtype=torch.float32)
        next_index = data.transition.next_state_index
        probs = strategies_by_depth[depth]
        for action_slot in range(probs.shape[1]):
            valid = next_index[:, action_slot] >= 0
            if torch.any(valid):
                next_prob.index_add_(0, next_index[valid, action_slot].long(), state_prob_by_depth[depth][valid] * probs[valid, action_slot])
        state_prob_by_depth[depth + 1] = next_prob

    state_values: dict[int, torch.Tensor] = {}
    for depth in range(game.max_depth - 1, -1, -1):
        data = game.depths[depth]
        probs = strategies_by_depth[depth]
        values = torch.zeros_like(probs)
        terminal_rewards = data.transition.terminal_rewards
        terminal_flags = data.transition.terminal_flags
        values = torch.where(terminal_flags, terminal_rewards, values)
        if depth < game.max_depth - 1:
            next_index = data.transition.next_state_index
            for action_slot in range(values.shape[1]):
                valid = next_index[:, action_slot] >= 0
                if torch.any(valid):
                    values[valid, action_slot] = state_values[depth + 1][next_index[valid, action_slot].long()]
        state_values[depth] = (values * probs).sum(dim=1)

    ev = float((state_values[0] * game.depths[0].root_probability).sum().item())
    return EvaluationSummary(expected_utility=ev, deterministic=True)
