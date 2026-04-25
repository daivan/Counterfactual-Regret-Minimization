from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PasurConfig:
    deck_values: tuple[int, ...] = (1, 2, 2, 3, 3, 4)
    table_cards: int = 2
    hand_size: int = 2
    rounds: int = 2
    sweep_bonus: int = 1
    capture_card_weight: int = 1

    @property
    def max_depth(self) -> int:
        return self.rounds * 2


@dataclass(frozen=True)
class SolverConfig:
    iterations: int = 50
    alpha: float = 1.5
    beta: float = 0.0
    gamma: float = 2.0
    device: str = "cpu"
    seed: int = 7
    profile: bool = True
    checkpoint_every: int = 25


@dataclass(frozen=True)
class TrainingConfig:
    pasur: PasurConfig
    solver: SolverConfig


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _fallback_yaml_load(path: Path) -> dict[str, Any]:
    root: dict[str, Any] = {}
    current: dict[str, Any] | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            key = line[:-1].strip()
            current = {}
            root[key] = current
            continue
        if current is None:
            raise ValueError(f"Invalid config structure in {path}.")
        key, raw_value = line.strip().split(":", 1)
        current[key.strip()] = _parse_scalar(raw_value)
    return root


def load_training_config(path: str | Path) -> TrainingConfig:
    config_path = Path(path)
    try:
        import yaml  # type: ignore

        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except ModuleNotFoundError:
        payload = _fallback_yaml_load(config_path)

    pasur_cfg = PasurConfig(**payload["pasur"])
    solver_cfg = SolverConfig(**payload["solver"])
    return TrainingConfig(pasur=pasur_cfg, solver=solver_cfg)
