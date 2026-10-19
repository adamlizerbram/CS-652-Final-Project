"""Hooks on the IB gate sigmoid(G) in EfficientChannelAttention (project_plan.md Steps 5-6)."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from prismatic.util.nn_utils import EfficientChannelAttention


def attach_gate_hook(model: torch.nn.Module, hook) -> int:
    """Install `hook` on every IB gate in `model`; returns how many (0 for VLA-Adapter, 1 for StableVLA)."""
    blocks = [m for m in model.modules() if isinstance(m, EfficientChannelAttention)]
    for block in blocks:
        block.gate_hook = hook
    return len(blocks)


def chain_gate_hooks(*hooks):
    """Apply `hooks` in order; `gate_hook` holds one callable."""

    def chained(gate: torch.Tensor) -> torch.Tensor:
        for hook in hooks:
            gate = hook(gate)
        return gate

    return chained


class TemporalGateEMA:
    """EMA of sigmoid(G) over model calls within an episode; span k maps to alpha = 1 - 2/(k+1)."""

    def __init__(self, k: int):
        self.alpha = 1 - 2 / (k + 1)
        self.reset()

    def reset(self) -> None:
        self.state = None

    @torch.no_grad()
    def __call__(self, gate: torch.Tensor) -> torch.Tensor:
        # float32 state: bf16 rounding (~4e-3 per entry) is comparable to the flicker being averaged.
        g = gate.float()
        self.state = g if self.state is None else self.alpha * self.state + (1 - self.alpha) * g
        return self.state.to(gate.dtype)


class GateRecorder:
    """Observes sigmoid(G) once per model call and summarizes each episode; returns the gate unchanged.

    Per call and head: openness O = mean entry, variation V = mean squared entry change from the previous call.
    """

    def __init__(self, out_dir: str | Path, save_full_episodes: int = 2):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.save_full_episodes = save_full_episodes
        self.saved_full = 0
        self.reset()

    def reset(self) -> None:
        self.prev = None
        self.openness, self.variation, self.full = [], [], []

    @torch.no_grad()
    def __call__(self, gate: torch.Tensor) -> torch.Tensor:
        assert gate.shape[0] == 1, "stats assume one environment per model call"
        g = gate[0].float()  # (H, D, D)
        self.openness.append(g.mean(dim=(-1, -2)).cpu())
        if self.prev is not None:
            self.variation.append(((g - self.prev) ** 2).mean(dim=(-1, -2)).cpu())
        self.prev = g
        if self.saved_full < self.save_full_episodes:
            self.full.append(g.half().cpu())
        return gate

    def end_episode(self, task_id: int, episode: int) -> dict:
        openness = torch.stack(self.openness).numpy() if self.openness else np.zeros((0, 0))
        variation = torch.stack(self.variation).numpy() if self.variation else np.zeros((0, 0))
        summary = {
            "calls": len(openness),
            "openness": float(openness.mean()) if openness.size else math.nan,
            "variation": float(variation.mean()) if variation.size else math.nan,
        }
        with open(self.out_dir / "gate_calls.jsonl", "a") as f:
            record = {"task_id": task_id, "episode": episode, "openness": openness.round(6).tolist(),
                      "variation": variation.round(9).tolist()}
            f.write(json.dumps(record) + "\n")
        if self.full:
            np.savez_compressed(self.out_dir / f"gates_task{task_id}_ep{episode}.npz", gates=torch.stack(self.full).numpy())
            self.saved_full += 1
        self.reset()
        return summary
