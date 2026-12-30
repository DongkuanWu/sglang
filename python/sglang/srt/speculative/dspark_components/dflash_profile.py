"""Opt-in DFlash2 selector confidence head and frozen whole-step costs."""

import json
import math
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


class DFlashProfile:
    """Price a compact graph at its measured token capacity, including anchors."""

    def __init__(self, path: str):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.head_path = (Path(path).parent / data["head"]).resolve()
        interpolate = data.get("interpolate", False)
        self.presence_penalty = float(data["presence_penalty"])
        if not 0 <= self.presence_penalty <= 2:
            raise ValueError("Expected a draft presence penalty in [0, 2].")
        self.graph_tokens = data["graph_tokens"]
        if (
            not self.graph_tokens
            or any(type(t) is not int or t <= 0 for t in self.graph_tokens)
            or self.graph_tokens != sorted(set(self.graph_tokens))
            or self.graph_tokens[-1] not in (1024, 1280)
        ):
            raise ValueError("Expected unique sorted D16 tiers ending at 1024 or 1280.")
        self.capacity = self.graph_tokens[-1] // 16
        self.sweep_batches = data.get("sweep_batches")
        if self.sweep_batches is not None:
            if not self.sweep_batches or "step_ms" in data:
                raise ValueError(
                    "Calibration and frozen pricing are mutually exclusive"
                )
            return
        rows = {
            int(b): {int(t): float(ms) for t, ms in row.items()}
            for b, row in data["step_ms"].items()
        }
        if not rows or not all(1 <= b <= self.capacity for b in rows):
            raise ValueError("Measurement outside profile capacity.")
        for b, row in rows.items():
            expected = self._tiers(b).keys()
            # Removing a graph from a measured union can change the final tier.
            # Price that endpoint only from observations of its own physical T.
            sparse = interpolate and data.get("subset_of_sweep", False)
            if (
                not row
                or not row.keys() <= expected
                or (not sparse and row.keys() != expected)
                or not all(math.isfinite(ms) and ms > 0 for ms in row.values())
            ):
                raise ValueError(f"Invalid or incomplete DFlash step costs for B={b}.")
        self.budgets = {}
        for b in range(1, self.capacity + 1):
            times = []
            tiers = self._tiers(b)
            for t in tiers:
                # Only borrow from a measurement of the same physical graph.
                donors = [n for n in rows if t in rows[n]]
                if not donors:
                    raise ValueError(f"No timing for graph size {t}.")
                if interpolate and min(donors) < b < max(donors) and b not in donors:
                    lo = max(n for n in donors if n < b)
                    hi = min(n for n in donors if n > b)
                    ms = ((b - lo) * rows[hi][t] + (hi - b) * rows[lo][t]) / (hi - lo)
                else:
                    donor = min(donors, key=lambda n: (abs(n - b), -n))
                    ms = rows[donor][t]
                times.append(ms / 1000)
            self.budgets[b] = (
                torch.tensor(list(tiers.values()), dtype=torch.long, device="cpu"),
                torch.tensor(times, dtype=torch.float64, device="cpu"),
            )

    def _tiers(self, b):
        tiers = {}
        for t in self.graph_tokens:
            if t >= b:
                tiers[t] = min(t, 16 * b) - b
            if t >= 16 * b:
                break
        return tiers

    def choose(self, survival: torch.Tensor) -> tuple[int, float, float]:
        """Choose draft count from lagged rows. Current rows decide placement."""
        b, gamma = survival.shape
        if gamma != 15 or b not in self.budgets:
            raise ValueError(
                f"Expected 1–{self.capacity} D16 rows, got {survival.shape}."
            )
        budgets, seconds = self.budgets[b]
        ranked = survival.flatten().sort(descending=True).values
        gain = F.pad(ranked.cumsum(0, dtype=torch.float64), (1, 0))
        rate = (b + gain[budgets]) / seconds
        i = int(rate.argmax())
        return int(budgets[i]), float(seconds[i]), float(rate[i])


@lru_cache
def load_dflash_profile(path: str) -> DFlashProfile:
    return DFlashProfile(path)


class DFlashAcceptanceHead:
    """Frozen conditional acceptance probabilities, not prefix probabilities."""

    def __init__(self, profile: DFlashProfile, selector, device):
        params = load_file(str(profile.head_path), device="cpu")
        weight = params["weight"]
        mean, std = params["mean"], params["std"]
        if (
            selector._quantized_hidden_projection
            or selector.hidden_projection.weight.shape != (512, 4096)
            or selector.predecessor_codebook.shape[1] != 512
            or weight.shape != (4610,)
            or mean.shape != (2,)
            or std.shape != (2,)
            or params["bias"].numel() != 1
            or not (std > 0).all()
            or any(not x.isfinite().all() for x in params.values())
        ):
            raise ValueError("Expected a 4096+512+2 unquantized DFlash2 selector head.")
        self.selector = selector
        self.weight = weight[:-2].float().view(1, -1).to(device)
        self.bias = params["bias"].float().view(1).to(device)
        self.c, self.d = (weight[-2:] / std).tolist()
        self.shift = -self.c * mean[0].item() - self.d * mean[1].item()
        self.reciprocal = torch.arange(
            1, 16, device=device, dtype=torch.float32
        ).reciprocal()

    def __call__(self, hidden, anchors, tokens, q_rows):
        prev = torch.cat((anchors.reshape(-1, 1), tokens[:, :-1]), dim=1)
        ctx = (
            self.selector.hidden_projection(hidden)
            * self.selector.predecessor_codebook[prev.long()]
        )
        features = torch.cat((hidden.bfloat16(), ctx.bfloat16()), dim=-1)
        z = F.linear(features.float(), self.weight, self.bias).squeeze(-1)
        q = q_rows.float()
        entropy = -(q * q.clamp_min(1e-30).log()).sum(dim=-1)
        avg = entropy.cumsum(1) * self.reciprocal
        return torch.sigmoid(z + self.c * entropy + self.d * avg + self.shift)
