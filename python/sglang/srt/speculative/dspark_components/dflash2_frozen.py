"""Conditional draft acceptance and measured complete-round costs for DFlash2."""

import torch
import torch.nn.functional as F


class DFlash2AcceptanceHead(torch.nn.Module):
    def __init__(self, checkpoint, device):
        super().__init__()
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            data["feature_order"] != ["draft_hidden", "selector_context"]
            or data["input_dim"] != 4608
        ):
            raise ValueError(
                "Expected DFlash2 hidden and selector context features (4096 + 512)"
            )
        state = data["state_dict"]
        weight, bias = state["proj.weight"], state["proj.bias"]
        temperatures = data["temperatures"]
        if (
            weight.shape != (1, 4608)
            or bias.shape != (1,)
            or temperatures.shape != (15,)
        ):
            raise ValueError("Expected a D16 linear head with 15 position temperatures")
        if (
            not all(t.isfinite().all() for t in (weight, bias, temperatures))
            or (temperatures <= 0).any()
        ):
            raise ValueError("Invalid head weights or temperatures")
        self.register_buffer("weight", weight.to(device, torch.float32))
        self.register_buffer("bias", bias.to(device, torch.float32))
        self.register_buffer("temperatures", temperatures.to(device, torch.float32))

    @torch.no_grad()
    def forward(self, hidden, anchor, tokens, selector):
        # Position j sees the predecessor actually walked, including the anchor at j=0.
        predecessors = torch.cat((anchor[:, None], tokens[:, :-1]), dim=1)
        context = (
            selector.hidden_projection(hidden)
            * selector.predecessor_codebook[predecessors.long()]
        )
        features = torch.cat((hidden.bfloat16(), context.bfloat16()), dim=-1).float()
        logits = F.linear(features, self.weight, self.bias).squeeze(-1)
        return torch.sigmoid(logits / self.temperatures)


class FrozenRoundCosts:
    """Measured whole-round wall time, indexed by active requests and anchor-inclusive K."""

    def __init__(self, data):
        self.width = int(data["block_size"])
        self.grid = tuple(data["graph_tokens"])
        if (
            self.width != 16
            or not self.grid
            or sorted(set(self.grid)) != list(self.grid)
            or self.grid[0] <= 0
        ):
            raise ValueError("Invalid D16 graph token grid")
        self.rows = {}
        for key, row in data["round_ms"].items():
            b = int(key)
            budgets = sorted({min(t, b * self.width) for t in self.grid if t >= b})
            if (
                b <= 0
                or not budgets
                or budgets[-1] != b * self.width
                or set(map(int, row)) != set(budgets)
            ):
                raise ValueError(f"Incomplete measured graph menu for B={b}")
            seconds = torch.tensor(
                [row[str(k)] / 1000 for k in budgets], dtype=torch.float64
            )
            if not seconds.isfinite().all() or not (seconds > 0).all():
                raise ValueError(f"Invalid round time for B={b}")
            self.rows[b] = (torch.tensor(budgets, dtype=torch.int64) - b, seconds)
        if not self.rows or sorted(self.rows) != list(range(1, max(self.rows) + 1)):
            raise ValueError("Expected contiguous batch sizes starting at one")

    def choose(self, survival):
        b, gamma = survival.shape
        if b not in self.rows or gamma + 1 != self.width:
            raise ValueError(
                f"No measured costs for batch {b} and draft width {gamma + 1}"
            )
        drafts, seconds = self.rows[b]
        scores = survival.flatten().double().sort(descending=True).values
        output = b + torch.cat((scores.new_zeros(1), scores.cumsum(0)))
        efficiency = output[drafts] / seconds
        best = int(efficiency.argmax())
        return int(drafts[best]), float(seconds[best]), float(efficiency[best])
