"""Select H800 target graphs from an independent second-pass development sweep.

Both the native tiers and optional finer tiers must have been timed together.
The third pass is held out. No server is started and no timings are simulated.
"""

import json
import math
from statistics import median

NATIVE = (
    16,
    32,
    48,
    64,
    80,
    96,
    112,
    128,
    160,
    192,
    224,
    256,
    320,
    384,
    448,
    512,
    640,
    768,
    896,
    1024,
)
BATCHES = (1, 2, 5, 11, 21, 32, 43, 53, 64)


def tiers(grid, batch):
    for size in sorted(grid):
        if size >= batch:
            yield size
        if size >= batch * 16:
            return
    raise ValueError(f"Missing full graph for batch {batch}")


def select(scan):
    """Prune redundant native graphs, then add measured high-value candidates."""
    grid = {int(t) for row in scan["cost"].values() for t in row}
    if not set(NATIVE) <= grid or max(grid) != 1024 or min(grid) < 1:
        raise ValueError("Expected a measured union containing the D16 native grid")
    prices = {}
    curves = {}
    pinned = {16}
    for b in BATCHES:
        row = scan["cost"][str(b)]
        native_end = max(tiers(NATIVE, b))
        if (
            set(map(int, row)) != set(tiers(grid, b))
            or max(tiers(grid, b)) != native_end
        ):
            raise ValueError(f"Missing graph or changed final physical tier for B={b}")
        pinned.add(native_end)
        prices[b] = {}
        for t, cell in row.items():
            first, second, held = cell["ms"]
            if min(map(len, (first, second, held))) < 3 or any(
                not math.isfinite(x) or x <= 0 for x in first + second + held
            ):
                raise ValueError(f"Invalid clock samples at B={b}, T={t}")
            prices[b][int(t)] = median(first + second)
        first, second, held = scan["curves"][str(b)]
        if not first or not second or not held:
            raise ValueError(f"Empty sweep at B={b}")
        for y in first + second + held:
            if (
                len(y) != 15 * b + 1
                or y[0] != b
                or any(not 0 <= v - u <= 1.00001 for u, v in zip(y, y[1:]))
            ):
                raise ValueError(f"Invalid yield curve for B={b}")
        curves[b] = first + second

    def rates(menu):
        return {
            b: [
                max(y[min(t, b * 16) - b] / prices[b][t] for t in tiers(menu, b))
                for y in curves[b]
            ]
            for b in BATCHES
        }

    def change(old, new):
        # Give each batch size the same weight regardless of trace length.
        return [
            sum(y / x - 1 for x, y in zip(old[b], new[b])) / len(old[b])
            for b in BATCHES
        ]

    keep = set(NATIVE)
    current = rates(keep)
    spent = 0.0
    while True:
        choices = []
        for t in sorted(keep - pinned):
            alt = rates(keep - {t})
            losses = change(current, alt)
            loss = -sum(losses) / len(losses)
            worst = -min(losses)
            if worst <= 0.001 and loss <= 0.0001 and spent + loss <= 0.0005:
                choices.append((loss, worst, t, alt))
        if not choices:
            break
        loss, _, t, current = min(choices)
        keep.remove(t)
        spent += loss
    while True:
        choices = []
        for t in sorted(grid - set(NATIVE) - keep):
            alt = rates(keep | {t})
            gains = change(current, alt)
            gain = sum(gains) / len(gains)
            if gain >= 0.0001 and min(gains) >= -0.001:
                choices.append((gain, -t, alt))
        if not choices:
            break
        _, neg, current = max(choices)
        keep.add(-neg)
    return sorted(keep), {
        str(b): {str(t): prices[b][t] for t in tiers(keep, b)} for b in BATCHES
    }


def from_scan(path, backend, pp):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("backend") != backend or data.get("pp") != pp:
        raise ValueError("Scan must identify the same target backend and PP.")
    return select(data)
