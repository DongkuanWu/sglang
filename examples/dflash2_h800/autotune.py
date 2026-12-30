"""Select compact H800 graphs using independent development sweeps.

Both the native tiers and optional finer tiers must have been timed together.
The third pass is held out. No server is started and no timings are simulated.
"""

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


def measurements(scan, grid, batches):
    prices = {}
    curves = {}
    if sorted(map(int, scan["cost"])) != list(batches) or sorted(
        map(int, scan["curves"])
    ) != list(batches):
        raise ValueError("Unexpected set of development batch sizes")
    for b in batches:
        row = scan["cost"][str(b)]
        if set(map(int, row)) != set(tiers(grid, b)):
            raise ValueError(f"Incomplete graph sweep for B={b}")
        prices[b] = {}
        for t, cell in sorted(row.items(), key=lambda pair: int(pair[0])):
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

    return prices, curves


def propose(scan, *, native=NATIVE, batches=BATCHES, limit_count=16):
    """Rank up to 16 aligned candidates. Only measured prices reach the selector."""
    prices, curves = measurements(scan, native, batches)
    tails = [(16 * b, max(prices[b])) for b in batches]
    scores = {}
    for b, rows in curves.items():
        price = prices[b]
        for t in range(4 * math.ceil(b / 4), 16 * b + 1, 4):
            if t in native or any(lo <= t < hi for lo, hi in tails):
                continue
            hi = min((g for g in price if g > t), default=None)
            if hi is None:
                continue
            lo = max((g for g in price if g < t), default=0)
            left, right = price.get(lo, price[hi]), price[hi]
            frac = (t - lo) / (hi - lo)
            mid = left + (right - left) * frac
            jump = max(0.0, right / left - 1)
            item = scores.setdefault(
                t, dict(gap=(lo, hi), score=0.0, peak=0.0, jump=0.0)
            )
            for y in rows:
                best, neg = max(
                    (y[min(g, b * 16) - b] / ms, -g) for g, ms in price.items()
                )
                q = y[t - b] / best
                value = max(0.0, q / mid - 1) + 0.35 * max(0.0, q / min(left, mid) - 1)
                if -neg in (lo, hi):
                    value += 0.001 + 0.12 * jump * frac + 0.008 * frac * (1 - frac)
                item["score"] += value / len(batches) / len(rows)
                item["peak"] = max(item["peak"], value)
                item["jump"] = max(item["jump"], jump)

    # Spread probes across gaps, reserving one for a large cost discontinuity.
    pool = sorted(scores, key=lambda t: (-scores[t]["score"], -scores[t]["peak"], t))
    chosen = []
    counts = {}
    for limit in (1, 2, 3):
        for t in pool:
            gap = scores[t]["gap"]
            if t in chosen or counts.get(gap, 0) >= limit:
                continue
            if scores[t]["score"] <= 0 or len(chosen) >= max(
                1, min(limit_count, len(pool)) - 1
            ):
                break
            chosen.append(t)
            counts[gap] = counts.get(gap, 0) + 1
    rest = set(pool) - set(chosen)
    if rest:

        def priority(t):
            distance = min(abs(t - v) for v in (*native, *chosen))
            return scores[t]["jump"], distance, -t

        chosen.append(max(rest, key=priority))
    return sorted(chosen)


def comparison_menus(base, capacity):
    """Optional paired measurement of a frozen automatic menu and its extensions."""
    if capacity == 80:
        native = sorted([*NATIVE, 1152, 1280])
        auto = sorted([*base, 1152, 1280])
        extended = sorted(set(auto + native + list(range(240, 417, 16)) + [480]))
        return {
            "auto": auto,
            "native": native,
            "expanded64": extended,
            "expanded80": extended,
        }, (1, 2, 4, 8, 16, 32, 48, 64, 80)
    # Aligned neighbours of 1/3, 1/2 and 2/3 of the D16 block for B=1..5.
    shared = set()
    for b in range(1, 6):
        for part in (1 / 3, 1 / 2, 2 / 3):
            n = 16 * b * part / 4
            shared.update((4 * math.floor(n), 4 * math.ceil(n)))
    return {
        "auto": base,
        "expanded1": sorted(set(base) | {4, 12}),
        "expanded2": sorted(set(base) | {12, 20, 24}),
        "expanded4": sorted(set(base) | {t for t in shared if t <= 64}),
        "expanded8": sorted(set(base) | shared | {84, 88}),
    }, (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64)


def resolve(scan, menu="auto"):
    if scan.get("selector") == "cross":
        from cross_select import resolve_cross

        return resolve_cross(scan, menu)
    if "base_grid" in scan:
        menus, batches = comparison_menus(scan["base_grid"], scan["capacity"])
        if menu not in menus:
            raise ValueError(f"Available menus: {list(menus)}")
        grid = menus[menu]
        union = sorted(set().union(*menus.values()))
        price, _ = measurements(scan, union, batches)
        return grid, {
            str(b): {str(t): price[b][t] for t in tiers(grid, b) if t in price[b]}
            for b in batches
        }
    if menu == "auto":
        return select(scan)
    if menu == "native":
        select(scan)
        grid = sorted({int(t) for row in scan["cost"].values() for t in row})
        prices, _ = measurements(scan, grid, BATCHES)
        return list(NATIVE), {
            str(b): {str(t): prices[b][t] for t in tiers(NATIVE, b)} for b in BATCHES
        }
    raise ValueError(
        "Expanded menus require a measured union. Run --autotune with --menu expanded1 or --capacity 80."
    )


def select(scan):
    """Prune redundant native graphs, then add measured high-value candidates."""
    grid = {int(t) for row in scan["cost"].values() for t in row}
    if not set(NATIVE) <= grid or max(grid) != 1024 or min(grid) < 1:
        raise ValueError("Expected a measured union containing the D16 native grid")
    pinned = {16}
    for b in BATCHES:
        native_end = max(tiers(NATIVE, b))
        if max(tiers(grid, b)) != native_end:
            raise ValueError(f"Changed final physical tier for B={b}")
        pinned.add(native_end)
    prices, curves = measurements(scan, grid, BATCHES)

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
