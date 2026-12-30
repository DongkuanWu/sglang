"""Experimental 80-request grid with cross-pass stability checks."""

from statistics import median

from autotune import NATIVE, measurements, propose, tiers

# Deliberately leave B=13,37,73 to the independent serving benchmark.
ANCHORS = (1, 2, 3, 4, 5, 6, 8, 16, 24, 32, 64, 80)
BASE = (*NATIVE, 1152, 1280)


# PP 1.5 historical controls, measured for comparison only.
# fmt: off
PRIOR = {
    "marlin": [8, 16, 28, 32, 60, 64, 80, 160, 172, 192, 224, 256, 320, 384, 512, 768, 896, 1024, 1152, 1280],
    "flashinfer": [8, 16, 28, 32, 48, 60, 64, 80, 96, 128, 156, 160, 192, 224, 256, 384, 512, 768, 896, 1024, 1152, 1280],
    "cutlass": [8, 16, 28, 32, 48, 60, 64, 80, 112, 124, 128, 156, 160, 172, 192, 224, 256, 384, 512, 768, 896, 1024, 1152, 1280],
}
# fmt: on


def controls_for(backend, pp):
    menus = {"native": list(BASE)}
    if pp == 1.5 and backend in PRIOR:
        prior = PRIOR[backend]
        expanded = sorted(set(BASE).union(prior, range(240, 417, 16), [480]))
        menus.update(prior=prior, expanded80=expanded)
    return menus


def discover(coarse):
    prices, curves = measurements(coarse, BASE, ANCHORS)
    endpoints = [(16 * b, max(prices[b])) for b in ANCHORS]

    def legal(t):
        return t not in BASE and not any(left <= t < right for left, right in endpoints)

    tiny = set()
    peaks = []
    for b in ANCHORS:
        if b <= 6:
            for x in (2, 3, 4):
                z = 16 * b * x
                tiny.update(
                    t for t in ((z // 24) * 4, ((z + 23) // 24) * 4) if legal(t)
                )
            continue
        cost = prices[b]
        rows = curves[b]
        hits = [max(cost, key=lambda g: y[min(16 * b, g) - b] / cost[g]) for y in rows]
        center = median(min(t, 16 * b) for t in hits)
        options = []
        for lo, hi in zip(list(cost), list(cost)[1:]):
            end = min(hi, 16 * b)
            jump = cost[hi] / cost[lo] - 1
            for t in range(lo + 4, end, 4):
                if not legal(t):
                    continue
                f = (t - lo) / (end - lo)
                estimate = cost[lo] * (1 + jump * f)
                gain = sum(
                    (y[t - b] / estimate) / (y[min(hit, 16 * b) - b] / cost[hit]) - 1
                    for y, hit in zip(rows, hits)
                ) / len(rows)
                merit = gain + 0.18 * max(jump, 0) * f * (end - lo) / max(
                    end - lo, abs(t - center)
                )
                options.append((merit, -abs(t - center), -t))
        if options:
            peaks.append(-max(options)[2])
    choices = set(tiny)
    for t in peaks + propose(coarse, native=BASE, batches=ANCHORS, limit_count=18):
        if len(choices) < 24 and legal(t):
            choices.add(t)
    return sorted(choices)


def rate(grid, b, rows, predicted, actual):
    options = [
        (min(t, b * 16) - b, 1 / predicted[t], actual[t]) for t in tiers(grid, b)
    ]
    tokens = elapsed = 0.0
    for y in rows:
        k, _, ms = max(options, key=lambda o: y[o[0]] * o[1])
        tokens += y[k]
        elapsed += ms
    return tokens / elapsed


def held_out_rate(scan, grid, rows):
    """Expected output per ms on cycle 3, choosing K with cycles 1 and 2."""
    return {
        b: rate(
            grid,
            b,
            scan["curves"][str(b)][2],
            {int(t): price for t, price in rows[str(b)].items()},
            {int(t): median(cell["ms"][2]) for t, cell in scan["cost"][str(b)].items()},
        )
        for b in ANCHORS
    }


def choose(scan, prices, train):
    cycles = [
        {
            b: {int(t): median(x["ms"][i]) for t, x in scan["cost"][str(b)].items()}
            for b in ANCHORS
        }
        for i in (0, 1)
    ]

    def rates(grid):
        result = {}
        for b in ANCHORS:
            result[b] = [rate(grid, b, train[b], prices[b], prices[b])]
            for i in (0, 1):
                rows = scan["curves"][str(b)][i]
                result[b].append(rate(grid, b, rows, cycles[1 - i][b], cycles[i][b]))
        return result

    def gains(new, old):
        return [min(x / y - 1 for x, y in zip(new[b], old[b])) for b in ANCHORS]

    keep = set(BASE)
    current = rates(keep)
    while True:
        choices = []
        for t in sorted(set(scan["candidates"]) - keep):
            after = rates(keep | {t})
            delta = gains(after, current)
            avg = sum(delta) / len(delta)
            if (avg >= 0.00015 or max(delta) >= 0.002) and min(delta) >= -0.0005:
                choices.append((avg + 0.1 * max(delta), -t, after))
        if not choices:
            break
        _, neg, current = max(choices)
        keep.add(-neg)
    pins = {max(tiers(BASE, b)) for b in ANCHORS}
    original = current
    for t in sorted(keep - pins):
        after = rates(keep - {t})
        if (
            min(gains(after, current)) >= -0.00005
            and min(gains(after, original)) >= -0.0005
        ):
            keep.remove(t)
            current = after
    return sorted(keep)


def resolve_cross(scan, menu):
    # Additional control probes share measured prices but cannot enter the search.
    controls = scan["controls"]
    if scan["candidates"] != discover(scan["coarse"]):
        raise ValueError("Candidate list differs from the native development pass")
    union = sorted(set(BASE).union(scan["candidates"], *controls.values()))
    prices, train = measurements(scan, union, ANCHORS)
    if menu == "auto":
        grid = choose(scan, prices, train)
    elif menu in controls:
        grid = controls[menu]
    else:
        raise ValueError(f"Unsupported comparison menu {menu}")
    return grid, {
        str(b): {str(t): prices[b][t] for t in tiers(grid, b) if t in prices[b]}
        for b in ANCHORS
    }
