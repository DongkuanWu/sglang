"""Run one private SGLang engine per measured grid, before opening the HTTP port."""

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

from autotune import (
    BATCHES,
    NATIVE,
    comparison_menus,
    measurements,
    propose,
    select,
    tiers,
)


def read_prompts(path, capacity):
    rows = [
        json.loads(line)["input_ids"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) < capacity:
        raise ValueError(f"Supply at least {capacity} distinct development prompts")
    prompts = rows[:capacity]
    for row in prompts:
        if (
            not isinstance(row, list)
            or not 0 < len(row) <= 8192
            or any(type(t) is not int or t < 0 for t in row)
        ):
            raise ValueError("Expected 1 to 8192 token IDs per development prompt")
    if len(set(map(tuple, prompts))) != capacity:
        raise ValueError("Duplicate development prompts")
    return prompts


def run_engine(data, config_path, argv):
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.server_args import prepare_server_args

    config = json.loads(config_path.read_text(encoding="utf-8"))
    batches = config["sweep_batches"]
    prompts = read_prompts(data, max(batches))
    engine = Engine(server_args=prepare_server_args(argv))
    try:
        for b in batches:
            # D16 upper bound keeps every request live for 32 warmup steps,
            # 3 passes of 5 visits per tier and the last timing boundary.
            size = len(list(tiers(config["graph_tokens"], b)))
            limit = 16 * (48 + 15 * size)
            print(
                f"DFlash calibration B={b}, {size} tiers, {limit} output tokens/request",
                flush=True,
            )
            result = engine.generate(
                input_ids=prompts[:b],
                rid=[f"dflash-sweep-{b}-{i}" for i in range(b)],
                sampling_params=dict(
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    ignore_eos=True,
                    max_new_tokens=limit,
                    presence_penalty=config["presence_penalty"],
                ),
            )
            if isinstance(result, dict):
                result = [result]
            if len(result) != b:
                raise RuntimeError(f"Incomplete calibration wave at B={b}")
            for row in result:
                meta = row["meta_info"]
                if (
                    meta["finish_reason"]["type"] != "length"
                    or meta["completion_tokens"] != limit
                    or meta.get("num_retractions")
                    or meta.get("spec_target_only_ct")
                ):
                    raise RuntimeError(f"Invalid development generation at B={b}")
            if not engine.flush_cache().success:
                raise RuntimeError(f"Could not drain the calibration wave at B={b}")
    finally:
        engine.shutdown()


def read_wave(directory, grid, b):
    ranks = []
    for rank in range(4):
        path = directory / f"rank-{rank}-batch-{b}.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        if (
            row["rank"] != rank
            or row["batch"] != b
            or len(row["rounds"]) != len(row["ms"])
            or any(not math.isfinite(x) or x <= 0 for x in row["ms"])
            or (ranks and row["rounds"] != ranks[0]["rounds"])
        ):
            raise RuntimeError(f"Bad rank evidence at TP{rank}, B={b}")
        ranks.append(row)
    costs = {str(t): {"ms": [[], [], []]} for t in tiers(grid, b)}
    curves = [[], [], []]
    schedule = ranks[0]["rounds"]
    if len(schedule) != 15 * len(costs) or len(ranks[0]["curves"]) != 3 * len(costs):
        raise RuntimeError(f"Incomplete measurement at B={b}")
    for i in range(0, len(schedule), 5):
        cycle, t, _ = schedule[i]
        if (
            cycle != i // (5 * len(costs))
            or str(t) not in costs
            or schedule[i : i + 5] != [[cycle, t, j] for j in range(5)]
            or costs[str(t)]["ms"][cycle]
        ):
            raise RuntimeError(f"Invalid measurement order at B={b}")
        curves[cycle].append(ranks[0]["curves"][i // 5])
        # Rank zero is the timing reference. All ranks verify the physical replay.
        costs[str(t)]["ms"][cycle] = ranks[0]["ms"][i + 1 : i + 5]
    return costs, curves


def measure(*, args, backend, grid, batches, capacity, command, env, head):
    start = time.monotonic()
    config = dict(
        backend=backend,
        head=str(head),
        presence_penalty=args.pp,
        graph_tokens=grid,
        sweep_batches=batches,
    )
    scan = dict(backend=backend, pp=args.pp, capacity=capacity, cost={}, curves={})
    with tempfile.TemporaryDirectory(prefix="dflash-sweep-") as directory:
        path = Path(directory) / "sweep.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        argv = command(
            path=path, capacity=capacity, mode="dynamic", postprocess="packed"
        )
        subprocess.run(
            [sys.executable, __file__, str(args.autotune), str(path), *argv],
            check=True,
            env=env,
        )
        for b in batches:
            scan["cost"][str(b)], scan["curves"][str(b)] = read_wave(
                path.parent, grid, b
            )
    prices, _ = measurements(scan, grid, batches)
    errors = [
        abs(median(scan["cost"][str(b)][str(t)]["ms"][2]) / ms - 1)
        for b, row in prices.items()
        for t, ms in row.items()
    ]
    scan["elapsed_s"] = time.monotonic() - start
    scan["holdout_median_error"] = median(errors)
    print(
        f"Measured {len(grid)} graphs, {len(errors)} cells in {scan['elapsed_s']:.1f}s. "
        f"Third-pass median relative error {median(errors):.2%}",
        file=sys.stderr,
        flush=True,
    )
    return scan


def calibrate(*, args, backend, command, env, head):
    read_prompts(args.autotune, args.capacity)

    def run(grid, batches, capacity):
        return measure(
            args=args,
            backend=backend,
            grid=grid,
            batches=batches,
            capacity=capacity,
            command=command,
            env=env,
            head=head,
        )

    if args.selector == "cross":
        from cross_select import ANCHORS, BASE, controls_for, discover

        coarse = run(list(BASE), ANCHORS, 80)
        candidates = discover(coarse)
        controls = controls_for(args.backend, args.pp)
        union = sorted(set(BASE).union(candidates, *controls.values()))
        print(f"Cross-pass graph candidates: {candidates}", file=sys.stderr, flush=True)
        fine = run(union, ANCHORS, 80)
        fine.update(
            coarse=coarse, selector="cross", candidates=candidates, controls=controls
        )
        return fine

    coarse = run(list(NATIVE), BATCHES, 64)
    candidates = propose(coarse)
    print(f"Additional graph candidates: {candidates}", file=sys.stderr, flush=True)
    fine = run(sorted([*NATIVE, *candidates]), BATCHES, 64)
    base, _ = select(fine)
    print(f"Selected D16 graph capacities: {base}", file=sys.stderr, flush=True)
    fine["coarse"] = coarse
    if args.capacity == 80 or args.menu.startswith("expanded"):
        menus, batches = comparison_menus(base, args.capacity)
        union = sorted(set().union(*menus.values()))
        paired = run(union, batches, args.capacity)
        paired.update(base_grid=base, fine=fine)
        return paired
    return fine


if __name__ == "__main__":
    run_engine(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
