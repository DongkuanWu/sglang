"""Rebuild step_ms from three independent passes over the same development grid."""

import argparse
import json
import math
import os
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.template.read_text(encoding="utf-8"))
    cells = {
        (int(b), int(t)): [[], [], []] for b, row in cfg["step_ms"].items() for t in row
    }
    for line in args.samples.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample = json.loads(line)
        key = (sample["batch"], sample["graph_tokens"])
        i, ms = sample["pass"], sample["step_ms"]
        if (
            sample["pp"] != cfg["presence_penalty"]
            or sample.get("backend", cfg.get("backend")) != cfg.get("backend")
            or key not in cells
            or i not in (0, 1, 2)
            or not math.isfinite(ms)
            or ms <= 0
        ):
            parser.error(f"Invalid development observation for {key}")
        cells[key][i].append(ms)

    errors = []
    for (b, t), (first, second, held_out) in cells.items():
        if min(len(first), len(second), len(held_out)) < 3:
            parser.error(
                f"Need at least three observations per pass for B={b}, graph={t}"
            )
        price = statistics.median(first + second)
        cfg["step_ms"][str(b)][str(t)] = price
        errors.append(abs(statistics.median(held_out) / price - 1))

    head = (args.template.parent / cfg["head"]).resolve(strict=True)
    cfg["head"] = os.path.relpath(head, args.output.resolve().parent)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    print(
        f"{len(errors)} cells; held-out median absolute relative error {statistics.median(errors):.3%}"
    )


if __name__ == "__main__":
    main()
