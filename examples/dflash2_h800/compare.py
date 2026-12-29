"""Compare two JSON windows only when the measurement protocols match."""

import argparse
import json
from pathlib import Path


def compare(fixed, dynamic, *, menus=False):
    if fixed.get("targets", [fixed["concurrency"]]) != dynamic.get(
        "targets", [dynamic["concurrency"]]
    ):
        raise ValueError("Different concurrency schedules")
    for key in (
        "pp",
        "backend",
        "precision",
        "capacity",
        "marlin_mode",
        *(("packed_requested", "sweep_id") if menus else ("cost_id", "graph_tokens")),
        "workload",
        "concurrency",
        "load_interval",
        "warmup",
        "seconds",
        "tail",
        "server_version",
    ):
        if fixed[key] != dynamic[key]:
            raise ValueError(f"Different {key}: {fixed[key]} vs {dynamic[key]}")
    if menus:
        if not fixed["sweep_id"] or not (fixed["mode"] == dynamic["mode"] == "dynamic"):
            raise ValueError("Compare two dynamic menus from one paired sweep.")
    elif (
        fixed["mode"] != "fixed5"
        or fixed["avg_verify"] != 5
        or dynamic["mode"] != "dynamic"
    ):
        raise ValueError("Pass the fixed-5 result first and the dynamic result second.")
    print(
        f"{fixed['backend']} / {fixed['precision'] or fixed['marlin_mode'] or '-'} / capacity {fixed['capacity']}"
    )
    reference = fixed["menu"] if menus else "fixed5"
    baseline = fixed["output_tokens"] / fixed["seconds"]
    print(
        f"| PP | Mode | Output tokens | Seconds | Token/s | vs {reference} | Verify | Accept | Mean clients | Full clients | Mean running | P95 s | Graphs | Packed requested |"
    )
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|")
    for row in (fixed, dynamic):
        running = "-" if row["avg_running"] is None else f"{row['avg_running']:.2f}"
        latency = (
            "-" if row["completion_p95_s"] is None else f"{row['completion_p95_s']:.2f}"
        )
        mode = row["menu"] if menus else row["mode"]
        tps = row["output_tokens"] / row["seconds"]
        gain = "-" if row is fixed else f"{tps / baseline - 1:+.2%}"
        print(
            f"| {row['pp']} | {mode} | {row['output_tokens']:,} | {row['seconds']} | "
            f"{tps:,.2f} | {gain} | {row['avg_verify']:.3f} | {row['avg_accept']:.3f} | "
            f"{row['avg_concurrency']:.3f} | {row['full_client_fraction']:.2%} | {running} | {latency} | {len(row['graph_tokens'])} | {row['packed_requested']} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("dynamic", type=Path)
    parser.add_argument(
        "--menus",
        action="store_true",
        help="Compare two dynamic menus from one paired sweep.",
    )
    args = parser.parse_args()
    compare(
        *(
            json.loads(p.read_text(encoding="utf-8"))
            for p in (args.fixed, args.dynamic)
        ),
        menus=args.menus,
    )
