"""Compare two JSON windows only when the measurement protocols match."""

import argparse
import json
from pathlib import Path


def compare(fixed, dynamic):
    for key in (
        "pp",
        "cost_id",
        "backend",
        "marlin_mode",
        "graph_tokens",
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
    if (
        fixed["mode"] != "fixed5"
        or fixed["avg_verify"] != 5
        or dynamic["mode"] != "dynamic"
    ):
        raise ValueError("Pass the fixed-5 result first and the dynamic result second.")
    print(
        f"{fixed['backend']} / {fixed['marlin_mode'] or '-'} / {len(fixed['graph_tokens'])} graphs"
    )
    baseline = fixed["output_tokens"] / fixed["seconds"]
    print(
        "| PP | Mode | Output tokens | Seconds | Token/s | vs fixed5 | Verify | Accept | Mean clients | Full clients | Mean running | Packed requested |"
    )
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|")
    for row in (fixed, dynamic):
        running = "-" if row["avg_running"] is None else f"{row['avg_running']:.2f}"
        tps = row["output_tokens"] / row["seconds"]
        gain = "-" if row is fixed else f"{tps / baseline - 1:+.2%}"
        print(
            f"| {row['pp']} | {row['mode']} | {row['output_tokens']:,} | {row['seconds']} | "
            f"{tps:,.2f} | {gain} | {row['avg_verify']:.3f} | {row['avg_accept']:.3f} | "
            f"{row['avg_concurrency']:.3f} | {row['full_client_fraction']:.2%} | {running} | {row['packed_requested']} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("dynamic", type=Path)
    args = parser.parse_args()
    compare(
        *(json.loads(p.read_text(encoding="utf-8")) for p in (args.fixed, args.dynamic))
    )
