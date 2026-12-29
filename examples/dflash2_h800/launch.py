"""Start one arm of the H800 DFlash2 experiment, or print its command."""

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

PROFILES = Path(__file__).resolve().parent / "profiles"


def cached_costs(backend, graphs, pp):
    rows = {}
    with (PROFILES / "reference.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row["backend"], row["graphs"]) != (backend, graphs):
                continue
            if row["pp"] != "both" and float(row["pp"]) != pp:
                continue
            rows.setdefault(row["batch"], {})[row["graph_tokens"]] = float(
                row["step_ms"]
            )
    if not rows:
        raise ValueError(f"No measured {graphs} grid for {backend}, PP={pp}")
    return sorted({int(t) for r in rows.values() for t in r}), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--mode", choices=["fixed5", "dynamic"], required=True)
    parser.add_argument("--pp", type=float, choices=[0, 1.5], required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--profile", type=Path, help="Use a previously exported calibration."
    )
    source.add_argument(
        "--scan", type=Path, help="Select graphs from a measured development sweep."
    )
    source.add_argument("--graphs", choices=["manual", "tuned"])
    parser.add_argument(
        "--export-profile", type=Path, help="Write the resolved profile and exit."
    )
    parser.add_argument(
        "--backend", choices=["humming", "flashinfer", "marlin"], default="humming"
    )
    parser.add_argument("--marlin-mode", choices=["local", "global", "k_aligned"])
    parser.add_argument("--postprocess", choices=["packed", "dense"])
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.backend != "marlin" and args.marlin_mode:
        parser.error("--marlin-mode only applies to the Marlin target.")
    if args.backend == "humming" and args.graphs == "tuned":
        parser.error(
            "The tuned Humming measurements used FlashInfer. Supply native timings via --scan."
        )
    backend = "flashinfer_mxfp4" if args.backend == "flashinfer" else args.backend
    graphs = args.graphs or ("manual" if args.backend == "humming" else "tuned")
    name = "pp1_5" if args.pp else "pp0"
    if args.profile or (backend == "humming" and not args.scan):
        path = args.profile or PROFILES / f"{name}.json"
        profile = json.loads(path.read_text(encoding="utf-8"))
    else:
        if args.scan:
            from autotune import from_scan

            grid, rows = from_scan(args.scan, backend, args.pp)
            graphs = "scan"
        else:
            grid, rows = cached_costs(backend, graphs, args.pp)
        profile = dict(
            backend=backend,
            head=str(PROFILES / f"{name}.safetensors"),
            presence_penalty=args.pp,
            graph_tokens=grid,
            step_ms=rows,
            interpolate=graphs != "manual",
        )
        path = None
    if args.export_profile:
        if path is not None:
            profile["head"] = str((path.parent / profile["head"]).resolve())
        if (
            profile.get("backend", "humming") != backend
            or profile["presence_penalty"] != args.pp
        ):
            parser.error("Profile backend or PP mismatch.")
        with args.export_profile.open("x", encoding="utf-8") as out:
            json.dump(profile, out, indent=2)
            out.write("\n")
        return
    if path is not None:
        return launch(args, parser, backend, path, profile)
    # Keep one immutable file accessible to the workers and local load generator
    # for the server lifetime. A future run can simply reselect from the scan.
    with tempfile.TemporaryDirectory(prefix="dflash-") as directory:
        path = Path(directory) / f"{backend}_{graphs}_{name}.json"
        path.write_text(json.dumps(profile), encoding="utf-8")
        return launch(args, parser, backend, path, profile, temporary=True)


def launch(args, parser, backend, path, profile, temporary=False):
    if profile.get("backend", "humming") != backend:
        parser.error("Profile backend does not match the target runner.")
    if profile["presence_penalty"] != args.pp:
        parser.error("The profile must match the requested draft penalty.")
    if args.mode == "dynamic" and not (path.parent / profile["head"]).is_file():
        parser.error("Missing selector head.")
    env = {
        "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3"),
        "SGLANG_RUST_SERVER": "0",
        "SGLANG_RAGGED_VERIFY_MODE": "compact",
        "SGLANG_DSPARK_CONFIDENCE_RELAY_LAG_STEPS": "2",
    }
    if args.backend == "humming":
        env.update(
            {
                "SGLANG_HUMMING_INPUT_QUANT_CONFIG": '{"dtype":"float8e4m3"}',
                "SGLANG_HUMMING_MOE_GEMM_TYPE": "indexed",
                "SGLANG_HUMMING_USE_F16_ACCUM": "false",
            }
        )
    # Keep the D16 proposal model and the target graph set identical in both arms.
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.target,
        "--speculative-draft-model-path",
        args.draft,
        "--speculative-algorithm",
        "DFLASH",
        "--speculative-num-draft-tokens",
        "16",
        "--speculative-dflash-profile",
        str(path.resolve()),
        "--tp-size",
        "4",
        "--ep-size",
        "4",
        "--moe-runner-backend",
        backend,
        "--speculative-moe-runner-backend",
        "marlin",
        "--speculative-draft-model-quantization",
        "unquant",
        "--quantization",
        "mxfp4",
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "fa3",
        "--max-running-requests",
        "64",
        "--min-free-slots-delay",
        "4",
        "--context-length",
        "98304",
        "--max-total-tokens",
        "1835008",
        "--mem-fraction-static",
        "0.75",
        "--random-seed",
        "7234",
        "--cuda-graph-max-bs-decode",
        "64",
        "--cuda-graph-bs-decode",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "10",
        "12",
        "14",
        "16",
        "20",
        "24",
        "28",
        "32",
        "40",
        "48",
        "56",
        "64",
        "--skip-tokenizer-init",
        "--incremental-streaming-output",
        "--stream-interval",
        "16",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    if args.mode == "fixed5":
        cmd += ["--speculative-dflash-fixed-verify", "5"]
    if args.postprocess == "packed" or (
        not args.postprocess and args.mode == "dynamic"
    ):
        cmd.append("--speculative-dflash-packed-postprocess")
    if args.backend == "marlin":
        cmd += ["--marlin-mxfp4-ep-mode", args.marlin_mode or "global"]
    if args.backend == "flashinfer":
        cmd += ["--flashinfer-mxfp4-moe-precision", "fp8"]
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    if args.dry_run:
        if temporary:
            print(
                "Temporary profile for inspection only. Use --export-profile to keep it.",
                file=sys.stderr,
            )
        print(shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *cmd]))
        return
    if temporary:
        subprocess.run(cmd, env={**os.environ, **env}, check=True)
        return
    os.execve(sys.executable, cmd, {**os.environ, **env})


if __name__ == "__main__":
    main()
