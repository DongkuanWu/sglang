"""Start one arm of the H800 DFlash2 experiment, or print its command."""

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

PROFILES = Path(__file__).resolve().parent / "profiles"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--mode", choices=["fixed5", "dynamic"], required=True)
    parser.add_argument("--pp", type=float, choices=[0, 1.5], required=True)
    parser.add_argument("--profile", type=Path, help="Override the measured JSON.")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    path = args.profile or PROFILES / ("pp1_5.json" if args.pp else "pp0.json")
    profile = json.loads(path.read_text(encoding="utf-8"))
    if profile["presence_penalty"] != args.pp:
        parser.error("The profile must match the requested draft penalty.")
    if args.mode == "dynamic" and not (path.parent / profile["head"]).is_file():
        parser.error("Missing selector head.")
    env = {
        "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3"),
        "SGLANG_RUST_SERVER": "0",
        "SGLANG_RAGGED_VERIFY_MODE": "compact",
        "SGLANG_DSPARK_CONFIDENCE_RELAY_LAG_STEPS": "2",
        "SGLANG_HUMMING_INPUT_QUANT_CONFIG": '{"dtype":"float8e4m3"}',
        "SGLANG_HUMMING_MOE_GEMM_TYPE": "indexed",
        "SGLANG_HUMMING_USE_F16_ACCUM": "false",
    }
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
        "humming",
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
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    if args.dry_run:
        print(shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *cmd]))
        return
    os.execve(sys.executable, cmd, {**os.environ, **env})


if __name__ == "__main__":
    main()
