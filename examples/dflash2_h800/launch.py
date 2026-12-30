"""Start one arm of the H800 DFlash2 experiment, or print its command."""

import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path

PROFILES = Path(__file__).resolve().parent / "profiles"


MEASURED_MENUS = {"native": "A", "prior": "B", "expanded80": "C", "auto": "D"}


def measured_profile(backend, menu):
    # The four menus share the same GPU measurements for each backend.
    costs = {}
    rows = {}
    with (PROFILES / "measured80.csv").open(encoding="utf-8", newline="") as f:
        for cell in csv.DictReader(f):
            if cell["backend"] != backend:
                continue
            b, t, ms = cell["batch"], cell["graph_tokens"], float(cell["step_ms"])
            costs.setdefault(b, {})[t] = ms
            if MEASURED_MENUS[menu] in cell["menus"]:
                rows.setdefault(b, {})[t] = ms
    if not rows:
        raise ValueError(f"No capacity-80 measurements for {backend}, {menu}")
    return dict(
        graph_tokens=sorted({int(t) for row in rows.values() for t in row}),
        step_ms=rows,
        interpolate=True,
        subset_of_sweep=True,
        menu=menu,
        sweep_id=hashlib.blake2s(
            json.dumps(costs, sort_keys=True).encode()
        ).hexdigest(),
    )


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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--mode", choices=["fixed5", "dynamic"], required=True)
    parser.add_argument("--pp", type=float, choices=[0, 1.5], required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--profile", type=Path, help="Reuse an exported calibration.")
    source.add_argument(
        "--scan", type=Path, help="Select from an existing development sweep."
    )
    source.add_argument(
        "--autotune",
        type=Path,
        metavar="DEV.jsonl",
        help="Time GPU decode waves before serving.",
    )
    source.add_argument("--graphs", choices=["manual", "tuned", "measured80"])
    parser.add_argument(
        "--selector",
        choices=["classic", "cross"],
        help="Use the experimental two-pass 80-request selector with --autotune.",
    )
    parser.add_argument("--capacity", type=int, choices=[64, 80])
    parser.add_argument(
        "--menu",
        choices=[
            "auto",
            "native",
            "prior",
            "expanded1",
            "expanded2",
            "expanded4",
            "expanded8",
            "expanded64",
            "expanded80",
        ],
        default="auto",
    )
    parser.add_argument(
        "--save-scan",
        type=Path,
        help="Keep raw development measurements for reuse with --scan.",
    )
    parser.add_argument(
        "--export-profile", type=Path, help="Write the resolved profile and exit."
    )
    parser.add_argument(
        "--backend",
        choices=["humming", "flashinfer", "cutlass", "marlin"],
        default="humming",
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
        parser.error("Native Humming needs its own --autotune or --scan.")
    if args.graphs == "measured80":
        if (
            args.backend == "humming"
            or args.pp != 1.5
            or args.capacity not in (None, 80)
            or args.marlin_mode not in (None, "global")
            or args.menu not in MEASURED_MENUS
        ):
            parser.error(
                "measured80 requires PP=1.5, capacity 80, marlin (global), flashinfer or "
                "cutlass and menu native, prior, expanded80 or auto."
            )
        args.capacity = 80
    elif args.backend == "cutlass" and not (args.profile or args.scan or args.autotune):
        parser.error(
            "CUTLASS requires --autotune, --scan, --profile or --graphs measured80."
        )
    if args.selector and not args.autotune:
        parser.error(
            "--selector applies to --autotune. Saved scans identify their selector."
        )
    if args.autotune and args.selector == "cross":
        from cross_select import controls_for

        if args.capacity not in (None, 80) or args.menu not in (
            "auto",
            *controls_for(args.backend, args.pp),
        ):
            parser.error(
                "Cross-pass selection requires capacity 80 and a matching control."
            )
        args.capacity = 80
    elif args.autotune and args.menu == "prior":
        parser.error("The historical prior menu requires --selector cross.")
    if args.save_scan and not args.autotune:
        parser.error("--save-scan requires --autotune")
    if args.menu != "auto" and not (
        args.autotune or args.scan or args.graphs == "measured80"
    ):
        parser.error("--menu requires --autotune, --scan or --graphs measured80")
    if args.autotune:
        args.capacity = args.capacity or 64
        if args.menu.startswith("expanded") and (int(args.menu[8:]) >= 64) != (
            args.capacity == 80
        ):
            parser.error("Use capacity 64 for expanded1/2/4/8 or 80 for expanded64/80.")
    if args.dry_run and (args.save_scan or args.export_profile):
        parser.error("A dry run writes no measurements or profiles.")
    for output in (args.save_scan, args.export_profile):
        if output and (output.exists() or not output.parent.is_dir()):
            parser.error(f"Use a new file in an existing directory: {output}")
    if (
        args.save_scan
        and args.export_profile
        and args.save_scan.resolve() == args.export_profile.resolve()
    ):
        parser.error("Keep the raw scan and profile in distinct files.")
    return args


def settings(args):
    if args.backend == "marlin":
        return dict(backend="marlin", marlin_mode=args.marlin_mode or "global")
    if args.backend in ("flashinfer", "cutlass"):
        return dict(
            backend="flashinfer_mxfp4",
            precision="fp8" if args.backend == "flashinfer" else "bf16",
        )
    return dict(backend="humming")


def resolve_profile(args, env):
    from autotune import resolve

    name = "pp1_5" if args.pp else "pp0"
    head = PROFILES / f"{name}.safetensors"
    target = settings(args)
    if args.graphs == "measured80":
        return None, dict(
            **target,
            head=str(head),
            presence_penalty=args.pp,
            **measured_profile(args.backend, args.menu),
        )
    if args.scan or args.autotune:
        if args.autotune:
            from sweep import calibrate

            data = calibrate(
                args=args,
                backend=target["backend"],
                command=partial(server_args, args, seed=6234),
                env=env,
                head=head,
            )
            data.update(target)
            if args.save_scan:
                with args.save_scan.open("x", encoding="utf-8") as f:
                    json.dump(data, f, allow_nan=False)
        else:
            data = json.loads(args.scan.read_text(encoding="utf-8"))
            check_target(data, target)
            if data["pp"] != args.pp:
                raise ValueError("Scan and request presence penalties differ")
        grid, rows = resolve(data, args.menu)
        print(f"Selected physical graph sizes: {grid}", file=sys.stderr)
        if data.get("selector") == "cross" and args.menu in ("auto", "native"):
            from cross_select import held_out_rate

            check = held_out_rate(data, grid, rows)
            print(
                "Held-out expected tokens/ms by batch (development only): "
                + json.dumps({b: round(x, 5) for b, x in check.items()}),
                file=sys.stderr,
            )
        return None, dict(
            **target,
            head=str(head),
            presence_penalty=args.pp,
            graph_tokens=grid,
            step_ms=rows,
            interpolate=True,
            subset_of_sweep="base_grid" in data or "controls" in data,
            menu=args.menu,
            sweep_id=hashlib.blake2s(
                json.dumps(data["cost"], sort_keys=True).encode()
            ).hexdigest(),
        )
    if args.profile or args.backend == "humming":
        path = args.profile or PROFILES / f"{name}.json"
        return path, json.loads(path.read_text(encoding="utf-8"))
    graphs = args.graphs or "tuned"
    grid, rows = cached_costs(target["backend"], graphs, args.pp)
    return None, dict(
        **target,
        head=str(head),
        presence_penalty=args.pp,
        graph_tokens=grid,
        step_ms=rows,
        interpolate=graphs != "manual",
    )


def check_target(data, target):
    # Older exports predate the explicit runner and precision fields.
    if data.get("backend", "humming") != target["backend"]:
        raise ValueError("Profile backend does not match the target runner")
    if "precision" in target and data.get("precision", "fp8") != target["precision"]:
        raise ValueError("Cannot mix FlashInfer FP8 and BF16 measurements")
    if "marlin_mode" in data and data["marlin_mode"] != target["marlin_mode"]:
        raise ValueError("Different Marlin modes require separate measurements")


def main():
    args = parse_args()
    overrides = environment(args)
    env = {**os.environ, **overrides}
    if args.dry_run and args.autotune:
        from sweep import read_prompts

        read_prompts(args.autotune, args.capacity)
        stages = ["native", "native+proposals"]
        if args.selector == "cross":
            stages = ["native80", "native80+proposals+controls"]
        elif args.capacity == 80 or args.menu.startswith("expanded"):
            stages.append("paired")
        print(
            f"GPU calibration plan: {stages}. No measurements or files created.",
            file=sys.stderr,
        )
        path = Path("selected-after-scan.json")
        profile = None
    else:
        path, profile = resolve_profile(args, env)
        check_target(profile, settings(args))
        if profile["presence_penalty"] != args.pp or "sweep_batches" in profile:
            raise ValueError("Use a frozen profile for the requested presence penalty")
        capacity = profile["graph_tokens"][-1] // 16
        if capacity not in (64, 80) or args.capacity not in (None, capacity):
            raise ValueError("Capture capacity and measured graph grid do not match")
        args.capacity = capacity
        head = ((path.parent if path else PROFILES) / profile["head"]).resolve()
        if args.mode == "dynamic" and not head.is_file():
            raise ValueError("Missing selector head")
        if args.export_profile:
            profile["head"] = str(head)
            with args.export_profile.open("x", encoding="utf-8") as f:
                json.dump(profile, f, indent=2, allow_nan=False)
                f.write("\n")
            return

    with tempfile.TemporaryDirectory(prefix="dflash-") as folder:
        if path is None:
            path = Path(folder) / "selected.json"
            path.write_text(json.dumps(profile, allow_nan=False), encoding="utf-8")
        post = args.postprocess or ("packed" if args.mode == "dynamic" else "dense")
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            *server_args(
                args,
                path=path,
                capacity=args.capacity,
                mode=args.mode,
                postprocess=post,
            ),
        ]
        if args.dry_run:
            if path.parent == Path(folder):
                print(
                    "Temporary profile for inspection only. Use --export-profile to keep it.",
                    file=sys.stderr,
                )
            print(
                shlex.join(["env", *(f"{k}={v}" for k, v in overrides.items()), *cmd])
            )
            return
        subprocess.run(cmd, env=env, check=True)


def environment(args):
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
    return env


def server_args(args, *, path, capacity, mode, postprocess, seed=7234):
    cmd = [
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
        settings(args)["backend"],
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
        str(capacity),
        "--min-free-slots-delay",
        "4",
        "--context-length",
        "98304",
        "--max-total-tokens",
        "1835008",
        "--mem-fraction-static",
        "0.75",
        "--random-seed",
        str(seed),
        "--cuda-graph-max-bs-decode",
        str(capacity),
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
        *(["72", "80"] if capacity == 80 else []),
        "--skip-tokenizer-init",
        "--incremental-streaming-output",
        "--stream-interval",
        "16",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    if mode == "fixed5":
        cmd += ["--speculative-dflash-fixed-verify", "5"]
    if postprocess == "packed":
        cmd.append("--speculative-dflash-packed-postprocess")
    if args.backend == "marlin":
        cmd += ["--marlin-mxfp4-ep-mode", args.marlin_mode or "global"]
    if args.backend in ("flashinfer", "cutlass"):
        cmd += ["--flashinfer-mxfp4-moe-precision", settings(args)["precision"]]
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    return cmd


if __name__ == "__main__":
    main()
