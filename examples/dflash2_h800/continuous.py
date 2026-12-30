"""Benchmark /generate under sustained load or drain an ordered pool once."""

import argparse
import asyncio
import hashlib
import itertools
import json
import math
import time
from collections import Counter
from pathlib import Path

import aiohttp

# Each target lasts 120 s. Downshifts stop admissions until old requests finish.
WAVE = (8, 32, 73, 80, 37, 13, 4, 1, 2, 16, 64, 80, 13, 37, 8)


def load_pool(path, *, drain=False):
    pool = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ids = row["input_ids"]
        if not isinstance(ids, list):
            raise ValueError(f"Expected input_ids array at row {len(pool) + 1}")
        limit = 98304 - len(ids) - 2 if drain else row["max_new_tokens"]
        if (
            not ids
            or any(type(x) is not int or x < 0 for x in ids)
            or type(limit) is not int
            or limit < 2
            or len(ids) + limit >= 98304
        ):
            raise ValueError(f"Invalid workload row {len(pool) + 1}")
        pool.append((ids, limit))
    if not pool:
        raise ValueError("Empty workload")
    return pool


def counters(meta):
    if meta.get("num_retractions") or meta.get("spec_target_only_ct"):
        raise RuntimeError("Retraction or target-only step in measurement")
    out = meta["completion_tokens"]
    calls = meta.get("spec_verify_ct", 0)
    if not calls:
        if out > 1:
            raise RuntimeError("Missing verification metrics; check the server branch")
        return (out, 0, 0, 0)
    # cap_length includes the anchor. Count real positions, excluding graph padding.
    drafts = round(meta["spec_cap_length"] * calls) - calls
    correct = meta["spec_num_correct_drafts"]
    if not 0 <= correct <= drafts <= calls * 15:
        raise RuntimeError("Invalid cumulative speculative counters")
    return (out, calls, drafts, correct)


def request_body(ids, limit, pp, *, drain=False):
    return {
        "input_ids": ids,
        "stream": not drain,
        "sampling_params": {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "presence_penalty": pp,
            "ignore_eos": not drain,
            "max_new_tokens": limit,
        },
    }


def summary(args, totals, finishes, latencies, seconds):
    tokens, calls, drafts, correct = totals
    if not calls or not tokens or (args.mode == "fixed5" and drafts != 5 * calls):
        raise RuntimeError(f"Invalid window counters: {totals}")
    return {
        "completion_p95_s": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1]
        if latencies
        else None,
        "seconds": seconds,
        "output_tokens": tokens,
        "tps": tokens / seconds,
        "verify_calls": calls,
        "avg_verify": drafts / calls,
        "avg_accept": correct / calls,
        "finishes": dict(finishes),
    }


async def drain_pool(session, url, pool, args, capacity):
    # Keep at most one request per slot, then time the final underfilled batches.
    jobs = iter(pool)
    results = []

    async def generate(ids, limit):
        body = request_body(ids, limit, args.pp, drain=True)
        if args.return_logprob:
            body.update(return_logprob=True, logprob_start_len=-1)
        sent = time.monotonic()
        async with session.post(url, json=body) as response:
            meta = (await response.json())["meta_info"]
        finish = meta["finish_reason"]["type"]
        counts = counters(meta)
        if finish not in ("length", "stop") or not 0 < counts[0] <= limit:
            raise RuntimeError(f"Invalid natural completion: {finish}, {counts[0]}")
        if finish == "length" and counts[0] != limit:
            raise RuntimeError("Truncated generation")
        return counts, finish, time.monotonic() - sent

    async def worker():
        for row in jobs:
            results.append(await generate(*row))

    start = time.monotonic()
    await asyncio.gather(*(worker() for _ in range(min(len(pool), capacity))))
    elapsed = time.monotonic() - start
    counts, finishes, latencies = zip(*results)
    totals = [sum(values) for values in zip(*counts)]
    return summary(args, totals, Counter(finishes), latencies, elapsed)


async def run(args):
    drain = getattr(args, "drain", False)
    pool = load_pool(args.data, drain=drain)
    timeout = aiohttp.ClientTimeout(
        total=None, sock_connect=30, sock_read=None if drain else 180
    )
    base = args.url.rstrip("/")
    async with aiohttp.ClientSession(timeout=timeout, raise_for_status=True) as session:
        async with session.get(base + "/server_info") as response:
            server = await response.json()
        profile = Path(server["speculative_dflash_profile"])
        cfg = json.loads(profile.read_text(encoding="utf-8"))
        backend = cfg.get("backend", "humming")
        capacity = cfg["graph_tokens"][-1] // 16
        if not drain and args.concurrency > capacity:
            raise ValueError(
                f"Requested concurrency exceeds service capacity {capacity}"
            )
        expected = {
            "tp_size": 4,
            "ep_size": 4,
            "max_running_requests": capacity,
            "speculative_algorithm": "DFLASH",
            "speculative_num_draft_tokens": 16,
            "moe_runner_backend": backend,
            "speculative_dflash_fixed_verify": 5 if args.mode == "fixed5" else None,
        }
        if backend == "flashinfer_mxfp4":
            expected["flashinfer_mxfp4_moe_precision"] = cfg.get("precision", "fp8")
        for key, value in expected.items():
            if key not in server or server[key] != value:
                raise RuntimeError(
                    f"Server {key}={server.get(key)!r}, expected {value!r}"
                )
        if cfg["presence_penalty"] != args.pp:
            raise RuntimeError("Draft and target presence penalties differ")

        common = {
            "mode": args.mode,
            "pp": args.pp,
            "menu": cfg.get("menu"),
            "sweep_id": cfg.get("sweep_id"),
            "profile": profile.name,
            "cost_id": hashlib.blake2s(
                json.dumps(cfg, sort_keys=True).encode()
            ).hexdigest(),
            "backend": backend,
            "precision": expected.get("flashinfer_mxfp4_moe_precision"),
            "capacity": capacity,
            "marlin_mode": server["marlin_mxfp4_ep_mode"]
            if backend == "marlin"
            else None,
            "graph_tokens": cfg["graph_tokens"],
            "packed_requested": server["speculative_dflash_packed_postprocess"],
            "workload": hashlib.blake2s(json.dumps(pool).encode()).hexdigest(),
            "pool_size": len(pool),
            "server_version": server.get("version"),
        }
        if drain:
            return {
                **common,
                "protocol": "drain",
                "concurrency": capacity,
                "return_logprob": args.return_logprob,
                **await drain_pool(session, base + "/generate", pool, args, capacity),
            }
        jobs = itertools.cycle(pool)
        start = time.monotonic() + args.warmup
        end = start + args.seconds
        stop = end + args.tail
        totals = [0] * 4
        finishes = Counter()
        latencies = []
        active = 0
        targets = WAVE if getattr(args, "wave", False) else (args.concurrency,)
        period = args.seconds / len(targets)
        target = targets[0]
        admitted = asyncio.Event()
        segments = [0] * len(targets)
        load_areas = [0.0] * len(targets)
        load_seconds = full_seconds = 0.0
        last_change = start

        def change_load(delta):
            nonlocal active, load_seconds, full_seconds, last_change
            now = min(max(time.monotonic(), start), end)
            load_seconds += active * (now - last_change)
            cursor = last_change
            while cursor < now:
                index = min(int((cursor - start) / period), len(targets) - 1)
                boundary = min(now, start + (index + 1) * period)
                if boundary <= cursor:
                    boundary = now
                load_areas[index] += active * (boundary - cursor)
                if active == targets[index]:
                    full_seconds += boundary - cursor
                cursor = boundary
            active += delta
            last_change = now
            if active < target:
                admitted.set()

        async def update_target():
            nonlocal target
            for i, count in enumerate(targets[1:], 1):
                await asyncio.sleep(max(0, start + i * period - time.monotonic()))
                change_load(0)
                target = count
                admitted.set()

        async def worker():
            while time.monotonic() < stop:
                if active >= target:
                    admitted.clear()
                    await admitted.wait()
                    continue
                ids, limit = next(jobs)
                body = request_body(ids, limit, args.pp)
                prev = (0, 0, 0, 0)
                finished = False
                sent = time.monotonic()
                change_load(1)
                try:
                    async with session.post(base + "/generate", json=body) as response:
                        async for line in response.content:
                            if not line.startswith(b"data:"):
                                continue
                            payload = line[5:].strip()
                            if payload == b"[DONE]":
                                break
                            meta = json.loads(payload)["meta_info"]
                            now = time.monotonic()
                            finish = meta.get("finish_reason")
                            if finish and finish["type"] != "length":
                                raise RuntimeError(
                                    f"Unexpected termination: {finish['type']}"
                                )
                            current = counters(meta)
                            if any(x < y for x, y in zip(current, prev)):
                                raise RuntimeError("Non-monotonic streaming counters")
                            if start <= now < end:
                                segments[int((now - start) / period)] += (
                                    current[0] - prev[0]
                                )
                                for i, (x, y) in enumerate(zip(current, prev)):
                                    totals[i] += x - y
                                if finish:
                                    finishes[finish["type"]] += 1
                                    latencies.append(now - sent)
                            prev = current
                            if finish:
                                finished = True
                                if current[0] != limit:
                                    raise RuntimeError("Truncated generation")
                        if not finished:
                            raise RuntimeError("Stream ended before final metadata")
                finally:
                    change_load(-1)

        running = Counter()
        waiting = 0

        async def sample_load():
            nonlocal waiting
            await asyncio.sleep(max(0, start - time.monotonic()))
            while time.monotonic() < end:
                async with session.get(base + "/v1/loads?include=core") as response:
                    # TP4/EP4 is one scheduler, not four independent clients.
                    (snapshot,) = (await response.json())["loads"]
                if time.monotonic() >= end:
                    break
                running[snapshot["num_running_reqs"]] += 1
                waiting += snapshot["num_waiting_reqs"]
                await asyncio.sleep(args.load_interval)

        tasks = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
        if len(targets) > 1:
            tasks.append(asyncio.create_task(update_target()))
        if args.load_interval:
            tasks.append(asyncio.create_task(sample_load()))
        try:
            done, _ = await asyncio.wait(
                tasks,
                timeout=max(0, stop - time.monotonic()),
                return_when=asyncio.FIRST_EXCEPTION,
            )
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                raise result

    samples = sum(running.values())
    if args.load_interval and not samples:
        raise RuntimeError("No scheduler load samples in the measurement window")
    return {
        **common,
        **summary(args, totals, finishes, latencies, args.seconds),
        "full_client_fraction": full_seconds / args.seconds,
        "concurrency": args.concurrency,
        "targets": list(targets),
        "segments": [
            dict(
                target=n,
                seconds=period,
                output_tokens=out,
                tps=out / period,
                avg_clients=area / period,
            )
            for n, out, area in zip(targets, segments, load_areas)
        ],
        "avg_concurrency": load_seconds / args.seconds,
        "load_interval": args.load_interval,
        "scheduler_samples": samples,
        "running_histogram": dict(sorted(running.items())),
        "avg_running": sum(n * f for n, f in running.items()) / samples
        if samples
        else None,
        "avg_waiting": waiting / samples if samples else None,
        "warmup": args.warmup,
        "tail": args.tail,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--mode", choices=["fixed5", "dynamic"], required=True)
    parser.add_argument("--pp", type=float, choices=[0, 1.5], required=True)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    load = parser.add_mutually_exclusive_group()
    load.add_argument("--concurrency", type=int, choices=range(1, 81), default=64)
    load.add_argument(
        "--wave",
        action="store_true",
        help="Run 15 consecutive load targets on the same capacity-80 service.",
    )
    load.add_argument(
        "--drain",
        action="store_true",
        help="Submit the pool once with EOS and time through the last completion.",
    )
    parser.add_argument(
        "--return-logprob",
        action="store_true",
        help="Request output logprobs during a drain (dense postprocessing).",
    )
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--tail", type=int)
    parser.add_argument(
        "--load-interval",
        type=int,
        default=0,
        help="Poll /v1/loads every N seconds (0 disables).",
    )
    args = parser.parse_args()
    if args.drain:
        if args.load_interval or any(
            n is not None for n in (args.seconds, args.warmup, args.tail)
        ):
            parser.error("--drain does not use window or scheduler sampling options")
        print(json.dumps(asyncio.run(run(args)), indent=2))
        return
    if args.return_logprob:
        parser.error("--return-logprob requires --drain")
    args.warmup = 180 if args.warmup is None else args.warmup
    args.seconds = 1800 if args.seconds is None else args.seconds
    args.tail = 30 if args.tail is None else args.tail
    if args.wave:
        args.concurrency = max(WAVE)
        if args.seconds != 1800:
            parser.error("--wave requires 15 x 120 seconds")
    if min(args.warmup, args.tail, args.load_interval) < 0 or args.seconds < 1:
        parser.error(
            "Expected nonnegative warmup, tail and load interval and positive duration"
        )
    print(json.dumps(asyncio.run(run(args)), indent=2))


if __name__ == "__main__":
    main()
