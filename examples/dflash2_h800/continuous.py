"""Closed-loop /generate benchmark with a shared, ordered pool of tokenized requests."""

import argparse
import asyncio
import hashlib
import itertools
import json
import time
from collections import Counter
from pathlib import Path

import aiohttp


def load_pool(path):
    pool = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ids, limit = row["input_ids"], row["max_new_tokens"]
        if (
            not isinstance(ids, list)
            or not ids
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
            raise RuntimeError(
                "Missing streaming verification metrics; check the server branch"
            )
        return (out, 0, 0, 0)
    # cap_length includes the anchor. Count real positions, excluding graph padding.
    drafts = round(meta["spec_cap_length"] * calls) - calls
    correct = meta["spec_num_correct_drafts"]
    if not 0 <= correct <= drafts <= calls * 15:
        raise RuntimeError("Invalid cumulative speculative counters")
    return (out, calls, drafts, correct)


async def run(args):
    pool = load_pool(args.data)
    jobs = itertools.cycle(pool)
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=180)
    base = args.url.rstrip("/")
    async with aiohttp.ClientSession(timeout=timeout, raise_for_status=True) as session:
        async with session.get(base + "/server_info") as response:
            server = await response.json()
        expected = {
            "tp_size": 4,
            "ep_size": 4,
            "max_running_requests": 64,
            "speculative_algorithm": "DFLASH",
            "speculative_num_draft_tokens": 16,
            "moe_runner_backend": "humming",
            "speculative_dflash_fixed_verify": 5 if args.mode == "fixed5" else None,
        }
        for key, value in expected.items():
            if key not in server or server[key] != value:
                raise RuntimeError(
                    f"Server {key}={server.get(key)!r}, expected {value!r}"
                )
        profile = Path(server["speculative_dflash_profile"])
        if (
            json.loads(profile.read_text(encoding="utf-8"))["presence_penalty"]
            != args.pp
        ):
            raise RuntimeError("Draft and target presence penalties differ")

        start = time.monotonic() + args.warmup
        end = start + args.seconds
        stop = end + args.tail
        totals = [0] * 4
        finishes = Counter()
        active = 0
        load_seconds = 0.0
        last_change = start

        def change_load(delta):
            nonlocal active, load_seconds, last_change
            now = min(max(time.monotonic(), start), end)
            load_seconds += active * (now - last_change)
            active += delta
            last_change = now

        async def worker():
            while time.monotonic() < stop:
                ids, limit = next(jobs)
                body = {
                    "input_ids": ids,
                    "stream": True,
                    "sampling_params": {
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                        "presence_penalty": args.pp,
                        "ignore_eos": True,
                        "max_new_tokens": limit,
                    },
                }
                prev = (0, 0, 0, 0)
                finished = False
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
                                for i, (x, y) in enumerate(zip(current, prev)):
                                    totals[i] += x - y
                                if finish:
                                    finishes[finish["type"]] += 1
                            prev = current
                            if finish:
                                finished = True
                                if current[0] != limit:
                                    raise RuntimeError("Truncated generation")
                        if not finished:
                            raise RuntimeError("Stream ended before final metadata")
                finally:
                    change_load(-1)

        tasks = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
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

    tokens, calls, drafts, correct = totals
    if not calls or not tokens or (args.mode == "fixed5" and drafts != 5 * calls):
        raise RuntimeError(f"Invalid window counters: {totals}")
    return {
        "mode": args.mode,
        "pp": args.pp,
        "profile": profile.name,
        "workload": hashlib.blake2s(json.dumps(pool).encode()).hexdigest(),
        "pool_size": len(pool),
        "concurrency": args.concurrency,
        "avg_concurrency": load_seconds / args.seconds,
        "warmup": args.warmup,
        "seconds": args.seconds,
        "tail": args.tail,
        "output_tokens": tokens,
        "tps": tokens / args.seconds,
        "verify_calls": calls,
        "avg_verify": drafts / calls,
        "avg_accept": correct / calls,
        "finishes": dict(finishes),
        "server_version": server.get("version"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--mode", choices=["fixed5", "dynamic"], required=True)
    parser.add_argument("--pp", type=float, choices=[0, 1.5], required=True)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--concurrency", type=int, choices=range(1, 65), default=64)
    parser.add_argument("--warmup", type=int, default=180)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--tail", type=int, default=30)
    args = parser.parse_args()
    if min(args.warmup, args.tail) < 0 or args.seconds < 1:
        parser.error("Expected nonnegative warmup and tail and positive duration")
    print(json.dumps(asyncio.run(run(args)), indent=2))


if __name__ == "__main__":
    main()
