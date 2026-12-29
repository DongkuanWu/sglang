"""GPU-only calibration of compact D16 decode steps in an isolated engine."""

import json
import random
from pathlib import Path

import torch


class DFlashSweep:
    """Measure whole rounds between consecutive decode starts on the forward stream."""

    def __init__(self, *, path: str, batches, grid, rank: int):
        self.directory = Path(path).parent
        self.grid = grid
        self.rank = rank
        self.waves = iter(batches)
        self._advance()

    def _advance(self):
        self.batch = b = next(self.waves, None)
        self.current = None
        self.events = []
        self.snapshots = []
        if b is None:
            return
        self.rids = {f"dflash-sweep-{b}-{i}" for i in range(b)}
        tiers = []
        for t in self.grid:
            if t >= b:
                tiers.append(t)
            if t >= 16 * b:
                break
        self.rounds = []
        for cycle in range(3):
            order = tiers.copy()
            random.Random(62234 + 100 * b + cycle).shuffle(order)
            for t in order:
                self.rounds.extend((cycle, t, j) for j in range(5))
        self.warm = min(tiers, key=lambda t: abs(min(t, 16 * b) - 5 * b))
        self.step = -32

    def begin(self, reqs):
        self.current = None
        if self.batch is None or len(reqs) != self.batch:
            if self.batch and self.step > 0:
                raise RuntimeError("DFlash sweep lost a request before the last timing")
            return
        if {r.rid for r in reqs} != self.rids:
            raise RuntimeError("Unexpected requests in the isolated DFlash sweep")
        if self.step >= 0:
            tick = torch.cuda.Event(enable_timing=True)
            tick.record()
            self.events.append(tick)
            if self.step == len(self.rounds):
                self._save()
                self._advance()
                return
            self.current = self.rounds[self.step]
        else:
            self.current = (-1, self.warm, 0)
        self.step += 1

    def budget(self):
        return min(self.current[1], self.batch * 16) - self.batch

    def observe(self, *, runner, layout, replayed, confidence, packed):
        cycle, t, j = self.current
        if (
            not replayed
            or layout is None
            or layout.graph_num_tokens != t
            or runner._ragged_graph_size != t
            or runner.raw_bs != self.batch
            or runner.bs != min(t, self.grid[-1] // 16)
            or not packed
        ):
            raise RuntimeError(f"Expected packed CUDA graph B={self.batch}, T={t}")
        if cycle >= 0 and j == 0 and self.rank == 0:
            # Copy before the next replay overwrites the selector graph output.
            self.snapshots.append(confidence.detach().clone())

    def _save(self):
        self.events[-1].synchronize()
        ms = [
            begin.elapsed_time(end) for begin, end in zip(self.events, self.events[1:])
        ]
        data = dict(rank=self.rank, batch=self.batch, rounds=self.rounds, ms=ms)
        if self.rank == 0:
            probs = torch.stack(self.snapshots).cpu().double()
            if not ((probs >= 0) & (probs <= 1)).all():
                raise ValueError("Non-finite or out-of-range selector probabilities")
            survival = probs.cumprod(-1).flatten(1).sort(descending=True).values
            data["curves"] = [
                [self.batch, *row] for row in (survival.cumsum(1) + self.batch).tolist()
            ]
        file = self.directory / f"rank-{self.rank}-batch-{self.batch}.json"
        with file.open("x", encoding="utf-8") as out:
            json.dump(data, out, allow_nan=False)
