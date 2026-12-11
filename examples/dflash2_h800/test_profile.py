"""Run with a CPU PyTorch installation from the source checkout."""

import importlib.util
import json
import unittest
from pathlib import Path

import torch

ASSETS = Path(__file__).resolve().parent
MODULE = (
    ASSETS.parents[1]
    / "python/sglang/srt/speculative/dspark_components/dflash2_frozen.py"
)
spec = importlib.util.spec_from_file_location("dflash2_frozen", MODULE)
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)


class ServingProfileTest(unittest.TestCase):
    def test_head_scores_walked_predecessors(self):
        head = frozen.DFlash2AcceptanceHead(ASSETS / "acceptance-head.pt", "cpu")
        rng = torch.Generator().manual_seed(128)
        selector = torch.nn.Module()
        selector.hidden_projection = torch.nn.Linear(4096, 512, bias=False)
        selector.predecessor_codebook = torch.nn.Parameter(
            torch.randn(23, 512, generator=rng)
        )
        for batch in (1, 16, 32):
            hidden = torch.randn(batch, 15, 4096, generator=rng)
            anchor = torch.randint(23, (batch,), generator=rng)
            tokens = torch.randint(23, (batch, 15), generator=rng)
            with torch.no_grad():
                actual = head(hidden, anchor, tokens, selector)
                projected = selector.hidden_projection(hidden)
                for j in (0, 1, 14):
                    pred = anchor if j == 0 else tokens[:, j - 1]
                    ctx = projected[:, j] * selector.predecessor_codebook[pred]
                    features = torch.cat(
                        (hidden[:, j].bfloat16(), ctx.bfloat16()), dim=-1
                    ).float()
                    expected = (
                        (features @ head.weight.T + head.bias) / head.temperatures[j]
                    ).sigmoid()
                    torch.testing.assert_close(
                        actual[:, j], expected[:, 0], atol=2e-5, rtol=2e-5
                    )

    def test_measured_menus_and_anchor_accounting(self):
        source = json.loads((ASSETS / "h800-tp4-cost.json").read_text())
        table = frozen.FrozenRoundCosts(source)
        self.assertEqual(list(table.rows), list(range(1, 33)))
        self.assertEqual(sum(len(row) for row in source["round_ms"].values()), 336)
        rng = torch.Generator().manual_seed(128)
        for batch in range(1, 33):
            survival = torch.rand(batch, 15, generator=rng).cumprod(1)
            sorted_probs = sorted(survival.flatten().tolist(), reverse=True)
            row = source["round_ms"][str(batch)]
            for probs, values in (
                (survival, sorted_probs),
                (torch.zeros_like(survival), [0.0] * (15 * batch)),
            ):

                def score(k):
                    return (batch + sum(values[: k - batch])) / row[str(k)]

                expected = max(sorted(map(int, row)), key=score)
                draft_count, seconds, efficiency = table.choose(probs)
                self.assertEqual(draft_count + batch, expected)
                self.assertAlmostEqual(seconds, row[str(expected)] / 1000)
                self.assertAlmostEqual(efficiency, score(expected) * 1000)


if __name__ == "__main__":
    unittest.main()
