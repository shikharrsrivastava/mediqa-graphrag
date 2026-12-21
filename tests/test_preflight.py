import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cluster_stats import summarize
from phase1.checkpoint import configure, fold_file
from phase1.data import Group
from phase1.loss_probe import surrogate
from phase1.probes import design, transform
from phase1.run import decode_folds


class Preflight(unittest.TestCase):
    def test_pair_loss_equivalence(self):
        for n in (3, 5):
            errors = np.random.default_rng(123).normal(size=(8, n))
            i, j = np.triu_indices(n, 1)
            loss = (errors**2).mean(1) + 0.25 * (
                (errors[:, i] - errors[:, j]) ** 2
            ).mean(1)
            np.testing.assert_allclose(loss, (transform(errors, 0.25) ** 2).mean(1))

    def test_held_labels_and_features_cannot_change_fit(self):
        rng = np.random.default_rng(34)
        x = rng.normal(size=(7, 3, 5))
        y = rng.uniform(size=(7, 3))
        mask = np.arange(7) < 5
        before = design(x, y, mask, 0.25)
        x[~mask] *= 50
        y[~mask] = np.nan
        after = design(x, y, mask, 0.25)
        for i in (0, 1, 3):
            np.testing.assert_array_equal(before[i], after[i])

    def test_signed_pair_loss(self):
        z = torch.tensor([[0.7, 0.4, 0.4]], requires_grad=True)
        i, j = np.triu_indices(3, 1)
        labels = torch.tensor([[1, 1, 0]])
        adv = torch.tensor([[1.0, -0.5, -0.5]])
        good = surrogate(z, z.detach(), adv, (i, j), labels, 0.05, True)
        bad = surrogate(z, z.detach(), adv, (i, j), -labels, 0.05, True)
        self.assertLess(good.item(), bad.item())
        good.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_run_identity_and_atomic_fold(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            config = {"seed": 2027}
            token = configure(out, config, False)
            self.assertEqual(configure(out, config, True), token)
            with self.assertRaises(ValueError):
                configure(out, {"seed": 73}, True)
            held = [Group(("x", "y"), (("a", "b"), ("a", "b")))]
            scores = {"x": 0.5, "y": 0.55}
            (out / "fold-1.part").write_text("{")
            self.assertIsNone(fold_file(out, 0, token, held))
            fold_file(out, 0, token, held, scores)
            self.assertEqual(fold_file(out, 0, token, held), scores)
            value = round(0.525 * 2**30) / 2**30
            self.assertEqual(decode_folds(held, scores), {"x": value, "y": value})
            self.assertEqual(value, np.mean([value] * 5))
            with self.assertRaises(ValueError):
                fold_file(out, 0, token, held, scores)
            with self.assertRaises(ValueError):
                fold_file(out, 0, "stale", held)
            path = out / "fold-1.json"
            payload = json.loads(path.read_text())
            payload["values"][0] = 0.1
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                fold_file(out, 0, token, held)

    def test_degenerate_resamples(self):
        result = summarize(np.array([0.1, 0.3, 0.1]), np.array([0.5, np.nan, 0.4]))
        self.assertEqual(result["undefined"], 1)
        self.assertIsNone(result["ci"])
        self.assertIsNone(result["p"])

    def test_pilot_resume_control_flow(self):
        # The fold lifecycle is real. Stand-ins isolate it from CUDA and expensive models.
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch

        import phase1.run as runner

        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "cv"
            a = SimpleNamespace(
                dry_run=False,
                pilot=True,
                resume=False,
                device="cuda",
                kit=None,
                model="test",
                revision="a",
                out=out,
            )
            groups = [Group(((i, "a"), (i, "b")), (("r",), ("r",))) for i in range(5)]
            folds = [(set(range(5)) - {i}, {i}) for i in range(5)]
            truth = {k: 0.5 for g in groups for k in g.keys}

            def predict(net, held, *args):
                return {
                    k: v
                    for g in held
                    for k, v in zip(g.keys, [0.23, 0.74], strict=True)
                }

            train = MagicMock()
            score = MagicMock(return_value={"en": 0.1, "zh": 0.2})
            with (
                patch.multiple(
                    runner,
                    kit=lambda _: Path(t),
                    read=lambda _: [],
                    manifest=lambda _: ({}, folds),
                    examples=lambda *_: (groups, truth),
                    tokenizer=MagicMock(),
                    build=MagicMock(),
                    train=train,
                    evaluate=predict,
                    official=score,
                ),
                patch.multiple(
                    torch.cuda,
                    is_available=lambda: True,
                    is_bf16_supported=lambda: False,
                    max_memory_allocated=lambda: 0,
                ),
                patch.object(torch, "manual_seed"),
                patch("os.umask"),
            ):
                runner.run(a)
                self.assertEqual(train.call_count, 1)
                score.assert_not_called()
                a.pilot = False
                a.resume = True
                runner.run(a)
                self.assertEqual(train.call_count, 5)
                score.assert_called_once()
                self.assertEqual(set(score.call_args.args[-1]), set(truth))
