import unittest
from types import SimpleNamespace

import torch

from phase1.data import Group, manifest
from phase1.model import Grader, encode, objective, ties


class PhaseOne(unittest.TestCase):
    def setUp(self):
        self.group = Group(
            (
                ("secret", "en", "first", "A", "overall"),
                ("secret", "en", "second", "B", "overall"),
            ),
            (("ref1", "ref2"), ("ref1", "ref2")),
        )

    def test_only_metric_candidate_reference(self):
        class Tokenizer:
            def __call__(self, left, right, **opts):
                self.args = (left, right, opts)
                return FakeBatch(input_ids=torch.ones((4, 6), dtype=torch.long))

        class FakeBatch(dict):
            __getattr__ = dict.__getitem__

        tok = Tokenizer()
        encode([self.group], tok)
        self.assertEqual(
            tok.args[0], ["overall | first"] * 2 + ["overall | second"] * 2
        )
        self.assertEqual(tok.args[1], ["ref1", "ref2"] * 2)
        self.assertEqual(tok.args[2]["max_length"], 512)

    def test_panel_and_padding(self):
        class Fixed(torch.nn.Module):
            config = SimpleNamespace(hidden_size=1)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(
                    last_hidden_state=input_ids.float().unsqueeze(-1)
                )

        net = Grader(Fixed())
        with torch.no_grad():
            net.head.weight.fill_(1)
            net.head.bias.fill_(0)
        inp = {
            "input_ids": torch.tensor([[0, 99], [2, 99], [1, 99], [1, 99]]),
            "attention_mask": torch.tensor([[1, 0]] * 4),
        }
        z = net(inp, [self.group])
        torch.testing.assert_close(
            z, torch.tensor([0.0, 2.0, 1.0, 1.0]).sigmoid().reshape(2, 2).mean(1)
        )

    def test_signed_margin(self):
        t = dict(zip(self.group.keys, [0.0, 1.0]))
        p = torch.tensor([1.0, 0.0], requires_grad=True)
        loss = objective(p, [self.group], t)
        self.assertAlmostEqual(loss.item(), 2.0)
        loss.backward()
        self.assertGreater(p.grad[0], 0)
        self.assertLess(p.grad[1], 0)
        self.assertEqual(objective(1 - p, [self.group], t).item(), 0.0)
        with self.assertRaises(ValueError):
            objective(p[:1], [self.group], t)

    def test_checkpoint_loading_and_backprop(self):
        from tempfile import TemporaryDirectory

        from phase1.model import build

        with TemporaryDirectory() as path:

            class Vocabulary:
                pad_token_id = 1

                def __len__(self):
                    return 24

            vocab = Vocabulary()
            build(path, None, vocab, True).backbone.save_pretrained(path)
            model = build(path, None, vocab, False)
            model.train()
            x = torch.tensor([[0, i, 2] for i in range(4, 8)])
            pred = model(
                {"input_ids": x, "attention_mask": torch.ones_like(x)}, [self.group]
            )
            objective(
                pred, [self.group], dict(zip(self.group.keys, [0.5, 1.0]))
            ).backward()
            self.assertTrue(model.backbone.is_gradient_checkpointing)
            self.assertTrue(
                model.backbone.get_input_embeddings().weight.grad.abs().max() > 0
            )

    def test_ties(self):
        # No chaining past the fixed span. Preserve candidate order.
        self.assertEqual(
            ties([0.75, 0.5, 0.5625, 0.625], 4), [0.75, 0.53125, 0.53125, 0.625]
        )
        self.assertEqual(ties([0.5, 0.5625], 5), [0.5, 0.5625])

    def test_unexpected_split_rejected(self):
        rows = [
            {
                "encounter_id": str(i),
                "candidate": str(i),
                "lang": "en",
                "reference": "ref" + str(i),
            }
            for i in range(105)
        ]
        with self.assertRaisesRegex(ValueError, "unexpected groups"):
            manifest(rows)
