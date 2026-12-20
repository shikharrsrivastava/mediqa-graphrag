"""One shared cross-encoder. Entity IDs, case IDs and rater IDs never enter the input."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoModel, AutoTokenizer, XLMRobertaConfig, XLMRobertaModel

MODEL = "FacebookAI/xlm-roberta-base"
REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
LENGTH = 512


def tokenizer(name, revision):
    if name == MODEL:
        # Restrict the smoke test to the three tokenizer files. Loading this local
        # directory avoids remote metadata probes even in offline mode.
        for filename in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            snapshot = Path(hf_hub_download(name, filename, revision=revision)).parent
        tok = AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, use_fast=True
        )
    else:
        tok = AutoTokenizer.from_pretrained(name, revision=revision, use_fast=True)
    if not tok.is_fast or tok.pad_token_id is None:
        raise ValueError("need a fast padding tokenizer")
    return tok


def encode(groups, tok):
    # Keep each reference separate. The metric goes first so truncation retains it.
    left, right = [], []
    for g in groups:
        for k, refs in zip(g.keys, g.refs, strict=True):
            left.extend([f"{k[4]} | {k[2]}"] * len(refs))
            right.extend(refs)
    ids = tok(
        left,
        right,
        padding=True,
        truncation="longest_first",
        max_length=LENGTH,
        return_tensors="pt",
    )
    if ids.input_ids.size(0) != len(left) or ids.input_ids.size(1) > LENGTH:
        raise ValueError("batch shape")
    return dict(ids)


class Grader(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.config.hidden_size, 1)

    def forward(self, inputs, groups):
        h = self.backbone(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (h * mask).sum(1) / mask.sum(1)
        ratings = self.head(pooled).squeeze(-1).float().sigmoid()
        sizes = [len(rs) for g in groups for rs in g.refs]
        # One grade per candidate per dimension. Equal weight for each supplied expert.
        return torch.stack([v.mean() for v in ratings.split(sizes)])


def build(name, revision, tok, tiny):
    if tiny:
        core = XLMRobertaModel(
            XLMRobertaConfig(
                vocab_size=len(tok),
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                intermediate_size=64,
                max_position_embeddings=514,
                pad_token_id=tok.pad_token_id,
                type_vocab_size=1,
            )
        )
    else:
        core = AutoModel.from_pretrained(name, revision=revision, use_safetensors=True)
        core.gradient_checkpointing_enable()
    if len(tok) > core.get_input_embeddings().num_embeddings:
        raise ValueError("wrong tokenizer")
    return Grader(core)


def objective(pred, groups, targets):
    keys = [k for g in groups for k in g.keys]
    y = pred.new_tensor([targets[k] for k in keys])
    if pred.shape != y.shape or not ((y >= 0) & (y <= 1)).all():
        raise ValueError("bad labels or shape")
    # Squared residual of each signed pair difference retains the strength of a preference.
    errors = (pred - y).split([len(g.keys) for g in groups])
    losses = []
    for e in errors:
        i, j = torch.triu_indices(len(e), len(e), offset=1).to(pred.device)
        losses.append(e.square().mean() + 0.25 * (e[i] - e[j]).square().mean())
    return torch.stack(losses).mean()


def ties(values, panel_size):
    # One half of the smallest change in a panel mean. No parameters learned on validation.
    out = list(values)
    ordered = sorted(range(len(values)), key=values.__getitem__)
    while ordered:
        root = values[ordered[0]]
        members = []
        while ordered and values[ordered[0]] - root <= 0.25 / panel_size:
            members.append(ordered.pop(0))
        avg = sum(values[j] for j in members) / len(members)
        for j in members:
            out[j] = avg
    return out
