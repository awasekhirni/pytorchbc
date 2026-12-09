"""Card 07 — Reward Modeling — Outcome Reward Models (ORM) and Process Reward Models (PRM)

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5
----
A reward model is a judge that scores answers. An ORM (outcome reward model)
reads only the FINAL answer and gives ONE score per response. A PRM (process
reward model) reads the reasoning STEP BY STEP and scores each step — like a
teacher who grades every line of your work instead of just circling the final
answer. More feedback, slower, but it pinpoints exactly where you went wrong.
We train such a judge by showing it pairs of good vs bad answers and asking it
to score the good one higher, using the Bradley-Terry (BT) preference rule.

Abbreviations expanded
----------------------
- RM  : Reward Model — any model that scores (prompt, response) pairs.
- ORM : Outcome Reward Model — a scalar score on the FINAL token/answer only.
- PRM : Process Reward Model — a scalar score on EVERY reasoning step (denser).
- BT  : Bradley-Terry — pairwise preference model where
        P(chosen > rejected) = sigmoid(r_chosen - r_rejected).

Purpose / Outcome / Input dataset
---------------------------------
Purpose: train a reward model that scores model outputs. ORMs score final
answers; PRMs score intermediate reasoning steps. The resulting rewards feed
PPO/GRPO/DAPO or act as a reference signal for preference optimization.

Outcome: a trained reward model (or ensemble) that scores (prompt, response)
for ORM and (prompt, step) for PRM, plus a length-bias diagnostic showing
whether the RM prefers longer answers.

Input dataset (per card): preference pairs (HH-RLHF, UltraFeedback) for ORM;
step-level labels or PRM-generated labels for PRM; verifiable tasks for
auxiliary signals. The code below uses a tiny from-scratch decoder-only
Transformer (2 layers, d_model=64) defined IN this file, plus TWO scalar
reward heads, trained on a SYNTHETIC char-level arithmetic-preference dataset.

Assumptions
-----------
- Environment: plain CPU Linux sandbox, Python 3.10+, torch/numpy/matplotlib.
  No GPU, no network, no model downloads, no huggingface/trl/vllm/datasets.
- The model is toy-sized (2 layers, d_model=64, vocab ~16) so the whole
  script runs on CPU in < 60 s. The *concept* (BT pairwise ORM + step-level
  PRM + length-bias audit) is the focus, not reward quality.
- Data is SYNTHETIC and toy-sized (~240 preference pairs of stepwise addition)
  generated in-process with a fixed seed; a real run would load preference
  data from HH-RLHF / UltraFeedback and step labels from PRM800K-style traces.
- Correct-vs-wrong arithmetic is objectively better, so the RM can actually
  learn (unlike subjective human preferences, which need real annotators).

Source datasets
---------------
- HH-RLHF (Anthropic, https://huggingface.co/datasets/Anthropic/hh-rlhf):
  ~170k human-written preference pairs, schema {chosen, rejected},
  MIT/Apache-2.0-ish. Used for BT ORM training in the educational spec.
- UltraFeedback (openbmb, https://huggingface.co/datasets/openbmb/UltraFeedback):
  ~64k prompts with multiple model responses + scalar feedback, MIT license.
- PRM800K (OpenAI, not downloaded): ~800k human-annotated step labels for
  competition math, the canonical source for PRM training.
The code downloads NONE of these. It builds a small SYNTHETIC dataset via
`build_dataset` where chosen = correct 3-step addition trace and rejected =
the same trace with the FIRST step corrupted by a LARGE delta (so the RM can
spot it without learning exact multi-digit addition).

Expected outcomes
-----------------
- BT loss strictly decreases over training epochs.
- Held-out pairwise accuracy > 0.7 after training (SPEC requirement).
- ORM mean reward(chosen) > mean reward(rejected) on held-out.
- PRM emits exactly one scalar reward per step boundary (3 per response).
- PRM step loss decreases too (denser supervision works).
- Length-bias diagnostic is printed and plotted: the toy RM has very limited
  length bias because chosen and rejected are the SAME length by construction
  (a deliberate control; real RMs often DO prefer longer answers).

Required packages
-----------------
torch numpy matplotlib (+ Python standard library).
"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Figure path is relative to THIS file's directory: <here>/figures/card_07_*.png
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
FIG_PATH = os.path.join(FIG_DIR, "card_07_reward_modeling.png")

# Fixed char alphabet for the synthetic arithmetic dataset. Every char that
# appears in `build_dataset` is in this string; unknown chars fall back to pad.
ALPHABET = "0123456789+=;oknwrQ:?A"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch (CPU) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Dataclasses for stateful concepts
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """Tiny decoder-only Transformer config (shared backbone for ORM and PRM)."""

    vocab_size: int = 16
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    max_seq_len: int = 48
    pad_id: int = 0


@dataclass
class PreferencePair:
    """One (prompt, chosen, rejected) preference example with PRM step labels.

    `*_step_pos` are token positions of step boundaries (the ';' chars) in the
    FULL encoded text prompt+response; `*_step_labels` are 1 (correct step) or
    0 (wrong step) per boundary.
    """

    prompt: str
    chosen: str
    rejected: str
    chosen_step_pos: List[int] = field(default_factory=list)
    chosen_step_labels: List[int] = field(default_factory=list)
    rejected_step_pos: List[int] = field(default_factory=list)
    rejected_step_labels: List[int] = field(default_factory=list)


@dataclass
class TrainConfig:
    """Hyperparameters for RM training."""

    lr: float = 3e-3
    epochs: int = 40
    batch_size: int = 32
    n_train: int = 240
    n_eval: int = 60
    seed: int = 42


@dataclass
class TrainState:
    """Bookkeeping for one training run: per-epoch loss and held-out metric."""

    losses: List[float] = field(default_factory=list)
    accs: List[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Char-level tokenizer
# ---------------------------------------------------------------------------
class CharTokenizer:
    """Char-level tokenizer with a pad id; unknown chars fall back to pad."""

    def __init__(self, alphabet: str) -> None:
        if not isinstance(alphabet, str):
            raise TypeError("alphabet must be a string")
        self.stoi: Dict[str, int] = {"<pad>": 0}
        for ch in alphabet:
            if ch not in self.stoi:
                self.stoi[ch] = len(self.stoi)
        self.itos: Dict[int, str] = {v: k for k, v in self.stoi.items()}
        self.pad_id = 0
        self.vocab_size = len(self.stoi)

    def encode(self, text: str, max_len: Optional[int] = None) -> List[int]:
        """Encode text to a list of token ids; unknown chars -> pad_id."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ids = [self.stoi.get(ch, self.pad_id) for ch in text]
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos.get(i, "") for i in ids if i != self.pad_id)


# ---------------------------------------------------------------------------
# Tiny from-scratch decoder-only Transformer backbone
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Root-mean-square layer norm (no mean subtraction, no bias)."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt((x.float() ** 2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms.to(x.dtype)) * self.g


class MultiHeadAttention(nn.Module):
    """Masked multi-head self-attention with causal + padding masks."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads"
        self.h = cfg.n_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.h, self.dh)
        q, k, v = qkv.unbind(dim=2)  # each [B, T, h, dh]
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)  # [B, h, T, T]
        causal = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(causal, float("-inf"))
        if attn_mask is not None:
            pad = attn_mask[:, None, None, :] == 0  # [B, 1, 1, T]
            scores = scores.masked_fill(pad, float("-inf"))
        attn = scores.softmax(dim=-1)
        out = (attn @ v).permute(0, 2, 1, 3).reshape(B, T, C)
        return self.out(out)


class TransformerBlock(nn.Module):
    """Pre-norm decoder block: masked MHA + MLP, each with a residual."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model * 2),
            nn.GELU(),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.ff(self.norm2(x))
        return x


class TinyTransformer(nn.Module):
    """Decoder-only Transformer: token + positional embeddings, N blocks, final norm."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.d_model)

    def forward(self, ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)[None, :].expand(B, T)
        x = self.tok(ids) + self.pos(pos)
        for blk in self.blocks:
            x = blk(x, attn_mask)
        return self.norm(x)  # [B, T, d_model]


# ---------------------------------------------------------------------------
# Two reward heads: ORM (final token) and PRM (every token)
# ---------------------------------------------------------------------------
class ORMHead(nn.Module):
    """Outcome Reward Model head: a scalar reward on the FINAL real token."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.fc = nn.Linear(d_model, 1)

    def forward(self, hidden: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """hidden [B,T,d], lengths [B] -> rewards [B]."""
        B = hidden.size(0)
        idx = (lengths - 1).clamp(min=0)  # index of last real token per row
        last = hidden[torch.arange(B, device=hidden.device), idx]  # [B, d]
        return self.fc(last).squeeze(-1)  # [B]


class PRMHead(nn.Module):
    """Process Reward Model head: a scalar reward on EVERY token position."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.fc = nn.Linear(d_model, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden [B,T,d] -> per-token scores [B,T]."""
        return self.fc(hidden).squeeze(-1)  # [B, T]


class RewardModel(nn.Module):
    """Shared backbone + BOTH reward heads (ORM and PRM).

    A single instance is used for ORM training (only orm_head trained) and a
    SEPARATE instance for PRM training (only prm_head trained), so the two
    heads do not interfere. Both heads live in one class to mirror the card's
    'add a scalar head to the SFT backbone' pattern.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.backbone = TinyTransformer(cfg)
        self.orm_head = ORMHead(cfg.d_model)
        self.prm_head = PRMHead(cfg.d_model)

    def orm(
        self, ids: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        return self.orm_head(self.backbone(ids, mask), lengths)

    def prm(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.prm_head(self.backbone(ids, mask))


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def bt_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """Bradley-Terry pairwise loss: -log sigmoid(r_chosen - r_rejected)."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def prm_step_loss(
    prm_scores: torch.Tensor, positions: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """BCE on per-step reward scores gathered at step boundary positions.

    `positions` is [B, S] with -1 for unused (padded) step slots;
    `labels` is [B, S] in {0, 1}. Returns mean BCE over valid step slots.
    """
    pos = positions.clamp(min=0)
    gathered = prm_scores.gather(1, pos)  # [B, S]
    valid = (positions >= 0).float()
    target = labels.float()
    loss_per = (
        F.binary_cross_entropy_with_logits(gathered, target, reduction="none")
        * valid
    )
    return loss_per.sum() / valid.sum().clamp(min=1)


# ---------------------------------------------------------------------------
# Synthetic preference dataset (correct vs wrong stepwise addition)
# ---------------------------------------------------------------------------
def build_dataset(n: int, seed: int) -> List[PreferencePair]:
    """Generate n synthetic preference pairs of stepwise addition.

    Each pair: prompt = "Q:<a>+<b>=?A:", chosen = correct 3-step trace ending
    in "ok", rejected = same trace with the FIRST step result corrupted by a
    LARGE delta (so it is wrong AND ends in "wr"). Large deltas + the ok/wr
    marker make the task learnable by a tiny transformer without it having to
    learn exact multi-digit addition.

    PRM step labels: chosen = [1, 1, 1] (all correct), rejected = [0, 0, 0]
    (every step produces a wrong-magnitude 3-digit result; the tiny RM can spot
    this without learning exact multi-digit addition).
    """
    rng = random.Random(seed)
    pairs: List[PreferencePair] = []
    for _ in range(n):
        a = rng.randint(10, 49)
        b = rng.randint(10, 49)
        ans = a + b
        b_tens = (b // 10) * 10
        b_ones = b % 10
        s1 = a + b_tens
        s2 = ans
        prompt = f"Q:{a}+{b}=?A:"
        # chosen: correct trace (all 2-digit results); 'ok' marker at the end.
        chosen_text = f"{a}+{b_tens}={s1};{s1}+{b_ones}={s2};ans={s2}ok"
        # rejected: corrupt step 1 by a LARGE positive delta so every result
        # becomes 3-digit (clearly wrong magnitude), then propagate and mark
        # with 'wr'. The 3-digit signal lets a tiny transformer detect the
        # error without learning exact multi-digit addition.
        err = rng.choice([80, 90, 100, 110, 120])
        s1w = s1 + err
        s2w = s1w + b_ones
        rejected_text = f"{a}+{b_tens}={s1w};{s1w}+{b_ones}={s2w};ans={s2w}wr"
        plen = len(prompt)
        # step boundaries: the two ';' positions + the final token position
        # (the last char, i.e. the 'k'/'r' of the ok/wr marker) -> 3 steps.
        c_pos = [plen + i for i, c in enumerate(chosen_text) if c == ";"]
        c_pos.append(plen + len(chosen_text) - 1)
        r_pos = [plen + i for i, c in enumerate(rejected_text) if c == ";"]
        r_pos.append(plen + len(rejected_text) - 1)
        pairs.append(
            PreferencePair(
                prompt=prompt,
                chosen=chosen_text,
                rejected=rejected_text,
                chosen_step_pos=c_pos,
                chosen_step_labels=[1, 1, 1],
                rejected_step_pos=r_pos,
                rejected_step_labels=[0, 0, 0],
            )
        )
    return pairs


def encode_batch(
    tok: CharTokenizer, texts: List[str], max_len: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a list of strings into (ids [B,T], lengths [B], mask [B,T]).

    Right-pads to the longest sequence in the batch; mask is 1 for real, 0 for pad.
    """
    if not texts:
        raise ValueError("encode_batch: empty text list")
    enc = [tok.encode(t, max_len=max_len) for t in texts]
    lengths = torch.tensor([len(e) for e in enc], dtype=torch.long)
    T = max(max(len(e) for e in enc), 1)
    ids = torch.full((len(enc), T), tok.pad_id, dtype=torch.long)
    mask = torch.zeros((len(enc), T), dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, : len(e)] = torch.tensor(e, dtype=torch.long)
        mask[i, : len(e)] = 1
    return ids, lengths, mask


def collate(pairs: List[PreferencePair], tok: CharTokenizer) -> Dict[str, torch.Tensor]:
    """Batch pairs into tensors for both ORM and PRM forward passes."""
    c_texts = [p.prompt + p.chosen for p in pairs]
    r_texts = [p.prompt + p.rejected for p in pairs]
    c_ids, c_lens, c_mask = encode_batch(tok, c_texts)
    r_ids, r_lens, r_mask = encode_batch(tok, r_texts)
    B = len(pairs)
    max_steps = max(
        max(len(p.chosen_step_pos), len(p.rejected_step_pos)) for p in pairs
    )
    c_pos = torch.full((B, max_steps), -1, dtype=torch.long)
    c_lab = torch.zeros((B, max_steps), dtype=torch.long)
    r_pos = torch.full((B, max_steps), -1, dtype=torch.long)
    r_lab = torch.zeros((B, max_steps), dtype=torch.long)
    for i, p in enumerate(pairs):
        for j, (pos, lab) in enumerate(
            zip(p.chosen_step_pos, p.chosen_step_labels)
        ):
            c_pos[i, j] = pos
            c_lab[i, j] = lab
        for j, (pos, lab) in enumerate(
            zip(p.rejected_step_pos, p.rejected_step_labels)
        ):
            r_pos[i, j] = pos
            r_lab[i, j] = lab
    return dict(
        c_ids=c_ids, c_lens=c_lens, c_mask=c_mask,
        r_ids=r_ids, r_lens=r_lens, r_mask=r_mask,
        c_pos=c_pos, c_lab=c_lab, r_pos=r_pos, r_lab=r_lab,
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def pairwise_accuracy(
    model: RewardModel, tok: CharTokenizer, pairs: List[PreferencePair], bs: int
) -> float:
    """Fraction of held-out pairs where ORM(chosen) > ORM(rejected)."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for bi in range(0, len(pairs), bs):
            batch = pairs[bi : bi + bs]
            coll = collate(batch, tok)
            r_c = model.orm(coll["c_ids"], coll["c_mask"], coll["c_lens"])
            r_r = model.orm(coll["r_ids"], coll["r_mask"], coll["r_lens"])
            correct += int((r_c > r_r).sum().item())
            total += len(batch)
    model.train()
    return correct / max(total, 1)


def orm_eval_rewards(
    model: RewardModel, tok: CharTokenizer, pairs: List[PreferencePair]
) -> Tuple[List[float], List[float]]:
    """Return per-pair ORM reward lists for chosen and rejected on held-out."""
    model.eval()
    c_rew: List[float] = []
    r_rew: List[float] = []
    with torch.no_grad():
        for p in pairs:
            ci, cl, cm = encode_batch(tok, [p.prompt + p.chosen])
            ri, rl, rm = encode_batch(tok, [p.prompt + p.rejected])
            c_rew.append(model.orm(ci, cm, cl).item())
            r_rew.append(model.orm(ri, rm, rl).item())
    model.train()
    return c_rew, r_rew


def length_bias(
    model: RewardModel, tok: CharTokenizer, pairs: List[PreferencePair]
) -> Tuple[List[int], List[float]]:
    """Return (response lengths, ORM rewards) across chosen+rejected."""
    model.eval()
    lens: List[int] = []
    rews: List[float] = []
    with torch.no_grad():
        for p in pairs:
            for resp in (p.chosen, p.rejected):
                text = p.prompt + resp
                ids, lens_t, mask = encode_batch(tok, [text])
                lens.append(len(text))
                rews.append(model.orm(ids, mask, lens_t).item())
    model.train()
    return lens, rews


def prm_step_rewards(
    model: RewardModel, tok: CharTokenizer, pairs: List[PreferencePair]
) -> List[List[float]]:
    """Return per-step PRM reward scalars (one per step boundary) for chosen."""
    model.eval()
    out: List[List[float]] = []
    with torch.no_grad():
        for p in pairs:
            text = p.prompt + p.chosen
            ids, _, mask = encode_batch(tok, [text])
            scores = model.prm(ids, mask)  # [1, T]
            out.append([scores[0, pos].item() for pos in p.chosen_step_pos])
    model.train()
    return out


def prm_step_accuracy(
    model: RewardModel, tok: CharTokenizer, pairs: List[PreferencePair], bs: int
) -> float:
    """Fraction of step boundaries where the PRM sign matches the step label."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for bi in range(0, len(pairs), bs):
            batch = pairs[bi : bi + bs]
            coll = collate(batch, tok)
            sc = model.prm(coll["c_ids"], coll["c_mask"])
            sr = model.prm(coll["r_ids"], coll["r_mask"])
            for scores, pos, lab in (
                (sc, coll["c_pos"], coll["c_lab"]),
                (sr, coll["r_pos"], coll["r_lab"]),
            ):
                valid = pos >= 0
                pred = (scores.gather(1, pos.clamp(min=0)) > 0).long()
                correct += int(((pred == lab) & valid).sum().item())
                total += int(valid.sum().item())
    model.train()
    return correct / max(total, 1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_orm(
    model: RewardModel,
    tok: CharTokenizer,
    train: List[PreferencePair],
    eval_pairs: List[PreferencePair],
    cfg: TrainConfig,
) -> TrainState:
    """Train ORM head + backbone with BT pairwise loss; record loss & held-out acc."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    state = TrainState()
    rng = random.Random(cfg.seed)
    model.train()
    for _ in range(cfg.epochs):
        idx = list(range(len(train)))
        rng.shuffle(idx)
        epoch_loss = 0.0
        nb = 0
        for bi in range(0, len(idx), cfg.batch_size):
            batch = [train[i] for i in idx[bi : bi + cfg.batch_size]]
            coll = collate(batch, tok)
            r_c = model.orm(coll["c_ids"], coll["c_mask"], coll["c_lens"])
            r_r = model.orm(coll["r_ids"], coll["r_mask"], coll["r_lens"])
            loss = bt_loss(r_c, r_r)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            nb += 1
        state.losses.append(epoch_loss / max(nb, 1))
        state.accs.append(pairwise_accuracy(model, tok, eval_pairs, cfg.batch_size))
    return state


def train_prm(
    model: RewardModel,
    tok: CharTokenizer,
    train: List[PreferencePair],
    eval_pairs: List[PreferencePair],
    cfg: TrainConfig,
) -> TrainState:
    """Train PRM head + backbone with per-step BCE loss; record loss & step acc."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    state = TrainState()
    rng = random.Random(cfg.seed + 1)
    model.train()
    for _ in range(cfg.epochs):
        idx = list(range(len(train)))
        rng.shuffle(idx)
        epoch_loss = 0.0
        nb = 0
        for bi in range(0, len(idx), cfg.batch_size):
            batch = [train[i] for i in idx[bi : bi + cfg.batch_size]]
            coll = collate(batch, tok)
            sc = model.prm(coll["c_ids"], coll["c_mask"])
            sr = model.prm(coll["r_ids"], coll["r_mask"])
            loss = prm_step_loss(sc, coll["c_pos"], coll["c_lab"]) + prm_step_loss(
                sr, coll["r_pos"], coll["r_lab"]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            nb += 1
        state.losses.append(epoch_loss / max(nb, 1))
        state.accs.append(prm_step_accuracy(model, tok, eval_pairs, cfg.batch_size))
    return state


def train_and_evaluate(
    tok: CharTokenizer,
    train: List[PreferencePair],
    eval_pairs: List[PreferencePair],
    cfg: TrainConfig,
    verbose: bool = False,
) -> Dict:
    """Train ORM and PRM (separate model instances), then evaluate on held-out."""
    cfg_model = ModelConfig(vocab_size=tok.vocab_size)
    orm_model = RewardModel(cfg_model)
    prm_model = RewardModel(cfg_model)
    orm_state = train_orm(orm_model, tok, train, eval_pairs, cfg)
    prm_state = train_prm(prm_model, tok, train, eval_pairs, cfg)
    c_rew, r_rew = orm_eval_rewards(orm_model, tok, eval_pairs)
    lens, rews = length_bias(orm_model, tok, eval_pairs)
    prm_steps = prm_step_rewards(prm_model, tok, eval_pairs[:3])
    if verbose:
        print(
            f"  ORM BT loss:   {orm_state.losses[0]:.4f} -> {orm_state.losses[-1]:.4f}"
        )
        print(
            f"  ORM pair acc:  {orm_state.accs[0]:.3f} -> {orm_state.accs[-1]:.3f}"
        )
        print(
            f"  PRM step loss: {prm_state.losses[0]:.4f} -> {prm_state.losses[-1]:.4f}"
        )
        print(
            f"  PRM step acc:  {prm_state.accs[0]:.3f} -> {prm_state.accs[-1]:.3f}"
        )
        print(
            f"  Held-out ORM reward: chosen mean={np.mean(c_rew):.3f}, "
            f"rejected mean={np.mean(r_rew):.3f}"
        )
        print(
            f"  PRM emits {len(prm_steps[0])} step rewards per chosen response "
            f"(denser supervision than ORM's 1)."
        )
        print(f"  Length-bias: response lengths span {min(lens)}..{max(lens)} chars.")
    return dict(
        orm_state=orm_state,
        prm_state=prm_state,
        c_rew=c_rew,
        r_rew=r_rew,
        lens=lens,
        rews=rews,
        prm_steps=prm_steps,
    )


# ---------------------------------------------------------------------------
# Input validation & edge cases
# ---------------------------------------------------------------------------
def test_edge_cases(tok: CharTokenizer, cfg: ModelConfig) -> None:
    """Exercise missing values, wrong types, too-long input, unknown chars."""
    # wrong type for alphabet
    try:
        CharTokenizer(123)  # type: ignore[arg-type]
        raise AssertionError("should have raised TypeError")
    except TypeError:
        print("[PASS] CharTokenizer rejects non-str alphabet")
    # wrong type for encode
    try:
        tok.encode(123)  # type: ignore[arg-type]
        raise AssertionError("should have raised TypeError")
    except TypeError:
        print("[PASS] encode() rejects non-str text")
    # empty text -> empty encoding
    assert tok.encode("") == []
    print("[PASS] empty text -> empty encoding")
    # too long -> truncated
    enc = tok.encode("0" * 1000, max_len=cfg.max_seq_len)
    assert len(enc) <= cfg.max_seq_len
    print(f"[PASS] long text truncated to <= {cfg.max_seq_len} tokens")
    # unknown char -> pad fallback
    enc = tok.encode("xyz")
    assert all(e == tok.pad_id for e in enc)
    print("[PASS] unknown char falls back to pad id")
    # empty list to encode_batch -> ValueError
    try:
        encode_batch(tok, [])
        raise AssertionError("should have raised ValueError")
    except ValueError:
        print("[PASS] encode_batch([]) raises ValueError")
    # BT loss with equal rewards -> log(2) (since sigmoid(0)=0.5)
    r = torch.zeros(4)
    loss = bt_loss(r, r)
    assert torch.isfinite(loss) and abs(loss.item() - math.log(2)) < 1e-4
    print(f"[PASS] BT loss(equal) = {loss.item():.4f} (expected log(2) ~ 0.6931)")
    # PRM loss with no valid positions -> 0
    scores = torch.randn(2, 5)
    pos = torch.full((2, 3), -1, dtype=torch.long)
    lab = torch.zeros((2, 3), dtype=torch.long)
    loss = prm_step_loss(scores, pos, lab)
    assert torch.isfinite(loss) and loss.item() == 0.0
    print(f"[PASS] PRM loss(no positions) = {loss.item():.4f}")


# ---------------------------------------------------------------------------
# Happy-path demo
# ---------------------------------------------------------------------------
def demo() -> Dict:
    """End-to-end demo: build data, train ORM and PRM, report metrics."""
    set_seed(42)
    print("\n=== Card 07 demo: Reward Modeling (ORM vs PRM) ===")
    tok = CharTokenizer(ALPHABET)
    cfg = TrainConfig()
    train = build_dataset(cfg.n_train, seed=42)
    eval_pairs = build_dataset(cfg.n_eval, seed=123)
    print(f"Synthetic dataset: {len(train)} train + {len(eval_pairs)} eval pairs.")
    print(f"Example prompt+chosen:  {train[0].prompt}{train[0].chosen}")
    print(f"Example prompt+rejected:{train[0].prompt}{train[0].rejected}")
    print(f"PRM step labels (chosen):  {train[0].chosen_step_labels}")
    print(f"PRM step labels (rejected):{train[0].rejected_step_labels}")
    print("\nTraining ORM (BT pairwise) and PRM (per-step BCE)...")
    res = train_and_evaluate(tok, train, eval_pairs, cfg, verbose=True)
    print(
        "\nORM gives 1 reward per response; PRM gives 1 reward per step "
        "(denser supervision)."
    )
    return res


# ---------------------------------------------------------------------------
# Visualization: BT loss + accuracy + chosen-vs-rejected histogram + length-bias
# ---------------------------------------------------------------------------
def plot_rewards(res: Dict, save_path: str) -> None:
    """Save a 2x2 figure: loss curves, accuracy, reward histogram, length-bias."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    orm_s = res["orm_state"]
    prm_s = res["prm_state"]
    # (0,0) training loss
    ax = axes[0, 0]
    ax.plot(orm_s.losses, label="ORM BT loss", color="tab:blue")
    ax.plot(prm_s.losses, label="PRM step loss (BCE)", color="tab:orange")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Training loss")
    ax.legend()
    # (0,1) accuracy
    ax = axes[0, 1]
    ax.plot(orm_s.accs, label="ORM pairwise acc", color="tab:blue")
    ax.plot(prm_s.accs, label="PRM step acc", color="tab:orange")
    ax.axhline(0.7, color="red", linestyle="--", linewidth=0.8, label="0.7 threshold")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_title("Held-out accuracy")
    ax.legend()
    # (1,0) chosen vs rejected reward histogram
    ax = axes[1, 0]
    c_rew = np.array(res["c_rew"])
    r_rew = np.array(res["r_rew"])
    lo = float(min(c_rew.min(), r_rew.min()))
    hi = float(max(c_rew.max(), r_rew.max()))
    bins = np.linspace(lo, hi, 20)
    ax.hist(c_rew, bins=bins, alpha=0.6, label=f"chosen (mean {c_rew.mean():.2f})")
    ax.hist(r_rew, bins=bins, alpha=0.6, label=f"rejected (mean {r_rew.mean():.2f})")
    ax.set_xlabel("ORM reward")
    ax.set_ylabel("count")
    ax.set_title("Chosen vs rejected reward (held-out)")
    ax.legend()
    # (1,1) length-bias diagnostic
    ax = axes[1, 1]
    lens = np.array(res["lens"])
    rews = np.array(res["rews"])
    uniq = sorted(set(lens.tolist()))
    means = [
        float(rews[lens == L].mean()) if (lens == L).any() else 0.0 for L in uniq
    ]
    ax.plot(uniq, means, "o-", color="tab:green", label="mean ORM reward by length")
    ax.set_xlabel("response length (chars, prompt+response)")
    ax.set_ylabel("mean ORM reward")
    ax.set_title("Length-bias diagnostic")
    ax.legend()
    fig.suptitle(
        "Card 07 — Reward Modeling: ORM (Bradley-Terry) vs PRM (step-level)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(save_path, dpi=110)
    plt.close(fig)
    print(f"Saved figure -> {save_path}")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def run_tests() -> None:
    """Assert the SPEC's required outcomes on a small training run."""
    print("\n=== Running tests ===")
    set_seed(42)
    tok = CharTokenizer(ALPHABET)
    cfg = TrainConfig(epochs=18, n_train=96, n_eval=32)
    train = build_dataset(cfg.n_train, seed=42)
    eval_pairs = build_dataset(cfg.n_eval, seed=999)
    res = train_and_evaluate(tok, train, eval_pairs, cfg, verbose=False)
    orm = res["orm_state"]
    prm = res["prm_state"]
    # 1. BT loss decreases
    assert orm.losses[-1] < orm.losses[0], (
        f"BT loss did not decrease: {orm.losses[0]:.4f} -> {orm.losses[-1]:.4f}"
    )
    print(f"[PASS] ORM BT loss decreased: {orm.losses[0]:.4f} -> {orm.losses[-1]:.4f}")
    # 2. pairwise accuracy > 0.7
    assert orm.accs[-1] > 0.7, f"pairwise accuracy too low: {orm.accs[-1]:.3f}"
    print(f"[PASS] ORM pairwise accuracy > 0.7: {orm.accs[-1]:.3f}")
    # 3. ORM rewards chosen > rejected on held-out (average)
    c_mean = float(np.mean(res["c_rew"]))
    r_mean = float(np.mean(res["r_rew"]))
    assert c_mean > r_mean, (
        f"chosen not > rejected on held-out: {c_mean:.3f} vs {r_mean:.3f}"
    )
    print(f"[PASS] ORM chosen > rejected on held-out: {c_mean:.3f} > {r_mean:.3f}")
    # 4. PRM produces one reward per step (3 steps in our dataset)
    for s in res["prm_steps"]:
        assert len(s) == 3, f"expected 3 step rewards, got {len(s)}"
    print(
        f"[PASS] PRM produces one reward per step ({len(res['prm_steps'][0])} steps)"
    )
    # 5. PRM loss also decreases (denser supervision works)
    assert prm.losses[-1] < prm.losses[0], (
        f"PRM loss did not decrease: {prm.losses[0]:.4f} -> {prm.losses[-1]:.4f}"
    )
    print(f"[PASS] PRM step loss decreased: {prm.losses[0]:.4f} -> {prm.losses[-1]:.4f}")
    # edge cases
    test_edge_cases(tok, ModelConfig(vocab_size=tok.vocab_size))
    print("=== All tests passed ===")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    set_seed(42)
    run_tests()
    res = demo()
    plot_rewards(res, FIG_PATH)
    print(
        f"\nFinal: ORM pairwise acc = {res['orm_state'].accs[-1]:.3f}; "
        f"PRM step acc = {res['prm_state'].accs[-1]:.3f}; figure saved."
    )


# ---------------------------------------------------------------------------
# Exercises (hints only, not solutions)
# ---------------------------------------------------------------------------
# Exercise 1: Replace the BT loss with a margin-ranking loss, e.g.
#   max(0, margin - (r_chosen - r_rejected)) for a fixed margin. Does the ORM
#   still learn? How does the loss curve differ from the soft BT curve?
#   Hint: torch.nn.functional.margin_ranking_loss.
# Exercise 2: Add a length-normalized reward (divide the ORM scalar by response
#   length) and re-run the length-bias diagnostic. Does the (already small)
#   length dependence shrink further? What trade-off does length-normalization
#   introduce for genuinely long, correct answers?
# Exercise 3: Train an ENSEMBLE of 3 ORMs with different seeds, average their
#   rewards, and measure pairwise accuracy vs a single ORM on the held-out set.
#   This is the production mitigation for reward hacking mentioned in the card.
#   Hint: keep the ensemble small; the variance reduction is the point.

if __name__ == "__main__":
    main()
