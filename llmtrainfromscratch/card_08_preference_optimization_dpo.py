"""Card 08 — Preference Optimization (DPO, ORPO, KTO, SimPO)

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5
----
Instead of training a separate reward model and then running an RL loop, you
show the model pairs (or single examples) of good and bad answers and tell it
directly: "make the good answer more likely than the bad one — but don't drift
too far from what you already know." DPO does this with a frozen reference
model; ORPO, KTO, and SimPO relax that requirement in different ways.

Abbreviations expanded
----------------------
- DPO   : Direct Preference Optimization — KL-regularized paired loss using a frozen reference policy.
- ORPO  : Odds Ratio Preference Optimization — reference-free; SFT loss on chosen + an odds-ratio penalty.
- KTO   : Kahneman-Tversky Optimization — unpaired desirable/undesirable labels with prospect-theory weighting.
- SimPO : Simple Preference Optimization — reference-free; length-normalized reward with a target margin.
- IPO   : Identity Preference Optimization — a DPO variant that regularizes the closed-form optimum (related algorithm).
- β     : Beta — the KL / preference-strength hyperparameter scaling the log-ratio reward.

Purpose / Outcome / Input dataset
---------------------------------
Purpose: align a language model to human preferences using one of four offline
objectives (DPO, ORPO, KTO, SimPO) compared side by side.
Outcome: a preference-aligned policy that assigns higher log-probability to
chosen answers than to rejected ones, with no reward model at inference time.
Input dataset: preference pairs (HH-RLHF, UltraFeedback) for DPO/ORPO/SimPO;
unpaired desirable/undesirable examples for KTO.

Assumptions
-----------
- Python 3.10+, CPU-only torch; runs in < 60 s, no network, no model downloads.
- Data is SYNTHETIC and toy-sized (8 preference pairs, char-level, fixed seed).
- A tiny 2-layer decoder-only Transformer is defined in this file as both the
  learnable policy and (for DPO/KTO) the frozen reference policy.

Source datasets
---------------
Real datasets referenced by the card: Anthropic HH-RLHF (human-preference
dialogue pairs, Apache-2.0, ~161k train pairs, schema {chosen, rejected} text)
and UltraFeedback (~64k preference pairs with numeric scores, ODC-BY).
The code below does NOT download them; it generates a small SYNTHETIC dataset
with a fixed seed: each pair has prompt "x:<c>", chosen answer "y:<c>" (echo the
prompt char), rejected answer "y:<d>" with d != c. Generation logic lives in
`make_preference_dataset`.

Expected outcomes
-----------------
- Every loss is finite and decreases over ~50 training steps.
- The frozen reference policy used by DPO/KTO has requires_grad=False and is
  byte-for-byte unchanged after training.
- After training, mean logp(chosen) > mean logp(rejected) for all four
  objectives (gap positive and larger than at init, within stochastic tolerance).

Required packages
-----------------
torch, numpy, matplotlib (plus the Python standard library only).
"""
from __future__ import annotations

import copy
import math
import os
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------- reproducibility
def set_seed(seed: int = 42) -> None:
    """Seed Python, numpy and torch (CPU) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- tokenizer
ALPHABET = "_x:yabcd"  # '_'=pad(0), then x, :, y, a, b, c, d  (vocab_size=8)


class CharTokenizer:
    """Minimal char-level tokenizer over a fixed alphabet (id 0 reserved = pad)."""

    def __init__(self, alphabet: str = ALPHABET) -> None:
        chars = list(alphabet)
        if len(set(chars)) != len(chars):
            raise ValueError("alphabet must have unique characters")
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}
        self.pad_id = 0

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("encode() expects str")
        missing = [c for c in text if c not in self.stoi]
        if missing:
            raise ValueError(f"chars not in alphabet: {sorted(set(missing))}")
        return [self.stoi[c] for c in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


# ---------------------------------------------------------------- dataclasses
class PreferenceObjective(Enum):
    """Switch between the four offline preference objectives."""
    DPO = "dpo"
    ORPO = "orpo"
    KTO = "kto"
    SIMPO = "simpo"


@dataclass
class PreferencePair:
    """One preference example: a shared prompt plus chosen & rejected responses.

    chosen = the correct answer (echo of the prompt char); rejected = a wrong
    answer (a different char). `*_ids` are pre-tokenized for speed.
    """
    prompt: str
    chosen: str
    rejected: str
    prompt_ids: list[int] = field(default_factory=list)
    chosen_ids: list[int] = field(default_factory=list)
    rejected_ids: list[int] = field(default_factory=list)


@dataclass
class TrainConfig:
    """Hyperparameters for one objective's training run."""
    objective: PreferenceObjective = PreferenceObjective.DPO
    steps: int = 100
    lr: float = 1e-3
    beta: float = 0.5      # KL / preference strength (DPO/ORPO/KTO/SimPO)
    gamma: float = 0.5     # SimPO target margin
    lam_d: float = 1.0     # KTO prospect weight for desirable examples
    lam_u: float = 2.25    # KTO prospect weight for undesirable (loss aversion)


# ---------------------------------------------------------------- model (from scratch)
class RMSNorm(nn.Module):
    """Root-mean-square layer norm (no bias, no mean subtraction)."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention built from plain linear layers."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.nh = n_heads
        self.hd = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.nh, self.hd)
        q, k, v = qkv.unbind(dim=2)          # each [B, T, nh, hd]
        q = q.transpose(1, 2)                # [B, nh, T, hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)   # [B, nh, T, T]
        causal = torch.triu(
            torch.full((T, T), float("-inf"), device=x.device), diagonal=1
        )
        att = att + causal
        att = F.softmax(att, dim=-1)
        y = att @ v                          # [B, nh, T, hd]
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.out(y)


class TransformerBlock(nn.Module):
    """Pre-norm residual block: RMSNorm -> attn -> add -> RMSNorm -> FFN -> add."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class TinyTransformer(nn.Module):
    """Tiny decoder-only Transformer (from scratch) used as policy & reference.

    2 layers, d_model=64, 4 heads, learned positional embeddings, RMSNorm,
    causal self-attention, no weight tying. Small enough to train on CPU.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        max_len: int = 32,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying: the output projection shares the token-embedding matrix.
        # This makes the "copy prompt char -> answer char" toy task trivially
        # expressible (attend to the prompt char; its own embedding scores it),
        # so a few gradient steps produce a clear chosen-vs-rejected gap.
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)
        x = self.tok_emb(ids) + self.pos_emb(pos)[None]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_f(x)
        return self.lm_head(x)


# ---------------------------------------------------------------- dataset & batching
def make_preference_dataset(
    tok: CharTokenizer, n: int = 8, seed: int = 42
) -> list[PreferencePair]:
    """Build a SYNTHETIC preference dataset with a fixed seed.

    Each pair: prompt "x:<c>", chosen "y:<c>" (echo c), rejected "y:<d>" where
    d is the next char in {a,b,c,d} (so d != c). Correct answer = chosen.
    """
    rng = random.Random(seed)
    chars = "abcd"
    pairs: list[PreferencePair] = []
    order = list(range(len(chars))) * (n // len(chars) + 1)
    rng.shuffle(order)
    for i in range(n):
        ci = order[i] % len(chars)
        di = (ci + 1) % len(chars)   # guaranteed different char
        c, d = chars[ci], chars[di]
        prompt, chosen, rejected = f"x:{c}", f"y:{c}", f"y:{d}"
        pairs.append(
            PreferencePair(
                prompt=prompt, chosen=chosen, rejected=rejected,
                prompt_ids=tok.encode(prompt),
                chosen_ids=tok.encode(chosen),
                rejected_ids=tok.encode(rejected),
            )
        )
    return pairs


def collate(
    tok: CharTokenizer, pairs: list[PreferencePair], key: str = "chosen"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a batch of (prompt + response) sequences with a response mask.

    key in {"chosen", "rejected"} selects which response to append.
    Returns:
      ids  : LongTensor [B, T] padded with tok.pad_id
      mask : FloatTensor [B, T], 1.0 at response-token positions (whose logp we
             score), 0.0 at prompt / pad positions.
    """
    if key not in ("chosen", "rejected"):
        raise ValueError("key must be 'chosen' or 'rejected'")
    seqs: list[list[int]] = []
    masks: list[list[int]] = []
    for p in pairs:
        resp = p.chosen_ids if key == "chosen" else p.rejected_ids
        full = p.prompt_ids + resp
        seqs.append(full)
        masks.append([0] * len(p.prompt_ids) + [1] * len(resp))
    T = max(len(s) for s in seqs)
    B = len(seqs)
    ids = torch.full((B, T), tok.pad_id, dtype=torch.long)
    rmask = torch.zeros((B, T), dtype=torch.float)
    for i, (s, m) in enumerate(zip(seqs, masks)):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        rmask[i, : len(m)] = torch.tensor(m, dtype=torch.float)
    return ids, rmask


def make_ref(policy: TinyTransformer) -> TinyTransformer:
    """Deep-copy a policy into a FROZEN reference (requires_grad=False, eval)."""
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()
    return ref


# ---------------------------------------------------------------- per-sequence log-prob
def seq_logp_mean(
    model: TinyTransformer, ids: torch.Tensor, response_mask: torch.Tensor
) -> torch.Tensor:
    """Length-normalized per-sequence log-prob over response tokens.

    ids: [B, T] full sequence (prompt + response, padded). The model predicts
         token t from the prefix ending at t-1, so we shift by one.
    response_mask: [B, T], 1.0 at the response target positions.
    Returns: [B] mean per-token log-prob (a length-normalized scalar per seq).

    We use the MEAN (not the SUM) so that ORPO's odds ratio, SimPO's length
    normalization and the β scale of all four losses stay well-behaved for the
    toy model. This is a standard simplification documented here.
    """
    if ids.dim() != 2 or response_mask.dim() != 2:
        raise ValueError("ids and response_mask must be 2-D [B, T]")
    if ids.shape != response_mask.shape:
        raise ValueError("ids and response_mask shape mismatch")
    logits = model(ids[:, :-1])                                  # [B, T-1, V]
    logp = F.log_softmax(logits, dim=-1)
    targets = ids[:, 1:]                                         # [B, T-1]
    tok_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, T-1]
    mask = response_mask[:, 1:].to(tok_logp.dtype)               # [B, T-1]
    denom = mask.sum(-1).clamp(min=1.0)
    return (tok_logp * mask).sum(-1) / denom


# ---------------------------------------------------------------- shared loss helpers
def log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(1 - exp(x)) for x <= 0 (x = log-prob).

    Uses log(-expm1(x)) for x > -ln2 and log1p(-exp(x)) otherwise, the standard
    Machler-Maechler-Statzinger branch. exp(x) is a probability in (0,1). We
    clamp x just below 0 so a near-perfect prediction (logp -> 0) cannot drive
    the odds-ratio gradient to infinity.
    """
    x = x.clamp(max=-1e-7)
    return torch.where(
        x > -0.6931471805599453,
        torch.log(-torch.expm1(x)),
        torch.log1p(-torch.exp(x)),
    )


def _validate(name: str, tensors: tuple[torch.Tensor, ...], beta: Optional[float]) -> None:
    """Shared input checks: type, finiteness, non-empty, equal shapes, beta>0."""
    shapes: set[tuple[int, ...]] = set()
    for i, t in enumerate(tensors):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name}: arg {i} must be torch.Tensor, got {type(t).__name__}")
        if t.numel() == 0:
            raise ValueError(f"{name}: empty batch (tensor {i} has 0 elements)")
        if not torch.isfinite(t).all():
            raise ValueError(f"{name}: non-finite values in tensor {i}")
        shapes.add(tuple(t.shape))
    if len(shapes) > 1:
        raise ValueError(f"{name}: shape mismatch across inputs: {shapes}")
    if beta is not None and not (beta > 0):
        raise ValueError(f"{name}: beta must be > 0, got {beta}")


# ---------------------------------------------------------------- the four losses
def loss_dpo(
    pi_c: torch.Tensor,
    ref_c: torch.Tensor,
    pi_r: torch.Tensor,
    ref_r: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """DPO loss (needs a frozen reference policy).

    L = -log σ( β · [ (π(c) - π_ref(c)) - (π(r) - π_ref(r)) ] )
    Minimizing increases π(c) and decreases π(r) relative to the frozen ref.
    `-log σ(x) = softplus(-x)` is used for numerical stability.
    """
    _validate("loss_dpo", (pi_c, ref_c, pi_r, ref_r), beta)
    logits = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    return F.softplus(-logits).mean()


def loss_orpo(
    pi_c: torch.Tensor, pi_r: torch.Tensor, beta: float = 1.0
) -> torch.Tensor:
    """ORPO loss (reference-free): SFT loss on chosen + β · odds-ratio penalty.

    L = -mean(π_c) + β · mean[ -log σ( log_odds(c) - log_odds(r) ) ]
    where log_odds(x) = x - log(1 - exp(x))   (x = mean per-token log-prob).
    SFT pulls π_c up (maximize chosen likelihood); the odds-ratio penalty pushes
    chosen odds above rejected odds. Reference-free.
    """
    _validate("loss_orpo", (pi_c, pi_r), beta)
    sft = -pi_c.mean()
    log_odds_c = pi_c - log1mexp(pi_c)
    log_odds_r = pi_r - log1mexp(pi_r)
    penalty = F.softplus(-(log_odds_c - log_odds_r)).mean()
    return sft + beta * penalty


def loss_kto(
    r_desirable: torch.Tensor,
    r_undesirable: torch.Tensor,
    beta: float = 0.5,
    lam_d: float = 1.0,
    lam_u: float = 2.25,
    z_ref: Optional[float] = None,
) -> torch.Tensor:
    """KTO loss (unpaired, prospect-theory weighted desirable/undesirable).

    r_desirable / r_undesirable: per-example implicit rewards (π - π_ref) for
    desirable and undesirable examples respectively (NOT paired).
    z_ref: KL reference point (default 0.0 = the initial KL, since π=π_ref at
           start; production KTO tracks this with an EMA).
    L = λ_d · mean[-log σ(β(r_d - z_ref))]
        + λ_u · mean[-log σ(β(z_ref - r_u))]
    λ_u > λ_d encodes Kahneman-Tversky loss aversion.
    """
    _validate("loss_kto", (r_desirable, r_undesirable), beta)
    if z_ref is None:
        z_ref = 0.0
    z = float(z_ref)
    loss_d = lam_d * F.softplus(beta * (z - r_desirable)).mean()
    loss_u = lam_u * F.softplus(beta * (r_undesirable - z)).mean()
    return loss_d + loss_u


def loss_simpo(
    pi_c: torch.Tensor, pi_r: torch.Tensor, beta: float = 2.0, gamma: float = 0.5
) -> torch.Tensor:
    """SimPO loss (reference-free): length-normalized reward + target margin γ.

    π is already length-normalized (mean per-token log-prob), so the reward is
    just π itself.
    L = -log σ( β · (π_c - π_r) - γ )
    The margin γ forces a target separation before the loss saturates to 0;
    there is no reference model and no explicit KL term.
    """
    _validate("loss_simpo", (pi_c, pi_r), beta)
    logits = beta * (pi_c - pi_r) - gamma
    return F.softplus(-logits).mean()


# ---------------------------------------------------------------- training loop
def objective_needs_ref(obj: PreferenceObjective) -> bool:
    """DPO and KTO use a frozen reference policy; ORPO and SimPO do not."""
    return obj in (PreferenceObjective.DPO, PreferenceObjective.KTO)


def default_cfg(obj: PreferenceObjective) -> TrainConfig:
    """Sensible per-objective hyperparameters (β, γ, λ) for the toy run."""
    base = dict(objective=obj, steps=100, lr=1e-3)
    if obj is PreferenceObjective.DPO:
        return TrainConfig(**base, beta=0.5)
    if obj is PreferenceObjective.ORPO:
        return TrainConfig(**base, beta=1.0)
    if obj is PreferenceObjective.KTO:
        return TrainConfig(**base, beta=0.5, lam_d=1.0, lam_u=2.25)
    return TrainConfig(**base, beta=2.0, gamma=0.5)


def train_objective(
    policy: TinyTransformer,
    ref: Optional[TinyTransformer],
    pairs: list[PreferencePair],
    tok: CharTokenizer,
    cfg: TrainConfig,
) -> tuple[list[float], list[float]]:
    """Train `policy` with one objective for cfg.steps and track loss + gap.

    gap = mean π(chosen) - mean π(rejected) under the current policy. It should
    start near 0 and grow positive. Returns (per-step losses, per-step gaps).
    """
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr)
    losses: list[float] = []
    gaps: list[float] = []
    ids_c, mask_c = collate(tok, pairs, "chosen")
    ids_r, mask_r = collate(tok, pairs, "rejected")
    for _ in range(cfg.steps):
        pi_c = seq_logp_mean(policy, ids_c, mask_c)   # grad flows here
        pi_r = seq_logp_mean(policy, ids_r, mask_r)
        obj = cfg.objective
        if obj is PreferenceObjective.DPO:
            with torch.no_grad():
                ref_c = seq_logp_mean(ref, ids_c, mask_c)
                ref_r = seq_logp_mean(ref, ids_r, mask_r)
            loss = loss_dpo(pi_c, ref_c, pi_r, ref_r, beta=cfg.beta)
        elif obj is PreferenceObjective.ORPO:
            loss = loss_orpo(pi_c, pi_r, beta=cfg.beta)
        elif obj is PreferenceObjective.KTO:
            with torch.no_grad():
                ref_c = seq_logp_mean(ref, ids_c, mask_c)
                ref_r = seq_logp_mean(ref, ids_r, mask_r)
            # KTO is unpaired: treat chosen seqs as desirable, rejected as undesirable.
            r_d, r_u = pi_c - ref_c, pi_r - ref_r
            loss = loss_kto(r_d, r_u, beta=cfg.beta, lam_d=cfg.lam_d, lam_u=cfg.lam_u, z_ref=0.0)
        else:  # SimPO
            loss = loss_simpo(pi_c, pi_r, beta=cfg.beta, gamma=cfg.gamma)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        with torch.no_grad():
            gaps.append(float((pi_c.mean() - pi_r.mean()).item()))
    return losses, gaps


# ---------------------------------------------------------------- visualization
def plot_results(
    results: dict[PreferenceObjective, tuple[list[float], list[float]]],
    save_path: str,
) -> None:
    """One figure with two panels: training loss curves + final gap bar chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    objs = [
        PreferenceObjective.DPO, PreferenceObjective.ORPO,
        PreferenceObjective.KTO, PreferenceObjective.SIMPO,
    ]
    colors = {"DPO": "tab:blue", "ORPO": "tab:orange", "KTO": "tab:green", "SIMPO": "tab:red"}
    for obj in objs:
        losses, _ = results[obj]
        ax1.plot(range(len(losses)), losses, label=obj.name, color=colors[obj.name], lw=1.6)
    ax1.set_xlabel("training step")
    ax1.set_ylabel("loss")
    ax1.set_title("Per-objective training loss")
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    names = [o.name for o in objs]
    init_gaps = [results[o][1][0] for o in objs]
    final_gaps = [results[o][1][-1] for o in objs]
    x = np.arange(len(names))
    w = 0.36
    ax2.bar(x - w / 2, init_gaps, w, label="init gap", color="lightgray", edgecolor="black")
    ax2.bar(x + w / 2, final_gaps, w, label="final gap", color=[colors[n] for n in names], edgecolor="black")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("mean logp(chosen) − mean logp(rejected)")
    ax2.set_title("Chosen-vs-rejected log-prob gap")
    ax2.axhline(0, color="black", linewidth=0.6)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- edge cases
def test_edge_cases() -> None:
    """Exercise bad inputs: empty, non-tensor, NaN, shape mismatch, beta<=0."""
    z = torch.zeros(3)
    # empty batch
    try:
        loss_dpo(torch.zeros(0), torch.zeros(0), torch.zeros(0), torch.zeros(0))
        raise AssertionError("empty batch should raise")
    except (ValueError, TypeError):
        pass
    # non-tensor input
    try:
        loss_dpo(1.0, z, z, z)
        raise AssertionError("non-tensor should raise")
    except (ValueError, TypeError):
        pass
    # NaN input
    try:
        loss_dpo(torch.tensor([float("nan")]), torch.zeros(1), torch.zeros(1), torch.zeros(1))
        raise AssertionError("NaN should raise")
    except ValueError:
        pass
    # shape mismatch
    try:
        loss_dpo(torch.zeros(3), torch.zeros(2), torch.zeros(3), torch.zeros(3))
        raise AssertionError("shape mismatch should raise")
    except (ValueError, RuntimeError):
        pass
    # beta <= 0
    try:
        loss_dpo(z, z, z, z, beta=0.0)
        raise AssertionError("beta<=0 should raise")
    except ValueError:
        pass
    # SimPO gamma may be 0 or negative (margin is a free real) -> must NOT raise
    g = loss_simpo(z, z, beta=1.0, gamma=-1.0)
    assert torch.isfinite(g).item(), "SimPO with negative gamma should be finite"
    # log1mexp stability across the range of mean-logp values
    xs = torch.tensor([-3.0, -2.0, -1.0, -0.5, -0.01])
    assert torch.isfinite(log1mexp(xs)).all(), "log1mexp must stay finite"
    print("[PASS] edge cases: empty / non-tensor / NaN / shape mismatch / beta<=0 / log1mexp")


# ---------------------------------------------------------------- tests
def run_tests() -> None:
    """Assert: losses finite & decreasing, ref frozen & unchanged, gap positive."""
    set_seed(42)
    tok = CharTokenizer(ALPHABET)
    pairs = make_preference_dataset(tok, n=8, seed=42)
    print("Running tests...")

    # 1. all loss functions finite on a real batch
    pol = TinyTransformer(tok.vocab_size)
    ref = make_ref(pol)
    ids_c, m_c = collate(tok, pairs, "chosen")
    ids_r, m_r = collate(tok, pairs, "rejected")
    pi_c = seq_logp_mean(pol, ids_c, m_c)
    pi_r = seq_logp_mean(pol, ids_r, m_r)
    with torch.no_grad():
        ref_c = seq_logp_mean(ref, ids_c, m_c)
        ref_r = seq_logp_mean(ref, ids_r, m_r)
    ld = loss_dpo(pi_c, ref_c, pi_r, ref_r)
    lo = loss_orpo(pi_c, pi_r)
    lk = loss_kto(pi_c - ref_c, pi_r - ref_r)
    ls = loss_simpo(pi_c, pi_r)
    for name, val in (("DPO", ld), ("ORPO", lo), ("KTO", lk), ("SimPO", ls)):
        assert torch.isfinite(val).item(), f"{name} loss not finite"
    print(f"[PASS] all four losses finite on real batch: "
          f"DPO={ld:.3f} ORPO={lo:.3f} KTO={lk:.3f} SimPO={ls:.3f}")

    # 2. reference policy is frozen
    assert all(not p.requires_grad for p in ref.parameters()), "ref params require grad"
    print("[PASS] reference policy is frozen (requires_grad=False on every param)")

    # 3. per-sequence log-prob shape
    assert tuple(pi_c.shape) == (len(pairs),), f"expected shape [{len(pairs)}], got {tuple(pi_c.shape)}"
    print(f"[PASS] per-sequence log-prob shape [{len(pairs)}]")

    # 4. per-objective: loss decreases, gap positive & growing, loss finite
    summary: dict[str, tuple[float, float, float, float]] = {}
    for obj in PreferenceObjective:
        set_seed(123)
        p2 = TinyTransformer(tok.vocab_size)
        r2 = make_ref(p2) if objective_needs_ref(obj) else None
        cfg = default_cfg(obj)
        losses, gaps = train_objective(p2, r2, pairs, tok, cfg)
        assert math.isfinite(losses[0]) and math.isfinite(losses[-1]), f"{obj.name} loss non-finite"
        first5 = float(np.mean(losses[:5]))
        last5 = float(np.mean(losses[-5:]))
        assert last5 < first5, f"{obj.name} loss did not decrease ({first5:.3f} -> {last5:.3f})"
        early_gap = float(np.mean(gaps[:5]))
        late_gap = float(np.mean(gaps[-5:]))
        assert late_gap > 0, f"{obj.name} late gap not positive: {late_gap:.3f}"
        assert late_gap > early_gap, (
            f"{obj.name} gap did not grow: {early_gap:.3f} -> {late_gap:.3f}")
        summary[obj.name] = (losses[0], losses[-1], gaps[0], gaps[-1])
        print(f"[PASS] {obj.name}: loss {losses[0]:.3f}->{losses[-1]:.3f} "
              f"(avg5 {first5:.3f}->{last5:.3f}), gap {gaps[0]:.3f}->{gaps[-1]:.3f}")

    # 5. DPO must not mutate the frozen reference
    set_seed(123)
    p3 = TinyTransformer(tok.vocab_size)
    r3 = make_ref(p3)
    before = [p.detach().clone() for p in r3.parameters()]
    train_objective(p3, r3, pairs, tok, default_cfg(PreferenceObjective.DPO))
    after = [p.detach().clone() for p in r3.parameters()]
    assert all(torch.equal(b, a) for b, a in zip(before, after)), "DPO mutated the reference policy"
    print("[PASS] DPO left the frozen reference policy byte-for-byte unchanged")

    test_edge_cases()
    print("\nEXPECTED vs ACTUAL summary:")
    print(f"  {'objective':8s} {'loss0':>8s} {'lossN':>8s} {'gap0':>8s} {'gapN':>8s}")
    for name, (l0, lN, g0, gN) in summary.items():
        print(f"  {name:8s} {l0:8.3f} {lN:8.3f} {g0:8.3f} {gN:8.3f}")
    print("All tests passed.")


# ---------------------------------------------------------------- happy-path demo
def demo() -> dict[PreferenceObjective, tuple[list[float], list[float]]]:
    """Run all four objectives end-to-end on synthetic data, narrate results."""
    set_seed(42)
    tok = CharTokenizer(ALPHABET)
    pairs = make_preference_dataset(tok, n=8, seed=42)
    print("\n=== Demo: synthetic preference pairs (chosen = echo, rejected = wrong) ===")
    for p in pairs[:3]:
        print(f"  prompt={p.prompt!r:7s}  chosen={p.chosen!r:7s}  rejected={p.rejected!r:7s}")
    print(f"  ... ({len(pairs)} pairs total)")

    results: dict[PreferenceObjective, tuple[list[float], list[float]]] = {}
    print("\n=== Training each objective (100 steps, full-batch, lr=1e-3) ===")
    for obj in PreferenceObjective:
        set_seed(123)  # reset policy init for a fair side-by-side comparison
        policy = TinyTransformer(tok.vocab_size)
        ref = make_ref(policy) if objective_needs_ref(obj) else None
        cfg = default_cfg(obj)
        losses, gaps = train_objective(policy, ref, pairs, tok, cfg)
        results[obj] = (losses, gaps)
        tag = "ref" if objective_needs_ref(obj) else "no-ref"
        print(f"  {obj.name:5s} ({tag:6s}): loss {losses[0]:.3f} -> {losses[-1]:.3f}, "
              f"gap {gaps[0]:+.3f} -> {gaps[-1]:+.3f}")
    best = max(results, key=lambda o: results[o][1][-1])
    print(f"\nLargest final chosen-rejected gap: {best.name} "
          f"(gap={results[best][1][-1]:+.3f})")
    return results


# ---------------------------------------------------------------- exercises
# Exercises (hints only, not solutions):
# 1. Sweep β for DPO in {0.05, 0.1, 0.5, 1.0}; plot final gap vs β. What happens
#    to the chosen-rejected gap and to KL(π||π_ref) at the extremes? (Hint: track
#    mean(π-π_ref) as a cheap KL proxy.)
# 2. Replace the fixed z_ref=0 in KTO with an EMA of mean(r_undesirable) over
#    steps (momentum ~0.99, detached). Does the undesirable loss still decrease?
#    Why might a lagging reference point be important?
# 3. Make the SimPO margin γ adaptive: γ = γ0 + α·response_length. Does
#    length-normalization alone neutralize length bias, or does the margin also
#    matter? (Hint: compare gap on long vs short responses.)


# ---------------------------------------------------------------- entry point
def main() -> None:
    set_seed(42)
    run_tests()
    results = demo()
    here = os.path.dirname(os.path.abspath(__file__))
    fig_path = os.path.join(here, "figures", "card_08_preference_optimization.png")
    plot_results(results, fig_path)
    print(f"\nFigure saved -> {fig_path}")
    print("Card 08 done: DPO, ORPO, KTO, SimPO trained from scratch; "
          "all losses decrease and chosen > rejected.")


if __name__ == "__main__":
    main()
