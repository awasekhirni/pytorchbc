"""Card 10 — Proximal Policy Optimization (PPO)

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5:
  You let the model generate answers to prompts, score each answer with a judge
  (a reward model or verifier), and nudge the model to produce more high-scoring
  answers — while a leash (the KL penalty to a frozen reference policy) stops it
  from drifting too far from its original style. Like a student writing essays:
  the teacher scores them, the student writes more like the best ones, but must
  keep their own voice.

Abbreviations expanded:
  PPO   — Proximal Policy Optimization: clipped-surrogate policy-gradient method.
  GAE   — Generalized Advantage Estimation: discounted TD(lambda) advantage estimate.
  KL    — Kullback-Leibler divergence: penalty measuring policy drift from reference.
  β     — beta: coefficient scaling the KL penalty against the frozen reference.
  ε     — epsilon: PPO clip range bounding the policy update ratio.
  γ     — gamma: discount factor for future rewards inside GAE.
  λ     — lambda: bias/variance trade-off in GAE (TD(lambda)).
  RLHF  — Reinforcement Learning from Human Feedback: aligning LLMs via RM + PPO.

Purpose / Outcome / Input dataset:
  Optimize a policy against a reward model/verifier using the classic RLHF loop:
  generate rollouts, score them, compute GAE, update with clipped surrogate + KL
  penalty. Outcome: a PPO-trained policy with higher held-out reward and bounded
  KL from the reference. Input: RL prompts (GSM8K / arithmetic warm-up) and a
  trained reward model from Step 7.

Assumptions:
  Python 3.10+, CPU-only torch, ~60 s runtime. Data is SYNTHETIC and toy-sized
  (single-digit arithmetic), no network or model downloads. A brief SFT warm-up
  initialises the policy (card step 1: "init from SFT"); a frozen deepcopy is the
  reference. The "reward model" is a deterministic arithmetic verifier (a valid
  choice per the card's "tiny reward model or deterministic verifier").

Source datasets:
  Real card datasets: GSM8K (grade-school math, ~8.5K problems, MIT license;
  schema: question -> answer) used as RL prompts, plus a trained reward model
  from Step 7. This module uses a SYNTHETIC arithmetic corpus generated with a
  fixed seed (single-digit + and * problems, zero-padded 2-digit answers),
  produced by make_prompts() in-code.

Expected outcomes:
  Reward trends upward (or stays non-collapsed) across PPO iterations; KL stays
  finite and bounded (< ~5 nats) by the beta penalty; advantage shapes match the
  value/log-prob shapes; PPO loss is finite; the reference policy never changes.
  Figure saved to figures/card_10_ppo.png next to this file.

Required packages:
  torch numpy matplotlib (Python stdlib only otherwise).
"""
from __future__ import annotations

import copy
import math
import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# Path to the figures dir, relative to THIS file (per SPEC).
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42) -> None:
    """Seed Python, numpy and torch (CPU) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- #
# Dataclasses (config / hyperparams / batch)
# --------------------------------------------------------------------------- #
@dataclass
class TransformerConfig:
    """Tiny decoder-only Transformer (actor-critic) configuration."""

    vocab_size: int = 17
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    max_len: int = 16
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.max_len < 1:
            raise ValueError("max_len >= 1")
        if self.vocab_size < 2:
            raise ValueError("vocab_size >= 2")


@dataclass
class PPOConfig:
    """PPO / GAE hyperparameters (the card's key_hyperparameters)."""

    gamma: float = 0.99          # γ discount
    lam: float = 0.95            # λ GAE bias/variance
    clip_eps: float = 0.2        # ε PPO clip range
    beta: float = 0.02           # β KL penalty coefficient vs frozen reference
    kl_reward_coef: float = 0.0  # optional per-token KL penalty inside GAE reward
    lr: float = 1e-3
    ppo_epochs: int = 4          # PPO update epochs per rollout batch
    rollout_batch_size: int = 64
    response_len: int = 2
    prompt_len: int = 4
    ppo_iters: int = 20          # outer PPO iterations
    vf_coef: float = 0.5         # value-loss coefficient
    ent_coef: float = 0.005      # entropy bonus coefficient
    sft_steps: int = 50          # supervised warm-up steps ("init from SFT")
    grad_clip: float = 0.5

    def __post_init__(self) -> None:
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError("gamma must be in [0, 1]")
        if not (0.0 <= self.lam <= 1.0):
            raise ValueError("lam must be in [0, 1]")
        if self.clip_eps <= 0:
            raise ValueError("clip_eps must be > 0")
        if self.beta < 0:
            raise ValueError("beta must be >= 0")
        if self.ppo_epochs < 1:
            raise ValueError("ppo_epochs >= 1")
        if self.response_len < 1:
            raise ValueError("response_len >= 1")


@dataclass
class RolloutBatch:
    """Everything needed to run PPO updates for one rollout batch."""

    prompt_tokens: torch.Tensor      # [B, L_p]
    response_tokens: torch.Tensor    # [B, L_r]
    old_log_probs: torch.Tensor      # [B, L_r]  (from the rollout policy)
    mask: torch.Tensor               # [B, L_r]  1 = real response token
    rewards: torch.Tensor            # [B]       outcome reward per sample
    advantages: torch.Tensor         # [B, L_r]  GAE
    returns: torch.Tensor            # [B, L_r]  advantages + values
    values: torch.Tensor             # [B, L_r]  baseline V(s_t) at rollout


# --------------------------------------------------------------------------- #
# Char-level tokenizer
# --------------------------------------------------------------------------- #
class CharTokenizer:
    """Tiny char-level tokenizer with <PAD> and <BOS> special tokens."""

    SPECIAL: List[str] = ["<PAD>", "<BOS>"]
    CHARS: str = "0123456789+-*= "  # digits, operators, '=', space

    def __init__(self) -> None:
        self.tokens: List[str] = self.SPECIAL + list(self.CHARS)
        self.stoi = {t: i for i, t in enumerate(self.tokens)}
        self.itos = {i: t for i, t in enumerate(self.tokens)}
        self.pad_id = self.stoi["<PAD>"]
        self.bos_id = self.stoi["<BOS>"]
        self.vocab_size = len(self.tokens)

    def encode(self, s: str) -> List[int]:
        if not isinstance(s, str):
            raise TypeError(f"encode expects str, got {type(s).__name__}")
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids) -> str:
        return "".join(
            self.itos[int(i)] for i in ids if int(i) not in (self.pad_id, self.bos_id)
        )


# --------------------------------------------------------------------------- #
# Decoder-only Transformer policy (defined IN this file, from scratch)
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    """RMSNorm (no bias, no mean subtraction)."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (no KV cache, fine for tiny seqs)."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.h = cfg.n_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.h, self.dh)
        q, k, v = qkv.unbind(2)                       # each [B, T, h, dh]
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).reshape(B, T, C)
        return self.o(y)


class Block(nn.Module):
    """Pre-norm Transformer block: attn residual + MLP residual."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.n2 = RMSNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model * 2),
            nn.GELU(),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return x


class TransformerPolicy(nn.Module):
    """Decoder-only Transformer with a policy head (logits) and a value head."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.value_head = nn.Linear(cfg.d_model, 1)

    def forward(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        logits = self.lm_head(x)                  # [B, T, V]
        values = self.value_head(x).squeeze(-1)   # [B, T]
        return logits, values


# --------------------------------------------------------------------------- #
# Data generation (synthetic arithmetic warm-up corpus)
# --------------------------------------------------------------------------- #
def make_prompts(n: int, seed: int = 0) -> Tuple[List[str], List[int]]:
    """Generate n synthetic single-digit arithmetic prompts + integer answers."""
    rng = random.Random(seed)
    prompts: List[str] = []
    answers: List[int] = []
    for _ in range(n):
        a = rng.randint(0, 9)
        b = rng.randint(0, 9)
        op = rng.choice(["+", "*"])
        ans = a + b if op == "+" else a * b
        prompts.append(f"{a}{op}{b}=")  # always length 4
        answers.append(ans)
    return prompts, answers


def encode_prompts(prompts_str: List[str], tok: CharTokenizer) -> torch.Tensor:
    """Encode a batch of prompts to a right-padded [B, L_p] long tensor."""
    rows: List[List[int]] = []
    for p in prompts_str:
        if not isinstance(p, str) or len(p) == 0:
            raise ValueError(f"prompt must be non-empty str, got {p!r}")
        rows.append(tok.encode(p))
    widths = {len(r) for r in rows}
    if len(widths) > 1:
        w = max(widths)
        rows = [r + [tok.pad_id] * (w - len(r)) for r in rows]
    return torch.tensor(rows, dtype=torch.long)


def encode_responses(responses_str: List[str], tok: CharTokenizer) -> torch.Tensor:
    """Encode a batch of responses to a right-padded [B, L_r] long tensor."""
    rows: List[List[int]] = []
    for r in responses_str:
        if not isinstance(r, str):
            raise TypeError("response must be str")
        rows.append(tok.encode(r))
    widths = {len(r) for r in rows}
    if len(widths) > 1:
        w = max(widths)
        rows = [r + [tok.pad_id] * (w - len(r)) for r in rows]
    return torch.tensor(rows, dtype=torch.long)


# --------------------------------------------------------------------------- #
# Deterministic verifier (reward model substitute, per the card)
# --------------------------------------------------------------------------- #
def compute_rewards(
    prompt_strs: List[str], response_strs: List[str], answers: List[int]
) -> torch.Tensor:
    """Deterministic verifier: +1 exact zero-padded match, else graded partial credit.

    Reward range is [0, 1]; dense positional credit gives PPO a climbable signal
    even when the policy is only partly correct.
    """
    out: List[float] = []
    for ans, resp in zip(answers, response_strs):
        target = f"{ans:02d}"              # zero-padded 2-digit answer
        resp = resp.strip()
        if resp == target:
            out.append(1.0)
        else:
            match = sum(
                1 for i, c in enumerate(target) if i < len(resp) and resp[i] == c
            )
            out.append(0.5 * match / len(target))
    return torch.tensor(out, dtype=torch.float32)


@torch.no_grad()
def expected_reward(
    policy: TransformerPolicy, prompt_tokens: torch.Tensor,
    answers: List[int], tok: CharTokenizer,
) -> torch.Tensor:
    """Expected exact-match reward = mean P(policy emits the correct answer).

    Smooth and deterministic (no sampling noise), so it cleanly reflects policy
    improvement across PPO iterations. Computed from two teacher-forced forwards:
    P_exact = P(r1 = tens digit) * P(r2 = ones digit | r1 = tens digit). This is
    the expectation of the exact-match verifier reward under the policy, i.e. the
    card's "Task accuracy (exact-match)" benchmark.
    """
    policy.eval()
    B, L_p = prompt_tokens.shape
    dev = prompt_tokens.device
    bos = torch.full((B, 1), tok.bos_id, dtype=torch.long, device=dev)
    seq1 = torch.cat([bos, prompt_tokens], dim=1)            # [B, 1+L_p]
    logits1, _ = policy(seq1)
    p1 = F.softmax(logits1[:, -1, :], dim=-1)                # P(r1 = ·)
    c1 = torch.tensor([tok.stoi[str(a // 10)] for a in answers], dtype=torch.long, device=dev)
    P1 = p1.gather(1, c1.unsqueeze(1)).squeeze(1)
    seq2 = torch.cat([bos, prompt_tokens, c1.unsqueeze(1)], dim=1)   # teacher-force r1
    logits2, _ = policy(seq2)
    p2 = F.softmax(logits2[:, -1, :], dim=-1)                # P(r2 = · | r1 = c1)
    c2 = torch.tensor([tok.stoi[str(a % 10)] for a in answers], dtype=torch.long, device=dev)
    P2 = p2.gather(1, c2.unsqueeze(1)).squeeze(1)
    return (P1 * P2).mean()


# --------------------------------------------------------------------------- #
# Rollout + log-prob helpers
# --------------------------------------------------------------------------- #
def _full_seq(prompt_tokens: torch.Tensor, response_tokens: torch.Tensor,
              tok: CharTokenizer) -> torch.Tensor:
    """Prepend <BOS> to (prompt, response) -> [B, 1+L_p+L_r]."""
    B = prompt_tokens.size(0)
    bos = torch.full((B, 1), tok.bos_id, dtype=torch.long, device=prompt_tokens.device)
    return torch.cat([bos, prompt_tokens, response_tokens], dim=1)


def policy_log_probs_and_values(
    policy: TransformerPolicy, prompt_tokens: torch.Tensor,
    response_tokens: torch.Tensor, tok: CharTokenizer
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute response-token log-probs, values and selected logits (with grad).

    The token at full-seq index (1+L_p+i) is predicted by logits at index L_p+i,
    so the response block starts at logits index L_p. (BOS occupies index 0 and
    the prompt occupies 1..L_p, so the '=' token at index L_p predicts r_1.)
    """
    L_p = prompt_tokens.size(1)
    L_r = response_tokens.size(1)
    seq = _full_seq(prompt_tokens, response_tokens, tok)
    logits, values = policy(seq)                       # [B, T, V], [B, T]
    sel_logits = logits[:, L_p:L_p + L_r, :]           # [B, L_r, V]
    sel_values = values[:, L_p:L_p + L_r]              # [B, L_r]
    log_probs = (
        F.log_softmax(sel_logits, dim=-1)
        .gather(2, response_tokens.unsqueeze(-1))
        .squeeze(-1)
    )                                                  # [B, L_r]
    return log_probs, sel_values, sel_logits


@torch.no_grad()
def generate_rollouts(
    policy: TransformerPolicy, prompt_tokens: torch.Tensor,
    cfg: PPOConfig, tok: CharTokenizer, sample: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Autoregressively produce `response_len` tokens per prompt.

    sample=True -> stochastic sampling (for training rollouts); sample=False ->
    greedy argmax (for low-noise held-out evaluation). Returns response_tokens
    [B, L_r], old_log_probs [B, L_r] (under the rollout policy, detached) and a
    mask [B, L_r] (all ones for fixed-length responses).
    """
    policy.eval()
    B, L_p = prompt_tokens.shape
    L_r = cfg.response_len
    dev = prompt_tokens.device
    seq = _full_seq(prompt_tokens, torch.empty(B, 0, dtype=torch.long, device=dev), tok)
    response = torch.zeros(B, L_r, dtype=torch.long, device=dev)
    log_probs = torch.zeros(B, L_r, device=dev)
    for t in range(L_r):
        logits, _ = policy(seq)                          # [B, T, V]
        next_logits = logits[:, -1, :]                   # predict next token
        logp = F.log_softmax(next_logits, dim=-1)
        if sample:
            dist = torch.distributions.Categorical(logits=next_logits)
            a = dist.sample()                            # [B]
        else:
            a = logp.argmax(dim=-1)                      # greedy decode
        response[:, t] = a
        log_probs[:, t] = logp.gather(1, a.unsqueeze(1)).squeeze(1)
        seq = torch.cat([seq, a.unsqueeze(1)], dim=1)
    mask = torch.ones_like(response, dtype=torch.float)
    return response, log_probs, mask


@torch.no_grad()
def ref_log_full(
    ref_policy: TransformerPolicy, prompt_tokens: torch.Tensor,
    response_tokens: torch.Tensor, tok: CharTokenizer
) -> torch.Tensor:
    """Frozen reference's full log-softmax at response positions -> [B, L_r, V]."""
    _, _, sel_logits = policy_log_probs_and_values(
        ref_policy, prompt_tokens, response_tokens, tok
    )
    return F.log_softmax(sel_logits, dim=-1)


# --------------------------------------------------------------------------- #
# GAE (Generalized Advantage Estimation)
# --------------------------------------------------------------------------- #
def compute_gae(
    rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor,
    gamma: float, lam: float,
    kl_per_tok: torch.Tensor | None = None, kl_coef: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GAE(γ, λ) over per-token rewards.

    Per-token reward = outcome reward broadcast across the effective response
    length (so total magnitude equals the outcome), plus an OPTIONAL per-token
    KL penalty (the card's "optional KL per-token penalty"). Masks handle
    variable-length responses; here masks are all ones.
    """
    B, L_r = values.shape
    eff_len = mask.sum(1).clamp(min=1)                         # [B]
    token_reward = (rewards.unsqueeze(1) / eff_len.unsqueeze(1)) * mask  # [B, L_r]
    if kl_per_tok is not None and kl_coef != 0.0:
        token_reward = token_reward - kl_coef * kl_per_tok
    advantages = torch.zeros_like(values)
    last_gae = torch.zeros(B, device=values.device)
    for t in reversed(range(L_r)):
        if t + 1 < L_r:
            next_value = values[:, t + 1]
            next_mask = mask[:, t + 1]                         # continue only if valid
        else:
            next_value = torch.zeros(B, device=values.device)
            next_mask = torch.zeros(B, device=values.device)
        cur_mask = mask[:, t]
        delta = token_reward[:, t] + gamma * next_value * next_mask - values[:, t]
        last_gae = delta + gamma * lam * next_mask * last_gae   # TD(λ) recursion
        advantages[:, t] = last_gae * cur_mask
    returns = advantages + values
    return advantages, returns, token_reward


# --------------------------------------------------------------------------- #
# PPO update (clipped surrogate + value loss + KL penalty + entropy bonus)
# --------------------------------------------------------------------------- #
def ppo_update(
    policy: TransformerPolicy, ref_policy: TransformerPolicy, batch: RolloutBatch,
    cfg: PPOConfig, tok: CharTokenizer, optimizer: torch.optim.Optimizer,
) -> dict:
    """Run `ppo_epochs` of clipped-surrogate PPO over one rollout batch.

    Objective = clipped_policy_loss + vf_coef·value_loss + β·KL(π‖π_ref)
                − ent_coef·entropy. KL is the full-distribution KL per token
                against the FROZEN reference (cheap thanks to the tiny vocab).
    """
    policy.train()
    pt, rt = batch.prompt_tokens, batch.response_tokens
    mask = batch.mask
    old_logp = batch.old_log_probs.detach()
    returns = batch.returns.detach()
    valid = mask.bool()

    # Advantage normalisation over valid tokens (guards the "normalization bugs"
    # pitfall from the card).
    adv = batch.advantages.detach()
    if valid.sum() > 0:
        adv = (adv - adv[valid].mean()) / (adv[valid].std() + 1e-8)

    ref_lsm = ref_log_full(ref_policy, pt, rt, tok)           # [B, L_r, V], frozen

    metrics: dict = {}
    for _ in range(cfg.ppo_epochs):
        logp, values, sel_logits = policy_log_probs_and_values(policy, pt, rt, tok)
        new_lsm = F.log_softmax(sel_logits, dim=-1)           # [B, L_r, V]
        ratio = torch.exp(logp - old_logp)                    # π_new / π_old
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
        policy_loss = -(torch.min(surr1, surr2) * mask).sum() / mask.sum().clamp(min=1)
        vf_loss = (((values - returns) ** 2) * mask).sum() / mask.sum().clamp(min=1)
        kl = (new_lsm.exp() * (new_lsm - ref_lsm)).sum(-1)    # KL(π‖π_ref) per token
        kl_mean = (kl * mask).sum() / mask.sum().clamp(min=1)
        entropy = -(new_lsm.exp() * new_lsm).sum(-1)
        ent_mean = (entropy * mask).sum() / mask.sum().clamp(min=1)
        loss = policy_loss + cfg.vf_coef * vf_loss + cfg.beta * kl_mean - cfg.ent_coef * ent_mean
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
        optimizer.step()
        metrics = dict(
            policy_loss=policy_loss.item(), vf_loss=vf_loss.item(),
            kl=kl_mean.item(), entropy=ent_mean.item(), loss=loss.item(),
        )
    return metrics


# --------------------------------------------------------------------------- #
# SFT warm-up (card step 1: "init policy from SFT, freeze reference")
# --------------------------------------------------------------------------- #
def sft_warmup(policy: TransformerPolicy, tok: CharTokenizer,
              cfg: PPOConfig) -> float:
    """Brief teacher-forced supervised pre-training so the policy is a competent
    SFT init before PPO (otherwise sparse RL signal barely moves a random LM)."""
    opt = torch.optim.Adam(policy.parameters(), lr=2e-3)
    policy.train()
    last = 0.0
    for step in range(cfg.sft_steps):
        prompts_str, answers = make_prompts(cfg.rollout_batch_size, seed=step)
        targets = [f"{a:02d}" for a in answers]
        pt = encode_prompts(prompts_str, tok)
        rt = encode_responses(targets, tok)
        L_p = pt.size(1)
        inp = _full_seq(pt, rt, tok)                          # [B, 1+L_p+L_r]
        logits, _ = policy(inp)
        sel = logits[:, L_p:L_p + rt.size(1), :]              # predict response tokens
        loss = F.cross_entropy(sel.reshape(-1, sel.size(-1)), rt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = loss.item()
    return last


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #
def test_edge_cases() -> None:
    """Exercise missing/empty/wrong-type/extreme inputs; each handled or bounded."""
    tok = CharTokenizer()

    # wrong type to tokenizer
    try:
        tok.encode(123)
        raise AssertionError("should have raised TypeError")
    except TypeError:
        print("[PASS] encode() rejects non-str input")

    # empty prompt rejected
    try:
        encode_prompts([""], tok)
        raise AssertionError("should have raised ValueError")
    except ValueError:
        print("[PASS] empty prompt rejected")

    # extreme config rejected by __post_init__ (construct each inside try/except
    # because __post_init__ raises at instantiation time, not at iteration).
    bad_kwargs = [dict(gamma=1.5), dict(lam=-0.1), dict(clip_eps=0),
                  dict(beta=-1.0), dict(ppo_epochs=0)]
    for kw in bad_kwargs:
        try:
            PPOConfig(**kw)
            raise AssertionError(f"should reject PPOConfig({kw})")
        except ValueError:
            pass
    print(f"[PASS] extreme hyperparameters rejected ({len(bad_kwargs)} cases)")

    # reward bounded in [0, 1] for wrong/empty response
    r = compute_rewards(["1+2=", "3*4="], ["", "zz"], [3, 12])
    assert r.shape == (2,)
    assert torch.all((r >= 0) & (r <= 1)), r
    print(f"[PASS] reward bounded [0,1] even on garbage responses -> {r.tolist()}")

    # TransformerConfig divisibility check
    try:
        TransformerConfig(d_model=66, n_heads=4)
        raise AssertionError("should reject non-divisible d_model")
    except ValueError:
        print("[PASS] d_model not divisible by n_heads rejected")


# --------------------------------------------------------------------------- #
# Happy-path demo
# --------------------------------------------------------------------------- #
def demo() -> Tuple[List[float], List[float]]:
    """Run the full RLHF PPO loop end-to-end on synthetic arithmetic data."""
    tok = CharTokenizer()
    tcfg = TransformerConfig(vocab_size=tok.vocab_size)
    cfg = PPOConfig()
    policy = TransformerPolicy(tcfg)

    print("== Step 1: SFT warm-up (init policy, then freeze a reference copy) ==")
    ce = sft_warmup(policy, tok, cfg)
    print(f"   SFT done: {cfg.sft_steps} steps, final CE loss = {ce:.4f}")

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)               # FROZEN reference (never updated)

    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)

    # Fixed held-out eval set (the card's "mean held-out reward" benchmark) for a
    # low-noise policy-improvement curve, separate from the fresh training rollouts.
    eval_prompts, eval_answers = make_prompts(128, seed=999)
    eval_pt = encode_prompts(eval_prompts, tok)

    train_reward_hist: List[float] = []
    eval_reward_hist: List[float] = []
    kl_hist: List[float] = []
    print(f"== Steps 2-4: PPO loop ({cfg.ppo_iters} iters x {cfg.ppo_epochs} epochs) ==")
    for it in range(cfg.ppo_iters):
        # --- training rollout on fresh prompts ---
        prompts_str, answers = make_prompts(cfg.rollout_batch_size, seed=1000 + it)
        pt = encode_prompts(prompts_str, tok)
        rt, old_logp, mask = generate_rollouts(policy, pt, cfg, tok)
        resp_str = [tok.decode(rt[i].tolist()) for i in range(rt.size(0))]
        rewards = compute_rewards(prompts_str, resp_str, answers)

        with torch.no_grad():
            _, values, sel_logits = policy_log_probs_and_values(policy, pt, rt, tok)
            new_lsm = F.log_softmax(sel_logits, dim=-1)
        ref_lsm = ref_log_full(ref_policy, pt, rt, tok)
        kl_pt = (new_lsm.exp() * (new_lsm - ref_lsm)).sum(-1)   # per-token KL vs ref
        adv, returns, _ = compute_gae(
            rewards, values, mask, cfg.gamma, cfg.lam, kl_pt, cfg.kl_reward_coef
        )
        batch = RolloutBatch(pt, rt, old_logp, mask, rewards, adv, returns, values)
        m = ppo_update(policy, ref_policy, batch, cfg, tok, optimizer)
        train_reward_hist.append(rewards.mean().item())

        # --- held-out expected reward (smooth, deterministic improvement curve) ---
        erew = expected_reward(policy, eval_pt, eval_answers, tok)
        eval_reward_hist.append(erew.item())
        kl_hist.append(m["kl"])
        print(
            f"   iter {it + 1:2d}/{cfg.ppo_iters}: "
            f"train_reward={rewards.mean().item():.3f}  "
            f"heldout_reward={erew.item():.3f}  "
            f"kl={m['kl']:.4f}  policy_loss={m['policy_loss']:.4f}"
        )
    return eval_reward_hist, kl_hist


# --------------------------------------------------------------------------- #
# Visualization
# --------------------------------------------------------------------------- #
def plot_reward_kl(reward_hist: List[float], kl_hist: List[float],
                   out_path: str) -> None:
    """Save reward & KL vs PPO iteration to one PNG (twin y-axes)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    it = list(range(1, len(reward_hist) + 1))
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(it, reward_hist, "b-o", label="held-out reward (expected exact-match)")
    ax1.set_xlabel("PPO iteration")
    ax1.set_ylabel("expected reward", color="b")
    ax1.tick_params(axis="y", labelcolor="b")
    ax1.set_ylim(bottom=min(0.0, min(reward_hist) - 0.05),
                 top=max(1.0, max(reward_hist) + 0.05))
    ax2 = ax1.twinx()
    ax2.plot(it, kl_hist, "r-s", label="KL(π‖π_ref)")
    ax2.set_ylabel("KL divergence (nats)", color="r")
    ax2.tick_params(axis="y", labelcolor="r")
    fig.suptitle("Card 10 — PPO: reward & KL vs iteration")
    ax1.legend(loc="upper left")
    ax2.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def run_tests() -> None:
    """Assert shapes, finite loss/KL, frozen reference (SPEC sanity invariants)."""
    set_seed(42)
    tok = CharTokenizer()
    tcfg = TransformerConfig(vocab_size=tok.vocab_size)
    cfg = PPOConfig()
    policy = TransformerPolicy(tcfg)

    pt = encode_prompts(["1+2=", "3*4="], tok)
    rt, old_logp, mask = generate_rollouts(policy, pt, cfg, tok)
    assert rt.shape == (2, cfg.response_len)
    assert old_logp.shape == rt.shape
    assert mask.shape == rt.shape
    print(f"[PASS] rollout shapes: rt{tuple(rt.shape)} logp{tuple(old_logp.shape)}")

    logp, values, sel_logits = policy_log_probs_and_values(policy, pt, rt, tok)
    assert logp.shape == rt.shape
    assert values.shape == rt.shape
    print(f"[PASS] policy log-prob/value shapes match responses: {tuple(logp.shape)}")

    rewards = compute_rewards(
        ["1+2=", "3*4="], [tok.decode(rt[i].tolist()) for i in range(rt.size(0))], [3, 12]
    )
    adv, returns, _ = compute_gae(rewards, values, mask, cfg.gamma, cfg.lam)
    assert adv.shape == values.shape, (adv.shape, values.shape)
    assert returns.shape == values.shape
    print(f"[PASS] advantage shapes match values: {tuple(adv.shape)}")

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    ref_before = [p.detach().clone() for p in ref_policy.parameters()]
    batch = RolloutBatch(pt, rt, old_logp, mask, rewards, adv, returns, values)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    m = ppo_update(policy, ref_policy, batch, cfg, tok, opt)

    assert math.isfinite(m["policy_loss"]), m
    assert math.isfinite(m["kl"]), m
    assert m["kl"] >= 0.0, m
    print(f"[PASS] PPO policy_loss finite ({m['policy_loss']:.4f}); KL finite ({m['kl']:.4f})")

    for before, now in zip(ref_before, ref_policy.parameters()):
        assert torch.equal(before, now.detach()), "reference policy was modified!"
    print("[PASS] reference policy is frozen (no parameter changed)")

    print("\nExpected-vs-actual summary:")
    print(f"  advantage shape == value shape : OK ({tuple(adv.shape)})")
    print(f"  policy_loss finite             : OK ({m['policy_loss']:.4f})")
    print(f"  KL finite & non-negative       : OK ({m['kl']:.4f})")
    print(f"  reference frozen               : OK")


# --------------------------------------------------------------------------- #
# Exercises (hints only)
# --------------------------------------------------------------------------- #
# Exercises:
# 1. Raise beta (the KL penalty coefficient) to 0.5 and re-run. Reward growth
#    should slow and KL shrink — the card's "KL too large -> no learning" trap.
# 2. Set kl_reward_coef > 0 so GAE subtracts a per-token KL penalty inside the
#    reward, and compare the KL trajectory to the pure objective-side beta penalty.
# 3. Replace the deterministic verifier with a tiny trained reward model (an MLP
#    over mean-pooled response embeddings trained to imitate the verifier), then
#    watch for reward hacking as the policy exploits the RM's blind spots.


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    set_seed(42)
    run_tests()
    print()
    test_edge_cases()
    print()
    reward_hist, kl_hist = demo()
    fig_path = os.path.join(FIG_DIR, "card_10_ppo.png")
    plot_reward_kl(reward_hist, kl_hist, fig_path)

    # SPEC outcome asserts: reward does not collapse; KL finite & bounded.
    assert all(math.isfinite(r) for r in reward_hist), "reward not finite"
    assert all(math.isfinite(k) for k in kl_hist), "KL not finite"
    assert reward_hist[-1] > 0.1, f"reward collapsed: {reward_hist[-1]:.3f}"
    assert max(kl_hist) < 5.0, f"KL unbounded: {max(kl_hist):.4f}"
    trend = reward_hist[-1] - reward_hist[0]
    print()
    print(f"[PASS] held-out reward did not collapse: {reward_hist[0]:.3f} -> "
          f"{reward_hist[-1]:.3f} (Δ={trend:+.3f})")
    print(f"[PASS] KL finite & bounded: max={max(kl_hist):.4f}")
    print(f"[PASS] figure saved -> {fig_path}")
    print(f"Card 10 (PPO) complete: {len(reward_hist)} iterations.")


if __name__ == "__main__":
    main()
