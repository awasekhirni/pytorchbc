"""Card 12 — Decoupled clip and Dynamic sAmpling Policy Optimization (DAPO)

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

A GRPO variant for LONG chain-of-thought (CoT) reasoning. DAPO stabilises RL
on long rollouts via three innovations, each clearly separated in the code:

  1. Decoupled clipping  — separate eps_low / eps_high clip ranges on the PPO
     importance ratio (asymmetric: allow larger positive ratio updates,
     smaller negative), with the clip mask computed explicitly.
  2. Dynamic sampling    — drop "uninformative" GRPO groups (all-correct OR
     all-wrong, i.e. zero advantage variance) BEFORE the gradient update.
  3. Token-level loss    — average the policy-gradient surrogate over TOKENS
     (with an explicit loss mask) instead of over sequences, with length
     normalisation, so long rollouts are not penalised purely for length.

ELI5
  Long essays are harder to grade than short answers. DAPO gives the judge a
  finer ruler (token-level loss), throws out uninformative essays (dynamic
  sampling), and loosens the leash asymmetrically (decoupled clipping) so the
  model can improve on long reasoning without collapsing. Concretely: imagine
  a teacher who, instead of one letter grade per essay, marks each sentence,
  ignores essays where every student got the same score (no signal), and lets
  students push their good ideas further than they pull back bad ones.

Abbreviations expanded
  DAPO — Decoupled clip and Dynamic sAmpling Policy Optimization (this card).
  GRPO — Group Relative Policy Optimization: RL that normalises advantages
         within a group of rollouts of the same prompt (no value critic).
  CoT  — Chain-of-Thought: multi-step reasoning text emitted before the answer.
  VAPO — Value-Augmented PPO: a related long-horizon RL method that adds a
         value head; DAPO instead stays critic-free like GRPO.

Purpose / Outcome / Input dataset
  Purpose: stabilise RL on long-CoT reasoning where standard GRPO becomes
  unstable due to long rollouts, sparse rewards, and high variance.
  Outcome: a reasoning checkpoint with stable training on long-CoT and
  improved accuracy vs GRPO on long-horizon tasks.
  Input dataset: reasoning prompts with verifiable answers (math, code) and
  long CoT rollouts. Here: synthetic single-digit addition "a+b" with a
  multi-step trace "a;b;sum" (3 phases, ~5-7 generated chars).

Assumptions
  - Python 3.10+, CPU-only torch, runs in < 60 s, no network.
  - Data is SYNTHETIC and toy-sized (a,b in 0..4); a fixed seed makes runs
    reproducible. Char-level tokenizer, vocab < 20.
  - The policy is a tiny 2-layer decoder-only Transformer (d_model=64) trained
    from scratch in this file; DAPO is run on top of a brief SFT warmup
    (DAPO in production starts from an SFT/RFT checkpoint).

Source datasets
  Real datasets the card references: GSM8K (grade-school math, 8.5k problems,
  MIT licence, schema: question + answer + CoT), MATH (competition math,
  12.5k problems, MIT licence), AIME (American Invitational Mathematics Exam,
  ~880 problems). The code does NOT use them; it generates a SYNTHETIC
  arithmetic dataset with a fixed seed: for (a,b) in {0..4}^2 the prompt is
  "a+b" and the canonical multi-step trace is "a;b;a+b" (copy a, copy b,
  emit the sum).

Expected outcomes
  - reward (fraction of correct rollouts) trends UP over iterations.
  - fraction of groups KEPT by dynamic sampling is < 1.0 (some groups
    filtered) and > 0.0 (some kept); typically peaks mid-training when
    ~half the rollouts are correct (max variance), then declines.
  - decoupled clip uses eps_low=0.20, eps_high=0.28 (two DIFFERENT eps).
  - token-level loss is averaged over an explicit mask of generated tokens.
  - on every kept (nonzero-variance) group, mean(advantage) ~= 0 exactly
    (within 1e-5), by construction of group-relative advantages.

Required packages
  torch numpy matplotlib  (and the Python standard library only).
"""
from __future__ import annotations

import os
import math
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


# ------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and (CPU) PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU seed set by torch.manual_seed in torch 2.x


# ------------------------------------------------------------------
# Dataclasses
# ------------------------------------------------------------------
@dataclass
class DAPOConfig:
    """All hyperparameters for the DAPO loop (with sensible defaults)."""
    # task
    a_range: Tuple[int, int] = (0, 4)
    b_range: Tuple[int, int] = (0, 4)
    # GRPO
    group_size: int = 8           # G rollouts per prompt
    n_prompts_per_iter: int = 8
    n_iters: int = 25
    # DAPO innovations
    eps_low: float = 0.20         # decoupled clip lower bound -> ratio >= 1 - eps_low
    eps_high: float = 0.28        # decoupled clip upper bound -> ratio <= 1 + eps_high
                                  # eps_high > eps_low: larger positive updates allowed
    dynamic_sampling: bool = True  # drop zero-variance groups before update
    token_level_loss: bool = True  # average PG term over tokens (with mask)
    # optimisation
    lr: float = 5e-3
    k_epochs: int = 2             # PPO-style epochs over the rollout buffer
    grad_clip: float = 1.0
    # generation
    max_new_tokens: int = 8
    temperature: float = 1.0
    # KL / reference (DAPO removes KL by default; kept here as an option)
    kl_coef: float = 0.0
    # model
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    max_len: int = 48
    seed: int = 42


@dataclass
class Sample:
    """One rollout: prompt, generated trace, reward, advantage, bookkeeping."""
    prompt: str
    response: str
    reward: float = 0.0
    advantage: float = 0.0
    group_id: int = -1
    full_ids: Optional[List[int]] = None
    prompt_len: int = 0
    old_logps: List[float] = field(default_factory=list)


@dataclass
class GroupStats:
    """Per-group GRPO statistics used by dynamic sampling."""
    group_id: int
    rewards: List[float]
    mean: float
    std: float
    kept: bool


# ------------------------------------------------------------------
# Char-level tokenizer
# ------------------------------------------------------------------
class CharTokenizer:
    """Tiny char-level tokenizer with <pad> and <bos>."""
    def __init__(self) -> None:
        chars = "0123456789+;="   # digits, plus, semicolon, equals
        self.chars: List[str] = ["<pad>", "<bos>"] + list(chars)
        self.stoi: Dict[str, int] = {c: i for i, c in enumerate(self.chars)}
        self.itos: Dict[int, str] = {i: c for i, c in enumerate(self.chars)}
        self.pad_id = 0
        self.bos_id = 1
        self.vocab_size = len(self.chars)

    def encode(self, s: str, add_bos: bool = True) -> List[int]:
        ids = [self.bos_id] if add_bos else []
        for c in s:
            if c not in self.stoi:
                raise ValueError(f"unknown char {c!r} in {s!r}")
            ids.append(self.stoi[c])
        return ids

    def decode(self, ids: List[int]) -> str:
        out: List[str] = []
        for i in ids:
            if i in (self.pad_id, self.bos_id):
                continue
            out.append(self.itos[i])
        return "".join(out)


# ------------------------------------------------------------------
# From-scratch decoder-only Transformer
# ------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention implemented from scratch."""
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)               # each (B, T, H, hd)
        q = q.permute(0, 2, 1, 3)                 # (B, H, T, hd)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        att = att.masked_fill(~mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).permute(0, 2, 1, 3).reshape(B, T, D)
        return self.proj(y)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: attention + MLP."""
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    """Small decoder-only Transformer for char-level LM."""
    def __init__(self, vocab_size: int, d_model: int = 64, n_layers: int = 2,
                 n_heads: int = 4, max_len: int = 48) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.token_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return self.lm_head(x)


# ------------------------------------------------------------------
# Generation
# ------------------------------------------------------------------
@torch.no_grad()
def generate_with_logp(model: TinyTransformer, prompt_ids: torch.Tensor,
                       max_new_tokens: int, temperature: float = 1.0
                       ) -> Tuple[torch.Tensor, List[float]]:
    """Autoregressive sampling; returns full ids and per-token old log-probs."""
    model.eval()
    ids = prompt_ids.clone()
    gen_logps: List[float] = []
    for _ in range(max_new_tokens):
        logits = model(ids.unsqueeze(0))           # (1, T, V)
        next_logits = logits[0, -1, :] / temperature
        logp = F.log_softmax(next_logits, dim=-1)
        probs = logp.exp()
        nxt = torch.multinomial(probs, num_samples=1)   # (1,)
        gen_logps.append(float(logp[nxt].item()))
        ids = torch.cat([ids, nxt], dim=0)
    return ids, gen_logps


# ------------------------------------------------------------------
# Task: synthetic long-CoT arithmetic
# ------------------------------------------------------------------
def make_prompt(a: int, b: int) -> str:
    """Prompt for the task: 'a+b'."""
    return f"{a}+{b}"


def make_target_trace(a: int, b: int) -> str:
    """Canonical multi-step CoT: copy a, copy b, emit sum -> 'a;b;sum'.

    Three phases separated by ';': a long-horizon trace even though each
    phase is one char, so the rollout spans several generated tokens.
    """
    return f"{a};{b};{a+b}"


def reward_fn(generated_text: str, a: int, b: int) -> float:
    """Binary verifier: 1.0 iff the integer after the last ';' equals a+b.

    The verifier only checks the FINAL answer, matching how verifiable
    rewards work on math/code reasoning benchmarks (GSM8K etc.).
    """
    target = a + b
    parts = generated_text.split(";")
    if not parts:
        return 0.0
    last = parts[-1].strip()
    digits = ""
    for ch in last:
        if ch.isdigit():
            digits += ch
        else:
            break
    if not digits:
        return 0.0
    try:
        val = int(digits)
    except ValueError:
        return 0.0
    return 1.0 if val == target else 0.0


def make_dataset(cfg: DAPOConfig) -> List[Tuple[int, int]]:
    """Enumerate all (a,b) pairs in the configured range."""
    amin, amax = cfg.a_range
    bmin, bmax = cfg.b_range
    return [(a, b) for a in range(amin, amax + 1) for b in range(bmin, bmax + 1)]


# ------------------------------------------------------------------
# GRPO base: group-relative advantages + dynamic sampling filter
# ------------------------------------------------------------------
def compute_group_advantages(rewards: List[float]
                             ) -> Tuple[List[float], float, float]:
    """GRPO group-relative advantage: A_i = (r_i - mean) / (std + eps).

    Returns (advantages, mean, std). On a zero-variance group (all rewards
    equal) every advantage is 0.0 and std == 0 — dynamic sampling must drop
    these. On a kept (nonzero-variance) group, mean(advantages) == 0 exactly.
    """
    if not isinstance(rewards, (list, tuple, np.ndarray)):
        raise TypeError(f"rewards must be list/tuple/ndarray, got {type(rewards)}")
    if len(rewards) == 0:
        return [], 0.0, 0.0
    arr = np.asarray(rewards, dtype=np.float64)
    mean_r = float(arr.mean())
    std_r = float(arr.std())
    if std_r < 1e-8:
        return [0.0] * len(rewards), mean_r, std_r
    adv = ((arr - mean_r) / (std_r + 1e-8)).tolist()
    return adv, mean_r, std_r


def dynamic_sampling_filter(groups: List[List[float]], enabled: bool = True
                             ) -> Tuple[List[int], List[GroupStats]]:
    """Return indices of KEPT groups + per-group stats.

    A group is KEPT iff its reward variance is nonzero (informative);
    all-correct and all-wrong groups are filtered BEFORE the update.
    """
    kept_idx: List[int] = []
    stats: List[GroupStats] = []
    for gi, rewards in enumerate(groups):
        _, m, s = compute_group_advantages(rewards)
        kept = (s > 1e-8) if enabled else True
        stats.append(GroupStats(gi, rewards, m, s, kept))
        if kept:
            kept_idx.append(gi)
    return kept_idx, stats


# ------------------------------------------------------------------
# DAPO loss: decoupled clip + token-level (masked) surrogate
# ------------------------------------------------------------------
def dapo_surrogate_loss(policy: TinyTransformer,
                        full_ids: torch.Tensor,
                        prompt_len: int,
                        old_logps: List[float],
                        advantage: float,
                        eps_low: float,
                        eps_high: float,
                        ref_policy: Optional[TinyTransformer] = None,
                        kl_coef: float = 0.0,
                        ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """DAPO per-rollout loss with decoupled clip and token-level averaging.

    full_ids  : (T,) prompt+generation token ids.
    prompt_len: number of prompt tokens (generation = full_ids[prompt_len:]).
    old_logps : log pi_old(a_t) for each generated token (length T - prompt_len).

    Innovations vs PPO/GRPO:
      * Decoupled clip: ratio clipped to [1-eps_low, 1+eps_high] with
        eps_low != eps_high (asymmetric). eps_low=0.20 < eps_high=0.28 means
        the ratio may grow up to 1.28 (push good tokens further) but may only
        shrink to 0.80 (pull bad tokens less), protecting long CoT from
        collapse. PPO uses one symmetric eps.
      * Token-level loss: surrogate averaged over generated TOKENS via an
        explicit mask (with length normalisation), not over sequences.
    """
    T = full_ids.shape[0]
    logits = policy(full_ids.unsqueeze(0))            # (1, T, V)
    logp_all = F.log_softmax(logits[:, :-1, :], dim=-1)  # (1, T-1, V)
    targets = full_ids[1:]                            # (T-1,)
    token_logp = logp_all[0].gather(1, targets.unsqueeze(1)).squeeze(1)  # (T-1,)

    n_gen = T - prompt_len
    if n_gen <= 0:
        zero = torch.zeros((), device=token_logp.device, requires_grad=True)
        return zero, {"ratio_mean": 0.0, "clip_active": 0, "n_tokens": 0,
                      "entropy": 0.0}

    # ---- explicit loss mask: 1 only on generated-token positions ----
    # token_logp[i] predicts full_ids[i+1]; generated tokens are
    # full_ids[prompt_len .. T-1], so keep i in [prompt_len-1, T-2].
    mask = torch.zeros(T - 1, dtype=token_logp.dtype, device=token_logp.device)
    start = prompt_len - 1
    mask[start: start + n_gen] = 1.0

    old_full = torch.zeros(T - 1, dtype=token_logp.dtype, device=token_logp.device)
    old_full[start: start + n_gen] = torch.tensor(
        old_logps, dtype=token_logp.dtype, device=token_logp.device)

    # ---- importance ratio (per token) ----
    ratio = torch.exp(token_logp - old_full)          # (T-1,)

    # ---- DECOUPLED CLIP ----
    # PPO uses one eps; DAPO splits it: stricter floor, looser ceiling.
    clip_low = 1.0 - eps_low      # ratio floor (limits negative updates)
    clip_high = 1.0 + eps_high    # ratio ceiling (limits positive updates)
    assert clip_low != clip_high, "decoupled clip requires eps_low != eps_high"
    ratio_clipped = torch.clamp(ratio, min=clip_low, max=clip_high)

    surr1 = ratio * advantage
    surr2 = ratio_clipped * advantage
    surrogate = torch.min(surr1, surr2)              # PPO conservative min

    # ---- explicit clip mask: 1 where the clipped surrogate is the active one ----
    # For advantage > 0, the HIGH clip engages when ratio > clip_high.
    # For advantage < 0, the LOW clip engages when ratio < clip_low.
    clip_mask = ((surr2 < surr1) & (mask > 0)).float()

    # ---- TOKEN-LEVEL LOSS with mask and length normalisation ----
    n_valid = mask.sum().clamp(min=1.0)
    pg_loss = -(surrogate * mask).sum() / n_valid     # mean over generated tokens

    # optional entropy bonus (encourages exploration) on generated positions
    ent = -(logp_all.exp() * logp_all).sum(-1)        # (1, T-1)
    entropy = (ent[0] * mask).sum() / n_valid
    loss = pg_loss - 0.01 * entropy

    # optional KL to a frozen reference (DAPO sets kl_coef=0 by default)
    if ref_policy is not None and kl_coef > 0.0:
        with torch.no_grad():
            ref_logits = ref_policy(full_ids.unsqueeze(0))[:, :-1, :]
            ref_logp = F.log_softmax(ref_logits, dim=-1)
            ref_token_logp = ref_logp[0].gather(1, targets.unsqueeze(1)).squeeze(1)
        kl_per_tok = ratio - 1.0 - torch.log(ratio.clamp(min=1e-8))
        kl = (kl_per_tok * mask).sum() / n_valid
        loss = loss + kl_coef * kl

    diag = {
        "ratio_mean": float((ratio * mask).sum().item() / n_valid.item()),
        "clip_active": int(clip_mask.sum().item()),
        "n_tokens": int(n_valid.item()),
        "entropy": float(entropy.item()),
    }
    return loss, diag


# ------------------------------------------------------------------
# SFT warmup (DAPO in production starts from an SFT/RFT checkpoint)
# ------------------------------------------------------------------
def sft_warmup(policy: TinyTransformer, tokenizer: CharTokenizer,
               prompts: List[Tuple[int, int]], n_steps: int = 60,
               lr: float = 2e-2) -> None:
    """Brief supervised fine-tune so the policy emits well-formed traces."""
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for _ in range(n_steps):
        a, b = random.choice(prompts)
        p_ids = tokenizer.encode(make_prompt(a, b))
        t_ids = tokenizer.encode(make_target_trace(a, b), add_bos=False)
        full = p_ids + t_ids
        full_t = torch.tensor(full, dtype=torch.long)
        logits = policy(full_t.unsqueeze(0))[:, :-1, :]   # (1, T-1, V)
        pl = len(p_ids)
        # train only on target positions
        target_logits = logits[0, pl - 1:, :]
        target_tokens = full_t[pl:]
        loss = F.cross_entropy(target_logits, target_tokens)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()


# ------------------------------------------------------------------
# DAPO training loop (builds on GRPO)
# ------------------------------------------------------------------
def dapo_train(policy: TinyTransformer, tokenizer: CharTokenizer,
               config: DAPOConfig, prompts: List[Tuple[int, int]],
               ref_policy: Optional[TinyTransformer] = None
               ) -> Tuple[List[float], List[float], List[Dict[str, float]]]:
    """Run the DAPO loop. Returns reward, kept-fraction, clip diagnostics."""
    opt = torch.optim.Adam(policy.parameters(), lr=config.lr)
    reward_hist: List[float] = []
    kept_frac_hist: List[float] = []
    clip_hist: List[Dict[str, float]] = []

    for it in range(config.n_iters):
        batch = random.sample(prompts, min(config.n_prompts_per_iter, len(prompts)))

        # 1) Rollout: G samples per prompt (capture old log-probs for the ratio)
        groups: List[List[Sample]] = []
        for gi, (a, b) in enumerate(batch):
            p_ids = tokenizer.encode(make_prompt(a, b))
            p_t = torch.tensor(p_ids, dtype=torch.long)
            grp: List[Sample] = []
            for _ in range(config.group_size):
                full_t, old_lp = generate_with_logp(
                    policy, p_t, config.max_new_tokens, config.temperature)
                gen_text = tokenizer.decode(full_t[len(p_ids):].tolist())
                r = reward_fn(gen_text, a, b)
                grp.append(Sample(
                    prompt=make_prompt(a, b), response=gen_text, reward=r,
                    group_id=gi,
                    full_ids=full_t.tolist(), prompt_len=len(p_ids),
                    old_logps=old_lp))
            groups.append(grp)

        # 2) GRPO advantages + DYNAMIC SAMPLING (drop zero-variance groups)
        kept_samples: List[Sample] = []
        n_kept = 0
        for grp in groups:
            rewards = [s.reward for s in grp]
            advs, _, std_r = compute_group_advantages(rewards)
            if config.dynamic_sampling and std_r < 1e-8:
                continue                      # uninformative group -> drop
            n_kept += 1
            for s, adv in zip(grp, advs):
                s.advantage = adv
                kept_samples.append(s)

        kept_frac = n_kept / max(len(groups), 1)
        kept_frac_hist.append(kept_frac)
        avg_r = float(np.mean([s.reward for g in groups for s in g]))
        reward_hist.append(avg_r)

        # 3) UPDATE: k PPO-style epochs over kept samples (token-level loss)
        clip_active_tot = 0
        n_tok_tot = 0
        ratio_sum = 0.0
        if kept_samples:
            policy.train()
            for epoch in range(config.k_epochs):
                random.shuffle(kept_samples)
                for i in range(0, len(kept_samples), 8):
                    mb = kept_samples[i: i + 8]
                    opt.zero_grad()
                    tot = 0.0
                    for s in mb:
                        full_t = torch.tensor(s.full_ids, dtype=torch.long)
                        loss, diag = dapo_surrogate_loss(
                            policy, full_t, s.prompt_len, s.old_logps,
                            s.advantage, config.eps_low, config.eps_high,
                            ref_policy=ref_policy, kl_coef=config.kl_coef)
                        tot = tot + loss
                        if epoch == 0:
                            clip_active_tot += diag["clip_active"]
                            n_tok_tot += diag["n_tokens"]
                            ratio_sum += diag["ratio_mean"] * diag["n_tokens"]
                    (tot / len(mb)).backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_clip)
                    opt.step()
        clip_hist.append({
            "ratio_mean": ratio_sum / max(n_tok_tot, 1),
            "clip_active": clip_active_tot,
            "n_tok": n_tok_tot,
        })
        if (it + 1) % 5 == 0 or it == 0:
            print(f"  iter {it+1:2d}/{config.n_iters}: reward={avg_r:.3f}  "
                  f"kept_frac={kept_frac:.2f}  ratio={clip_hist[-1]['ratio_mean']:.3f}  "
                  f"clip_active={clip_active_tot}/{n_tok_tot}")

    return reward_hist, kept_frac_hist, clip_hist


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------
def run_tests() -> None:
    """Assert the four DAPO invariants the SPEC requires."""
    set_seed(42)
    print("=== run_tests ===")
    cfg = DAPOConfig()

    # 1) advantage mean ~= 0 on KEPT (nonzero-variance) groups
    rewards = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    advs, m, s = compute_group_advantages(rewards)
    assert s > 1e-6, "mixed group must have nonzero variance"
    assert abs(float(np.mean(advs))) < 1e-5, f"adv mean ~= 0, got {np.mean(advs)}"
    print("[PASS] advantage mean ~= 0 on kept (nonzero-variance) group")

    # 2) dynamic sampling filters zero-variance groups (all-correct / all-wrong)
    kept, stats = dynamic_sampling_filter(
        [[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], rewards], enabled=True)
    assert len(kept) == 1 and kept[0] == 2, f"only the mixed group kept, got {kept}"
    assert not stats[0].kept and not stats[1].kept and stats[2].kept
    assert all(stats[i].std < 1e-8 for i in (0, 1)), "filtered groups have zero std"
    assert stats[2].std > 1e-8, "kept group has nonzero variance"
    print("[PASS] dynamic sampling filters all-correct and all-wrong groups; "
          "kept groups have nonzero variance")

    # 3) decoupled clip uses TWO DIFFERENT eps
    assert cfg.eps_low != cfg.eps_high, "decoupled clip needs eps_low != eps_high"
    assert (1.0 - cfg.eps_low) != (1.0 + cfg.eps_high)
    print(f"[PASS] decoupled clip: eps_low={cfg.eps_low} != eps_high={cfg.eps_high}")

    # 4) token-level loss uses an explicit mask
    tok = CharTokenizer()
    model = TinyTransformer(tok.vocab_size, d_model=32, n_layers=1, n_heads=2, max_len=48)
    p = tok.encode("3+5")
    t = tok.encode("3;5;8", add_bos=False)
    full = torch.tensor(p + t, dtype=torch.long)
    old_lp = [0.0] * len(t)
    loss, diag = dapo_surrogate_loss(
        model, full, prompt_len=len(p), old_logps=old_lp,
        advantage=1.0, eps_low=0.2, eps_high=0.28)
    assert torch.isfinite(loss), "loss must be finite"
    assert diag["n_tokens"] == len(t), f"masked token count = {diag['n_tokens']} != {len(t)}"
    # changing prompt_len must change which tokens are masked
    _, diag2 = dapo_surrogate_loss(
        model, full, prompt_len=len(p) + 1, old_logps=old_lp[1:],
        advantage=1.0, eps_low=0.2, eps_high=0.28)
    assert diag2["n_tokens"] == len(t) - 1, "mask must track prompt_len"
    print("[PASS] token-level loss averages over an explicit mask of generated tokens")

    # 5) tiny transformer forward shape
    logits = model(full.unsqueeze(0))
    assert logits.shape == (1, full.shape[0], tok.vocab_size)
    print("[PASS] transformer forward shape correct")

    # 6) reward_fn verifier
    assert reward_fn("3;5;8", 3, 5) == 1.0
    assert reward_fn("3;5;9", 3, 5) == 0.0
    assert reward_fn("", 3, 5) == 0.0
    assert reward_fn("abc", 3, 5) == 0.0
    print("[PASS] reward_fn verifier behaves correctly")
    print()


def test_edge_cases() -> None:
    """Exercise missing/empty/wrong-type/extreme inputs."""
    print("=== test_edge_cases ===")
    advs, m, s = compute_group_advantages([])
    assert advs == [] and s < 1e-8
    print("[PASS] empty rewards -> empty advantages, zero std")
    advs, m, s = compute_group_advantages([0.5])
    assert len(advs) == 1 and s < 1e-8
    print("[PASS] single reward -> zero variance (uninformative)")
    try:
        compute_group_advantages("abc")
        assert False, "should have raised"
    except (TypeError, ValueError):
        print("[PASS] wrong type raises")
    _, _, s = compute_group_advantages([1e6, 1e6, 1e6])
    assert s < 1e-8
    print("[PASS] extreme equal rewards -> zero variance")
    tok = CharTokenizer()
    try:
        tok.encode("x")
        assert False
    except ValueError:
        print("[PASS] unknown char raises ValueError")
    kept, _ = dynamic_sampling_filter([[1.0, 1.0], [0.0, 1.0]], enabled=False)
    assert len(kept) == 2
    print("[PASS] dynamic sampling disabled keeps all groups")
    print()


# ------------------------------------------------------------------
# Demo
# ------------------------------------------------------------------
def demo() -> Dict:
    """Run DAPO end-to-end on synthetic long-CoT arithmetic."""
    print("=== demo: DAPO on synthetic long-CoT arithmetic ===")
    cfg = DAPOConfig()
    set_seed(cfg.seed)
    tok = CharTokenizer()
    policy = TinyTransformer(tok.vocab_size, d_model=cfg.d_model,
                             n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                             max_len=cfg.max_len)
    prompts = make_dataset(cfg)
    print(f"vocab={tok.vocab_size}  model params={sum(p.numel() for p in policy.parameters())}  "
          f"dataset size={len(prompts)}  (a,b) pairs")

    print("SFT warmup (60 steps) ...")
    sft_warmup(policy, tok, prompts, n_steps=60, lr=2e-2)

    # optional frozen reference (DAPO removes KL by default; kl_coef=0)
    ref = TinyTransformer(tok.vocab_size, d_model=cfg.d_model,
                          n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                          max_len=cfg.max_len)
    ref.load_state_dict(policy.state_dict())
    for p_ in ref.parameters():
        p_.requires_grad = False

    print(f"DAPO training: {cfg.n_iters} iters, G={cfg.group_size}, "
          f"eps_low={cfg.eps_low} eps_high={cfg.eps_high}, "
          f"dynamic_sampling={cfg.dynamic_sampling}, token_level_loss={cfg.token_level_loss}")
    r_hist, kf_hist, clip_hist = dapo_train(policy, tok, cfg, prompts, ref_policy=ref)

    print(f"\nreward: start={r_hist[0]:.3f} -> end={r_hist[-1]:.3f}")
    print(f"kept_frac: mean={np.mean(kf_hist):.2f}, min={min(kf_hist):.2f}, max={max(kf_hist):.2f}")
    print(f"some groups filtered: {any(k < 1.0 for k in kf_hist)}  "
          f"some groups kept: {any(k > 0.0 for k in kf_hist)}")

    # SPEC assertions on the demo run
    assert cfg.eps_low != cfg.eps_high, "decoupled clip must use two different eps"
    assert any(k < 1.0 for k in kf_hist), "dynamic sampling must filter some groups"
    assert any(k > 0.0 for k in kf_hist), "some groups must be kept"
    assert r_hist[-1] >= r_hist[0] - 0.15, "reward should not collapse"
    print("[PASS] SPEC invariants hold on the demo run")
    return {"reward": r_hist, "kept_frac": kf_hist, "clip": clip_hist, "cfg": cfg}


# ------------------------------------------------------------------
# Visualization
# ------------------------------------------------------------------
def plot_dapo(result: Dict, out_path: str) -> None:
    """Save reward-vs-iter and kept-fraction-vs-iter to one figure."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    r = result["reward"]
    k = result["kept_frac"]
    it = np.arange(1, len(r) + 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    ax1.plot(it, r, "-o", color="tab:blue", ms=3, label="mean reward")
    ax1.set_ylabel("Mean reward (fraction correct)")
    ax1.set_title("DAPO on synthetic long-CoT arithmetic")
    ax1.grid(alpha=0.3); ax1.legend(loc="best")
    ax2.plot(it, k, "-s", color="tab:orange", ms=3, label="frac groups kept")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Fraction of groups kept")
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(alpha=0.3); ax2.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"figure saved -> {out_path}")


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
def main() -> None:
    set_seed(42)
    run_tests()
    test_edge_cases()
    result = demo()
    fig_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "figures", "card_12_dapo.png")
    plot_dapo(result, fig_path)
    print("\nDONE: DAPO module ran end-to-end on CPU.")
    print(f"  reward start/end: {result['reward'][0]:.3f} / {result['reward'][-1]:.3f}")
    print(f"  kept_frac min/max: {min(result['kept_frac']):.2f} / {max(result['kept_frac']):.2f}")


# Exercises (hints only, not solutions):
# 1. Replace the binary verifier with a partial-credit reward (e.g. +0.3 for
#    valid format). How does the kept-fraction curve change? Does reward
#    climb faster or slower?
# 2. Set eps_low == eps_high (standard symmetric PPO clip) and compare reward
#    stability and kept_frac against the asymmetric DAPO clip on the same seed.
# 3. Add a true long-horizon task: two-digit addition with a 5-step CoT
#    ("c1:..;c2:..;c3:..;c4:..;=sum"). Increase max_new_tokens and max_len,
#    and check that token-level loss keeps training stable as rollout grows.

if __name__ == "__main__":
    main()
